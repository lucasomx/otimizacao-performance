"""Executar da raiz com python FINAL/qualidade_final.py."""
import csv, subprocess, json, tempfile, hashlib
from multiprocessing import active_children
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
if "--avaliar" in sys.argv:
    import onnxruntime as ort
    ort.disable_telemetry_events()

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parent
sys.path.insert(0, str(RAIZ))
import tartaruga as t



def salvar(pasta, nome, linhas):
    with (pasta / nome).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)


def avaliar(pasta):
    import onnxruntime as ort
    from T3.servidor_t3 import Servidor
    pasta.mkdir()
    print("ONNX Runtime", ort.__version__, flush=True)
    torch.set_num_threads(2)
    b = t.Bancada()
    b.preparar(cache=str(RAIZ / "modelo.pt"))
    X, y = b.verificacao(n=4000, seed=43)
    textos, rotulos = t.gerar_tickets(4000, 43)
    np.testing.assert_array_equal(y, rotulos)
    ref = t.prever(b.modelo, X, lote=256)
    f1 = t.f1_macro(y, ref)
    print(f"FP32 de referência: {f1:.6f}")
    if round(f1, 4) != 0.9138:
        raise RuntimeError("Conferir referência da T1")

    modelo = RAIZ / "T2" / "artefatos" / "tartaruga_int8.onnx"
    sessao = t.sessao_onnx(str(modelo), threads=1)
    entrada = sessao.get_inputs()[0].name
    dados = X.numpy().astype(np.float32, copy=False)

    def prever_lotes(n):
        return np.concatenate([
            np.asarray(sessao.run(None, {entrada: dados[i:i+n]})[0]).argmax(axis=1)
            for i in range(0, len(y), n)
        ])

    p1 = prever_lotes(1)
    p2 = prever_lotes(2)
    # map preserva a ordem dos textos. Dois clientes permitem lotes mistos.
    with Servidor(processos=2, threads=1, lote_max=2, timeout_ms=0.5,
                  textos_aquecimento=list(b.textos_teste[:20])) as servidor:
        filhos = active_children()
        servidor.distribuicao_lotes.clear()
        with ThreadPoolExecutor(max_workers=2) as clientes:
            pe = np.asarray(list(clientes.map(servidor.responder, textos))).reshape(-1)
        lotes = dict(servidor.distribuicao_lotes)
    for filho in filhos:
        filho.join(timeout=2)
    codigos = {p.pid:p.exitcode for p in filhos}
    print("Lotes:", lotes, "| filhos:", codigos)
    meta = dict(ort=ort.__version__, sha256=hashlib.sha256(modelo.read_bytes()).hexdigest(),
                seed=43, seed_bootstrap=42, lotes=lotes, filhos=codigos)
    (pasta/"ambiente.json").write_text(json.dumps(meta, indent=2))
    if sum(k*v for k, v in lotes.items()) != len(y):
        raise RuntimeError("Contagem de lotes incompatível")
    preds = dict(fp32=ref, lote1=p1, lote2=p2, dinamico=pe)
    for p in preds.values():
        if p.shape != y.shape or not np.isin(p, [0, 1, 2, 3]).all():
            raise ValueError("Conferir formato das predições")
    salvar(pasta, "qualidade_predicoes.csv", [
        dict(i=i, rotulo=y[i], **{k: p[i] for k, p in preds.items()})
        for i in range(len(y))
    ])
    linhas = []
    for a, bnome in [("lote1", "lote2"), ("lote1", "dinamico"),
                     ("fp32", "lote1"), ("fp32", "lote2"), ("fp32", "dinamico")]:
        pa, pb = preds[a], preds[bnome]
        bs = t.bootstrap_queda_f1(y, pa, pb, n=2000, confianca=0.95, seed=42)
        lo, hi = bs["ic_inf_pp"], bs["ic_sup_pp"]
        status = "DENTRO" if hi <= 1 else ("FORA" if lo > 1 else "INCONCLUSIVO")
        mudou = int(np.count_nonzero(pa != pb))
        f = t.f1_macro(y, pb)
        print(f"{a} -> {bnome}: {mudou}/4000 alteradas | F1={f:.6f} | "
              f"queda={bs['queda_pp']:.4f} p.p. | IC95% [{lo:.4f}, {hi:.4f}] | {status}")
        linhas.append(dict(referencia=a, variante=bnome, alteradas=mudou,
                           f1_ref=t.f1_macro(y, pa), f1_variante=f, **bs,
                           orcamento_1pp=status, lotes_E_1=lotes.get(1, 0),
                           lotes_E_2=lotes.get(2, 0)))
    salvar(pasta, "qualidade_resultados.csv", linhas)


    if len(filhos)<2 or any(p.exitcode != 0 for p in filhos):
        raise SystemExit("Encerramento dos processos filhos não confirmado")


def comparar(base):
    def ler(nome):
        pasta = base/nome
        meta = json.loads((pasta/"ambiente.json").read_text())
        with (pasta/"qualidade_predicoes.csv").open() as f:
            linhas = list(csv.DictReader(f))
        if len(linhas)!=4000:
            raise ValueError("Contagem incorreta")
        return meta, {k:np.array([int(r[k]) for r in linhas]) for k in linhas[0]}
    a,x = ler("original")
    b,y = ler("alternativa")
    if a["sha256"]!=b["sha256"] or a["ort"]==b["ort"]:
        raise ValueError("Confira modelos e versões")
    for k in ("i","rotulo","fp32"):
        np.testing.assert_array_equal(x[k],y[k])
    print("Comparação direta",a["ort"],"->",b["ort"])
    linhas=[]
    for k in ("lote1","lote2","dinamico"):
        n=int(np.count_nonzero(x[k]!=y[k]))
        bs=t.bootstrap_queda_f1(x["rotulo"], x[k], y[k], n=2000, confianca=0.95, seed=42)
        print(f"{k}: {n}/4000 diferentes | queda={bs['queda_pp']:.4f} p.p.")
        linhas.append(dict(variante=k, alteradas=n, **bs))
    salvar(base,"comparacao.csv",linhas)


def main():
    if sys.argv[1:2]==["--avaliar"]:
        avaliar(Path(sys.argv[2]))
        return
    raiz=PASTA/"resultados"
    raiz.mkdir(exist_ok=True)
    base=Path(tempfile.mkdtemp(prefix="qualidade_",dir=raiz))
    print("Destino:",base,flush=True)
    ambientes={"original":sys.executable}
    if len(sys.argv)>1:
        ambientes["alternativa"]=sys.argv[1]
    codigos={}
    for nome,exe in ambientes.items():
        cmd=[exe,"-X","faulthandler",str(Path(__file__).resolve()),"--avaliar",str(base/nome)]
        codigos[nome]=subprocess.run(cmd,check=False).returncode
    print("Saídas:",codigos)
    (base/"saidas.json").write_text(json.dumps(codigos))
    if any(codigos.values()):
        raise SystemExit("Falha de execução. Confira os registros.")
    if len(ambientes)==2:
        comparar(base)


if __name__=="__main__":
    main()
