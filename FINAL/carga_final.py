"""Carga aberta local com uma ou duas filas independentes no mesmo computador."""
import csv
import json
import os
import platform
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from importlib.metadata import version

import numpy as np
import onnxruntime as ort
import psutil

ort.disable_telemetry_events()
PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parent
sys.path.insert(0, str(RAIZ))
import tartaruga as t
from T3.servidor_t3 import Servidor

DURACAO, AQUEC, CLIENTES = 10, 1, 16
SEEDS = range(42, 47)
CENARIOS = [(1, 800), (1, 1000), (2, 1600)]


def salvar(arquivo, linhas):
    with arquivo.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(linhas)


def medir(destino, servidores, textos, taxa, seed):
    # Sorteio independente da agenda. Cada fila recebe em média metade do pico.
    nrep = len(servidores)
    rng = np.random.default_rng(10000 + seed)
    rotas = rng.integers(0, nrep, size=4*taxa*(DURACAO+AQUEC))
    entradas = [(int(r), textos[i % len(textos)]) for i, r in enumerate(rotas)]
    for s in servidores:
        s.distribuicao_lotes.clear()

    def atender(item):
        r, texto = item
        return servidores[r].responder(texto)

    r = t.carga_aberta(atender, taxa_req_s=taxa, duracao_s=DURACAO,
                       trabalhadores=CLIENTES, entradas=entradas,
                       aquecimento_s=AQUEC, poisson=True, seed=seed, imprimir=False)
    lat = np.asarray(r["latencias_ms"])
    serv = r["servico_ms"]
    n = len(lat)
    if n < 100 or n != len(serv) or not np.all(np.isfinite(lat)):
        raise ValueError("Medições inválidas")
    contagens = [dict(s.distribuicao_lotes) for s in servidores]
    total = sum(k*v for c in contagens for k,v in c.items())
    if not n <= total <= len(rotas):
        raise RuntimeError("Conferir contagens de lotes")
    # carga_aberta exclui do início os pedidos agendados durante o aquecimento.
    replicas = rotas[total-n:total]
    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    atraso = r["atraso_gerador_p99_ms"]
    with (destino / f"r{nrep}_{taxa}_{seed}.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["i", "replica", "latencia_ms", "servico_ms"])
        w.writerows(zip(range(n), replicas+1, lat, serv, strict=True))
    linha = dict(replicas=nrep, taxa=taxa, seed=seed, n=n, p50=p50, p95=p95,
                 p99=p99, cv=100*lat.std()/lat.mean(), req_s=r["vazao_req_s"],
                 atraso_p99=atraso, alerta=int(atraso > p50/2),
                 lotes_com_aquecimento=json.dumps(contagens))
    for j in range(2):
        x = lat[replicas == j]
        linha[f"n_r{j+1}"] = len(x)
        linha[f"p95_r{j+1}"] = np.percentile(x, 95) if len(x) else ""
    return linha


def main():
    destino = PASTA / "resultados" / time.strftime("carga_%Y%m%d_%H%M%S")
    destino.mkdir(parents=True, exist_ok=False)
    print("Destino:", destino, flush=True)
    ambiente = dict(data=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    so=platform.platform(), arquitetura=platform.machine(),
                    python=platform.python_version(), nucleos=os.cpu_count(),
                    ram_GiB=psutil.virtual_memory().total/2**30,
                    cpu_inicial_pct=psutil.cpu_percent(interval=1),
                    versoes={p:version(p) for p in ("torch","numpy","numba","onnx","onnxruntime","psutil")},
                    duracao_s=DURACAO, aquecimento_s=AQUEC, clientes=CLIENTES,
                    processos_por_replica=2, intra_op=1, lote_max=2, timeout_ms=0.5,
                    seeds=list(SEEDS), seed_textos=t.SEED, telemetria_solicitada=False)
    (destino/"ambiente.json").write_text(json.dumps(ambiente, indent=2), encoding="utf-8")
    textos = list(t.gerar_tickets(t.N_TICKETS, t.SEED)[0][t.N_TREINO:])
    linhas = []
    for seed in SEEDS:
        # Alternar a ordem e iniciar sessões novas para cada repetição.
        ordem = [1, 2] if seed % 2 == 0 else [2, 1]
        for nr in ordem:
            with ExitStack() as pilha:
                servidores = [pilha.enter_context(Servidor(
                    processos=2, threads=1, lote_max=2, timeout_ms=0.5,
                    textos_aquecimento=textos[:20])) for _ in range(nr)]
                taxas = [taxa for n,taxa in CENARIOS if n == nr]
                for taxa in (taxas if seed%2 == 0 else taxas[::-1]):
                    linha = medir(destino, servidores, textos, taxa, seed)
                    linhas.append(linha)
                    salvar(destino/"rodadas.csv", linhas)
                    print(f"seed {seed} | {nr} rép. | {taxa} req/s | p95 {linha['p95']:.3f} ms", flush=True)
    resumo = []
    print("\nRESUMO — medianas entre rodadas, n somado")
    for nr, taxa in CENARIOS:
        grupo = [x for x in linhas if x["taxa"] == taxa and x["replicas"] == nr]
        med = {k: float(np.median([x[k] for x in grupo]))
               for k in ("p50","p95","p99","cv","req_s","atraso_p99")}
        linha = dict(replicas=nr, taxa=taxa, n_total=sum(x["n"] for x in grupo),
                     **med, p95_ok=sum(int(x["p95"]<=4) for x in grupo),
                     alertas=sum(x["alerta"] for x in grupo))
        resumo.append(linha)
        print(f"{nr} rép. | {taxa} req/s | n={linha['n_total']} | "
              + " ".join(f"{k}={v:.3f}" for k,v in med.items())
              + f" | p95<=4: {linha['p95_ok']}/5 | alertas: {linha['alertas']}/5")
    salvar(destino/"resumo.csv", resumo)


if __name__ == "__main__":
    main()
