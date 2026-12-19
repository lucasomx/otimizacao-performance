"""Reproduz o protocolo principal em cópia isolada. 0 aprovado, 1 reprovado, 2 falha técnica."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

FINAL = Path(__file__).resolve().parent
RAIZ = FINAL.parent


def executar():
    inicio = time.monotonic()
    base = FINAL / "resultados"
    base.mkdir(exist_ok=True)
    saida = Path(tempfile.mkdtemp(prefix="reproducao_", dir=base))
    print("Destino:", saida, flush=True)
    etapas = []
    estado = {"etapas": etapas, "codigo": 2}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            raiz = Path(tmp)
            for pasta in ("T2", "T3", "FINAL"):
                (raiz / pasta).mkdir()
                for origem in (RAIZ / pasta).glob("*.py"):
                    shutil.copy2(origem, raiz / pasta)
            for origem in RAIZ.glob("*.py"):
                shutil.copy2(origem, raiz)
            resultados = raiz / "FINAL/resultados"
            resultados.mkdir()

            def rodar(script, *args, portao=False):
                print("Executando", script, flush=True)
                proc = subprocess.run([sys.executable, "-X", "faulthandler", script, *args],
                                      cwd=raiz, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace")
                nome = Path(script).stem + ".log"
                (saida / nome).write_text(proc.stdout.replace(str(raiz), "<teste>"), encoding="utf-8")
                alerta = any(x in proc.stdout for x in
                             ("libc++abi:", "Fatal Python error:", "Segmentation fault"))
                etapas.append(dict(script=script, retorno=proc.returncode, alerta_nativo=alerta))
                if alerta:
                    print("ATENÇÃO: erro nativo registrado em", nome, flush=True)
                if proc.returncode not in ((0, 1) if portao else (0,)):
                    raise RuntimeError(f"Falha em {script}. Veja {nome}")
                return proc.returncode

            def localizar(prefixo):
                pasta, = resultados.glob(prefixo + "_*")
                return pasta

            try:
                rodar("baseline.py")
                rodar("T2/preparar_variantes.py")
                rodar("FINAL/experimento_final.py")
                rodar("FINAL/consolidar_final.py", localizar("comparacao"))
                rodar("FINAL/carga_final.py")
                rodar("FINAL/qualidade_final.py")
                carga = localizar("carga")
                codigo = rodar("FINAL/portao_final.py", carga, localizar("qualidade"), portao=True)
                rel = json.loads((carga/"portao.json").read_text())
                if rel["aprovado"] is not (codigo == 0):
                    raise ValueError("Retorno incompatível com portao.json")
                print("Portão:", "APROVADO" if codigo == 0 else "REPROVADO")
                for motivo in rel["falhas"]:
                    print("-", motivo)
                if any(e["alerta_nativo"] for e in etapas):
                    raise RuntimeError("Erros nativos nos logs. Revisar antes de aceitar a reprodução.")
                estado["codigo"] = codigo
            finally:
                shutil.copytree(resultados, saida, dirs_exist_ok=True)
    except (OSError, ValueError, RuntimeError, KeyError) as erro:
        print("Falha técnica:", erro)
    finally:
        estado["duracao_s"] = round(time.monotonic()-inicio, 1)
        (saida/"execucao.json").write_text(json.dumps(estado, indent=2), encoding="utf-8")
        print("Duração (s):", estado["duracao_s"])
    return estado["codigo"]


if __name__ == "__main__":
    sys.exit(executar())
