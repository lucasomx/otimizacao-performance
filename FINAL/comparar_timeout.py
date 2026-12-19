"""Teste pareado no pico. Executar com python FINAL/comparar_timeout.py."""
from contextlib import ExitStack
from multiprocessing import active_children
from statistics import median
import time
import os
import json
from pathlib import Path
import carga_final as c


def diagnosticos():
    pasta = Path.home() / "Library/Logs/DiagnosticReports"
    for hora in ("160918", "161029"):
        arq = pasta / f"Python-2026-12-19-{hora}.ips"
        if not arq.exists():
            continue
        try:
            d = json.loads(arq.read_text().split("\n", 1)[1])
            frames = [f for th in d["threads"] if th.get("triggered")
                      for f in th.get("frames", [])]
            eventos = any("Microsoft::Applications::Events" in f.get("symbol","")
                          for f in frames)
            print(hora, "PID", d.get("pid"), "pai", d.get("parentPid"),
                  d.get("parentProc"), d.get("exception",{}).get("signal"),
                  "Microsoft Events na pilha:", eventos)
        except (OSError, ValueError, IndexError, KeyError):
            print("Não foi possível ler", arq.name)


def main():
    diagnosticos()
    pasta = c.PASTA / "resultados" / time.strftime("timeout_%Y%m%d_%H%M%S")
    pasta.mkdir(parents=True)
    print("Destino:", pasta, "| PID principal:", os.getpid(), flush=True)
    textos = list(c.t.gerar_tickets(c.t.N_TICKETS, c.t.SEED)[0][c.t.N_TREINO:])
    linhas = []
    for seed in c.SEEDS:
        ordem = (0.5, 0.25) if seed % 2 == 0 else (0.25, 0.5)
        for timeout in ordem:
            destino = pasta / f"{int(1000*timeout)}us"
            destino.mkdir(exist_ok=True)
            anteriores = {p.pid for p in active_children()}
            with ExitStack() as pilha:
                servidores = [pilha.enter_context(c.Servidor(
                    processos=2, threads=1, lote_max=2, timeout_ms=timeout,
                    textos_aquecimento=textos[:20])) for _ in range(2)]
                filhos = [p for p in active_children() if p.pid not in anteriores]
                r = c.medir(destino, servidores, textos, 1600, seed)
            for p in filhos:
                p.join(timeout=2)
            codigos = {p.pid:p.exitcode for p in filhos}
            ok = len(filhos) >= 4 and all(x == 0 for x in codigos.values())
            r.update(timeout_ms=timeout, filhos=json.dumps(codigos), saidas_ok=ok)
            linhas.append(r)
            c.salvar(pasta/"rodadas.csv", linhas)
            print(f"{seed} | {timeout} ms | p95={r['p95']:.3f} | "
                  f"req/s={r['req_s']:.2f} | filhos={codigos}", flush=True)
    print("RESUMO (inclui rodadas com alertas)")
    for timeout in (0.5, 0.25):
        g = [x for x in linhas if x["timeout_ms"] == timeout]
        print(f"{timeout} ms | p95 mediano={median(x['p95'] for x in g):.3f} | "
              f"vazão mediana={median(x['req_s'] for x in g):.2f} | "
              f"p95<=4: {sum(x['p95']<=4 for x in g)}/{len(g)} | "
              f"alertas gerador={sum(x['alerta'] for x in g)} | "
              f"saídas confirmadas={sum(x['saidas_ok'] for x in g)}/{len(g)}")
    if not all(x["saidas_ok"] for x in linhas):
        raise SystemExit("Verificar códigos dos filhos em rodadas.csv")


if __name__ == "__main__":
    main()
