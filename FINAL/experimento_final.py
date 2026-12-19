"""Comparação sob carga fechada. Executar da raiz: python FINAL/experimento_final.py"""
import csv
import sys
import time
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

import numpy as np
import torch
import onnxruntime as ort

# Desabilita a telemetria antes de criar as sessões.
ort.disable_telemetry_events()

PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parent
sys.path[:0] = [str(RAIZ), str(RAIZ / "T3")]
import tartaruga as t
from T3.servidor_t3 import Servidor

PT = RAIZ / "modelo.pt"
ORT = RAIZ / "T2/artefatos/tartaruga_int8.onnx"
ETAPAS = ("M1", "M2", "M3", "FINAL")
RODADAS, N, AQUEC, CLIENTES = 8, 400, 40, 2
SEED = 42


@contextmanager
def abrir(etapa, bancada, aquecimento):
    if etapa == "FINAL":
        with Servidor(processos=2, threads=1, lote_max=2, timeout_ms=0.5,
                      textos_aquecimento=aquecimento[:20]) as servidor:
            yield servidor.responder
        return
    if etapa == "M1":
        responder = bancada.responder_baseline
    else:
        sessao = t.sessao_onnx(str(ORT), threads=2)
        entrada = sessao.get_inputs()[0].name
        pre = t.preprocess_lento if etapa == "M2" else t.preprocess_rapido

        def responder(texto):
            x = np.asarray(pre(texto), dtype=np.float32).reshape(1, -1)
            saida = np.asarray(sessao.run(None, {entrada: x})[0])
            return int(saida.argmax(axis=1).item())

    # Um atendente serial para M1–M3. A espera em fila integra a latência.
    with ThreadPoolExecutor(max_workers=1) as fila:
        yield lambda texto: fila.submit(responder, texto).result()


def medir(clientes, responder, textos, indices):
    barreira = Barrier(CLIENTES, timeout=30)

    def cliente(k):
        linhas = []
        barreira.wait()
        for pos in range(k, len(indices), CLIENTES):
            i = indices[pos]
            texto = textos[i]
            inicio = time.perf_counter_ns()
            classe = int(responder(texto))
            fim = time.perf_counter_ns()
            linhas.append((pos, i, k, inicio, fim, (fim-inicio)/1e6, classe))
        return linhas

    linhas = sorted(x for parte in clientes.map(cliente, range(CLIENTES)) for x in parte)
    if len(linhas) != len(indices) or any(x[-1] not in range(4) for x in linhas):
        raise RuntimeError("Quantidade ou classe inválida")
    segundos = (max(x[4] for x in linhas)-min(x[3] for x in linhas))/1e9
    lat = np.array([x[5] for x in linhas])
    return linhas, [*np.percentile(lat, [50, 95, 99]), 100*lat.std()/lat.mean(),
                    len(linhas)/segundos]


def salvar(destino, cabecalho, linhas):
    with destino.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cabecalho.split())
        w.writerows(linhas)


def main():
    for arquivo in (PT, ORT):
        if not arquivo.is_file():
            raise FileNotFoundError(arquivo)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    bancada = t.Bancada()
    modelo = t.TartarugaNet()
    modelo.load_state_dict(torch.load(PT, map_location="cpu", weights_only=True))
    bancada.modelo = modelo
    textos = list(t.gerar_tickets(t.N_TICKETS, t.SEED)[0][t.N_TREINO:])
    pasta = PASTA / "resultados" / time.strftime("comparacao_%Y%m%d_%H%M%S")
    pasta.mkdir(parents=True, exist_ok=False)
    print("Destino:", pasta, flush=True)
    rng = random.Random(SEED)
    base = list(ETAPAS)
    rng.shuffle(base)
    ordens = [base[j:]+base[:j] for j in range(4)]
    ordens += [o[::-1] for o in ordens]
    rng.shuffle(ordens)
    grupos = {e: [] for e in ETAPAS}
    registros = []
    cab = "rodada ordem etapa n aquecimento p50_ms p95_ms p99_ms cv_pct req_s MB"
    for r, ordem in enumerate(ordens, 1):
        ids = rng.sample(range(len(textos)), N+AQUEC)
        aquec = [textos[i] for i in ids[:AQUEC]]
        for pos, e in enumerate(ordem, 1):
            with abrir(e, bancada, aquec) as fn, ThreadPoolExecutor(CLIENTES) as pool:
                medir(pool, fn, textos, ids[:AQUEC])
                bruto, dados = medir(pool, fn, textos, ids[AQUEC:])
            mb = (PT if e == "M1" else ORT).stat().st_size/1e6
            grupos[e].append(dados)
            registros.append([r, pos, e, N, AQUEC, *dados, mb])
            salvar(pasta / f"{r:02}_{e}.csv",
                   "posicao id_teste cliente inicio_ns fim_ns latencia_ms classe", bruto)
            salvar(pasta / "rodadas.csv", cab, registros)
        print(f"Rodada {r}/{RODADAS} concluída", flush=True)

    print("Etapa    p50_ms   p95_ms   p99_ms   CV_pct    req/s      MB")
    resumo = []
    for e in ETAPAS:
        med = np.median(grupos[e], axis=0)
        mb = (PT if e == "M1" else ORT).stat().st_size/1e6
        resumo.append([e, *med, mb])
        print(f"{e:6}", *(f"{v:8.3f}" for v in [*med, mb]))
    salvar(pasta / "medianas.csv", "etapa p50_ms p95_ms p99_ms cv_pct req_s MB", resumo)
    # Reamostrar rodadas pareadas, conservando a dependência dentro de cada rodada.
    idx = np.random.default_rng(SEED).integers(0, RODADAS, (10000, RODADAS))
    ganhos = []
    for j, nome in [(1, "reducao_p95_pct"), (4, "ganho_vazao_x")]:
        a, b = [np.array(grupos[e])[:, j] for e in ("M1", "FINAL")]
        def ganho(x, y):
            razao = np.median(y, axis=-1)/np.median(x, axis=-1)
            return 100*(1-razao) if j == 1 else razao
        valor = ganho(a, b)
        lo, hi = np.percentile(ganho(a[idx], b[idx]), [2.5, 97.5])
        ganhos.append([nome, valor, lo, hi])
        print(f"{nome}: {valor:.3f} | IC95% aproximado [{lo:.3f}, {hi:.3f}]")
    salvar(pasta / "ganhos.csv", "metrica valor ic_inf ic_sup", ganhos)


if __name__ == "__main__":
    main()
