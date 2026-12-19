import csv
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


# ============================================================
# Configuração
# ============================================================

PASTA_T3 = Path(__file__).resolve().parent
RAIZ = PASTA_T3.parent

sys.path.insert(0, str(RAIZ))

import tartaruga as t

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

N = 100
AQUECIMENTO = 5
SEED = 42

MODELO_ONNX = (
    RAIZ / "T2" / "artefatos" / "tartaruga_int8.onnx"
)


# ============================================================
# Preparação do sistema
# ============================================================

print("\n=== PREPARAÇÃO DO SISTEMA ===")

b = t.Bancada().preparar(
    cache=str(RAIZ / "modelo.pt")
)

sessao = t.sessao_onnx(
    str(MODELO_ONNX),
    threads=2,
)

nome_entrada = sessao.get_inputs()[0].name

chamados = list(b.textos_teste)

if len(chamados) < 2 * N + AQUECIMENTO:
    raise ValueError("Quantidade insuficiente de chamados.")

print("Providers:", sessao.get_providers())
print("Chamados disponíveis:", len(chamados))


# ============================================================
# Funções de inferência
# ============================================================

def inferir(vetor):
    entrada = np.asarray(
        vetor, dtype=np.float32
    ).reshape(1, -1)

    logits = sessao.run(
        None, {nome_entrada: entrada}
    )[0]

    return int(np.argmax(logits, axis=1)[0])


def servico_lento(texto):
    return inferir(t.preprocess_lento(texto))


def servico_rapido(texto):
    return inferir(t.preprocess_rapido(texto))


# ============================================================
# Benchmark intercalado
# ============================================================

amostras = []
resultados = []

rng = random.Random(SEED)


def benchmark(cenario, funcoes, textos):

    tempos = {
        nome: []
        for nome in funcoes
    }

    # Aquecimento com chamados separados da medição
    for texto in chamados[-AQUECIMENTO:]:
        for fn in funcoes.values():
            fn(texto)

    # Medição com ordem aleatorizada
    for i, texto in enumerate(textos):

        ordem = list(funcoes)
        rng.shuffle(ordem)

        for nome in ordem:
            fn = funcoes[nome]

            inicio = time.perf_counter_ns()

            fn(texto)

            fim = time.perf_counter_ns()

            ms = (fim - inicio) / 1e6

            tempos[nome].append(ms)

            amostras.append([
                cenario,
                nome,
                i,
                ms,
            ])

    print(f"\n=== {cenario.upper()} ===")

    p50_ref = statistics.median(tempos["lento"])
    p95_ref = float(np.percentile(tempos["lento"], 95))

    for nome, valores in tempos.items():

        p50 = statistics.median(valores)
        p95 = float(np.percentile(valores, 95))
        p99 = float(np.percentile(valores, 99))

        media = statistics.mean(valores)
        cv = statistics.pstdev(valores) / media * 100

        throughput = 1000 / p50
        speedup = p50_ref / p50

        reducao_p50 = (1 - p50 / p50_ref) * 100
        reducao_p95 = (1 - p95 / p95_ref) * 100

        print(f"\nVariante: {nome}")
        print(f"p50: {p50:.4f} ms")
        print(f"p95: {p95:.4f} ms")
        print(f"p99: {p99:.4f} ms")
        print(f"CV: {cv:.2f}%")
        print(f"req/s estimadas: {throughput:.2f}")
        print(f"Speedup p50: {speedup:.3f}x")
        print(f"Redução p50: {reducao_p50:.2f}%")
        print(f"Redução p95: {reducao_p95:.2f}%")

        resultados.append([
            cenario,
            nome,
            len(valores),
            AQUECIMENTO,
            p50,
            p95,
            p99,
            media,
            cv,
            throughput,
            speedup,
            reducao_p50,
            reducao_p95,
        ])


# ============================================================
# 1. Pré-processamento isolado
# ============================================================

benchmark(
    "preprocessamento_isolado",
    {
        "lento": t.preprocess_lento,
        "rapido": t.preprocess_rapido,
    },
    chamados[N:2 * N],
)


# ============================================================
# 2. Sistema fim a fim
# ============================================================

benchmark(
    "fim_a_fim",
    {
        "lento": servico_lento,
        "rapido": servico_rapido,
    },
    chamados[:N],
)


# ============================================================
# 3. Equivalência dos vetores e das predições
# ============================================================

print("\n=== EQUIVALÊNCIA ===")

vetores_diferentes = 0
predicoes_diferentes = 0
erro_maximo = 0.0

equivalencia = []

for i, texto in enumerate(chamados):

    v_lento = np.asarray(
        t.preprocess_lento(texto),
        dtype=np.float32,
    )

    v_rapido = np.asarray(
        t.preprocess_rapido(texto),
        dtype=np.float32,
    )

    erro = float(
        np.max(np.abs(v_lento - v_rapido))
    )

    erro_maximo = max(erro_maximo, erro)

    iguais = np.array_equal(
        v_lento, v_rapido
    )

    if not iguais:
        vetores_diferentes += 1

    pred_lento = inferir(v_lento)
    pred_rapido = inferir(v_rapido)

    if pred_lento != pred_rapido:
        predicoes_diferentes += 1

    equivalencia.append([
        i,
        erro,
        int(iguais),
        pred_lento,
        pred_rapido,
    ])

print(f"Chamados avaliados: {len(chamados)}")
print(f"Vetores diferentes em FP32: {vetores_diferentes}")
print(f"Erro máximo: {erro_maximo:.10f}")
print(f"Predições alteradas: {predicoes_diferentes}")


# ============================================================
# 4. Registro dos resultados
# ============================================================

def salvar_csv(nome, cabecalho, linhas):

    with open(
        PASTA_T3 / nome,
        "w",
        newline="",
        encoding="utf-8",
    ) as arquivo:

        escritor = csv.writer(
            arquivo,
            lineterminator="\n",
        )

        escritor.writerow(cabecalho)
        escritor.writerows(linhas)


salvar_csv(
    "preprocessamento_amostras.csv",
    [
        "cenario",
        "variante",
        "i",
        "latencia_ms",
    ],
    amostras,
)

salvar_csv(
    "preprocessamento_resultados.csv",
    [
        "cenario",
        "variante",
        "n",
        "aquecimento",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "media_ms",
        "cv_pct",
        "req_s_estimadas",
        "speedup_p50",
        "reducao_p50_pct",
        "reducao_p95_pct",
    ],
    resultados,
)

salvar_csv(
    "preprocessamento_equivalencia.csv",
    [
        "i",
        "erro_maximo",
        "vetores_iguais",
        "pred_lento",
        "pred_rapido",
    ],
    equivalencia,
)

print("\nAvaliação do pré-processamento concluída.")
print("Arquivos CSV salvos com sucesso.")