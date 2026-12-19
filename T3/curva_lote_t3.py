import csv
import statistics
import sys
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

LOTES = (1, 2, 4, 8, 16, 32, 64, 128, 256)

N = 100
AQUECIMENTO = 10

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

entrada = sessao.get_inputs()[0]

nome_entrada = entrada.name

print("Providers:", sessao.get_providers())
print("Nome da entrada:", nome_entrada)
print("Formato da entrada:", entrada.shape)
print("Threads intra-op:", sessao.get_session_options().intra_op_num_threads)

# Um chamado previamente featurizado

x = np.asarray(
    t.preprocess_rapido(b.exemplo),
    dtype=np.float32,
).reshape(1, -1)

print("Formato do vetor:", x.shape)


# ============================================================
# Inferência em lote
# ============================================================

def modelo_ort8(xb):
    return sessao.run(
        None,
        {nome_entrada: xb},
    )[0]


# ============================================================
# Medição da curva de lotes
# ============================================================

resultados = []
amostras = []

print("\n=== CURVA DE LOTES — ONNX INT8 ===")

print(
    f"{'Lote':>6}"
    f"{'p50':>11}"
    f"{'p95':>11}"
    f"{'p99':>11}"
    f"{'ms/item':>12}"
    f"{'req/s':>12}"
    f"{'CV (%)':>10}"
)

print("-" * 73)

for lote in LOTES:

    xb = np.repeat(x, lote, axis=0)

    # Verifica se a dimensão de lote é dinâmica

    saida = modelo_ort8(xb)

    if saida.shape[0] != lote:
        raise ValueError(
            f"Saída incompatível com lote {lote}"
        )

    tempos = t.medir(
        lambda: modelo_ort8(xb),
        n=N,
        aquecimento=AQUECIMENTO,
    )

    p50 = statistics.median(tempos)
    p95 = float(np.percentile(tempos, 95))
    p99 = float(np.percentile(tempos, 99))

    media = statistics.mean(tempos)

    cv = statistics.pstdev(tempos) / media * 100

    ms_item = p50 / lote

    req_s = lote * 1000 / p50

    resultados.append({
        "lote": lote,
        "n": len(tempos),
        "aquecimento": AQUECIMENTO,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "ms_item": ms_item,
        "req_s": req_s,
        "cv_pct": cv,
    })

    for i, tempo in enumerate(tempos):
        amostras.append([lote, i, tempo])

    print(
        f"{lote:>6}"
        f"{p50:>11.4f}"
        f"{p95:>11.4f}"
        f"{p99:>11.4f}"
        f"{ms_item:>12.6f}"
        f"{req_s:>12.2f}"
        f"{cv:>10.2f}"
    )


# ============================================================
# Identificação do joelho da curva
# ============================================================

def joelho(curva, limiar=0.25):

    anterior = None

    for linha in curva:

        if anterior is not None:

            ganho = linha["req_s"] / anterior - 1

            if ganho < limiar:
                return linha["lote"]

        anterior = linha["req_s"]

    return None


print("\n=== JOELHO DA CURVA ===")

for limiar in (0.10, 0.25, 0.50):

    j = joelho(resultados, limiar)

    print(
        f"Limiar de {limiar:.0%}: "
        f"{j if j is not None else 'Não identificado'}"
    )


# ============================================================
# Ganho ao dobrar o lote
# ============================================================

print("\n=== GANHO DE THROUGHPUT AO DOBRAR O LOTE ===")

anterior = None

for linha in resultados:

    atual = linha["req_s"]

    if anterior is None:

        linha["ganho_pct"] = None

    else:

        ganho = (atual / anterior - 1) * 100

        linha["ganho_pct"] = ganho

        print(
            f"Lote {linha['lote']:>3}: "
            f"{ganho:>8.2f}%"
        )

    anterior = atual


# ============================================================
# Melhor custo por item
# ============================================================

melhor = min(
    resultados,
    key=lambda linha: linha["ms_item"],
)

ganho_total = (
    resultados[0]["ms_item"] / melhor["ms_item"]
)

lote64 = next(
    linha for linha in resultados
    if linha["lote"] == 64
)

ganho64 = (
    lote64["req_s"] / resultados[0]["req_s"]
)

print("\n=== RESUMO ===")

print("Joelho principal:", joelho(resultados, 0.25))
print("Lote com menor custo por item:", melhor["lote"])

print(
    f"Menor ms/item: "
    f"{melhor['ms_item']:.6f} ms"
)

print(
    f"Maior throughput: "
    f"{melhor['req_s']:.2f} req/s"
)

print(
    f"Speedup lote 1 para melhor lote: "
    f"{ganho_total:.3f}x"
)

print(
    f"Speedup lote 1 para lote 64: "
    f"{ganho64:.3f}x"
)


# ============================================================
# Salvar amostras brutas
# ============================================================

with open(
    PASTA_T3 / "curva_lote_amostras.csv",
    "w",
    newline="",
    encoding="utf-8",
) as arquivo:

    escritor = csv.writer(
        arquivo,
        lineterminator="\n",
    )

    escritor.writerow([
        "lote",
        "i",
        "latencia_ms",
    ])

    escritor.writerows(amostras)


# ============================================================
# Salvar resultados consolidados
# ============================================================

with open(
    PASTA_T3 / "curva_lote_resultados.csv",
    "w",
    newline="",
    encoding="utf-8",
) as arquivo:

    escritor = csv.DictWriter(
        arquivo,
        fieldnames=list(resultados[0].keys()),
        lineterminator="\n",
    )

    escritor.writeheader()
    escritor.writerows(resultados)


print("\nCurva de lotes concluída.")
print("Dados experimentais salvos com sucesso.")