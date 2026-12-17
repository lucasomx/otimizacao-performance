
import sys
import csv
import time
import random
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from torch.ao.quantization import quantize_dynamic

RAIZ = Path(__file__).resolve().parent.parent
PASTA_T2 = RAIZ / "T2"
ARTEFATOS = PASTA_T2 / "artefatos"

sys.path.insert(0, str(RAIZ))

from tartaruga import (
    Bancada,
    preprocess_lento,
    resumo,
    sessao_onnx
)

from coleta import ficha_ambiente, salvar_amostras

# Configuração experimental
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.quantized.engine = "qnnpack"

N = 100
AQUECIMENTO = 5

print("\n=== FICHA DE AMBIENTE ===")
ficha_ambiente()

# 1. Modelo original
cache = str(RAIZ / "modelo.pt")

b = Bancada()

if not b._cache_vale(cache):
    raise RuntimeError("Cache original incompatível.")

b.preparar(cache=cache)

modelo = b.modelo
assert modelo is not None

modelo.eval()

# 2. Modelo PyTorch INT8
modelo_int8 = quantize_dynamic(
    modelo,
    {nn.Linear},
    dtype=torch.qint8,
    inplace=False
)

modelo_int8.load_state_dict(
    torch.load(
        ARTEFATOS / "tartaruga_int8.pt",
        weights_only=True
    )
)

modelo_int8.eval()

# 3. Sessões ONNX
onnx_fp32 = sessao_onnx(
    str(ARTEFATOS / "tartaruga_fp32.onnx"),
    threads=2
)

onnx_int8 = sessao_onnx(
    str(ARTEFATOS / "tartaruga_int8.onnx"),
    threads=2
)

# 4. Preparar entradas
textos = b.textos_teste[:N + AQUECIMENTO]

tensores = [
    torch.tensor(
        [preprocess_lento(t)],
        dtype=torch.float32
    )
    for t in textos
]

arrays = [x.numpy() for x in tensores]

# 5. Inferência isolada
def inferir_torch(m, x):
    m.eval()
    with torch.no_grad():
        return int(m(x).argmax(1).item())


def inferir_onnx(sessao, x):
    saida = sessao.run(
        None, {"entrada": x}
    )[0]
    return int(saida.argmax(1).item())


inferencia = {
    "PyTorch FP32": lambda i: inferir_torch(
        modelo, tensores[i]
    ),
    "PyTorch INT8": lambda i: inferir_torch(
        modelo_int8, tensores[i]
    ),
    "ONNX FP32": lambda i: inferir_onnx(
        onnx_fp32, arrays[i]
    ),
    "ONNX INT8": lambda i: inferir_onnx(
        onnx_int8, arrays[i]
    )
}

# 6. Execução fim a fim
def responder_torch(m, texto):
    vet = preprocess_lento(texto)
    x = torch.tensor([vet], dtype=torch.float32)
    return inferir_torch(m, x)


def responder_onnx(sessao, texto):
    vet = preprocess_lento(texto)
    x = np.asarray([vet], dtype=np.float32)
    return inferir_onnx(sessao, x)


fim_a_fim = {
    "FP32 baseline": lambda i: b.responder_baseline(
        textos[i]
    ),
    "PyTorch FP32": lambda i: responder_torch(
        modelo, textos[i]
    ),
    "PyTorch INT8": lambda i: responder_torch(
        modelo_int8, textos[i]
    ),
    "ONNX FP32": lambda i: responder_onnx(
        onnx_fp32, textos[i]
    ),
    "ONNX INT8": lambda i: responder_onnx(
        onnx_int8, textos[i]
    )
}

# 7. Benchmarking intercalado
def benchmark_intercalado(variantes):
    amostras = {
        nome: [] for nome in variantes
    }

    rng = random.Random(42)

    # Aquecimento
    for i in range(AQUECIMENTO):
        ordem = list(variantes)
        rng.shuffle(ordem)

        for nome in ordem:
            variantes[nome](i)

    # Medições
    for i in range(
        AQUECIMENTO,
        AQUECIMENTO + N
    ):
        ordem = list(variantes)
        rng.shuffle(ordem)

        for nome in ordem:
            inicio = time.perf_counter()

            variantes[nome](i)

            fim = time.perf_counter()

            amostras[nome].append(
                (fim - inicio) * 1000
            )

    return amostras


print("\n=== INFERÊNCIA ISOLADA ===")

am_inferencia = benchmark_intercalado(
    inferencia
)

print("\n=== EXECUÇÃO FIM A FIM ===")

am_fim_a_fim = benchmark_intercalado(
    fim_a_fim
)

# 8. Salvar dados brutos
salvar_amostras(
    PASTA_T2 / "inferencia_amostras.csv",
    am_inferencia
)

salvar_amostras(
    PASTA_T2 / "fim_a_fim_amostras.csv",
    am_fim_a_fim
)

# 9. Resumo e comparação
with open(
    PASTA_T2 / "benchmark_resultados.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "experimento",
        "variante",
        "n",
        "aquecimento",
        "p50_ms",
        "p95_ms",
        "cv_pct",
        "throughput",
        "speedup_p50",
        "reducao_p95_pct"
    ])

    for experimento, amostras, referencia in [
        (
            "inferencia",
            am_inferencia,
            "PyTorch FP32"
        ),
        (
            "fim_a_fim",
            am_fim_a_fim,
            "FP32 baseline"
        )
    ]:

        print(f"\n=== RESULTADOS: {experimento} ===")

        p50_ref = np.median(amostras[referencia])
        p95_ref = np.percentile(
            amostras[referencia], 95
        )

        for nome, am in amostras.items():

            r = resumo(nome, am)

            p50 = r["p50"]
            p95 = r["p95"]

            cv_pct = (
                np.std(am) / np.mean(am) * 100
            )

            throughput = 1000 / p50

            speedup = p50_ref / p50

            reducao = (
                1 - p95 / p95_ref
            ) * 100

            print(
                f"  req/s: {throughput:.2f} | "
                f"Speedup p50: {speedup:.3f}x | "
                f"Redução p95: {reducao:.2f}%"
            )

            writer.writerow([
                experimento,
                nome,
                len(am),
                AQUECIMENTO,
                p50,
                p95,
                cv_pct,
                throughput,
                speedup,
                reducao
            ])

print("\nBenchmarking concluído.")
