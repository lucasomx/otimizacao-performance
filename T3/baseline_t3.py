import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numba
import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch


# ============================================================
# Configuração dos caminhos
# ============================================================

PASTA_T3 = Path(__file__).resolve().parent
RAIZ = PASTA_T3.parent

sys.path.insert(0, str(RAIZ))

import tartaruga as t


# ============================================================
# Configuração experimental
# ============================================================

THREADS = 2
N = 100
AQUECIMENTO = 5

torch.set_num_threads(THREADS)
torch.set_num_interop_threads(1)

MODELO_ORIGINAL = RAIZ / "modelo.pt"

MODELO_ONNX = (
    RAIZ / "T2" / "artefatos" / "tartaruga_int8.onnx"
)

if not MODELO_ONNX.is_file():
    raise FileNotFoundError(
        f"Modelo ONNX INT8 não encontrado: {MODELO_ONNX}"
    )


# ============================================================
# Ficha de ambiente
# ============================================================

ambiente = {
    "data": datetime.now().isoformat(timespec="seconds"),
    "onde": "Máquina própria - Mac Mini",
    "cpu": "Apple M2",
    "arquitetura": platform.machine(),
    "nucleos_logicos": psutil.cpu_count(logical=True),
    "nucleos_fisicos": psutil.cpu_count(logical=False),
    "memoria_gb": round(
        psutil.virtual_memory().total / (1024 ** 3), 2
    ),
    "so": platform.platform(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "numpy": np.__version__,
    "numba": numba.__version__,
    "onnx": onnx.__version__,
    "onnxruntime": ort.__version__,
    "psutil": psutil.__version__,
    "threads_intra_op": THREADS,
    "threads_inter_op": 1,
    "cpu_ocupada_pct": psutil.cpu_percent(interval=1),
}

print("\n=== FICHA DE AMBIENTE T3 ===")

for chave, valor in ambiente.items():
    print(f"{chave:<25} {valor}")


# ============================================================
# Preparação do sistema
# ============================================================

print("\n=== PREPARAÇÃO DO SISTEMA ===")

b = t.Bancada().preparar(
    cache=str(MODELO_ORIGINAL)
)

sessao = t.sessao_onnx(
    str(MODELO_ONNX),
    threads=THREADS,
)

nome_entrada = sessao.get_inputs()[0].name

ambiente["providers"] = sessao.get_providers()

print("Providers:", sessao.get_providers())
print("Entrada:", nome_entrada)
print("Threads intra-op:", sessao.get_session_options().intra_op_num_threads)
print("Threads inter-op:", sessao.get_session_options().inter_op_num_threads)

tamanho_mb = MODELO_ONNX.stat().st_size / 1e6

print(f"Tamanho do artefato: {tamanho_mb:.4f} MB")


# ============================================================
# Serviço de referência da T3
# ============================================================

def responder_baseline_t3(texto):
    vetor = t.preprocess_lento(texto)

    entrada = np.asarray(
        vetor, dtype=np.float32
    ).reshape(1, -1)

    logits = sessao.run(
        None, {nome_entrada: entrada}
    )[0]

    return int(np.argmax(logits, axis=1)[0])


# ============================================================
# Aquecimento
# ============================================================

print("\n=== BASELINE T3 — ONNX INT8 ===")

chamados = list(b.textos_teste)

for i in range(AQUECIMENTO):
    responder_baseline_t3(chamados[i])


# ============================================================
# Medição com chamados variados
# ============================================================

amostras = []

for i in range(N):
    texto = chamados[i]

    inicio = time.perf_counter_ns()

    responder_baseline_t3(texto)

    fim = time.perf_counter_ns()

    latencia_ms = (fim - inicio) / 1e6

    amostras.append(latencia_ms)


# ============================================================
# Estatísticas
# ============================================================

p50 = statistics.median(amostras)
p95 = float(np.percentile(amostras, 95))
p99 = float(np.percentile(amostras, 99))

media = statistics.mean(amostras)
cv = statistics.pstdev(amostras) / media * 100

throughput = 1000 / p50

print(f"Amostras: {N}")
print(f"Aquecimento: {AQUECIMENTO}")
print(f"p50: {p50:.4f} ms")
print(f"p95: {p95:.4f} ms")
print(f"p99: {p99:.4f} ms")
print(f"Média: {media:.4f} ms")
print(f"CV: {cv:.2f}%")
print(f"Throughput sequencial estimado: {throughput:.2f} req/s")


# ============================================================
# Contrato da T3
# ============================================================

print("\n=== CONTRATO T3 ===")

print(
    "Demanda de pico:",
    t.DEMANDA_BLACK_FRIDAY_REQ_S,
    "req/s",
)

print("Limite p95:", t.CONTRATO["p95_ms"], "ms")

print(
    "Throughput mínimo por réplica:",
    t.CONTRATO["throughput_req_s"],
    "req/s",
)

print(
    "Limite de custo mensal: US$",
    t.CONTRATO["custo_mensal_usd"],
)


# ============================================================
# Registro dos dados brutos
# ============================================================

with open(
    PASTA_T3 / "baseline_t3_amostras.csv",
    "w",
    newline="",
    encoding="utf-8",
) as arquivo:

    escritor = csv.writer(
        arquivo, lineterminator="\n"
    )

    escritor.writerow([
        "variante",
        "i",
        "latencia_ms",
    ])

    for i, valor in enumerate(amostras):
        escritor.writerow([
            "onnx_int8_preprocess_lento",
            i,
            valor,
        ])


# ============================================================
# Registro do resumo
# ============================================================

resultado = {
    "variante": "ONNX INT8 + preprocess_lento",
    "lote": 1,
    "n": N,
    "aquecimento": AQUECIMENTO,
    "p50_ms": p50,
    "p95_ms": p95,
    "p99_ms": p99,
    "media_ms": media,
    "cv_pct": cv,
    "throughput_estimado_req_s": throughput,
    "artefato_mb": tamanho_mb,
}

with open(
    PASTA_T3 / "baseline_t3_resultados.json",
    "w",
    encoding="utf-8",
) as arquivo:
    json.dump(
        resultado,
        arquivo,
        indent=4,
        ensure_ascii=False,
    )

with open(
    PASTA_T3 / "ambiente.json",
    "w",
    encoding="utf-8",
) as arquivo:
    json.dump(
        ambiente,
        arquivo,
        indent=4,
        ensure_ascii=False,
    )

print("\nBaseline da T3 concluído.")
print("Dados experimentais salvos com sucesso.")