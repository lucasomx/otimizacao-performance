
import sys
import csv
import gc
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from torch.ao.quantization import quantize_dynamic

RAIZ = Path(__file__).resolve().parent.parent
PASTA_T2 = RAIZ / "T2"
ARTEFATOS = PASTA_T2 / "artefatos"

sys.path.insert(0, str(RAIZ))

from tartaruga import TartarugaNet, sessao_onnx, HASH_DIM
from coleta import memoria_processo_mb

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.quantized.engine = "qnnpack"

# 1. Selecionar a variante
opcoes = [
    "torch_fp32",
    "torch_int8",
    "onnx_fp32",
    "onnx_int8"
]

if len(sys.argv) != 2 or sys.argv[1] not in opcoes:
    raise ValueError(
        f"Informe uma variante: {opcoes}"
    )

variante = sys.argv[1]

# Entrada de teste
rng = np.random.default_rng(42)

x_np = rng.random(
    (1, HASH_DIM)
).astype(np.float32)

x_np /= np.linalg.norm(x_np)

x = torch.from_numpy(x_np)

# 2. Memória antes de carregar o modelo
gc.collect()

antes = memoria_processo_mb()

# 3. Carregar somente a variante selecionada
if variante == "torch_fp32":

    modelo = TartarugaNet()

    modelo.load_state_dict(
        torch.load(
            RAIZ / "modelo.pt",
            weights_only=True
        )
    )

    modelo.eval()

    def inferir():
        with torch.no_grad():
            return modelo(x)

elif variante == "torch_int8":

    modelo = quantize_dynamic(
        TartarugaNet().eval(),
        {nn.Linear},
        dtype=torch.qint8,
        inplace=True
    )

    modelo.load_state_dict(
        torch.load(
            ARTEFATOS / "tartaruga_int8.pt",
            weights_only=True
        )
    )

    modelo.eval()

    def inferir():
        with torch.no_grad():
            return modelo(x)

else:

    arquivo = (
        "tartaruga_fp32.onnx"
        if variante == "onnx_fp32"
        else "tartaruga_int8.onnx"
    )

    sessao = sessao_onnx(
        str(ARTEFATOS / arquivo),
        threads=2
    )

    def inferir():
        return sessao.run(
            None,
            {"entrada": x_np}
        )[0]

# 4. Memória após carregar
gc.collect()

carregado = memoria_processo_mb()

# 5. Aquecimento e inferência
for _ in range(5):
    inferir()

for _ in range(100):
    inferir()

gc.collect()

depois = memoria_processo_mb()

# 6. Resultados
delta_rss = (
    depois["rss_mb"] - antes["rss_mb"]
)

print("\n=== MEMÓRIA DO PROCESSO ===")
print(f"Variante: {variante}")
print(f"RSS inicial: {antes['rss_mb']:.2f} MB")
print(f"RSS carregado: {carregado['rss_mb']:.2f} MB")
print(f"RSS após inferências: {depois['rss_mb']:.2f} MB")
print(f"Delta RSS: {delta_rss:.2f} MB")
print(f"Pico RSS: {depois['pico_mb']:.2f} MB")

# 7. Registrar resultados
caminho = PASTA_T2 / "memoria_resultados.csv"

novo_arquivo = not caminho.exists()

with open(
    caminho,
    "a",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    if novo_arquivo:
        writer.writerow([
            "variante",
            "rss_inicial_mb",
            "rss_carregado_mb",
            "rss_apos_inferencia_mb",
            "delta_rss_mb",
            "pico_mb"
        ])

    writer.writerow([
        variante,
        antes["rss_mb"],
        carregado["rss_mb"],
        depois["rss_mb"],
        delta_rss,
        depois["pico_mb"]
    ])

print("\nResultado de memória registrado.")
