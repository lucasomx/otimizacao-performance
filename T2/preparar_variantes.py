
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import onnx
import onnxruntime as ort

from torch.ao.quantization import quantize_dynamic as quantizar_torch
from onnxruntime.quantization import (
    quantize_dynamic as quantizar_onnx,
    QuantType
)

# Caminhos do projeto
RAIZ = Path(__file__).resolve().parent.parent
PASTA_T2 = RAIZ / "T2"
ARTEFATOS = PASTA_T2 / "artefatos"

sys.path.insert(0, str(RAIZ))

from tartaruga import Bancada, sessao_onnx

ARTEFATOS.mkdir(exist_ok=True)

# Configuração experimental
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.quantized.engine = "qnnpack"

# 1. Carregar o modelo original
cache = str(RAIZ / "modelo.pt")

b = Bancada()

if not b._cache_vale(cache):
    raise RuntimeError("Cache original da T1 ausente ou incompatível.")

b.preparar(cache=cache)

modelo = b.modelo
assert modelo is not None

modelo.eval()

x = b.x_exemplo

with torch.no_grad():
    saida_ref = modelo(x).numpy()

tamanhos = {
    "PyTorch FP32": Path(cache).stat().st_size / 1e6
}

# 2. Quantização dinâmica PyTorch
print("\n=== PYTORCH INT8 ===")

modelo_int8 = quantizar_torch(
    modelo,
    {nn.Linear},
    dtype=torch.qint8,
    inplace=False
)

modelo_int8.eval()

with torch.no_grad():
    saida_int8 = modelo_int8(x).numpy()

caminho_torch_int8 = ARTEFATOS / "tartaruga_int8.pt"

torch.save(
    modelo_int8.state_dict(),
    caminho_torch_int8
)

tamanhos["PyTorch INT8"] = (
    caminho_torch_int8.stat().st_size / 1e6
)

print("Engine:", torch.backends.quantized.engine)
print("Modelo quantizado:")
print(modelo_int8)
print("Saída:", saida_int8)
print("Arquivo:", caminho_torch_int8)
print(f"Tamanho: {tamanhos['PyTorch INT8']:.4f} MB")

# 3. Exportação para ONNX FP32
print("\n=== ONNX FP32 ===")

caminho_onnx_fp32 = ARTEFATOS / "tartaruga_fp32.onnx"

b.exportar_onnx(str(caminho_onnx_fp32))

onnx.checker.check_model(str(caminho_onnx_fp32))

sessao_fp32 = sessao_onnx(
    str(caminho_onnx_fp32),
    threads=2
)

saida_onnx_fp32 = sessao_fp32.run(
    None,
    {"entrada": x.numpy()}
)[0]

tamanhos["ONNX FP32"] = (
    caminho_onnx_fp32.stat().st_size / 1e6
)

print("Providers:", sessao_fp32.get_providers())
print("Opset: 17")
print("Saída:", saida_onnx_fp32)
print(f"Tamanho: {tamanhos['ONNX FP32']:.4f} MB")

# 4. Quantização dinâmica ONNX
print("\n=== ONNX INT8 ===")

caminho_onnx_int8 = ARTEFATOS / "tartaruga_int8.onnx"

quantizar_onnx(
    str(caminho_onnx_fp32),
    str(caminho_onnx_int8),
    weight_type=QuantType.QInt8
)

onnx.checker.check_model(str(caminho_onnx_int8))

sessao_int8 = sessao_onnx(
    str(caminho_onnx_int8),
    threads=2
)

saida_onnx_int8 = sessao_int8.run(
    None,
    {"entrada": x.numpy()}
)[0]

tamanhos["ONNX INT8"] = (
    caminho_onnx_int8.stat().st_size / 1e6
)

print("Providers:", sessao_int8.get_providers())
print("Saída:", saida_onnx_int8)
print(f"Tamanho: {tamanhos['ONNX INT8']:.4f} MB")

# 5. Teste preliminar de equivalência
print("\n=== TESTE PRELIMINAR DE EQUIVALÊNCIA ===")

ATOL = 1e-5
RTOL = 1e-5

saidas = {
    "PyTorch INT8": saida_int8,
    "ONNX FP32": saida_onnx_fp32,
    "ONNX INT8": saida_onnx_int8
}

print("Saída original:", saida_ref)

for nome, saida in saidas.items():
    iguais = np.allclose(
        saida_ref,
        saida,
        atol=ATOL,
        rtol=RTOL
    )

    erro = np.abs(saida_ref - saida).max()

    print(f"\n{nome}")
    print(f"allclose: {iguais}")
    print(f"Diferença máxima: {erro:.8f}")
    print(
        "Predição alterada:",
        bool(saida_ref.argmax() != saida.argmax())
    )

# 6. Resumo dos tamanhos
print("\n=== TAMANHO DOS ARTEFATOS ===")

original = tamanhos["PyTorch FP32"]

with open(
    PASTA_T2 / "tamanhos.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)
    writer.writerow([
        "variante",
        "tamanho_mb",
        "reducao_pct"
    ])

    for nome, tamanho in tamanhos.items():
        reducao = (1 - tamanho / original) * 100

        print(
            f"{nome:<18} "
            f"{tamanho:8.4f} MB | "
            f"Redução: {reducao:.2f}%"
        )

        writer.writerow([nome, tamanho, reducao])

print("\nArtefatos gerados com sucesso.")
