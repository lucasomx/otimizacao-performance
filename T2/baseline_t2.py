
import sys
from pathlib import Path

import torch

# Localização da raiz do projeto
RAIZ = Path(__file__).resolve().parent.parent
PASTA_T2 = RAIZ / "T2"

sys.path.insert(0, str(RAIZ))

from tartaruga import Bancada, medir, resumo, prever, f1_macro
from coleta import ficha_ambiente, salvar_amostras

# Configuração experimental da T2
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

N = 100
AQUECIMENTO = 5

# Preservar os pesos originais da T1
cache = RAIZ / "modelo.pt"

if not cache.exists():
    raise FileNotFoundError("Modelo original da T1 não encontrado.")

print("\n=== FICHA DE AMBIENTE T2 ===")
for chave, valor in ficha_ambiente().items():
    print(f"{chave:<25} {valor}")

print("\n=== PREPARAÇÃO DO SISTEMA ===")
b = Bancada().preparar(cache=str(cache))

modelo = b.modelo
assert modelo is not None

# Referência de qualidade
print("\n=== REFERÊNCIA DE QUALIDADE ===")

X_ver, y_ver = b.verificacao()
pred_ref = prever(modelo, X_ver)

f1_ref = f1_macro(y_ver, pred_ref)

print(f"Macro-F1 de referência: {f1_ref:.4f}")

# Baseline com duas threads
print("\n=== BASELINE T2: CHAMADOS VARIADOS ===")

amostras = medir(
    b.responder_baseline,
    n=N,
    aquecimento=AQUECIMENTO,
    entradas=b.textos_teste
)

r = resumo("FP32 - 2 threads", amostras)

print(f"Throughput: {1000 / r['p50']:.2f} req/s")

# Preservação das evidências
salvar_amostras(
    str(PASTA_T2 / "baseline_t2_amostras.csv"),
    {"fp32_2_threads": amostras}
)

print("\nBaseline T2 salvo com sucesso.")
