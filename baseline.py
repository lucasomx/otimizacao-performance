from tartaruga import Bancada, medir, resumo
from coleta import ficha_ambiente, salvar_amostras

# 1. Ficha de ambiente
print("\n=== FICHA DE AMBIENTE ===")
ficha_ambiente()

# 2. Preparação do sistema
print("\n=== PREPARAÇÃO DO SISTEMA ===")
b = Bancada().preparar(cache="modelo.pt")

# 3. Configuração das medições
N = 100
AQUECIMENTO = 5

# 4. Baseline com chamado repetido
print("\n=== BASELINE: CHAMADO REPETIDO ===")

am_repetido = medir(
    lambda: b.responder_baseline(b.exemplo),
    n=N,
    aquecimento=AQUECIMENTO
)

r_repetido = resumo("Chamado repetido", am_repetido)

print(f"Throughput: {1000 / r_repetido['p50']:.2f} req/s")

# 5. Baseline com chamados variados
print("\n=== BASELINE: CHAMADOS VARIADOS ===")

am_variados = medir(
    b.responder_baseline,
    n=N,
    aquecimento=AQUECIMENTO,
    entradas=b.textos_teste
)

r_variados = resumo("Chamados variados", am_variados)

print(f"Throughput: {1000 / r_variados['p50']:.2f} req/s")

# 6. Salvar os dados brutos
salvar_amostras(
    "amostras.csv",
    {
        "baseline_repetido": am_repetido,
        "baseline_variados": am_variados
    }
)

print("\nDados brutos salvos em amostras.csv")