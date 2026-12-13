
import csv

from tartaruga import (
    Bancada,
    tamanho_mb,
    prever,
    f1_macro,
    resumo,
    avaliar_contrato,
    replicas_para,
    custo_mensal
)

# 1. Carregar a bancada e o modelo treinado
b = Bancada().preparar(cache="modelo.pt")

# 2. Macro-F1 no conjunto de teste
f1_teste = b.f1_fp32()

print("\n=== QUALIDADE DO MODELO ===")
print(f"Macro-F1 (800 chamados): {f1_teste:.4f}")

# 3. Macro-F1 no conjunto de verificação
X_ver, y_ver = b.verificacao()
pred_ref = prever(b.modelo, X_ver)
f1_verificacao = f1_macro(y_ver, pred_ref)

print(f"Macro-F1 (4000 chamados): {f1_verificacao:.4f}")

# 4. Tamanho efetivo do artefato
artefato = tamanho_mb(b.modelo)

print("\n=== TAMANHO DO MODELO ===")
print(f"Tamanho: {artefato:.2f} MB")

# 5. Leitura automática dos dados brutos
amostras = []

with open("amostras.csv", newline="", encoding="utf-8") as f:
    leitor = csv.DictReader(f)

    for linha in leitor:
        if linha["variante"] == "baseline_variados":
            amostras.append(float(linha["latencia_ms"]))

if len(amostras) < 100:
    raise ValueError("O baseline deve conter pelo menos 100 amostras.")

# 6. Calcular as métricas a partir do CSV
print("\n=== MÉTRICAS RECUPERADAS DO CSV ===")

r = resumo("Baseline - chamados variados", amostras)

p95 = r["p95"]
throughput = 1000 / r["p50"]

print(f"Throughput: {throughput:.2f} req/s")

# 7. Estimativa de custo
print("\n=== CUSTO ESTIMADO ===")
print(f"Réplicas necessárias: {replicas_para(throughput)}")
print(f"Custo mensal: US$ {custo_mensal(throughput):.2f}")

# 8. Avaliação do contrato
print("\n=== AVALIAÇÃO DO CONTRATO ===")

avaliar_contrato(
    p95_ms=p95,
    throughput=throughput,
    artefato_mb=artefato,
    queda_f1_pp=0.0
)
