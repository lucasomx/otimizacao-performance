import csv
from pathlib import Path

PASTA = Path(__file__).resolve().parent

DEMANDA = 1600
REPLICAS = 2
TAXA = DEMANDA / REPLICAS

SLO_MS = 4.0

# Recuperar o p95 medido do pré-processamento rápido
with open(PASTA / "preprocessamento_resultados.csv") as arquivo:
    dados = list(csv.DictReader(arquivo))

pre_p95 = next(
    float(r["p95_ms"])
    for r in dados
    if r["cenario"] == "preprocessamento_isolado"
    and r["variante"] == "rapido"
)

# Recuperar a curva de lotes medida
with open(PASTA / "curva_lote_resultados.csv") as arquivo:
    curva = list(csv.DictReader(arquivo))

resultados = []

print("=== PONTO DE OPERAÇÃO ===")
print(f"Réplicas: {REPLICAS}")
print(f"Taxa por réplica: {TAXA:.2f} req/s")
print(f"Pré-processamento p95: {pre_p95:.4f} ms\n")

for linha in curva:

    lote = int(linha["lote"])
    espera = (lote - 1) / TAXA * 1000

    estimativa = (
        espera
        + pre_p95
        + float(linha["p95_ms"])
    )

    cabe = estimativa <= SLO_MS

    linha.update({
        "replicas": REPLICAS,
        "taxa_por_replica": TAXA,
        "pre_p95_ms": pre_p95,
        "espera_ms": espera,
        "p95_fim_a_fim_estimado_ms": estimativa,
        "cabe": cabe,
    })

    resultados.append(linha)

    print(
        f"Lote {lote:3d} | "
        f"Espera: {espera:8.4f} ms | "
        f"Total estimado: {estimativa:8.4f} ms | "
        f"{'CABE' if cabe else 'NÃO CABE'}"
    )

viaveis = [
    int(r["lote"])
    for r in resultados
    if r["cabe"]
]

print("\nMaior lote testado viável na estimativa:",
      max(viaveis, default=None))

with open(
    PASTA / "ponto_operacao_resultados.csv",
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

print("Resultados salvos.")
