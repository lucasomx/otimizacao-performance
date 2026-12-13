import statistics
import time
import random
import torch
import csv

from tartaruga import Bancada, preprocess_lento, resumo
from coleta import salvar_amostras

# 1. Preparar o sistema
b = Bancada().preparar(cache="modelo.pt")

N = 100
AQUECIMENTO = 5

textos = b.textos_teste[:N + AQUECIMENTO]

# 2. Pré-calcular os vetores, fora das medições
vetores = [preprocess_lento(texto) for texto in textos]

# 3. Serviço experimental sem pré-processamento
def responder_sem_preprocessamento(vet):
    modelo = b.modelo
    assert modelo is not None

    x = torch.tensor([vet], dtype=torch.float32)
    modelo.train()
    logits = modelo(x)
    return int(logits.argmax(1).item())

# 4. Aquecimento e conferência das saídas
for i in range(AQUECIMENTO):
    original = b.responder_baseline(textos[i])
    experimental = responder_sem_preprocessamento(vetores[i])

    assert original == experimental

# 5. Medições intercaladas
am_original = []
am_sem_pre = []
am_pre_isolado = []

rng = random.Random(42)

for i in range(AQUECIMENTO, AQUECIMENTO + N):

    operacoes = [
        (
            lambda: b.responder_baseline(textos[i]),
            am_original
        ),
        (
            lambda: responder_sem_preprocessamento(vetores[i]),
            am_sem_pre
        ),
        (
            lambda: preprocess_lento(textos[i]),
            am_pre_isolado
        )
    ]

    rng.shuffle(operacoes)

    for fn, amostras in operacoes:
        inicio = time.perf_counter()
        fn()
        fim = time.perf_counter()

        amostras.append((fim - inicio) * 1000)

# 6. Resumo das medições
print("\n=== VERIFICAÇÃO DO GARGALO ===")

resumo("Sistema original", am_original)
resumo("Sem pré-processamento", am_sem_pre)
resumo("Pré-processamento isolado", am_pre_isolado)

# 7. Calcular os tempos médios
t_original = statistics.mean(am_original)
t_sem_pre = statistics.mean(am_sem_pre)
t_pre = statistics.mean(am_pre_isolado)

# 8. Estimar a fração por dois cálculos
p_exclusao = (t_original - t_sem_pre) / t_original
p_isolado = t_pre / t_original

print("\n=== TEMPOS MÉDIOS ===")
print(f"Sistema original: {t_original:.3f} ms")
print(f"Sem pré-processamento: {t_sem_pre:.3f} ms")
print(f"Pré-processamento isolado: {t_pre:.3f} ms")

print("\n=== FRAÇÕES ESTIMADAS ===")
print(f"Por exclusão: {p_exclusao * 100:.2f}%")
print(f"Por medição isolada: {p_isolado * 100:.2f}%")

print("\n=== COMPARAÇÃO COM O CPROFILE ===")
with open("perfil_componentes.csv", newline="", encoding="utf-8") as f:
    leitor = csv.DictReader(f)

    for linha in leitor:
        if linha["componente"] == "Pré-processamento":
            percentual = float(linha["percentual"])
            print(f"cProfile: {percentual:.2f}%")
            break
print(f"Cronometragem por exclusão: {p_exclusao * 100:.2f}%")
print(f"Cronometragem isolada: {p_isolado * 100:.2f}%")

# 9. Salvar os dados brutos
salvar_amostras(
    "verificacao_amostras.csv",
    {
        "sistema_original": am_original,
        "sem_preprocessamento": am_sem_pre,
        "preprocessamento_isolado": am_pre_isolado
    }
)

print("\nDados brutos salvos em verificacao_amostras.csv")