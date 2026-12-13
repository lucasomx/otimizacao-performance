import cProfile
import pstats
import csv
from io import StringIO

from tartaruga import (
    Bancada,
    preprocess_lento,
    TartarugaNet
)

# 1. Preparação do sistema
b = Bancada().preparar(cache="modelo.pt")

# 2. Configuração do experimento
N = 100
AQUECIMENTO = 5

# 3. Aquecimento
for texto in b.textos_teste[:AQUECIMENTO]:
    b.responder_baseline(texto)

# 4. Profiling com chamados variados
print("\n=== EXECUTANDO PROFILING ===")

profiler = cProfile.Profile()

profiler.enable()

for texto in b.textos_teste[AQUECIMENTO:AQUECIMENTO + N]:
    b.responder_baseline(texto)

profiler.disable()

# 5. Salvar os dados do profiler
profiler.dump_stats("profiling.prof")

# 6. Organizar os resultados por tempo acumulado
saida = StringIO()

stats = pstats.Stats(profiler, stream=saida)
stats.strip_dirs()
stats.sort_stats("cumulative")
stats.print_stats(30)

print("\n=== RESULTADOS DO PROFILING ===")
print(saida.getvalue())

with open("profiling_resultados.txt", "w", encoding="utf-8") as f:
    f.write(saida.getvalue())

# 7. Obter os tempos acumulados das funções
stats_completo = pstats.Stats(profiler)

def tempo_acumulado(funcao):
    codigo = funcao.__code__

    chave = (
        codigo.co_filename,
        codigo.co_firstlineno,
        codigo.co_name
    )

    return stats_completo.stats[chave][3]  # pyright: ignore[reportAttributeAccessIssue]
    
tempo_total = tempo_acumulado(Bancada.responder_baseline)
tempo_pre = tempo_acumulado(preprocess_lento)
tempo_modelo = tempo_acumulado(TartarugaNet.forward)

tempo_demais = tempo_total - tempo_pre - tempo_modelo

# 8. Frações de tempo e teto de Amdahl
componentes = {
    "Pré-processamento": tempo_pre,
    "Forward da rede neural": tempo_modelo,
    "Demais operações": tempo_demais
}

print("\n=== FRAÇÕES E TETO DE AMDAHL ===")
print(f"Tempo total acumulado: {tempo_total:.4f} s")
print(f"Número de chamados: {N}")

with open("perfil_componentes.csv", "w",
          newline="", encoding="utf-8") as f:

    writer = csv.writer(f)

    writer.writerow([
        "componente",
        "tempo_acumulado_s",
        "tempo_medio_ms",
        "fracao",
        "percentual",
        "teto_amdahl"
    ])

    for nome, tempo in componentes.items():

        p = tempo / tempo_total
        teto = 1 / (1 - p)
        tempo_medio_ms = tempo * 1000 / N

        print(
            f"{nome:<25} "
            f"{tempo_medio_ms:8.3f} ms | "
            f"p = {p:.4f} | "
            f"{p * 100:6.2f}% | "
            f"Teto = {teto:.2f}x"
        )

        writer.writerow([
            nome,
            tempo,
            tempo_medio_ms,
            p,
            p * 100,
            teto
        ])

print("\nArquivos de profiling salvos com sucesso.")