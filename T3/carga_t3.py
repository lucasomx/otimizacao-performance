import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PASTA = Path(__file__).resolve().parent
RAIZ = PASTA.parent

sys.path.insert(0, str(RAIZ))

import tartaruga as t
from servidor_t3 import Servidor


# ============================================================
# Configurações experimentais
# ============================================================

CONFIGURACOES = [
    ("A", 1, 1, 1),
    ("B", 2, 1, 1),
    ("C", 4, 1, 1),
    ("D", 4, 1, 2),
]

TRABALHADORES = 16
AQUECIMENTO = 1.0
TIMEOUT_MS = 0.5
SEED = 42


# ============================================================
# Registro dos resultados
# ============================================================

def salvar_csv(caminho, dados):

    with open(
        caminho,
        "w",
        newline="",
        encoding="utf-8",
    ) as arquivo:

        escritor = csv.DictWriter(
            arquivo,
            fieldnames=list(dados[0].keys()),
            lineterminator="\n",
        )

        escritor.writeheader()
        escritor.writerows(dados)


# ============================================================
# Execução dos experimentos
# ============================================================

def executar(piloto, complementar=False):

    configuracoes = CONFIGURACOES

    if complementar:
        taxas = [400, 800, 1000, 1200, 1600]
        duracao = 10.0
        prefixo = "complementar"
        configuracoes = [("E", 2, 1, 2)]

    elif piloto:
        taxas = [400, 800]
        duracao = 3.0
        prefixo = "piloto"
    else:
        taxas = [400, 800, 1200, 1600]
        duracao = 10.0
        prefixo = "carga"

    print("\n=== PREPARAÇÃO DO SISTEMA ===")

    b = t.Bancada().preparar(
        cache=str(RAIZ / "modelo.pt")
    )

    chamados = list(b.textos_teste)

    resultados = []
    amostras = []

    print(f"\nModo: {prefixo}")
    print(f"Duração: {duracao} segundos")
    print(f"Aquecimento: {AQUECIMENTO} segundo")
    print(f"Taxas: {taxas}")

    for nome, processos, threads, lote in configuracoes:

        print(
            f"\n=== CONFIGURAÇÃO {nome} ==="
            f"\nProcessos: {processos}"
            f" | Threads: {threads}"
            f" | Lote máximo: {lote}"
        )

        with Servidor(
            processos=processos,
            threads=threads,
            lote_max=lote,
            timeout_ms=TIMEOUT_MS,
            textos_aquecimento=chamados[100:120],
        ) as servidor:

            for taxa in taxas:

                servidor.distribuicao_lotes.clear()

                print(
                    f"\nTaxa oferecida: {taxa} req/s",
                    flush=True,
                )

                r = t.carga_aberta(
                    servidor.responder,
                    taxa_req_s=taxa,
                    duracao_s=duracao,
                    trabalhadores=TRABALHADORES,
                    entradas=chamados,
                    aquecimento_s=AQUECIMENTO,
                    poisson=True,
                    seed=SEED,
                    imprimir=False,
                )

                latencias = np.asarray(
                    r["latencias_ms"]
                )

                servico = np.asarray(
                    r["servico_ms"]
                )

                p50, p95, p99 = np.percentile(
                    latencias, [50, 95, 99]
                )

                media = np.mean(latencias)

                cv = (
                    np.std(latencias)
                    / media * 100
                )

                vazao = r["vazao_req_s"]
                atraso = r["atraso_gerador_p99_ms"]

                lotes = dict(
                    servidor.distribuicao_lotes
                )

                alerta = atraso > 0.5 * p50

                print(
                    f"n={r['n']} | "
                    f"p50={p50:.3f} ms | "
                    f"p95={p95:.3f} ms | "
                    f"p99={p99:.3f} ms"
                )

                print(
                    f"CV={cv:.2f}% | "
                    f"Vazão={vazao:.2f} req/s"
                )

                print(
                    f"Serviço p50="
                    f"{np.median(servico):.3f} ms"
                )

                print(
                    f"Atraso gerador p99="
                    f"{atraso:.3f} ms"
                )

                print("Lotes:", lotes)

                if alerta:
                    print("ATENÇÃO: atraso do gerador.")

                resultados.append({
                    "config": nome,
                    "processos": processos,
                    "threads": threads,
                    "lote_max": lote,
                    "timeout_ms": TIMEOUT_MS,
                    "taxa_req_s": taxa,
                    "trabalhadores": TRABALHADORES,
                    "duracao_s": duracao,
                    "aquecimento_s": AQUECIMENTO,
                    "seed": SEED,
                    "n": r["n"],
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "p99_ms": p99,
                    "media_ms": media,
                    "cv_pct": cv,
                    "vazao_req_s": vazao,
                    "servico_p50_ms": np.median(servico),
                    "atraso_gerador_p99_ms": atraso,
                    "alerta_gerador": alerta,
                    "lotes_1_com_aquecimento": lotes.get(1, 0),
                    "lotes_2_com_aquecimento": lotes.get(2, 0),
                    "p95_atende": p95 <= 4.0,
                })

                for i, (lat, serv) in enumerate(
                    zip(latencias, servico)
                ):

                    amostras.append({
                        "config": nome,
                        "taxa_req_s": taxa,
                        "i": i,
                        "latencia_ms": lat,
                        "servico_ms": serv,
                    })

                # Salva o progresso após cada cenário
                salvar_csv(
                    PASTA / f"{prefixo}_resultados.csv",
                    resultados,
                )

                salvar_csv(
                    PASTA / f"{prefixo}_amostras.csv",
                    amostras,
                )

    print("\n=== EXPERIMENTOS CONCLUÍDOS ===")

    print(f"Cenários: {len(resultados)}")
    print(f"Amostras: {len(amostras)}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--piloto",
        action="store_true",
    )

    parser.add_argument(
        "--complementar",
        action="store_true",
        help="Executa a configuração E",
    )

    args = parser.parse_args()

    executar(args.piloto, args.complementar)