
import sys
import csv
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from torch.ao.quantization import quantize_dynamic

RAIZ = Path(__file__).resolve().parent.parent
PASTA_T2 = RAIZ / "T2"
ARTEFATOS = PASTA_T2 / "artefatos"

sys.path.insert(0, str(RAIZ))

from tartaruga import (
    Bancada,
    prever,
    f1_macro,
    f1_por_classe,
    bootstrap_queda_f1,
    mcnemar,
    sessao_onnx
)

from coleta import salvar_predicoes

# 1. Configuração experimental
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.quantized.engine = "qnnpack"

N = 4000
SEED_VERIFICACAO = 43
LOTE = 256

ORCAMENTO_PP = 1.0
CONFIANCA = 0.95
N_BOOTSTRAP = 2000

ATOL = 1e-5
RTOL = 1e-5

# 2. Carregar referência original
cache = str(RAIZ / "modelo.pt")

b = Bancada()

if not b._cache_vale(cache):
    raise RuntimeError(
        "Cache original da T1 incompatível."
    )

b.preparar(cache=cache)

modelo = b.modelo
modelo.eval()

# 3. Conjunto independente de verificação
print("\n=== CONJUNTO DE VERIFICAÇÃO ===")

X, y = b.verificacao(
    n=N,
    seed=SEED_VERIFICACAO
)

y = np.asarray(y)

print("Número de chamados:", len(y))
print("Seed:", SEED_VERIFICACAO)
print("Distribuição das classes:", np.bincount(y))

# 4. Referência fixa da T1
pred_ref = prever(
    modelo,
    X,
    lote=LOTE
)

f1_ref = f1_macro(y, pred_ref)

print(f"Macro-F1 original: {f1_ref:.6f}")

if round(f1_ref, 4) != 0.9138:
    raise RuntimeError(
        "Referência diferente da T1."
    )

# 5. Carregar variantes
modelo_int8 = quantize_dynamic(
    modelo,
    {nn.Linear},
    dtype=torch.qint8,
    inplace=False
)

modelo_int8.load_state_dict(
    torch.load(
        ARTEFATOS / "tartaruga_int8.pt",
        weights_only=True
    )
)

modelo_int8.eval()

onnx_fp32 = sessao_onnx(
    str(ARTEFATOS / "tartaruga_fp32.onnx"),
    threads=2
)

onnx_int8 = sessao_onnx(
    str(ARTEFATOS / "tartaruga_int8.onnx"),
    threads=2
)

# 6. Obter logits em lotes
def logits_torch(m, X):
    m.eval()

    with torch.no_grad():
        return np.concatenate([
            m(X[i:i + LOTE]).numpy()
            for i in range(0, len(X), LOTE)
        ], axis=0)


def logits_onnx(sessao, X):
    return np.concatenate([
        sessao.run(
            None,
            {"entrada": X[i:i + LOTE].numpy()}
        )[0]
        for i in range(0, len(X), LOTE)
    ], axis=0)


print("\n=== GERANDO LOGITS E PREDIÇÕES ===")

logits_ref = logits_torch(modelo, X)

assert np.array_equal(
    pred_ref,
    logits_ref.argmax(axis=1)
)

variantes = {
    "torch_int8": logits_torch(modelo_int8, X),
    "onnx_fp32": logits_onnx(onnx_fp32, X),
    "onnx_int8": logits_onnx(onnx_int8, X)
}

predicoes = {
    nome: logits.argmax(axis=1)
    for nome, logits in variantes.items()
}

# 7. Equivalência numérica
print("\n=== EQUIVALÊNCIA NUMÉRICA ===")

with open(
    PASTA_T2 / "equivalencia_resultados.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "variante",
        "atol",
        "rtol",
        "allclose",
        "erro_absoluto_maximo",
        "predicoes_alteradas",
        "predicoes_alteradas_pct"
    ])

    for nome, logits in variantes.items():

        allclose = np.allclose(
            logits_ref,
            logits,
            atol=ATOL,
            rtol=RTOL
        )

        erro = np.max(
            np.abs(logits_ref - logits)
        )

        alteradas = int(np.sum(
            pred_ref != predicoes[nome]
        ))

        percentual = alteradas / N * 100

        print(f"\n{nome}")
        print("allclose:", allclose)
        print(f"Erro máximo: {erro:.8f}")
        print(
            f"Predições alteradas: "
            f"{alteradas}/{N} "
            f"({percentual:.4f}%)"
        )

        writer.writerow([
            nome,
            ATOL,
            RTOL,
            allclose,
            erro,
            alteradas,
            percentual
        ])

# 8. Não-regressão de qualidade
print("\n=== NÃO-REGRESSÃO DE QUALIDADE ===")

with open(
    PASTA_T2 / "qualidade_resultados.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "variante",
        "n",
        "f1_referencia",
        "f1_variante",
        "queda_pp",
        "ic_inf_pp",
        "ic_sup_pp",
        "mcnemar_p",
        "so_ref_acerta",
        "so_variante_acerta",
        "predicoes_alteradas",
        "veredito"
    ])

    for nome, pred in predicoes.items():

        f1 = f1_macro(y, pred)

        ic = bootstrap_queda_f1(
            y,
            pred_ref,
            pred,
            n=N_BOOTSTRAP,
            confianca=CONFIANCA,
            seed=42
        )

        mc = mcnemar(
            y,
            pred_ref,
            pred
        )

        alteradas = int(np.sum(
            pred_ref != pred
        ))

        if ic["ic_sup_pp"] <= ORCAMENTO_PP:
            veredito = "DENTRO DO ORÇAMENTO"

        elif ic["ic_inf_pp"] > ORCAMENTO_PP:
            veredito = "FORA DO ORÇAMENTO"

        else:
            veredito = "INCONCLUSIVO"

        print(f"\n{nome}")
        print(f"F1 referência: {f1_ref:.6f}")
        print(f"F1 variante: {f1:.6f}")
        print(f"Queda: {ic['queda_pp']:.4f} p.p.")

        print(
            f"IC 95%: "
            f"[{ic['ic_inf_pp']:.4f}; "
            f"{ic['ic_sup_pp']:.4f}] p.p."
        )

        print(
            f"McNemar p: "
            f"{mc['p_valor']:.6f}"
        )

        print(
            "Somente referência acerta:",
            mc["so_ref_acerta"]
        )

        print(
            "Somente variante acerta:",
            mc["so_novo_acerta"]
        )

        print("Predições alteradas:", alteradas)
        print("Veredito:", veredito)

        writer.writerow([
            nome,
            N,
            f1_ref,
            f1,
            ic["queda_pp"],
            ic["ic_inf_pp"],
            ic["ic_sup_pp"],
            mc["p_valor"],
            mc["so_ref_acerta"],
            mc["so_novo_acerta"],
            alteradas,
            veredito
        ])

        salvar_predicoes(
            PASTA_T2 / f"predicoes_{nome}.csv",
            y,
            pred_ref,
            pred
        )

# 9. F1 por classe
print("\n=== F1 POR CLASSE ===")

todas_predicoes = {
    "torch_fp32": pred_ref,
    **predicoes
}

with open(
    PASTA_T2 / "f1_por_classe.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "variante",
        "P1",
        "P2",
        "P3",
        "P4"
    ])

    for nome, pred in todas_predicoes.items():

        valores = f1_por_classe(y, pred)

        print(f"\n{nome}")

        for i, valor in enumerate(valores):
            print(f"P{i + 1}: {valor:.6f}")

        writer.writerow([
            nome,
            *valores.tolist()
        ])

# 10. Preservar logits brutos
np.savez_compressed(
    PASTA_T2 / "logits_verificacao.npz",
    y=y,
    torch_fp32=logits_ref,
    **variantes
)

print("\nAvaliação de qualidade concluída.")
