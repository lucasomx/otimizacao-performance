"""Portão offline. Saída 0 aprovado, 1 reprovado, 2 dados inválidos."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import tartaruga as t


def ler(p):
    with p.open(encoding="utf-8", newline="") as arq:
        return list(csv.DictReader(arq))


def exigir(cond, msg):
    if not cond:
        raise ValueError(msg)


def numero(x):
    v = float(x)
    exigir(math.isfinite(v), "Valor não finito")
    return v


def grupo(dados, replicas, taxa):
    g = [r for r in dados if int(r["replicas"]) == replicas and int(r["taxa"]) == taxa]
    exigir(sorted(int(r["seed"]) for r in g) == list(range(42, 47)), "Rodadas incompletas")
    for r in g:
        exigir(int(r["n"]) >= 100 and numero(r["p95"]) > 0 and numero(r["req_s"]) > 0,
               "Amostra inválida")
    return g


def avaliar(carga, qualidade, ref=None):
    dados = ler(carga/"rodadas.csv")
    pico = grupo(dados, 2, 1600)
    unica = grupo(dados, 1, 800)
    pasta = qualidade/"original"
    meta = json.loads((pasta/"ambiente.json").read_text())
    ambiente = json.loads((carga/"ambiente.json").read_text())
    exigir(meta["ort"] == ambiente["versoes"]["onnxruntime"], "Versões ORT diferentes")
    exigir(ambiente["timeout_ms"] == 0.5, "Timeout incompatível")
    modelo = RAIZ/"T2/artefatos/tartaruga_int8.onnx"
    exigir(hashlib.sha256(modelo.read_bytes()).hexdigest() == meta["sha256"], "Modelo diferente")
    exigir(json.loads((qualidade/"saidas.json").read_text())["original"] == 0,
           "Falha na execução de qualidade")
    exigir(len(ler(pasta/"qualidade_predicoes.csv")) == 4000, "Esperados 4000 chamados")
    linha, = [r for r in ler(pasta/"qualidade_resultados.csv")
              if r["referencia"] == "fp32" and r["variante"] == "dinamico"]
    m = dict(p95_ms=median(numero(r["p95"]) for r in pico),
             throughput_req_s=median(numero(r["req_s"]) for r in unica),
             artefato_mb=modelo.stat().st_size/1e6,
             queda_f1_pp=numero(linha["ic_sup_pp"]))
    anterior = None
    if ref:
        aprovado = json.loads(ref.read_text())
        exigir(aprovado["aprovado"] is True, "Referência sem aprovação")
        anterior = {k: numero(aprovado["medido"][k]) for k in m if k != "queda_f1_pp"}
        exigir(min(anterior.values()) > 0, "Referência inválida")
    _, falhas = t.portao_performance(m, referencia=anterior, tolerancia_pct=10, imprimir=False)
    vazao = median(numero(r["req_s"]) for r in pico)
    custo = round(2*t.PRECO_HORA_USD*t.HORAS_MES, 2)
    ok = sum(numero(r["p95"]) <= t.CONTRATO["p95_ms"] for r in pico)
    if vazao < t.DEMANDA_BLACK_FRIDAY_REQ_S:
        falhas.append("Vazão agregada mediana abaixo de 1600 req/s")
    if custo > t.CONTRATO["custo_mensal_usd"]:
        falhas.append("Custo acima do orçamento")
    if ok < 4:
        falhas.append("Estabilidade insuficiente pelo critério interno de 4/5 no pico")
    avisos = {nome: sum(int(r["alerta"]) for r in g)
              for nome, g in [("uma_replica", unica), ("pico", pico)]}
    return dict(aprovado=not falhas, medido=m, vazao_pico=vazao, custo_usd=custo,
                rodadas_p95_ok=ok, alertas_gerador=avisos, falhas=falhas,
                referencia=str(ref) if ref else None, carga=carga.name, qualidade=qualidade.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("carga", type=Path)
    p.add_argument("qualidade", type=Path)
    p.add_argument("--referencia", type=Path, help="JSON do último portão aprovado")
    a = p.parse_args()
    r = avaliar(a.carga, a.qualidade, a.referencia)
    destino = a.carga/"portao.json"
    destino.write_text(json.dumps(r, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("PORTÃO:", "APROVADO" if r["aprovado"] else "REPROVADO")
    for k,v in r["medido"].items():
        print(f"{k}: {v:.5f}")
    print(f"Vazão no pico: {r['vazao_pico']:.2f} req/s | Custo: US$ {r['custo_usd']:.2f}")
    print("p95 no pico:", r["rodadas_p95_ok"], "/ 5 | Alertas do gerador:", r["alertas_gerador"])
    if not a.referencia:
        print("Sem referência aprovada. Regressão relativa não avaliada.")
    for motivo in r["falhas"]:
        print("-", motivo)
    print("Resultado:", destino)
    return 0 if r["aprovado"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, OSError, csv.Error) as erro:
        print("Dados inválidos:", erro, file=sys.stderr)
        sys.exit(2)
