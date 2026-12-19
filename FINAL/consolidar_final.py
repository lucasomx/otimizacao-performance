"""Uso: python FINAL/consolidar_final.py FINAL/resultados/comparacao_..."""
import csv
import math
from pathlib import Path
import sys

def numero(x):
    return f"{x:.3f}".replace(".", ",")

def grafico(p):
    azul, verde, laranja = "#153757", "#087C71", "#BD5222"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="2200" height="1100" viewBox="0 0 1100 550"><rect width="1100" height="550" fill="white"/>']
    def texto(x,y,s,t=21,cor=azul,a="middle",peso=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-family="Arial, sans-serif" font-weight="{peso}" font-size="{t}" fill="{cor}">{s}</text>')
    def linha(x,y,u,v,cor="#DAE3EA",d="none"):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{cor}" stroke-width="1.5" stroke-dasharray="{d}"/>')
    texto(32,45,"Latência p95 por intervenção (ms)",31,azul,"start",700)
    texto(32,80,"Carga fechada com dois clientes  •  Mediana de oito rodadas por configuração",21,"#496377","start")
    def y(v):
        return 423 - 275*v/max(p)
    for i in range(0,math.ceil(max(p))+1,2):
        linha(75,y(i),1060,y(i))
        texto(61,y(i)+6,i,18,"#496377","end")
    nomes=[("M1","FP32 original"),("M2","ONNX INT8"),("M3","Pré-proc. rápido"),("Final","Lote e processos"),("Resultado","p95 final")]
    for i,(nome,desc) in enumerate(nomes):
        x=168+196*i
        lo,hi = (0,p[0]) if i==0 else ((0,p[-1]) if i==4 else (p[i-1],p[i]))
        cor=azul if i in (0,4) else (verde if hi<lo else laranja)
        topo=min(y(lo),y(hi))
        svg.append(f'<rect x="{x-65}" y="{topo}" width="130" height="{abs(y(lo)-y(hi))}" fill="{cor}"/>')
        if i<4:
            linha(x+65,y(hi),x+131,y(hi),"#7892A5","5 4")
        rotulo=numero(hi) if i in (0,4) else ("+" if hi>=lo else "−")+numero(abs(hi-lo))
        texto(x,topo-12,rotulo,23,cor,"middle",700)
        texto(x,456,nome,22,azul,"middle",700)
        texto(x,482,desc,19)
    texto(32,532,"Barras intermediárias indicam a variação do p95 em relação à etapa anterior.",19,"#496377","start")
    return "\n".join(svg+["</svg>"])

def main():
    pasta=Path(sys.argv[1])
    with (pasta/"medianas.csv").open() as f:
        dados=list(csv.DictReader(f))
    if [r["etapa"] for r in dados]!=["M1","M2","M3","FINAL"]:
        raise ValueError("Verifique as etapas em medianas.csv")
    with (pasta/"custos.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["etapa","req_s","demanda","replicas","usd_mes"])
        for r in dados:
            n=math.ceil(1600/float(r["req_s"]))
            custo=f"{n*730*0.096:.2f}"
            w.writerow([r["etapa"],r["req_s"],1600,n,custo])
            print(r["etapa"],n,"réplicas | US$",custo)
    (pasta/"cascata_p95.svg").write_text(grafico([float(r["p95_ms"]) for r in dados]),encoding="utf-8")

if __name__=="__main__":
    main()
