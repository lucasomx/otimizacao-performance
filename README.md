
# Otimização de Performance — Sistema Tartaruga

## Contexto

Projeto desenvolvido na disciplina de Otimização de Performance
da especialização em Engenharia de Inteligência Artificial e MLOps
da PUC Minas.

Entrega T1 — Diagnóstico.

## Objetivo

Avaliar o desempenho do sistema Tartaruga, responsável pela
classificação de prioridades de chamados de suporte técnico.

O projeto contempla:

- Estabelecimento do contrato de desempenho.
- Benchmarking e medição do baseline.
- Profiling e identificação de gargalos.
- Aplicação da Lei de Amdahl.
- Verificação do diagnóstico por um segundo método.
- Formulação e avaliação experimental de uma hipótese sugerida por IA.

Nesta etapa, não foram realizadas intervenções de otimização
no sistema original.

## Ambiente computacional

- Mac Mini — Apple M2
- 8 núcleos físicos e 8 núcleos lógicos
- 16 GB de RAM
- macOS ARM64
- Python 3.13.18
- PyTorch 2.15.0
- NumPy 2.5.5
- Numba 0.68.1
- ONNX 1.23.2
- ONNX Runtime 1.29.0
- psutil 7.2.2
- PyTorch: 4 threads intra-op e 8 threads inter-op

As versões completas das dependências estão registradas
em requirements-lock.txt.

## Contrato de desempenho

| Dimensão | Alvo |
|---|---:|
| Latência p95 | ≤ 4 ms |
| Throughput | ≥ 400 req/s |
| Tamanho do artefato | ≤ 30 MB |
| Custo mensal | ≤ US$ 150 |
| Queda de macro-F1 | ≤ 1 p.p. |

## Resultados do baseline

Medições realizadas com 100 chamados variados e cinco
execuções de aquecimento.

| Indicador | Resultado |
|---|---:|
| Latência p50 | 5,52 ms |
| Latência p95 | 6,60 ms |
| Coeficiente de variação | 15,2% |
| Throughput serial | 181,02 req/s |
| Macro-F1 — teste | 0,9154 |
| Macro-F1 — verificação | 0,9138 |
| Tamanho do artefato | 94,45 MB |
| Réplicas estimadas | 3 |
| Custo mensal estimado | US$ 210,24 |

O sistema não atende a quatro das cinco dimensões do contrato.
A queda de qualidade é nula por definição, pois o baseline
constitui a própria referência FP32.

## Diagnóstico

O pré-processamento textual foi identificado como o principal
gargalo do sistema.

| Método | Fração do pré-processamento |
|---|---:|
| cProfile | 72,89% |
| Cronometragem por exclusão | 57,65% |
| Cronometragem isolada | 58,99% |

Os resultados sustentam o diagnóstico e demonstram a
importância de considerar o overhead do profiler.

## Estrutura do projeto

| Arquivo | Finalidade |
|---|---|
| tartaruga.py | Sistema original fornecido na disciplina |
| coleta.py | Funções auxiliares fornecidas na disciplina |
| baseline.py | Medições do baseline |
| avaliacao_baseline.py | Avaliação do contrato |
| profiling.py | Profiling e cálculo dos tetos de Amdahl |
| verificacao.py | Verificação por segundo método |
| requirements.txt | Dependências originais |
| requirements-lock.txt | Versões efetivamente utilizadas |
| amostras.csv | Dados brutos do baseline |
| perfil_componentes.csv | Tempos e frações dos componentes |
| profiling.prof | Dados originais do cProfile |
| profiling_resultados.txt | Resultados do profiling |
| verificacao_amostras.csv | Dados brutos do segundo método |

## Como reproduzir

Recomenda-se Python 3.13 e um ambiente compatível
com as dependências utilizadas.

Criar e ativar o ambiente virtual:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Instalar as dependências:

```bash
python -m pip install -r requirements-lock.txt
```

Executar os scripts na seguinte ordem:

```bash
python baseline.py
python avaliacao_baseline.py
python profiling.py
python verificacao.py
```

O arquivo modelo.pt e seus metadados são gerados
automaticamente durante a preparação da bancada.

## Preservação dos resultados experimentais

Os arquivos CSV e os resultados de profiling presentes neste
repositório correspondem às medições utilizadas no relatório.

A execução dos scripts pode sobrescrever esses arquivos.
Para preservar os resultados originais, recomenda-se executar
os experimentos em uma cópia separada do projeto.

## Limitações

- Experimentos realizados em CPU e máquina própria.
- Utilização de chamados sintéticos.
- Variabilidade do ambiente computacional.
- Overhead de instrumentação do cProfile.
- Throughput estimado para execução serial.
- Custo de nuvem estimado, não medido diretamente.
- Os resultados podem variar em outros ambientes.

## Autoria e créditos

Projeto acadêmico desenvolvido por Lucas Minelvino.

Especialização em Engenharia de Inteligência Artificial e MLOps
— PUC Minas.

Os arquivos tartaruga.py e coleta.py foram fornecidos
pelo professor da disciplina.


---

# Trabalho 02 — Intervenções no modelo

## Objetivo

Avaliar os efeitos da quantização dinâmica INT8 e da conversão
para ONNX Runtime no sistema Tartaruga, considerando desempenho,
tamanho dos artefatos, consumo de memória e não-regressão
de qualidade.

## Ambiente experimental

- Máquina própria: Mac Mini Apple M2 (ARM64)
- CPU: 8 núcleos
- RAM: 16 GB
- Sistema operacional: macOS 27.3
- Python: 3.13.18
- PyTorch: 2.15.0
- ONNX: 1.23.2
- ONNX Runtime: 1.29.0
- Threads: 2 intra-op e 1 inter-op
- Engine de quantização PyTorch: QNNPACK
- ONNX Runtime: CPUExecutionProvider
- ONNX opset: 17

## Variantes avaliadas

- PyTorch FP32
- PyTorch INT8 — quantização dinâmica
- ONNX FP32
- ONNX INT8 — quantização dinâmica

## Estrutura da T2

| Script | Finalidade |
|---|---|
| baseline_t2.py | Medição do baseline com duas threads |
| preparar_variantes.py | Quantização e exportação dos modelos |
| benchmark_t2.py | Benchmark de inferência isolada e fim a fim |
| memoria_t2.py | Medição do consumo de memória |
| qualidade_t2.py | Equivalência numérica e não-regressão de qualidade |

Os resultados experimentais estão registrados nos arquivos CSV
da pasta T2. Os logits da avaliação de qualidade estão
armazenados em logits_verificacao.npz.

## Principais resultados

| Variante | Disco (MB) | RSS (MB) | p95 fim a fim (ms) | req/s | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 94,4467 | 399,62 | 6,15 | 185,07 | 0,913835 |
| PyTorch INT8 | 23,6403 | 365,90 | 6,11 | 191,28 | 0,913824 |
| ONNX FP32 | 94,4447 | 414,70 | 5,87 | 197,03 | 0,913835 |
| ONNX INT8 | 23,6394 | 281,10 | 4,58 | 262,11 | 0,913824 |

Os valores de desempenho utilizam o baseline original
medido durante o benchmark intercalado como referência.
Os valores de req/s são estimados a partir da latência mediana.

## Não-regressão de qualidade

A avaliação foi realizada sobre 4.000 chamados independentes,
com bootstrap pareado de 2.000 reamostragens, intervalo
de confiança de 95% e teste exato de McNemar.

Todas as variantes permaneceram dentro do orçamento máximo
de queda de 1 ponto percentual de macro-F1.

## Reprodução dos experimentos

A partir da raiz do repositório, com o ambiente virtual
ativado e as dependências instaladas, gere o modelo
original da T1, caso ainda não exista:

```bash
python baseline.py
```

Execute os experimentos da T2 na seguinte ordem:

```bash
python T2/baseline_t2.py
python T2/preparar_variantes.py
python T2/benchmark_t2.py

python T2/memoria_t2.py torch_fp32
python T2/memoria_t2.py torch_int8
python T2/memoria_t2.py onnx_fp32
python T2/memoria_t2.py onnx_int8

python T2/qualidade_t2.py
```

Os artefatos dos modelos não são versionados e são gerados
localmente pelos scripts. A reprodução depende do ambiente,
das bibliotecas instaladas e da geração do modelo original.

## Conclusão

A variante ONNX INT8 apresentou a melhor combinação
de desempenho, compressão e preservação da qualidade:

- Redução de 74,97% no tamanho do artefato.
- Redução de 29,66% na memória residente do processo.
- Aceleração de 4,098x na inferência isolada.
- Redução de 25,44% na latência p95 fim a fim.
- Queda de macro-F1 de apenas 0,0012 p.p.
- IC 95% da queda de macro-F1: [-0,1001; 0,1023] p.p.

A variante ONNX INT8 foi selecionada para o Trabalho 03.
Os requisitos de tamanho e qualidade foram atendidos,
mas ainda são necessárias intervenções para alcançar
as metas de latência e throughput.

## Limitações

Os experimentos foram realizados em hardware Apple M2,
com dados sintéticos e sem concorrência de requisições.
Os resultados não garantem o mesmo desempenho no ambiente
on-premise especificado pelo cliente.

---

## Trabalho 03 — Intervenções de sistema

O objetivo é atender a 1.600 chamados/s com p95 fim a fim de até 4 ms, pelo menos 400 req/s por réplica e custo mensal de até US$ 150. O artefato deve ocupar até 30 MB e o limite superior do IC de 95% da queda de macro-F1 deve ser de até 1 ponto percentual.

### Como reproduzir

Execute os comandos na raiz de uma cópia de teste do repositório. Os scripts gravam novos resultados nos mesmos caminhos dos CSVs e JSONs originais. Para preservar as medições entregues, mantenha a cópia original intacta.

Ambiente utilizado: Mac mini Apple M2, 16 GB, macOS 27.3 ARM64, Python 3.13.18, ONNX Runtime 1.29.0 e CPUExecutionProvider. Para uma instalação limpa no Mac:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python baseline.py
python T2/preparar_variantes.py
```

Os dois últimos comandos geram o modelo de referência e as variantes da T2. Com modelo.pt e T2/artefatos/tartaruga_int8.onnx disponíveis, execute:

```bash
python T3/baseline_t3.py
python T3/preprocessamento_t3.py
python T3/curva_lote_t3.py
python T3/ponto_operacao_t3.py
python T3/carga_t3.py --piloto
python T3/carga_t3.py
python T3/carga_t3.py --complementar
python T3/estabilidade_t3.py
python T3/qualidade_t3.py
```

Para reproduzir as três repetições do baseline, execute o primeiro comando da T3 três vezes e guarde separadamente, após cada execução, ambiente.json, baseline_t3_resultados.json e baseline_t3_amostras.csv. As medições originais estão em T3/repeticoes_baseline/.

### Experimentos e evidências

- Pré-processamento: a substituição de preprocess_lento por preprocess_rapido reduziu o p95 sequencial de 4,7469 para 1,3529 ms. Em 800 chamados, os vetores FP32 e as classes coincidiram.
- Inferência isolada: curva de lotes de 1 a 256 com duas threads intra-op. O primeiro ganho inferior a 25% ao dobrar o lote ocorreu em 16. A estimativa preliminar de formação de lotes fixos em ponto_operacao_resultados.csv inclui um custo de pré-processamento. Para dois itens processados sequencialmente após o fechamento, a aproximação passa de 2,5554 para 3,3992 ms. O p95 sob carga é medido separadamente.
- Servidor local: servidor_t3.py usa uma sessão ONNX por processo com uma thread intra-op. Nos lotes dinâmicos, o servidor reúne até dois itens com espera de formação de até 0,5 ms.
- Carga aberta: chegadas de Poisson, 16 trabalhadores, 800 textos reutilizados, 1 s de aquecimento e 10 s de medição por cenário (3 s no piloto). A latência inclui a espera desde a chegada prevista. O gerador compartilha a máquina com o serviço. Seus atrasos podem afetar os percentis.
- Os pares de arquivos com sufixos _amostras.csv e _resultados.csv registram amostras e resumos. Os prefixos carga e complementar correspondem às configurações A–D e E. O prefixo estabilidade identifica as sementes 43 a 45, complementando a execução com semente 42.

### Resultados locais sob oferta de 1.600 req/s

| Configuração | Processos | Lote máximo | p95 (ms) | Vazão (req/s) |
|---|---:|---:|---:|---:|
| A | 1 | 1 | 9.622,997 | 838,16 |
| B | 2 | 1 | 1.482,715 | 1.407,58 |
| C | 4 | 1 | 12,146 | 1.604,26 |
| D | 4 | 2 | 3,611 | 1.604,43 |
| E | 2 | 2 | 12,192 | 1.604,84 |

### Qualidade e recomendação

Em 4.000 chamados de verificação (semente 43), o macro-F1 foi 0,913835 em FP32 e 0,914840 no teste dinâmico da configuração E, com quatro predições alteradas. O bootstrap pareado de 2.000 reamostragens produziu IC de 95% da queda de −0,2079 a −0,0243 p.p. O teste dinâmico formou 2.000 pares. O lote unitário também foi avaliado separadamente. Consulte qualidade_predicoes.csv e qualidade_resultados.csv em T3/. O artefato ONNX INT8 ocupa 23,6394 MB.

A configuração D atendeu à vazão e ao p95 no ensaio local de pico. Para a infraestrutura de referência, propõe-se testar duas réplicas da configuração E, cada uma com 2 vCPU e 4 GB. Com 800 req/s por réplica e capacidade de referência assumida de 1.000 req/s, a utilização alvo é 80%. O custo projetado é 2 × 730 h × US$ 0,096/h = US$ 140,16 mensais, sem custos adicionais de rede, balanceamento e observabilidade.

A 800 req/s, a mediana dos p95 de E foi 3,8795 ms e apenas 2 de 4 execuções atenderam ao limite. A 1.000 req/s, a mediana foi 3,8910 ms e as 4 execuções atenderam. A implantação depende de validação com duas instâncias simultâneas no hardware de destino. Os ensaios no M2 não demonstram atendimento integral ao contrato.

---

## Relatório Final — Otimização de ponta a ponta

**Decisão: manter a implantação em produção bloqueada.** Sob oferta de 1.600 req/s, duas réplicas simuladas no mesmo Apple M2 alcançaram vazão mediana de 1.604,38 req/s. A mediana dos p95 foi 4,065 ms, acima do limite de 4 ms. Apenas 1 de 5 rodadas atendeu à latência. A configuração usa ONNX INT8, pré-processamento rápido, dois processos por réplica, uma thread intra-op por processo e lotes de até dois itens com espera máxima de 0,5 ms.

### Reprodução do protocolo principal

Na raiz de uma cópia da versão FINAL, use Python 3.13 em ambiente virtual limpo. O ambiente alternativo abaixo concluiu a sequência no Mac mini M2 com macOS 27.3 ARM64, 16 GB e Python 3.13.18 em 263,1 s, sem contar a instalação.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r FINAL/requirements-final.txt
python -m pip check
```

Comando único após a instalação:

```bash
python FINAL/executar_final.py
```

O script usa uma cópia temporária do código para gerar os modelos, executar a comparação, calcular custos, criar o gráfico SVG, medir a carga aberta, verificar a qualidade e executar o portão. Os resultados e logs ficam em uma nova pasta `FINAL/resultados/reproducao_*`. Consulte `execucao.json` e o arquivo `portao.json` da subpasta de carga.

| Saída | Interpretação |
|---|---|
| 0 | Sequência concluída e portão aprovado |
| 1 | Sequência concluída e portão reprovado. Verificar os critérios violados |
| 2 | Falha técnica detectada. Consultar os logs antes de aceitar a execução |

As medições principais do relatório usaram ONNX Runtime 1.29.0. Para reproduzir esse ambiente, instale `requirements-lock.txt` da raiz em outro ambiente virtual limpo e execute o mesmo comando. A única diferença registrada entre as listas de dependências é o ONNX Runtime, atualizado para 1.32.0 em `FINAL/requirements-final.txt`. Na reprodução com 1.29.0, o portão reprovou e o executor detectou erros nativos no teste de carga (saída 2). Com 1.32.0, o portão também reprovou, sem erros técnicos detectados (saída 1). Os tempos e vereditos podem variar com o ambiente.

### Como interpretar as medições

- Carga fechada: dois clientes, oito rodadas balanceadas, 40 requisições de aquecimento e 400 medidas por configuração e rodada. Entre M1 e Final, o p95 caiu 78,468% e a vazão aumentou por um fator de 4,736. Os intervalos aproximados de 95% foram obtidos com 10.000 reamostragens de rodadas pareadas.
- Carga aberta: chegadas de Poisson, sementes de 42 a 46, 16 trabalhadores, 1 s de aquecimento e 10 s de medição por rodada. Os 812,32 req/s correspondem ao teste isolado de uma réplica a 800 req/s. O gerador emitiu alertas de atraso nas cinco rodadas desse cenário e em nenhuma das cinco no pico agregado. O gerador e os servidores compartilharam o M2.
- Qualidade: 4.000 chamados sintéticos de verificação (semente 43), bootstrap pareado com 2.000 reamostragens (semente 42). Macro-F1 de 0,913835 em FP32 e 0,914840 no lote dinâmico, que formou 2.000 pares. IC de 95% da queda de −0,2079 a −0,0243 p.p. O artefato ocupa 23,6394 MB.
- Custo projetado: duas instâncias de 2 vCPU e 4 GB a US$ 0,096/h por 730 h custam US$ 140,16/mês. A projeção exclui serviços adicionais. A validação na infraestrutura de destino continua pendente.
- O portão aplica os limites contratuais e exige, como critério interno, p95 de até 4 ms em pelo menos 4 de 5 rodadas no pico. A comparação relativa de 10% exige um JSON aprovado anterior, fornecido a `portao_final.py` com `--referencia`. Essa comparação não foi aplicada à execução inicial.

### Evidências em FINAL/resultados/

| Pasta | Conteúdo |
|---|---|
| `comparacao_20261219_153949` | Comparação oficial M1–Final, amostras, medianas, ganhos, custos e gráfico |
| `comparacao_20261219_152037` | Primeira tentativa, com falha nativa após a impressão dos resultados |
| `carga_20261219_160729` | Carga aberta, ambiente, resultados por rodada e portão. Houve erros nativos em processos filhos |
| `qualidade_away_6by` | Predições, intervalos e comparação entre versões |
| `timeout_20261219_162156` | Teste complementar com 1.29.0, 5 de 40 processos com encerramento anormal |
| `timeout_20261219_163640` | Teste complementar com 1.32.0, 0 de 40 processos com encerramento anormal |
| `reproducao_ilqulb15` | Reprodução com 1.29.0 em 261,8 s |
| `reproducao_i1_bk642` | Reprodução com 1.32.0 em 263,1 s |

### Experimentos complementares

Os ensaios de timeout e a comparação direta de versões são separados do comando principal. Em uma cópia de teste, com o ambiente original ativado e um segundo ambiente com 1.32.0, indique o caminho absoluto do segundo interpretador. A preparação abaixo grava arquivos também na raiz e em T2.

```bash
PY_ALT="/caminho/do/ambiente-alternativo/bin/python"
python baseline.py
python T2/preparar_variantes.py
python FINAL/comparar_timeout.py
"$PY_ALT" FINAL/comparar_timeout.py
python FINAL/qualidade_final.py "$PY_ALT"
```

O teste de timeout compara 0,50 e 0,25 ms no pico e sinaliza falhas dos processos filhos. O teste de qualidade compara as classes previstas pelo mesmo artefato, chamado a chamado. As versões coincidiram nas 4.000 predições em cada regime de lote avaliado.
