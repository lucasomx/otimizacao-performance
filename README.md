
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
