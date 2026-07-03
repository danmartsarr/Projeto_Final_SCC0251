# Remoção de linhas de pauta — CVC-MUSCIMA

Daniel Martins Arrais 
Nº USP 11819445 
SCC0251 Processamento de Imagens

Estudo comparativo de métodos clássicos de remoção das cinco linhas de pauta em
partituras manuscritas, com avaliação pixel a pixel contra o ground-truth da
base CVC-MUSCIMA.

## Conteúdo do envio

- `relatorio.pdf` — relatório final
- `staff_removal/` — código-fonte
- `figuras/` — figuras usadas no relatório (PNG).
- `saidas/metricas.csv` — métricas por imagem e método geradas pela avaliação.

## Dependências

Apenas `numpy`, `Pillow` e `matplotlib`

use um ambiente virtual para executar:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy Pillow matplotlib
```

## Convenção de tinta

. Internamente adota-se **tinta = 1, fundo = 0**. A máscara de
pauta  é derivada de `pauta = BW AND NOT NoStaff`, válido
porque `NoStaff esta contido em BW` .

## Execução

```bash
.venv/bin/python -m staff_removal.main
```

Roda a avaliação dos três métodos sobre a base e grava `saidas/metricas.csv` com a
tabela agregada ao final. Todos os parâmetros ficam em `config.py`.

## Estrutura dos módulos

- `config.py` — caminho da base, subconjunto, número de processos e semente.
- `imagem.py` — leitura/escrita de PNG, máscara de pauta e geometria por projeção.
- `operacoes.py` — morfologia, componentes conexos e pós-processamento (do zero).
- `metodos.py` — os três métodos de remoção e a interface `METODOS`.
- `avaliacao.py` — precisão, revocação, F-measure e preservação de símbolo.
- `figuras.py` — figuras do pipeline e de acurácia (matplotlib).
- `main.py` — roda a avaliação sobre a base e grava as métricas.

## Métodos comparados

- `morfologia` — abertura com elemento estruturante horizontal.
- `hough` — Transformada de Hough restrita a θ próximo a 90°.
- `stable_paths` — caminhos estáveis por programação dinâmica.

Todos passam pelo pós-processamento (fechamento + descarte de resíduos por área)
antes da avaliação por precisão, revocação, F-measure e preservação de símbolo.
