# lth-tabular

Projeto final de Inteligência Artificial: a hipótese do bilhete de loteria
(Frankle e Carbin, 2019) em redes MLP para dados tabulares, no benchmark de
Grinsztajn et al. (2022).

## Hipóteses

| | Hipótese |
|---|---|
| H1 | Bilhetes existem em MLPs tabulares também com poda por peso (replicação) |
| H2 | Bilhetes generalizam melhor e diminuem a distância para as árvores |
| H3 | Com o mesmo orçamento, uma MLP densa estreita empata em podas moderadas, mas não em fortes |
| H4 | A poda descarta as conexões de atributos irrelevantes (o mecanismo) |
| H5 | Métodos baratos chegam perto em podas moderadas (opcional) |

## Estrutura

```
configs/      um .yaml por experimento (conjunto, método, Pm, semente)
src/lth/      biblioteca: dados, modelos, máscaras, poda, linhas de base, treino, métricas
scripts/      run.py (uma configuração -> um JSON), aggregate.py, plots.py
notebooks/    colab.ipynb: roda os scripts no Colab salvando no Drive
tests/        testes que rodam antes de cada merge
results/      JSONs pequenos versionados (checkpoints ficam fora do git)
paper/        LaTeX do artigo
```

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Como rodar

```bash
python scripts/run.py configs/exemplo.yaml
python scripts/aggregate.py
python scripts/plots.py
```

Cada figura do artigo sai de um comando desta seção. Experimentos são definidos
por arquivos em `configs/`, nunca por código editado à mão.

## Regras do grupo

- Sementes fixas em toda configuração.
- Uma branch por funcionalidade, com revisão de um colega antes do merge.
- `pytest` passa antes de cada merge.
- Código congelado em 5/12.
