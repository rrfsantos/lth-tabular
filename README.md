# lth-tabular

Projeto final de Deep Learning: a hipótese do bilhete de loteria (Frankle e Carbin, 2019) em MLPs para dados
tabulares, nos conjuntos do benchmark de Grinsztajn et al. (2022). Entrega: 15/12/2026.

A matriz definitiva (v4.2) rodou de 12 a 15/11/2026 e o teste foi calculado uma única vez, em 15/11, depois de
congeladas as escolhas. Metodologia, resultados e discussão estão em
[`docs/resultados/metodologia_e_resultados.md`](docs/resultados/metodologia_e_resultados.md).

## Hipóteses

Reorganizadas em 11/11/2026, antes da matriz ([decisão](docs/decisoes/2026-11-11_reorganizacao_hipoteses.md)).
A numeração segue a proposta original.

| | Hipótese | Tipo |
|---|---|---|
| H1 | O bilhete (poda iterativa com volta a θ₀) supera três controles com o mesmo número de pesos: mesma máscara com pesos reinicializados, máscara aleatória com θ₀ e MLP densa estreita | Confirmatória |
| H4 | Com atributos gaussianos de ruído (+50% e +100%), o bilhete perde menos acurácia que a MLP densa sem poda | Confirmatória (principal) |
| — | Distância até as árvores (XGBoost e Random Forest), antes H2 | Descritiva |
| H5 | Métodos de poda baratos (one-shot, SNIP) | Fora do escopo; código mantido |

A antiga H3 (densa estreita) virou o terceiro controle da H1.

**Resultado em uma linha:** a H1 foi apoiada em 4 das 25 combinações de conjunto e rodada (MagicTelescope nas
rodadas 10, 15 e 21; house_16H na 21); a H4 foi apoiada nas podas fortes de quatro conjuntos e foi contrária no
Bioresponse; a robustez vem da conectividade esparsa, não da estrutura escolhida pela poda.

## Matriz definitiva (v4.2)

- **Conjuntos:** electricity, MagicTelescope, house_16H, MiniBooNE e Bioresponse (OpenML, versão processada do benchmark).
- **Sementes:** 0 a 4. **Ruído:** 0, +50% e +100% de atributos.
- **Rede:** MLP 512–256–128, Adam, lote 512, 50.000 iterações, taxa de aprendizado 3×10⁻⁴ nos cinco conjuntos.
- **Poda:** 25 rodadas, 20% por camada oculta (10% na saída); rodadas fixas 5, 10, 15, 21 e 25.
- **Volume:** 3.105 treinos de redes e 150 buscas de árvores (≈ 76 h numa RTX 4060 Laptop, WSL); 75 avaliações de
  teste, 1.800 pontos.
- **Experimentos:** `matriz_v4_2_<conjunto>`, com o sufixo `_ruido050` ou `_ruido100` nos níveis com ruído.

## Estrutura

```
src/lth/            biblioteca
  data.py           carga dos conjuntos e divisão do protocolo do benchmark
  models.py         MLP com inicialização Glorot gaussiana
  masks.py          máscaras: criar, aplicar, podar por magnitude, sortear, salvar
  train.py          treino com máscara, early stopping pela validação e registro de custo
  pruning/          poda iterativa (imp.py), controles, máscara aleatória; one-shot e SNIP (H5)
  baselines.py      XGBoost, Random Forest e MLP densa estreita
  selecao.py        escolha da taxa de aprendizado por conjunto
  ruido.py          níveis de ruído e tabelas da H4
  registro.py       assinaturas de configuração e de código, hashes e bloqueio da retomada
  avaliacao.py      congelamento do plano e avaliação final no teste
  aggregate.py      contrastes confirmatórios (H1, H4), leituras e análises descritivas
  metrics.py        métricas, inclusive as de sobrevivência por atributo
notebooks/          01 a 08 (abaixo), executados e versionados com as saídas
scripts/
  rodar_matriz.py   executor da matriz definitiva (mesmos módulos dos notebooks)
  manutencao/       scripts pontuais já aplicados (correções, inclusão de conjuntos, registro de notas)
tests/              pytest da biblioteca (dados, máscaras, treino, controles, ruído, avaliação, agregação)
docs/
  decisoes/         decisões de protocolo e desvios, com data
  resultados/       metodologia_e_resultados.md e figuras
paper/              main.tex, referencias.bib e figuras (paper/figuras/matriz_*.pdf)
results/            resultados versionados (JSON); checkpoints ficam fora do git
```

Legado, sem uso na matriz: `scripts/run.py`, `scripts/aggregate.py`, `scripts/plots.py` e `configs/exemplo.yaml`
(o plano inicial de uma configuração YAML por experimento foi substituído pelo executor e pelos notebooks).

## Notebooks

| Notebook | O que faz |
|---|---|
| 01_dados | Download do OpenML, divisão do protocolo, conferência dos conjuntos |
| 02_treino_e_poda | Treino, seleção da taxa de aprendizado e poda iterativa, com rastreabilidade |
| 03_controles | Reinicialização e máscara aleatória nas rodadas fixas |
| 04_linhas_de_base | Árvores (20 configurações cada) e MLP densa estreita |
| 05_ruido | Mesmos treinos com +50% e +100% de ruído; tabelas da H4 em Pm fixo |
| 06_agregacao | Contrastes confirmatórios com IC 95%, densa degenerada, leituras da H1 e da H4 |
| 07_verificacao_teto | Verificação do teto de iterações com 100.000 iterações |
| 08_figuras | Figuras da matriz (H1, H4 e árvores) |

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                           # testes que precisam de internet: pytest -m rede
```

## Como reproduzir

Na raiz do repositório, com a GPU:

```bash
python scripts/rodar_matriz.py --status          # o que já está feito, sem treinar
python scripts/rodar_matriz.py --fase treino     # treina o que falta (retoma se cair)
python scripts/rodar_matriz.py --fase teste      # congela o plano e calcula o teste
```

Depois, rodar `notebooks/06_agregacao.ipynb` (contrastes e leituras) e `notebooks/08_figuras.ipynb` (figuras).
Conferência do teste: `ls results/matriz_v4_2_*/teste/s*/avaliacao.json | wc -l` deve dar 75.

Travas do executor: o código de `src/` precisa estar commitado; a GPU fica registrada em
`results/matriz_hardware.json` e outra GPU é recusada; mudar configuração ou código bloqueia a retomada. As redes
só se repetem bit a bit na mesma GPU (RTX 4060 Laptop, PyTorch 2.5.0, CUDA 12.4).

| Item | Onde está |
|---|---|
| Registro da execução | `results/matriz_log.txt`, `results/matriz_hardware.json` |
| Plano congelado | `results/matriz_v4_2_*/congelamento.json` (15/11/2026, 15h25) |
| Resultados de teste | `results/matriz_v4_2_*/teste/s0` a `s4/avaliacao.json` (commit 12276a3) |
| Contrastes e leituras | notebook 06 e `src/lth/aggregate.py` (commits 465bf9c e 8ac2e76) |
| Figuras | notebook 08 e `paper/figuras/matriz_*` (commit 7a1b01b) |

## Regras do protocolo

- Todas as escolhas (taxa de aprendizado, rodada do bilhete, hiperparâmetros das árvores) usam só a validação.
- O teste é calculado uma única vez, depois do congelamento do plano, com conferência de hash dos pesos.
- Sementes fixas em toda configuração; a partição dos dados é a mesma para todos os métodos e sementes.
- Toda mudança de protocolo vira uma nota datada em `docs/decisoes/`, registrada antes do resultado que ela afeta.
- `pytest` passa antes de cada commit em `src/`.

## Referências

- Frankle, J.; Carbin, M. The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks. ICLR, 2019.
- Grinsztajn, L.; Oyallon, E.; Varoquaux, G. Why do tree-based models still outperform deep learning on typical
  tabular data? NeurIPS Datasets and Benchmarks, 2022.
- Liu, Z.; Sun, M.; Zhou, T.; Huang, G.; Darrell, T. Rethinking the Value of Network Pruning. ICLR, 2019.
