# lth-tabular

Projeto final de Deep Learning: a hipótese do bilhete de loteria (Frankle e Carbin, 2019) em MLPs para dados
tabulares, nos conjuntos do benchmark de Grinsztajn et al. (2022). Entrega: 20/12/2026.

A matriz definitiva (v4.2) rodou de 12 a 15/11/2026 e o teste foi calculado uma única vez, em 15/11, depois de
congeladas as escolhas. Metodologia, resultados e discussão estão em
[`docs/resultados/metodologia_e_resultados.md`](docs/resultados/metodologia_e_resultados.md).

De 18 a 22/11 a matriz foi repetida inteira medindo energia e emissões com o CodeCarbon (exigência do enunciado),
já com as colunas de ruído sorteadas com a semente de inicialização (sugestão do orientador, 19/11). Essa repetição
é a análise principal da H4; a matriz com ruído fixo fica como análise de sensibilidade. Resumos:
[`docs/resultados/contrastes_v4_2.md`](docs/resultados/contrastes_v4_2.md) (H1, H4, árvores e sensibilidade) e
[`docs/resultados/energia_v4_2.md`](docs/resultados/energia_v4_2.md) (energia e CO2eq).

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
Bioresponse. Na comparação exploratória com a máscara aleatória (ruído por semente, 50 combinações não independentes,
contagem descritiva), a evidência foi favorável à estrutura da poda em 4, contrária em 14, inconclusiva em 26 e não
avaliável em 6; isso não demonstra equivalência nem que a robustez decorra da conectividade esparsa
([nota](docs/decisoes/2026-11-25_limites_interpretativos_robustez.md)). Entre o ruído fixo e o ruído sorteado por
semente, 3 de 50 pontos da H4 mudam de categoria do IC (e em outros 4, na rodada 5, a média troca de sinal com IC incluindo zero). A poda não reduz a energia do treino (≈ 1 Wh por treino em qualquer rodada).

## Matriz definitiva (v4.2)

- **Conjuntos:** electricity, MagicTelescope, house_16H, MiniBooNE e Bioresponse (OpenML, versão processada do benchmark).
- **Sementes:** 0 a 4. **Ruído:** 0, +50% e +100% de atributos.
- **Rede:** MLP 512–256–128, Adam, lote 512, 50.000 iterações, taxa de aprendizado 3×10⁻⁴ nos cinco conjuntos.
- **Poda:** 25 rodadas, 20% por camada oculta (10% na saída); rodadas fixas 5, 10, 15, 21 e 25.
- **Volume:** 3.105 treinos de redes e 150 buscas de árvores (≈ 76 h numa RTX 4060 Laptop, WSL); 75 avaliações de
  teste, 1.800 pontos.
- **Experimentos:** `matriz_v4_2_<conjunto>`, com o sufixo `_ruido050` ou `_ruido100` nos níveis com ruído.

## Repetição com energia e diagnóstico da taxa

- **Repetição com energia (`energia_v4_2_<conjunto>`, 18 a 22/11):** os mesmos 3.105 treinos e 150 buscas de árvores,
  com o mesmo código, medidos com o CodeCarbon (OfflineEmissionsTracker, fator do Brasil). Nos níveis com ruído das
  sementes 1 a 4, as colunas de ruído são sorteadas com a semente de inicialização
  ([decisão](docs/decisoes/2026-11-19_ruido_por_semente.md)); a semente 0 e o nível sem ruído repetem a
  configuração da matriz: a acurácia de validação coincidiu nos 1.435 treinos de redes comparados
  (`results/energia/reproducao_acc_val.csv`) e a de teste, nos 840 pontos comparáveis. Pesos, máscaras e outros estados
  internos não foram comparados ([universos e exclusões](docs/resultados/energia_v4_2.md#comparação-com-a-matriz)). Total: 3,09 kWh e 0,304 kg CO2eq em ≈ 79 h. Só a GPU é medida (NVML);
  CPU e RAM são estimadas pelo CodeCarbon.
- **Diagnóstico da taxa de aprendizado com Optuna (24/11):** busca TPE de 10⁻⁵ a 10⁻² com o treino e o critério da
  seleção, para conferir se a grade (3×10⁻⁴, 10⁻³, 3×10⁻³) deixou de fora uma taxa claramente melhor. Não altera
  H1 nem H4 ([decisão](docs/decisoes/2026-11-23_diagnostico_optuna.md)); resultado em `results/optuna_taxa/resumo.csv`.
  **Resultado:** pelo critério operacional (ganho ≤ 0,005 na validação), 3×10⁻⁴ se confirma em 4 dos 5 conjuntos. No
  Bioresponse, 1,4×10⁻⁴ ficou 0,011 acima nas duas sementes da busca. Na réplica posterior com as sementes 0 a 4, o ganho
  médio foi de +0,0065, acima do limiar, mas o IC 95% [−0,0129; +0,0207] inclui zero: não há evidência conclusiva de
  superioridade ([réplica](docs/resultados/replica_taxa_bioresponse.md)). A taxa segue congelada e o resultado vai como
  limitação. As 60 tentativas (120 treinos) gastaram 116 Wh; a réplica (10 treinos), 10 Wh.

## Estrutura

```
src/lth/            biblioteca
  data.py           carga dos conjuntos e divisão do protocolo do benchmark
  models.py         MLP com inicialização Glorot gaussiana
  masks.py          máscaras: criar, aplicar, podar por magnitude, sortear, salvar
  train.py          treino com máscara, melhor checkpoint de validação e registro de custo
  pruning/          poda iterativa (imp.py), controles, máscara aleatória; one-shot e SNIP (H5)
  baselines.py      XGBoost, Random Forest e MLP densa estreita
  selecao.py        escolha da taxa de aprendizado por conjunto
  diagnostico_taxa.py  regra de decisão do diagnóstico da taxa com Optuna
  ruido.py          níveis de ruído e tabelas da H4
  registro.py       assinaturas de configuração e de código, hashes e bloqueio da retomada
  avaliacao.py      congelamento do plano e avaliação final no teste
  aggregate.py      contrastes confirmatórios (H1, H4), leituras e análises descritivas
  metrics.py        métricas, inclusive as de sobrevivência por atributo
notebooks/          01 a 08 (abaixo), executados e versionados com as saídas
scripts/
  rodar_matriz.py   executor da matriz definitiva (mesmos módulos dos notebooks)
  medir_energia.py  repete a matriz medindo energia e CO2eq com o CodeCarbon (ruído por semente)
  diagnostico_optuna.py  diagnóstico da taxa de aprendizado com Optuna
  manutencao/       scripts pontuais já aplicados (correções, inclusão de conjuntos, registro de notas)
tests/              pytest da biblioteca (dados, máscaras, treino, controles, ruído, avaliação, agregação)
docs/
  decisoes/         decisões de protocolo e desvios, com data
  resultados/       metodologia_e_resultados.md, contrastes_v4_2.md, energia_v4_2.md e figuras
  fichamentos/      fichamentos das cinco referências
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
| 06_agregacao | Contrastes confirmatórios com IC 95%, densa degenerada, leituras da H1 e da H4; no fim, a agregação da repetição com energia e a sensibilidade com o ruído fixo |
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

Repetição com energia e diagnóstico da taxa (mesmas travas; um processo de cada vez, porque o CodeCarbon mede a
máquina inteira):

```bash
python scripts/medir_energia.py --status         # o que já foi medido
python scripts/medir_energia.py                  # treina e mede o que falta (retoma se cair)
python scripts/medir_energia.py --teste          # teste da repetição, depois de todos os treinos
python scripts/medir_energia.py --resumo         # tabelas de energia e conferência da reprodução
python scripts/diagnostico_optuna.py             # diagnóstico da taxa (≈ 3 h)
python scripts/diagnostico_optuna.py --resumo    # veredito por conjunto
```

A agregação da repetição (H1, H4 e sensibilidade com o ruído fixo) está nas últimas células do notebook 06 e grava
os CSVs em `results/agregacao_energia_v4_2/`.

Travas do executor: o código de `src/` precisa estar commitado; a GPU fica registrada em
`results/matriz_hardware.json` e outra GPU é recusada; mudar configuração ou código bloqueia a retomada. A matriz
foi gerada na RTX 4060 Laptop (PyTorch 2.5.0, CUDA 12.4). Nesse equipamento, a acurácia de validação coincidiu nos 1.435
treinos comparados; não se afirma igualdade de pesos, de máscaras nem entre equipamentos.

| Item | Onde está |
|---|---|
| Registro da execução | `results/matriz_log.txt`, `results/matriz_hardware.json` |
| Plano congelado | `results/matriz_v4_2_*/congelamento.json` (15/11/2026, 15h25) |
| Resultados de teste | `results/matriz_v4_2_*/teste/s0` a `s4/avaliacao.json` (commit 12276a3) |
| Contrastes e leituras | notebook 06 e `src/lth/aggregate.py` (commits 465bf9c e 8ac2e76) |
| Figuras | notebook 08 e `paper/figuras/matriz_*` (commit 7a1b01b) |
| Repetição com energia | `results/energia_v4_2_*`, `results/energia/` e `results/energia_log.txt` (commit 5965f98) |
| Contrastes da repetição | `results/agregacao_energia_v4_2/` e `docs/resultados/contrastes_v4_2.md` (commit 3e7913f) |
| Diagnóstico da taxa | `results/optuna_taxa/` |

**Versão do PyTorch e checkpoints.** A matriz foi gerada com PyTorch 2.5.0 (CUDA 12.4), registrado em `results/matriz_hardware.json`. Essa versão está entre as afetadas pela [CVE-2025-32434](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6), que permite executar código ao carregar um arquivo `.pt` malicioso mesmo com `weights_only=True`. O projeto só carrega os checkpoints que ele mesmo gravou, conferidos por SHA-256; não carregue `.pt` de terceiros com essa versão. Para outro uso, prefira PyTorch 2.6.0 ou mais recente, sabendo que trocar a versão pode mudar os valores numéricos em relação à matriz.

## Limitações de engenharia conhecidas

Levantadas na revisão de código de 08/12/2026. Nenhuma altera os resultados atuais; ficam para quem for rodar experimentos novos. Correções em `masks.py`, `train.py`, `baselines.py` ou `avaliacao.py` mudam as assinaturas e impedem a reverificação dos resultados gravados, por isso não foram feitas antes da entrega.

- **Árvores no teste:** o reajuste de uma árvore é avaliado no teste mesmo quando a acurácia de validação não confere; a divergência só fica registrada em `validacao_confere`. Nos 300 reajustes gravados, 1 divergiu (Random Forest, MiniBooNE, semente 1, sem ruído, 1 exemplo em 6.570), e nessa semente a melhor árvore foi o XGBoost.
- **Assinatura da avaliação:** não inclui a taxa nem a arquitetura; para reavaliar depois de mudar o treino, o JSON de avaliação antigo precisa sair da pasta (mover, não reaproveitar).
- **Retomada e escrita:** o executor considera um treino pronto pela presença dos JSONs, não dos checkpoints; `hashes.json` e os resumos não são gravados de forma atômica; a grade do Optuna não se completa se a carga for interrompida no meio.
- **Poda com empates:** `podar_por_magnitude` remove todos os pesos iguais ao limiar. Nos 1.950 treinos da poda gravados, o número de pesos restantes confere com a regra de arredondamento em todos, ou seja, não houve empate.
- **Energia:** a medição troca funções do executor em tempo de importação; numa retomada em que só falte a busca de árvores, o rótulo do experimento pode vir do trabalho anterior.
- **Agregação:** `leitura_h1` exige os três contrastes em cada grupo (desde 08/12); a fração da distância fechada até as árvores pode dar infinito se a MLP densa e a melhor árvore empatarem no teste (não ocorreu nos CSVs atuais).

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
- Bluteau, R.; Gras, R.; Innes, Z.; Paulin, M. Lottery Ticket Structured Node Pruning for Tabular Datasets. MAKE, 2022.
- Edelman, B. L.; Goel, S.; Kakade, S.; Malach, E.; Zhang, C. Pareto Frontiers in Deep Feature Learning: Data,
  Compute, Width, and Luck. NeurIPS, 2023.

## Licença

- **Código** (`src/`, `scripts/`, `tests/` e o código dos notebooks): licença MIT, no arquivo [`LICENSE`](LICENSE).
- **Textos, figuras e resultados** (`docs/`, `paper/`, `results/` e as saídas dos notebooks): Creative Commons
  Atribuição 4.0 Internacional ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt-br)).
- **Dados:** os conjuntos de dados não fazem parte do repositório. São baixados do OpenML e seguem as condições de
  uso de cada conjunto nessa plataforma.

Autores: Renata Santos, Mateus Rangel e Lucas Lenz (UNIRIO, 2026). A licença foi acrescentada em 09/12/2026, depois
da tag de entrega `entrega-2026-12-20`; o código e os resultados são os mesmos dessa tag.
