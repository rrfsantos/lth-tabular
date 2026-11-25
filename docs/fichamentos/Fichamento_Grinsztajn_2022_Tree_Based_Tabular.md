---
title: "Fichamento: Why do tree-based models still outperform deep learning on typical tabular data?"
subtitle: "Grinsztajn, Oyallon e Varoquaux (NeurIPS 2022, Datasets and Benchmarks)"
date: "18/11/2026"
---

# 1. Referência bibliográfica

GRINSZTAJN, Léo; OYALLON, Edouard; VAROQUAUX, Gaël. **Why do tree-based models still outperform deep learning on typical tabular data?** In: *Advances in Neural Information Processing Systems 35* (NeurIPS 2022), Datasets and Benchmarks Track, 2022. arXiv:2207.08815.

Instituições: Soda, Inria Saclay; MLIA, Sorbonne Université.

# 2. Tema e problema de pesquisa

## 2.1 Tema central

Comparação sistemática entre redes neurais e modelos baseados em árvores (XGBoost, Random Forest, Gradient Boosting) em dados tabulares, e investigação dos vieses indutivos que explicam a diferença.

## 2.2 Problema

O aprendizado profundo transformou imagens, texto e áudio, mas em dados tabulares os conjuntos de árvores continuam sendo a ferramenta preferida de praticantes e competições. As publicações de arquiteturas tabulares chegam a conclusões diferentes porque cada uma usa conjuntos, pré-processamento e orçamento de ajuste próprios. Os autores querem responder duas perguntas com um protocolo único: as árvores ainda vencem quando todos os modelos recebem o mesmo tratamento? E, se vencem, por quê?

# 3. Objetivos

## 3.1 Objetivo geral

Estabelecer um benchmark padronizado de dados tabulares "típicos" e usá-lo para medir e explicar a distância entre redes neurais e árvores.

## 3.2 Objetivos específicos

- Definir critérios explícitos para escolher conjuntos de dados tabulares e montar um conjunto padrão de 45 tarefas.
- Propor um procedimento de comparação que inclua o custo e a variância do ajuste de hiperparâmetros.
- Comparar MLP, ResNet, FT-Transformer e SAINT com Random Forest, Gradient Boosting Trees e XGBoost.
- Testar três hipóteses sobre os vieses indutivos: suavidade da função aprendida, robustez a atributos não informativos e invariância a rotações.
- Publicar o benchmark e os resultados brutos de todas as buscas (cerca de 20.000 horas de computação).

# 4. Metodologia

## 4.1 Critérios de seleção dos conjuntos (Seção 3.1)

| Critério | Regra |
| --- | --- |
| Heterogêneo | Colunas com significados distintos (exclui imagens e sinais) |
| Não de alta dimensão | d/n abaixo de 1/10 e d abaixo de 500 |
| Não pequeno demais | Pelo menos 4 atributos e 3.000 exemplos |
| Documentados | Exclui conjuntos com pouca informação disponível |
| Dados IID | Exclui fluxos e séries temporais |
| Dados reais | Exclui dados artificiais, mas mantém alguns simulados de importância prática (como Higgs) |
| Não fácil demais | Exclui o conjunto se um modelo simples (uma árvore ou uma regressão) fica a menos de 5% de uma ResNet e de um HistGradientBoosting padrão |
| Não determinístico | Exclui alvos que são função determinística dos dados (por exemplo, jogos como pôquer e xadrez) |

## 4.2 Remoção de questões laterais (Seção 3.2)

- **Treino de tamanho médio:** o conjunto de treino é truncado em 10.000 exemplos. O regime de 50.000 aparece no Apêndice A.2.
- **Sem dados faltantes:** colunas com muitos faltantes e depois linhas com algum faltante são removidas.
- **Classes balanceadas:** em classificação, ficam as duas classes mais numerosas, com metade dos exemplos em cada uma.
- **Cardinalidade:** atributos categóricos com mais de 20 categorias e numéricos com menos de 10 valores distintos são removidos.

## 4.3 Partições e pré-processamento (Seção 3.5 e Apêndice A.3)

- 70% para treino (ou o que corresponder ao teto de 10.000); dos 30% restantes, 30% para validação e 70% para teste, cada um truncado em 50.000 "for speed".
- A validação serve só para escolher hiperparâmetros na busca. A parada antecipada usa **outra** validação, separada de dentro do treino.
- Para as redes, os atributos são gaussianizados com o `QuantileTransformer` do scikit-learn.
- O número de *folds* de avaliação varia com o tamanho do teste (1 fold acima de 6.000 exemplos; até 5 abaixo de 1.000).

## 4.4 Procedimento de comparação (Seção 3.3)

- Busca aleatória de cerca de 400 iterações por conjunto e modelo, sempre começando pelos hiperparâmetros padrão.
- Para cada orçamento n de iterações, escolhe-se o melhor modelo na validação e mede-se no teste. A ordem da busca é embaralhada 15 vezes, o que dá uma estimativa do tipo *bootstrap* do desempenho esperado com aquele orçamento.
- Os escores são normalizados por conjunto antes da média (Seção 3.4): o melhor modelo vira 1 e o quantil de 10% do erro de teste (em classificação) vira 0, para que modelos muito ruins não distorçam a escala.

## 4.5 Experimentos sobre vieses indutivos (Seção 5)

- **Suavidade (5.2):** suaviza-se o alvo do treino com um núcleo gaussiano de comprimento crescente e mede-se quanto cada modelo perde.
- **Atributos não informativos (5.3):** (a) removem-se atributos em ordem crescente de importância (Random Forest); (b) acrescentam-se atributos "sampled from standard Gaussians uncorrelated with the target and with other features".
- **Rotação (5.4):** aplica-se uma rotação aleatória aos atributos de treino e teste e compara-se o desempenho antes e depois.

# 5. Resultados

## 5.1 Benchmark (Seção 4.2)

- No regime de tamanho médio (cerca de 10.000 exemplos), as árvores ficam à frente em **todos os orçamentos de busca**, com ou sem atributos categóricos.
- A distância continua grande mesmo depois de muitas iterações, e isso sem contar que cada iteração das árvores custa bem menos tempo.
- Os atributos categóricos não são a principal fraqueza das redes: só com atributos numéricos a distância é menor, mas a maior parte dela continua.
- No regime de 50.000 exemplos (Apêndice A.2.2), aumentar o treino parece reduzir a distância "in some cases", mas poucos conjuntos cumprem os critérios e os autores deixam um estudo rigoroso para trabalhos futuros.

## 5.2 Achado 1: as redes tendem a soluções suaves demais

Suavizar o alvo prejudica muito as árvores e pouco as redes. Logo, os alvos dos conjuntos não são suaves, e as redes têm dificuldade com funções irregulares, em linha com o viés espectral descrito por Rahaman et al. (2019).

## 5.3 Achado 2: atributos não informativos prejudicam mais as MLPs

- Um GBT perde pouco quando metade dos atributos menos importantes é removida, e um GBT treinado só nesses atributos removidos vai mal: a maioria deles não é informativa, e não apenas redundante.
- Remover atributos não informativos **diminui** a distância entre MLP/ResNet e os demais modelos; acrescentar atributos gaussianos **aumenta** a distância.
- Os autores concluem que as MLPs "are less robust to uninformative features" e que isso explica parte do resultado do benchmark.

## 5.4 Achado 3: os dados não são invariantes a rotações

- Ng (2004) mostra que um procedimento invariante a rotações tem complexidade de amostra, no pior caso, que cresce pelo menos linearmente com o número de atributos irrelevantes.
- Depois de uma rotação aleatória, só a ResNet mantém o desempenho, e a ordem se inverte: as redes passam à frente das árvores.
- Conclusão: a base original dos dados, em que cada coluna tem um significado próprio, carrega informação, e um modelo que mistura atributos (como a MLP, cuja primeira camada é uma combinação linear densa) perde essa informação.

# 6. Contribuições

- Um benchmark de 45 conjuntos com critérios explícitos, disponível no OpenML, e os resultados brutos das buscas, para que novos métodos possam ser comparados sem refazer tudo.
- Um procedimento que trata o ajuste de hiperparâmetros como parte da comparação e mostra o desempenho em função do orçamento.
- Três desafios concretos para quem projeta redes tabulares: ser robusto a atributos não informativos, preservar a orientação dos dados e aprender funções irregulares com facilidade.

# 7. Limitações

## 7.1 Declaradas pelos autores (Seção 6)

- Só tarefas de tamanho médio e grande; conjuntos pequenos e muito grandes ficam para trabalhos futuros.
- Só classificação binária e regressão; classificação multiclasse fica de fora.
- Só acurácia e R²; métricas probabilísticas não são estudadas.
- Dados faltantes e categorias de alta cardinalidade são removidos, e não estudados.

## 7.2 Não declaradas (análise crítica)

- Binarizar e balancear as classes muda a tarefa original; os resultados valem para essa versão processada.
- Os critérios "não fácil demais" e "não de alta dimensão" excluem justamente casos em que as redes poderiam se sair melhor ou pior; o benchmark representa um recorte do que é "típico".
- O experimento de atributos acrescentados usa ruído gaussiano independente, que é o caso mais limpo; atributos não informativos reais podem ser correlacionados entre si ou com o alvo.

# 8. Citações-chave

> "Results show that tree-based models remain state-of-the-art on medium-sized data (∼10K samples) even without accounting for their superior speed." (Resumo)

> "This shows that MLPs are less robust to uninformative features, and, given the frequency of such features in tabular datasets, partly explain the results from Sec. 4.2." (Seção 5.3)

> "The validation and test sets are truncated to 50,000 samples for speed. Note that the validation set is only used to select the best performing hyperparameter combination during the random search, and is distinct from the validation set used for early stopping (which is part of the train set)." (Apêndice A.3)

# 9. Apreciação crítica

- O mérito principal é metodológico: o artigo troca comparações feitas com protocolos diferentes por um protocolo único, com o ajuste de hiperparâmetros dentro da comparação. Isso explica por que o benchmark virou referência.
- Os três achados são diagnósticos, não soluções. O de atributos não informativos é o mais acionável, porque aponta um mecanismo (a primeira camada densa mistura todos os atributos) que pode ser atacado mudando a conectividade da rede.
- Há uma tensão com trabalhos que relatam redes tabulares acima das árvores (como Bluteau et al., 2022). Em boa parte, ela se explica por protocolo: escolha dos conjuntos, pré-processamento e orçamento de ajuste.

# 10. Uso no projeto LTH tabular

## 10.1 O que adotamos

| Elemento | No artigo | No nosso projeto |
| --- | --- | --- |
| Conjuntos | 45 conjuntos padronizados no OpenML | 5 conjuntos numéricos de classificação do benchmark: electricity, MagicTelescope, house_16H, MiniBooNE e Bioresponse |
| Tamanho do treino | Truncado em 10.000 (Seção 3.2) | Truncado em 10.000 |
| Partição | 70/30, e os 30% divididos em 30/70; validação e teste truncados em 50.000 (A.3) | Mesma regra |
| Pré-processamento | `QuantileTransformer` para normal (Seção 3.5) | Mesmo, ajustado só no treino |
| Atributos de ruído | Gaussianas padrão independentes do alvo (Fig. 4b) | Mesma construção, com +50% e +100% dos atributos originais |
| Comparação com árvores | XGBoost, RF e GBT com cerca de 400 iterações de busca | XGBoost e RF com 20 configurações cada, como análise descritiva |

## 10.2 Onde divergimos (e precisamos declarar)

- **Uma validação para tudo.** O artigo separa a validação da busca da validação da parada antecipada. Nós usamos a mesma validação para escolher a taxa de aprendizado, o ponto de parada e a rodada do bilhete.
- **Orçamento de busca menor.** Vinte configurações por árvore, contra cerca de 400. Por isso a comparação com as árvores é só descritiva, e tende a favorecer as redes.
- **Bioresponse fora do critério.** Com 419 atributos e cerca de 3.400 exemplos, d/n fica em torno de 0,12, acima do limite de 1/10. Ele entra de propósito, como caso de alta dimensionalidade relativa, e foi justamente onde a H4 foi contrária.

## 10.3 Como o artigo motiva a H4

A Seção 5.3 mostra que atributos não informativos prejudicam as MLPs e a Seção 5.4 liga isso ao fato de a primeira camada misturar todos os atributos. A pergunta que fica, e que o artigo não faz, é se uma MLP **esparsa**, com parte das conexões de entrada removida, é menos afetada. A H4 testa isso com o bilhete: o resultado foi positivo em quatro dos cinco conjuntos nas podas fortes, mas o nosso contraste exploratório com a máscara aleatória não mostra vantagem consistente das conexões escolhidas pela poda, sem demonstrar que o ganho venha da esparsidade.

## 10.4 Resultado de posicionamento

Sem ruído, o bilhete escolhido pela validação ficou acima da melhor árvore em MagicTelescope (+0,007) e MiniBooNE (+0,001), não diferiu de forma conclusiva em house_16H e ficou abaixo em electricity (−0,048) e Bioresponse (−0,009). Com o orçamento reduzido das árvores, isso não contraria o benchmark: o bilhete só supera as árvores onde a MLP densa já tinha desempenho próximo do delas.

# 11. Parágrafo para o artigo

Grinsztajn et al. (2022) padronizaram um benchmark de 45 conjuntos tabulares e mostraram que, no regime de cerca de 10.000 exemplos de treino, os modelos baseados em árvores superam as redes neurais em qualquer orçamento de busca de hiperparâmetros. Entre as explicações investigadas, a mais diretamente ligada a este trabalho é a baixa robustez das MLPs a atributos não informativos: acrescentar colunas gaussianas independentes do alvo aumenta a distância entre as MLPs e as árvores. Os autores relacionam esse efeito à invariância a rotações da primeira camada densa, que combina todos os atributos. Seguimos a regra de partição, a truncagem do treino, o pré-processamento e a construção dos atributos de ruído desse benchmark, e investigamos se a conectividade esparsa obtida pela poda torna a MLP menos sensível a esses atributos.
