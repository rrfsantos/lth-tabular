---
title: "Fichamento: Pareto Frontiers in Deep Feature Learning: Data, Compute, Width, and Luck"
subtitle: "Edelman, Goel, Kakade, Malach e Zhang (NeurIPS 2023)"
date: "18/11/2026"
---

# 1. Referência bibliográfica

EDELMAN, Benjamin L.; GOEL, Surbhi; KAKADE, Sham; MALACH, Eran; ZHANG, Cyril. **Pareto Frontiers in Deep Feature Learning: Data, Compute, Width, and Luck.** In: *Advances in Neural Information Processing Systems 36* (NeurIPS 2023), 2023. arXiv:2309.03800.

Instituições: Harvard University; University of Pennsylvania; Hebrew University of Jerusalem; Microsoft Research NYC.

Observação sobre o título: a versão do arXiv (v2) se chama *Pareto Frontiers in Neural Feature Learning: Data, Compute, Width, and Luck*. A referência acima usa o título da versão publicada nos anais do NeurIPS (*Deep* em vez de *Neural*).

# 2. Tema e problema de pesquisa

## 2.1 Tema central

As trocas entre recursos no aprendizado de atributos por redes neurais: quantidade de dados, tempo de treino, largura da rede e "sorte" da inicialização.

## 2.2 Problema

Escolhas como largura, profundidade e taxa de aprendizado interagem de formas difíceis de prever, e o melhor algoritmo costuma ser encontrado por tentativa. Os autores perguntam se essa complexidade é inevitável. Para isso, estudam um problema sintético em que as trocas podem ser provadas: a **paridade esparsa offline**, em que o alvo é o produto de k entre n variáveis booleanas e há só m exemplos. O problema é difícil para qualquer método baseado em gradiente, e o limite inferior pode ser lido como uma fronteira: aprender exige ser "rico" (rede grande), "informado" (muitos dados), "paciente" (muitas iterações) ou "sortudo" (muitas tentativas aleatórias).

# 3. Objetivos

- Interpretar o limite inferior de consultas estatísticas (SQ) da paridade esparsa como uma fronteira entre dados, largura, tempo e sorte.
- Provar que inicialização esparsa e aumento de largura permitem mover-se ao longo dessa fronteira, trocando dados por largura.
- Verificar empiricamente essas trocas com treino padrão por SGD, em larga escala.
- Testar se as mesmas escolhas (largura e inicialização esparsa) melhoram MLPs em dados tabulares reais.

# 4. Metodologia

## 4.1 Teoria (Seção 3)

- MLP de 2 camadas com ReLU, em que cada neurônio da primeira camada recebe uma **inicialização s-esparsa**: s coordenadas sorteadas valem 1 e as demais 0. Os autores frisam que, depois da inicialização, todos os pesos podem se mover, e a esparsidade não se mantém no treino.
- Teoremas 4 e 5: com a largura e a esparsidade certas, existem neurônios "sortudos" cuja inicialização já está alinhada com parte das coordenadas relevantes. Quanto mais esparsa a inicialização, menos provável é sortear um desses neurônios, mas menos dados ele precisa para achar os atributos certos. Aumentar a largura compensa a menor probabilidade.

## 4.2 Experimentos sintéticos (Seção 4.1 e Apêndice C.1)

- Cerca de 200 mil treinos em GPU (600 horas de GPU no total, Apêndice C.4).
- Largura r de 10 a 10⁵ e tamanho de amostra m de 100 a 10⁶, com hiperparâmetros fixos (taxa 0,1, *weight decay* 0,01, lote 32, 10⁵ iterações).
- Comparação entre inicialização densa e esparsa.
- Apêndice C.2: experimento no estilo de Frankle e Carbin, que identifica os neurônios mais importantes de uma rede larga e esparsamente inicializada e treina só essa sub-rede a partir da inicialização.

## 4.3 Experimentos tabulares (Seção 4.2 e Apêndice C.3)

| Item | Valor |
| --- | --- |
| Conjuntos | As 16 tarefas de classificação numérica do benchmark de Grinsztajn et al. (2022), suíte 337 do OpenML (Tabela 1) |
| Pré-processamento | Padronização (média 0, desvio 1); os autores notam que Grinsztajn et al. usam transformação quantílica |
| Partição | 10% para teste; frações do restante, de 1 até 10⁻⁴, para treino; 100 repetições por configuração |
| Largura | 100 a 30.000 |
| Profundidade | 1 a 3 camadas ocultas |
| Inicialização | Densa ou s-esparsa com s ∈ {2, 4} |
| Treino | Taxa 10⁻³, lote 256, 100 épocas, *weight decay* 0 ou 0,01 |
| Comparador | Random Forest do scikit-learn, com busca pequena em profundidade, `max_features` e número de árvores |
| Métrica | Mediana do erro de teste em 100 execuções |

# 5. Resultados

## 5.1 Paridade esparsa

- **Fronteira de sucesso:** redes largas aprendem com conjuntos pequenos; largura compensa dados.
- **Largura só ajuda:** aumentar a rede melhora a probabilidade de sucesso, a eficiência de amostra e o número de passos até convergir. Os autores destacam que isso contraria limites de generalização baseados em convergência uniforme, que preveem o oposto.
- **Inicialização esparsa ajuda em todos os eixos** quando combinada com largura; s = 2 foi a melhor escolha.
- Aparecem *grokking* (convergência tardia quando m está no limite) e uma "dupla descida" em função do número de exemplos.
- No Apêndice C.2, a sub-rede dos neurônios mais importantes, treinada sozinha desde a inicialização, melhora rapidamente, ao contrário da maioria das sub-redes aleatórias do mesmo tamanho.

## 5.2 Dados tabulares

- **(2T)** Redes largas generalizam melhor em conjuntos tabulares pequenos; em alguns casos, mas não em todos, competem com árvores ajustadas.
- **(3T)** A inicialização esparsa "sometimes improves end-to-end performance", sobretudo quando o treino é reduzido em ordens de grandeza.
- Redes de 1 camada oculta perdem quase sempre para as mais profundas; s = 4 perde quase sempre para s = 2.

# 6. Contribuições

- Uma leitura do limite inferior da paridade esparsa como fronteira entre quatro recursos, com limites superiores que mostram como escolhas comuns (largura, inicialização, *weight decay*) se movem nela.
- Uma interpretação da largura como **busca paralela**: redes mais largas têm mais neurônios "bilhete premiado".
- Evidência empírica em larga escala, com SGD padrão, das trocas previstas pela teoria.
- Um indício preliminar de que inicialização esparsa e largura melhoram MLPs tabulares com poucos dados.

# 7. Limitações

## 7.1 Declaradas pelos autores

> "A key limitation is that our benchmarks on tabular data are only preliminary; it is a significant and perennial methodological challenge to devise fair and comprehensive comparisons between neural networks and tree-based learning paradigms." (Seção 5)

## 7.2 Não declaradas (análise crítica)

- **A esparsidade é só da inicialização da primeira camada.** Os pesos nulos podem crescer no treino. Isso é diferente de uma máscara fixa, como no bilhete de Frankle e Carbin ou numa sub-rede podada.
- **Os "bilhetes" são neurônios, não sub-redes de pesos.** A analogia com a LTH é de mecanismo (busca paralela), não de procedimento.
- **A métrica é eficiência de amostra**, isto é, erro em função do tamanho do treino. Robustez a atributos irrelevantes não é medida diretamente.
- **O comparador é só a Random Forest**, com busca pequena, e o pré-processamento difere do benchmark original.
- A ligação entre paridade esparsa e dados tabulares reais é uma analogia sustentada pelas três propriedades de Grinsztajn et al., não uma demonstração.

# 8. Citações-chave

> "Here, width plays the role of parallel search: it amplifies the probability of finding 'lottery ticket' neurons, which learn sparse features more sample-efficiently." (Resumo)

> "Note that after initialization, all of the network's weights are allowed to move, so sparsity is not necessarily preserved during training." (Seção 3.2.1)

> "Sparse axis-aligned initialization sometimes improves end-to-end performance. This effect is especially pronounced on datasets which are downsampled to be orders of magnitude smaller." (Seção 4.2, achado 3T)

# 9. Apreciação crítica

- O artigo é sobretudo teórico, e a parte tabular é declaradamente preliminar. O valor dela está em ligar formalmente os três desafios de Grinsztajn et al. (orientação dos dados, atributos não informativos, funções irregulares) a uma propriedade que as MLPs podem ganhar: conexões de entrada esparsas e alinhadas aos eixos.
- A leitura da largura como "comprar mais bilhetes" dá base teórica à metáfora da loteria de Frankle e Carbin, num problema em que ela pode ser provada.
- Os ganhos tabulares aparecem sobretudo com poucos dados; com o treino completo, o efeito é menor e inconsistente.

# 10. Uso no projeto LTH tabular

## 10.1 Por que o artigo entra nas referências

É o trabalho mais próximo da nossa H4 do ponto de vista do mecanismo. Os autores mostram que MLPs com conexões de entrada esparsas aprendem melhor nos dados do benchmark de Grinsztajn et al., e os cinco conjuntos que usamos (electricity, house_16H, MagicTelescope, MiniBooNE e Bioresponse) estão todos na Tabela 1 do artigo.

## 10.2 Resultado compatível, com cuidado

O nosso contraste exploratório não mostra vantagem consistente das conexões escolhidas pela poda (ruído fixo: IC de D(bilhete) − D(máscara aleatória) acima de zero em 2 de 44 combinações, incluindo zero em 26 e abaixo em 16; contagens descritivas). Isso não demonstra que a robustez venha da esparsidade. Edelman et al. chegam, por outro caminho, a uma conclusão compatível com um papel da esparsidade: a esparsidade das conexões de entrada, sorteada ao acaso, já ajuda.

A compatibilidade deve ser declarada com três ressalvas:

- Eles esparsificam só a **inicialização** da primeira camada, e os pesos se movem depois; nós usamos máscaras fixas em todas as camadas.
- Eles medem **eficiência de amostra**; nós medimos **perda de acurácia ao acrescentar ruído**.
- A parte tabular deles é preliminar, nas palavras dos próprios autores.

## 10.3 O que o artigo não cobre e nós cobrimos

- Atributos de ruído acrescentados de forma controlada (+50% e +100%), com o mesmo modelo nos três níveis.
- Controles que separam o papel da inicialização (reinicialização), da estrutura (máscara aleatória) e do número de parâmetros (densa estreita).
- Intervalos de confiança pareados entre sementes.

## 10.4 Uma pista para o Bioresponse

No Bioresponse (419 atributos, cerca de 2.400 exemplos de treino), a H4 foi contrária: o bilhete perdeu mais acurácia com ruído que a MLP densa. O artigo sugere uma leitura possível, a ser apresentada como hipótese: quando há muitos atributos, uma conectividade esparsa tem menor probabilidade de manter, por acaso, as conexões com os atributos informativos, e a poda por magnitude, feita com ruído presente, pode ter preservado conexões de ruído. Não testamos isso.

# 11. Parágrafo para o artigo

Edelman et al. (2023) estudaram a paridade esparsa, um problema sintético que compartilha as três dificuldades apontadas por Grinsztajn et al. (2022) para dados tabulares, e mostraram que redes mais largas e com inicialização esparsa na primeira camada aprendem com menos exemplos: a largura atua como busca paralela, aumentando a chance de existirem neurônios cuja inicialização já está alinhada aos atributos relevantes. Em experimentos preliminares nas 16 tarefas de classificação numérica desse benchmark, que incluem os cinco conjuntos usados aqui, a inicialização esparsa às vezes melhorou o desempenho, sobretudo com poucos dados. Esse resultado é compatível com a nossa observação de que a robustez a atributos de ruído não mostrou dependência consistente da estrutura escolhida pela poda. A comparação, porém, é indireta: os autores esparsificam apenas a inicialização da primeira camada e medem eficiência de amostra, enquanto nós usamos máscaras fixas em todas as camadas e medimos a perda de acurácia com atributos irrelevantes.
