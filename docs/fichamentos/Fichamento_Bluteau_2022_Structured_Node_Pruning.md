---
title: "Fichamento: Lottery Ticket Structured Node Pruning for Tabular Datasets"
subtitle: "Bluteau, Gras, Innes e Paulin (Machine Learning and Knowledge Extraction, 2022)"
date: "18/11/2026 (revisão do fichamento de outubro, com o uso no projeto atualizado)"
---

# 1. Referência bibliográfica

BLUTEAU, Ryan; GRAS, Robin; INNES, Zachary; PAULIN, Mitchel. **Lottery
Ticket Structured Node Pruning for Tabular Datasets.** *Machine Learning
and Knowledge Extraction*, v. 4, n. 4, p. 954–967, 2022. DOI:
10.3390/make4040048. Recebido em 26/09/2022, aceito em 25/10/2022,
publicado em 28/10/2022.

# 2. Tema e problema de pesquisa

## 2.1 Tema central

Aplicação da *Lottery Ticket Hypothesis* (LTH) a redes neurais para
dados tabulares, com **poda estruturada de neurônios** (nós inteiros) em
vez de pesos isolados.

## 2.2 Problema de pesquisa

Os autores partem da mesma pergunta de Frankle e Carbin (2019): se uma
rede podada funciona tão bem quanto a original, por que não treinar a
rede pequena desde o início? O foco, porém, é prático. Eles observam que
muitos conjuntos tabulares pequenos, com atributos categóricos e dados
faltantes, raramente são otimizados na pesquisa, e querem um **modelo de
referência** rápido e preciso, que qualquer pesquisador possa usar para
comparação.

A escolha pela poda **estruturada** responde a uma limitação declarada
do artigo original: máscaras sobre pesos individuais reduzem parâmetros,
mas não aceleram o treino nem a inferência. Removendo neurônios
inteiros, a rede resultante é fisicamente menor e roda mais rápido,
inclusive em CPU.

## 2.3 A proposta

Uma variante da poda iterativa em duas etapas: **primeiro escolher o
tamanho da rede** que melhor se sai na validação e, **depois, podar**
essa rede iterativamente. A intuição dos autores é que uma rede de
tamanho adequado conteria bilhetes "de melhor qualidade" do que uma rede
enorme, mesmo que em menor número.

# 3. Objetivos

## 3.1 Objetivo geral

Aplicar a LTH a redes neurais tabulares (as *tabular neural networks* do
FastAI) para gerar modelos menores, mais rápidos e com acurácia igual ou
superior à da rede original, e oferecer esse modelo como padrão de
comparação para conjuntos tabulares.

## 3.2 Objetivos específicos

- **Implementar poda estruturada** de neurônios com retorno aos pesos
  iniciais, copiando os pesos sobreviventes para uma rede fisicamente
  menor.

- **Comparar três estratégias:** poda iterativa partindo da maior rede
  (abordagem 1), poda iterativa partindo da rede de melhor tamanho
  (abordagem 2, a proposta) e poda *one-shot*.

- **Medir ganhos de tempo** de treino e de inferência em cada nível de
  poda.

- **Comparar com modelos clássicos** (KNN, regressão linear, SVM,
  gradient boosting, árvore de decisão e random forest) e com resultados
  publicados em outros artigos.

- **Encontrar o menor modelo** com perda de RMSE ou F1 inferior a 2%.

# 4. Metodologia

## 4.1 Caracterização do estudo

- **Tipo de estudo:** experimental, empírico e quantitativo, com foco
  aplicado (acurácia, tamanho e tempo).

- **Modelo:** rede tabular do FastAI, que concatena *embeddings* dos
  atributos categóricos com os atributos contínuos normalizados e passa
  por camadas lineares. A *batch normalization* foi removida porque os
  resultados foram melhores sem ela e as redes ficaram menores e mais
  rápidas.

- **Treino:** ciclo de taxa de aprendizado do FastAI (sobe e desce a
  taxa), mesmo número de épocas para todas as versões podadas de um
  conjunto e *early stopping* pela validação.

- **Hardware:** CPU com 2 núcleos, sem GPU, para mostrar que os modelos
  rodam em máquinas simples.

## 4.2 Conjuntos de dados

| **Conjunto** | **Métrica** | **Cat.:Cont.** | **Treino / validação / teste** | **Observação**                                                 |
|--------------|-------------|----------------|--------------------------------|----------------------------------------------------------------|
| Alcohol      | RMSE        | 17:10          | 253 / 63 / 79                  | Consumo de álcool de estudantes; tarefa definida pelos autores |
| Games        | RMSE        | 4:4            | 10.623 / 2.655 / 3.320         | Vendas na América do Norte; tarefa definida pelos autores      |
| Wine         | RMSE        | 0:11           | 1.024 / 255 / 320              | Nota de qualidade do vinho                                     |
| Chocolate    | RMSE        | 6:1            | 1.149 / 287 / 359              | Nota de especialistas                                          |
| Poker        | RMSE        | 10:0           | 20.008 / 5.002 / 1.000.000     | Classe da mão tratada como regressão; treino com 2% dos dados  |
| Titanic      | F1          | 6:2            | 463 / 154 / 155                | Versão sem atributos estendidos                                |
| Health       | F1          | 5:5            | 59.724 / 14.932 / 18.664       | Venda cruzada de seguro                                        |
| Susy         | F1          | 0:18           | 4.000.000 / 500.000 / 500.000  | Física de partículas; teste predefinido                        |

A seleção busca variedade: conjuntos grandes e pequenos, só contínuos,
só categóricos ou mistos, com e sem dados faltantes. Vários não vêm de
benchmarks padronizados, e em três deles (Alcohol, Games e Poker) a
própria tarefa foi definida pelos autores.

## 4.3 Poda estruturada com retorno a W₀

O procedimento de cada rodada:

- guardar os pesos iniciais **W₀**;

- treinar até o ponto ótimo da validação, obtendo **W₁**;

- gerar a máscara de **neurônios** sobre W₁, conforme o critério
  escolhido e a taxa de poda P;

- aplicar a máscara a **W₀** e **copiar os pesos sobreviventes para uma
  rede menor**, de tamanho exato;

- continuar treinando a rede menor, na forma iterativa ou *one-shot*.

**Critérios de seleção de neurônios**, usando as funções de poda do
PyTorch: norma L1 ("L1"), norma com N = −∞ ("LN"), descrita como seleção
pelo menor peso, e seleção aleatória ("Rand"). Um ponto a notar: os
autores escrevem que N = 1 "poda nós com pesos grandes", enquanto a
função de poda estruturada do PyTorch remove os canais de **menor**
norma. A descrição do critério no texto é ambígua.

## 4.4 As três estratégias

| **Estratégia**                    | **Como funciona**                                                                                                                                       | **Observação**                                                |
|-----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| Iterativa, abordagem 1            | Parte da rede \[1600, 800\] e poda 50% dos neurônios por rodada, até \[1, 1\]; escolhe o melhor estado pela validação                                   | É o análogo direto de Frankle e Carbin, com taxa de poda alta |
| Iterativa, abordagem 2 (proposta) | Treina redes de vários tamanhos (\[1600, 800\], \[800, 400\]...) do zero, escolhe a melhor pela validação e só então aplica a abordagem 1 a partir dela | Combina busca de arquitetura com poda                         |
| One-shot                          | Poda de uma vez, com P = 1,0, direto até \[1, 1\], a partir de cada tamanho inicial; fica o melhor                                                      | Pula todos os tamanhos intermediários                         |

Notação de tamanho: \[1600, 800\] significa 1.600 neurônios na primeira
camada linear, 800 na segunda e 1 na saída. Com 50% por rodada, os
estados são \[1600, 800\], \[800, 400\], \[400, 200\], \[200, 100\],
\[100, 50\], \[50, 25\], \[25, 13\], \[13, 7\], \[7, 3\], \[3, 1\] e
\[1, 1\].

## 4.5 Protocolo

- **Sementes:** "todas as sementes aleatórias foram fixadas no mesmo
  valor". Há uma única execução por configuração, sem barras de erro nem
  intervalos de confiança.

- **Mesma inicialização para todas as estratégias:** os pesos iniciais e
  os lotes são idênticos; muda apenas o tamanho do modelo e quais pesos
  são mantidos.

- **Seleção pela validação** e avaliação no teste.

- **Comparadores** ajustados por conjunto e avaliados nas mesmas
  partições, mas com pré-processamento diferente: para eles, os
  atributos categóricos viram valores numéricos; a rede usa
  *embeddings*.

- **Código:** o link foi omitido durante a revisão, e a seção de
  disponibilidade de dados diz "não se aplica".

## 4.6 Perguntas de estudo

### Pergunta 1. Na poda de neurônios com retorno a W₀, o que distingue o "bilhete" de uma MLP densa mais estreita?

**Quase nada na estrutura.** Na poda de pesos de Frankle e Carbin, o
bilhete é uma rede **esparsa**: os neurônios continuam lá, mas com
conexões faltando em padrões específicos. Na poda de neurônios, quando
um nó sai, saem todas as suas conexões, e o que sobra é uma rede
**densa** com menos neurônios por camada. Uma rede \[1600, 800\] podada
até \[100, 50\] é, estruturalmente, uma MLP \[100, 50\] comum.

**A diferença está só na inicialização.** O bilhete começa com o
subconjunto de W₀ correspondente aos neurônios escolhidos. Isso tem duas
consequências:

- A comparação que isola o efeito da LTH é **bilhete × MLP \[100, 50\]
  inicializada do zero**, o controle de densa estreita. O controle de
  reinicialização tem o mesmo papel.

- A escala dos pesos herdados foi definida para as camadas largas. Nas
  inicializações que dependem do número de entradas de cada neurônio,
  como Glorot ou Kaiming, ela não coincide com a de uma rede estreita
  inicializada do zero. Uma diferença de desempenho pode vir dessa
  escala, e não de um "bilhete".

**Em uma frase:** na poda por neurônios, o bilhete é uma MLP densa e
estreita que herdou parte de W₀; por isso, o teste decisivo é compará-lo
com a mesma MLP estreita inicializada de novo, controle que o artigo não
faz.

### Pergunta 2. Por que a abordagem 2 mistura busca de arquitetura com o efeito do bilhete?

A abordagem 2 primeiro treina redes de vários tamanhos **do zero** e
escolhe a melhor. Esse passo, sozinho, já é uma busca de hiperparâmetro
(largura da rede). Só depois vem a poda. Quando o resultado final é bom,
não dá para saber quanto veio da escolha do tamanho e quanto da poda com
retorno a W₀.

Os próprios resultados sugerem que a escolha do tamanho pesa muito: nas
Tabelas 4 e 6, o melhor modelo original, só com o tamanho certo, fica
muito perto dos modelos podados (seção 5).

**Em uma frase:** a abordagem 2 faz uma busca de largura antes de podar,
e sem um controle de rede estreita treinada do zero não há como separar
o ganho da busca do ganho do bilhete.

# 5. Resultados

## 5.1 Tempo de treino e de inferência

|                    | **Treino (média por época)**                                                    | **Inferência no teste**                      |
|--------------------|---------------------------------------------------------------------------------|----------------------------------------------|
| Conjuntos grandes  | Susy: de 3.611 s para até 281 s (−92%); Health: −62% a −83%; Games: −65% a −88% | Susy: até −43%; Poker: até −52%              |
| Conjuntos pequenos | Alcohol, Titanic: −25% a −45%, em frações de segundo                            | Diferenças de milissegundos, dentro do ruído |

Os ganhos se concentram nos primeiros cortes: a partir de \[100, 50\] ou
\[50, 25\], quase não há melhora adicional. Os autores concluem que não
é preciso podar até o menor estado para obter os ganhos de tempo.

## 5.2 Acurácia (Tabela 4)

| **Conjunto** | **Melhor original**      | **Iterativa, abordagem 2** | **Iterativa, abordagem 1** | **One-shot**        |
|--------------|--------------------------|----------------------------|----------------------------|---------------------|
| Alcohol      | 0,90356 \[7, 3\]         | +0,94% \[1, 1\]            | +0,46% \[1, 1\]            | **+1,11%** \[1, 1\] |
| Games        | 0,30398 \[25, 13\]       | +0,86% \[13, 7\]           | **+13,60%** \[100, 50\]    | −51,09% \[1, 1\]    |
| Wine         | **0,59206** \[100, 50\]  | −1,23% \[13, 7\]           | −1,11% \[25, 13\]          | −4,63% \[1, 1\]     |
| Chocolate    | **0,46411** \[200, 100\] | −4,14% \[1, 1\]            | −4,05% \[200, 100\]        | −3,68% \[1, 1\]     |
| Poker        | 0,56241 \[1600, 800\]    | **+4,78%** \[400, 200\]    | **+4,78%** \[400, 200\]    | −35,36% \[1, 1\]    |
| Titanic (F1) | 0,78571 \[13, 7\]        | +0,00% \[7, 3\]            | **+0,94%** \[13, 7\]       | −0,30% \[1, 1\]     |
| Health (F1)  | 0,82263 \[800, 400\]     | +0,07% \[7, 3\]            | **+0,20%** \[200, 100\]    | −0,03% \[1, 1\]     |
| Susy (F1)    | 0,77080 \[200, 100\]     | −0,01% \[100, 50\]         | **+0,04%** \[200, 100\]    | −2,29% \[1, 1\]     |

Percentuais positivos indicam melhora em relação ao melhor original
(menor RMSE ou maior F1); em negrito, o melhor de cada conjunto.

- Alguma forma de poda supera o melhor original em **6 de 8** conjuntos;
  Wine e Chocolate não melhoram com poda, mas podem ser muito reduzidos
  com pouca perda.

- A **abordagem 1** (partindo da maior rede) dá a maioria dos melhores
  resultados; a abordagem 2 chega a acurácias parecidas com redes
  menores (Health: \[7, 3\] contra \[200, 100\]; Chocolate: \[1, 1\]
  contra \[200, 100\]).

- O *one-shot* direto até \[1, 1\] costuma ir mal (−51% em Games, −35%
  em Poker), exceto no menor conjunto (Alcohol).

- Em vários conjuntos, os ganhos são de décimos ou centésimos de ponto
  percentual (Health +0,20%, Susy +0,04%), obtidos com **uma única
  semente**.

## 5.3 Comparação com outros modelos (Tabela 5)

A rede tabular **original** (sem poda) supera KNN, regressão linear,
SVM, gradient boosting, árvore de decisão e random forest em quase todos
os conjuntos. As exceções são Health (SVM +0,13% e RF +0,16%) e Susy
(gradient boosting +0,05%). KNN e SVM não terminaram em Susy nem com 32
CPUs e semanas de computação.

Algumas diferenças são grandes demais para serem levadas sem cautela: em
Games, todos os modelos clássicos ficam mais de 100% piores que a rede.
Como esses modelos receberam os atributos categóricos convertidos em
números, e a rede recebeu *embeddings*, parte da diferença pode vir do
pré-processamento.

**Comparações com outros artigos:**

| **Conjunto** | **Resultado dos autores**                               | **Referência externa**                                 |
|--------------|---------------------------------------------------------|--------------------------------------------------------|
| Wine         | RMSE 0,59206 (original \[100, 50\])                     | Melhor externo 0,61163 (GB): +3,2%                     |
| Health       | F1 0,82428 (abordagem 1, aleatória, \[200, 100\])       | Melhor externo 0,81 (RF): +1,76%                       |
| Poker        | Acurácia 0,88462 (abordagem 1, aleatória, \[400, 200\]) | HDES-ADP 0,9068: −2,45%                                |
| Susy         | Acurácia 0,80285 (abordagem 1, L1, \[200, 100\])        | GB 0,793, com outra partição (70/30 aleatória): +1,24% |

## 5.4 O menor modelo com perda inferior a 2% (Tabela 6)

| **Conjunto** | **Original**  | **Original \<2%** | **Iterativa (melhor orig.)** | **Iterativa (\[1600, 800\])** | **One-shot**    |
|--------------|---------------|-------------------|------------------------------|-------------------------------|-----------------|
| Alcohol      | \[7, 3\]      | −0,92% (0,600)    | +0,94% (0,800)               | +0,46% (0,800)                | +1,11% (0,800)  |
| Games        | \[25, 13\]    | −0,16% (0,737)    | +0,86% (0,474)               | +4,17% (−0,974)               | −51,09% (0,947) |
| Wine         | \[100, 50\]   | 0,00% (0,000)     | −1,23% (0,867)               | −1,11% (0,747)                | −4,63% (0,987)  |
| Chocolate    | \[200, 100\]  | 0,00% (0,000)     | −4,14% (0,993)               | −4,44% (0,993)                | −3,68% (0,993)  |
| Poker        | \[1600, 800\] | −0,77% (0,969)    | −0,35% (0,984)               | −0,35% (0,984)                | −35,36% (0,999) |
| Titanic      | \[13, 7\]     | 0,00% (0,000)     | −1,75% (0,800)               | −0,30% (0,900)                | −0,30% (0,900)  |
| Health       | \[800, 400\]  | −0,09% (0,997)    | −0,19% (0,998)               | −0,29% (0,998)                | −0,03% (0,998)  |
| Susy         | \[200, 100\]  | −1,76% (0,987)    | −0,38% (0,987)               | −0,40% (0,987)                | −2,29% (0,993)  |

Entre parênteses, a taxa de redução de neurônios em relação ao melhor
original. Os autores destacam que, em 6 de 8 conjuntos, a poda gera
modelos **mais de 85% menores** com perda inferior a 2%, e muitos **mais
de 98% menores**.

A coluna "Original \<2%" é a mais reveladora: **simplesmente escolher um
modelo original menor**, sem poda, já atinge reduções da mesma ordem em
Poker (96,9%), Health (99,7%) e Susy (98,7%). Nesses três conjuntos, a
poda acrescenta pouco à compressão que o ajuste do tamanho já dá.

## 5.5 Perguntas de estudo

### Pergunta 1. O que a coluna "Original \<2%" da Tabela 6 diz sobre a origem da compressão?

A coluna mostra o menor modelo **não podado**, treinado do zero com o
tamanho reduzido, que fica a menos de 2% do melhor original. Em Health,
uma rede original 99,7% menor perde só 0,09%; a poda iterativa chega a
99,8% com perda de 0,19%. Em Susy, as duas chegam a 98,7%.

Se uma rede pequena treinada do zero já entrega quase a mesma
compressão, a maior parte do ganho de tamanho não exige bilhete
premiado: vem do fato de a rede inicial, \[1600, 800\], ser grande
demais para esses problemas. É o mesmo argumento de Liu et al. (2019)
discutido no fichamento de Frankle e Carbin (seção 7.6): com folga
suficiente, a estrutura reduzida basta, e a inicialização herdada
importa pouco.

**Em uma frase:** em vários conjuntos, uma rede pequena treinada do zero
comprime quase tanto quanto a poda, o que indica que boa parte do ganho
vem do tamanho certo, não do bilhete.

### Pergunta 2. Por que uma única semente impede concluir que a poda melhora Health (+0,20%) ou Susy (+0,04%)?

Com uma semente, cada número é **uma** amostra de um processo aleatório:
inicialização, ordem dos lotes e, no caso da poda aleatória, a própria
escolha dos neurônios. Em redes treinadas com SGD, trocar a semente pode
mudar a métrica em décimos de ponto percentual ou mais. Sem várias
execuções, não há como saber se +0,20% está acima dessa variação.

Há ainda um problema de seleção: para cada conjunto, os autores comparam
vários modos (L1, LN, Rand), várias abordagens e vários tamanhos, e
reportam o melhor. Com muitas tentativas, alguma tende a sair acima do
original por acaso. O fato de a seleção **aleatória** de neurônios
aparecer entre os melhores resultados (Health na abordagem 1, onde é o
melhor resultado do conjunto, e Susy na abordagem 2) é coerente com essa
leitura.

**Em uma frase:** com uma execução por configuração e o melhor de muitas
tentativas reportado, diferenças de décimos de ponto podem ser ruído, e
o artigo não oferece como distinguir uma coisa da outra.

# 6. Contribuições e achados

## 6.1 Contribuições declaradas

- Um modelo tabular podado, rápido e preciso, proposto como padrão de
  comparação para conjuntos tabulares pouco estudados.

- Uma variante da poda iterativa (abordagem 2) que escolhe o tamanho
  antes de podar e chega a modelos menores com acurácia parecida.

- Poda estruturada que reduz de fato a arquitetura (até \[1, 1\]) e mede
  os ganhos de tempo de treino e inferência em cada nível.

## 6.2 Principais achados

- **Compressão:** mais de 85% dos neurônios removidos com perda inferior
  a 2% em 6 de 8 conjuntos; mais de 98% em vários.

- **Acurácia:** alguma forma de poda supera o melhor original em 6 de 8
  conjuntos, quase sempre por margens pequenas.

- **Tempo:** redução real de treino (até ≈ 92%) e de inferência (até ≈
  52%) nos conjuntos grandes, em CPU.

- **Iterativa × one-shot:** a poda iterativa partindo da maior rede dá a
  maioria dos melhores resultados; o *one-shot* direto até \[1, 1\]
  costuma ir mal.

- **Redes tabulares × modelos clássicos:** a rede do FastAI supera os
  modelos clássicos na maioria dos conjuntos testados, nas condições do
  artigo.

# 7. Limitações

## 7.1 Declaradas pelos autores

- É preciso treinar a rede original para escolher o bilhete e depois
  retreinar a rede menor.

- A seleção dos pesos depende do critério de medida usado (L1, LN,
  aleatório).

- Não é possível escolher diretamente o tamanho final; ele depende de
  encontrar um estado ótimo.

## 7.2 Não declaradas (análise crítica)

- **Uma única semente**, sem variância, intervalos de confiança ou
  testes estatísticos; diferenças de centésimos de ponto não podem ser
  interpretadas.

- **Nenhum controle de reinicialização** nem de rede estreita
  inicializada do zero no mesmo tamanho. Sem isso, o artigo não testa a
  LTH propriamente dita: mostra que redes menores funcionam, não que a
  inicialização herdada importa.

- **Seleção do melhor entre muitas configurações** (modos, abordagens e
  tamanhos) reportada como resultado, o que favorece achados positivos
  por acaso.

- **Comparadores com pré-processamento diferente** (valores numéricos ×
  *embeddings*) e comparações externas com partições ou métricas
  diferentes (Susy, Poker).

- **Conjuntos fora de benchmarks padronizados**, alguns com tarefas
  definidas pelos próprios autores e um (Poker) treinado com 2% dos
  dados.

- **Taxa de poda de 50% por rodada**, bem mais alta que os 20% de
  Frankle e Carbin, que mostraram que taxas altas pioram os bilhetes
  (Apêndice G.4).

- **Descrição ambígua do critério** de seleção por norma (seção 4.3) e
  **código não disponibilizado** no artigo publicado.

# 8. Comparação com Frankle e Carbin (2019)

| **Aspecto**         | **Frankle e Carbin (2019)**             | **Bluteau et al. (2022)**                |
|---------------------|-----------------------------------------|------------------------------------------|
| Domínio             | Visão (MNIST, CIFAR-10)                 | Tabular (8 conjuntos variados)           |
| Unidade podada      | Pesos (não estruturada)                 | Neurônios inteiros (estruturada)         |
| Taxa por rodada     | 20% (10% na saída)                      | 50%                                      |
| Retorno             | θ₀                                      | W₀, copiado para uma rede menor          |
| Controles           | Reinicialização e esparsidade aleatória | Nenhum controle de inicialização         |
| Repetições          | 5 execuções, barras de mínimo e máximo  | 1 semente                                |
| Ganho de tempo real | Não (máscaras esparsas)                 | Sim, em CPU                              |
| Objetivo            | Científico: a sub-rede aprende sozinha? | Aplicado: modelo menor, rápido e preciso |

# 9. Citações-chave e reflexões

### Citação 1 (p. 958): o procedimento de poda estruturada

> *"First, we save the initial untrained weights of the model W0. Then
> we train the model until we reach the optimal validation stopping
> point and record the weights W1. Next, we generate pruning masks for
> W1 \[...\], then apply the masks on the initial untrained weights W0.
> The remaining subset of weights from W0 will be copied over to a
> smaller blank model sized appropriately for the non-zero weights."*

**Reflexão:** é a versão estruturada do ciclo de Frankle e Carbin. A
cópia para uma rede menor é o que gera o ganho real de tempo, mas também
transforma o "bilhete" numa rede densa estreita, cuja comparação natural
é a mesma rede inicializada do zero.

### Citação 2 (p. 959): a motivação da abordagem 2

> *"We run iterative pruning like described in the first approach on
> this potentially smaller model ideally containing better lottery
> ticket weights available for the pruning strategy to select (instead
> of a large selection and stopping at a local minima of lower quality
> weights)."*

**Reflexão:** a ideia de que uma rede menor contém bilhetes "melhores" é
o oposto da metáfora original (mais bilhetes, mais chance de prêmio) e
não é testada diretamente. Os resultados mostram apenas que a abordagem
2 chega a redes menores, não que os bilhetes sejam de melhor qualidade.

### Citação 3 (p. 965): seleção de atributos como trabalho futuro

> *"\[...\] other focuses will be on feature selection using the lottery
> ticket hypothesis where pruning nodes responsible for certain features
> will result in the removal of that feature."*

**Reflexão:** os autores apontam, sem investigar, a ligação entre poda e
seleção de atributos. É exatamente o território da H4 do nosso projeto.

# 10. Apreciação crítica

- **O mérito principal é prático:** mostra que a poda estruturada
  inspirada na LTH produz redes tabulares bem menores e mais rápidas em
  CPU, com pouca perda, e mede esses ganhos em cada nível.

- **O teste da LTH é incompleto:** sem controles de reinicialização ou
  de rede estreita, e com uma única semente, o artigo não separa o
  efeito da inicialização herdada do efeito de simplesmente usar uma
  rede menor. A Tabela 6 sugere que o segundo é grande.

- **A afirmação de que redes tabulares superam os modelos clássicos**
  vale nas condições do artigo, mas contrasta com Grinsztajn et al.
  (2022), que encontram vantagem das árvores em benchmarks padronizados;
  a diferença de pré-processamento entre os modelos e a escolha dos
  conjuntos pesam nessa divergência.

- **Venue e reprodutibilidade:** revista de acesso aberto, com revisão
  rápida (um mês entre submissão e aceite) e sem código disponível no
  texto publicado.

# 11. Uso no projeto LTH tabular

A versão anterior deste fichamento foi escrita quando o projeto ainda tinha cinco hipóteses. Na reorganização de 11/11/2026, a antiga H3 (densa estreita) virou o terceiro controle da H1, a antiga H2 (distância até as árvores) virou análise descritiva e a H5 (métodos baratos) saiu do escopo. Esta seção reflete o desenho final e os resultados de 15/11/2026.

| Tema | Como o artigo é usado |
| --- | --- |
| H1: bilhete contra três controles | Já existe aplicação da LTH a redes tabulares, então não afirmamos "primeira aplicação". A diferença está na poda de pesos não estruturada (como Frankle e Carbin), nos controles de reinicialização, máscara aleatória e densa estreita, nas 5 sementes com ICs e no benchmark padronizado. |
| Densa estreita | A coluna "Original <2%" da Tabela 6 mostra que um modelo menor treinado do zero já comprime quase tanto quanto a poda. É o argumento empírico para o controle de densa estreita, que o artigo não tem. No nosso resultado, a densa estreita em parte dos casos não difere do bilhete de forma conclusiva ou o supera nas podas fortes, o que é compatível com a suspeita. |
| H4: robustez a atributos de ruído | Os autores propõem seleção de atributos via LTH como trabalho futuro (Seção 5), sem realizar. A H4 mede algo próximo: se o bilhete perde menos acurácia que a MLP densa quando se acrescentam atributos de ruído. Foi apoiada em 4 de 5 conjuntos nas podas fortes, mas o nosso contraste com a máscara aleatória não mostra vantagem consistente das conexões escolhidas pela poda, sem demonstrar que o ganho venha da esparsidade. |
| Árvores | O artigo relata a rede tabular acima de RF e GB, o que contraria Grinsztajn et al. (2022). No nosso projeto, o bilhete fica acima da melhor árvore só em MagicTelescope e MiniBooNE, com busca reduzida nas árvores. Tratamos a divergência como diferença de protocolo. |
| Taxa de poda | Usamos 20% por rodada (Frankle e Carbin, G.4), e não os 50% do artigo. |
| Sementes | O artigo usa uma semente. Usamos cinco e intervalos de confiança pareados, o que mostrou que várias diferenças pequenas não se sustentam. |
| Limitações | Só a poda estruturada acelera de verdade. As nossas máscaras reduzem parâmetros, não tempo. Por isso o custo do projeto é relatado em número de treinos e horas de GPU (e em energia, quando a medição com CodeCarbon for concluída), e não como ganho de eficiência das redes podadas. |

# 12. Parágrafos para o artigo

Rascunhos para adaptar ao texto final. Conferidos com o protocolo final (matriz v4.2) em 18/11/2026.

### 12.1 Trabalhos relacionados

A aplicação da hipótese do bilhete de loteria a dados tabulares foi
investigada por Bluteau et al. (2022), que podaram redes tabulares do
FastAI de forma estruturada, removendo neurônios inteiros a uma taxa de
50% por rodada e copiando os pesos iniciais sobreviventes para uma rede
fisicamente menor. Em oito conjuntos de dados, os autores relatam
melhora de RMSE ou F1 em seis deles e redes mais de 85% menores com
perda inferior a 2%, além de reduções reais no tempo de treino e de
inferência em CPU. O estudo, porém, usa uma única semente, não inclui
controles de reinicialização nem de rede estreita treinada do zero, e
seleciona o melhor resultado entre vários critérios e tamanhos de rede.
Em vários conjuntos, um modelo original menor, sem poda, alcança
compressão semelhante à dos modelos podados, o que sugere que parte do
ganho decorre da escolha do tamanho da rede, e não da inicialização
herdada.

### 12.2 Introdução: posicionamento e controle de densa estreita

Diferentemente de Bluteau et al. (2022), que aplicaram a hipótese com
foco em compressão e velocidade, este trabalho segue o desenho
experimental de Frankle e Carbin (2019): poda iterativa por magnitude,
não estruturada, com retorno aos pesos iniciais θ₀, e comparação com
controles que isolam o papel da inicialização e da estrutura. Esse
cuidado é necessário porque, na poda de neurônios inteiros, a sub-rede
resultante é uma rede densa mais estreita, e uma rede do mesmo tamanho
treinada do zero pode alcançar desempenho equivalente. Por isso,
comparamos cada bilhete com a mesma máscara reinicializada, com uma
máscara aleatória e com uma rede densa estreita na mesma esparsidade, em
cinco sementes, nos conjuntos do benchmark de Grinsztajn et al. (2022).

### 12.3 Motivação da H4

Bluteau et al. (2022) sugerem, como trabalho futuro, usar a hipótese do bilhete de loteria para seleção de atributos, já que a remoção dos neurônios associados a um atributo equivaleria a descartá-lo. Essa possibilidade não foi investigada pelos autores. A hipótese H4 examina uma questão próxima com poda de pesos: se o bilhete perde menos acurácia que a MLP densa quando se acrescentam atributos gaussianos independentes do alvo, e se essa robustez se deve às conexões escolhidas pela poda ou à esparsidade em si, o que se examina, sem isolar a causa, comparando o bilhete com uma máscara aleatória de mesma esparsidade.

### 12.4 Limitações

A poda empregada neste trabalho é não estruturada: remove conexões
individuais e reduz o número de parâmetros, mas não o tempo de treino ou
de inferência em hardware convencional, que opera sobre matrizes densas.
Bluteau et al. (2022) mostram que a poda estruturada de neurônios produz
ganhos reais de tempo em redes tabulares, com reduções de até cerca de
90% no treino nos conjuntos maiores. Por isso, os resultados de
eficiência deste trabalho são apresentados em número de parâmetros e de
iterações, e não devem ser interpretados como redução de custo
computacional efetivo.
