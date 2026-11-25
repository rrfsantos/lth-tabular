---
title: "Fichamento: Rethinking the Value of Network Pruning"
subtitle: "Liu, Sun, Zhou, Huang e Darrell (ICLR 2019)"
date: "18/11/2026"
---

# 1. Referência bibliográfica

LIU, Zhuang; SUN, Mingjie; ZHOU, Tinghui; HUANG, Gao; DARRELL, Trevor. **Rethinking the Value of Network Pruning.** In: *International Conference on Learning Representations* (ICLR), 2019. arXiv:1810.05270v2.

Instituições: University of California, Berkeley; Tsinghua University.

# 2. Tema e problema de pesquisa

## 2.1 Tema central

O valor real da poda de redes neurais: se o que importa numa rede podada são os pesos herdados da rede grande ou a arquitetura resultante.

## 2.2 Problema

A poda costuma seguir três etapas: treinar uma rede grande, podar pelos critérios de importância e fazer ajuste fino da rede menor. Esse procedimento se apoia em duas crenças: (1) começar com uma rede superparametrizada é importante, porque ela fornece um bom modelo do qual se removem partes redundantes; e (2) tanto a arquitetura podada quanto os pesos "importantes" herdados são essenciais para o modelo final. Os autores testam essas crenças treinando as arquiteturas podadas do zero, com inicialização aleatória, e comparando com o ajuste fino.

# 3. Objetivos

- Verificar, em vários métodos de poda estruturada e na poda não estruturada por magnitude, se treinar a rede podada do zero alcança o ajuste fino.
- Definir orçamentos de treino justos para essa comparação.
- Separar o valor da arquitetura encontrada pela poda do valor dos pesos herdados, tratando a poda automática como busca de arquitetura.
- Conciliar os resultados com a hipótese do bilhete de loteria de Frankle e Carbin (2019).

# 4. Metodologia

## 4.1 Métodos de poda avaliados (Seção 4)

- **Estruturada, com arquitetura predefinida:** poda de filtros por norma L1 (Li et al., 2017), ThiNet (Luo et al., 2017) e reconstrução de atributos por regressão (He et al., 2017b), em que a fração de canais por camada é escolhida pelo usuário.
- **Estruturada, com arquitetura automática:** Network Slimming (Liu et al., 2017) e Sparse Structure Selection (Huang & Wang, 2018), em que o algoritmo decide quantos canais ficam em cada camada.
- **Não estruturada:** poda por magnitude de pesos individuais (Han et al., 2015).
- **Apêndice A:** Soft Filter Pruning.

Dados: CIFAR-10, CIFAR-100 e ImageNet, com VGG, ResNet e DenseNet. No CIFAR, cada experimento é repetido com 5 sementes, com média e desvio-padrão.

## 4.2 Orçamento de treino da rede do zero (Seção 3)

Os autores observam que treinar a rede pequena pelo mesmo número de épocas da grande pode ser injusto, porque cada época custa menos. Definem duas versões:

| Versão | Definição |
| --- | --- |
| **Scratch-E** | Mesmo número de épocas da rede grande |
| **Scratch-B** | Mesmo orçamento de computação (FLOPs) da rede grande; no ImageNet, no máximo o dobro de épocas |

Ao estender as épocas no Scratch-B, o cronograma de redução da taxa de aprendizado é estendido proporcionalmente.

## 4.3 Treino

SGD com momentum de Nesterov, taxa inicial 0,1 e redução em degraus, que é o padrão em CIFAR e ImageNet. O ajuste fino usa a menor taxa do cronograma.

## 4.4 Comparação com a LTH (Seção 6)

- Poda não estruturada iterativa (20% por rodada) e *one-shot*, como em Frankle e Carbin, e poda de filtros por L1.
- VGG-16 e ResNet-50 no CIFAR-10.
- Duas taxas iniciais: 0,1 e 0,01, ambas com redução em degraus.
- Comparação entre o "bilhete" (máscara com a inicialização original) e a mesma máscara com reinicialização aleatória.

# 5. Resultados

## 5.1 Poda estruturada (Seções 4.1 e 4.2)

- Nos métodos com arquitetura predefinida, as redes treinadas do zero alcançam **pelo menos** a acurácia do ajuste fino, com Scratch-B um pouco acima de Scratch-E na maioria dos casos.
- Nos métodos automáticos, o resultado se repete: no Network Slimming, o Scratch-B supera o ajuste fino em 8 de 10 experimentos, e o Scratch-E fica um pouco abaixo, quase sempre dentro do desvio-padrão.

## 5.2 Poda não estruturada (Seção 4.3)

- No CIFAR, com poda moderada (até 80%), o Scratch-E às vezes fica abaixo do ajuste fino, mas o Scratch-B o alcança.
- Com poda forte (95%), o ajuste fino pode superar o treino do zero.
- No ImageNet, o Scratch-B fica abaixo do ajuste fino por uma margem perceptível.

## 5.3 A poda como busca de arquitetura (Seção 5)

- Arquiteturas do Network Slimming treinadas do zero chegam à mesma acurácia com até **5 vezes menos parâmetros** que redes podadas uniformemente (a mesma fração de canais em cada camada), também treinadas do zero.
- Na poda não estruturada, os padrões de esparsidade por camada também são mais eficientes que a esparsidade uniforme.
- Os padrões médios de esparsidade por estágio podem ser usados para projetar redes ("Guided Pruning/Sparsification") e, às vezes, transferidos para outras variantes da VGG.

## 5.4 A LTH com taxa de aprendizado alta e baixa (Seção 6)

- **Taxa 0,1:** o bilhete não supera a reinicialização aleatória, nem na poda não estruturada nem na de filtros. Na VGG-16 *one-shot*, por exemplo, com 80% de poda, o bilhete tem 93,74% e a reinicialização, 93,72%.
- **Taxa 0,01, poda não estruturada:** o bilhete supera a reinicialização, como em Frankle e Carbin, mas toda a curva fica abaixo da obtida com 0,1.
- **Taxa 0,01, poda de filtros:** o bilhete continua só empatando.
- A explicação sugerida pelos autores: com passos pequenos, os pesos finais não se afastam muito da inicialização, e por isso a inicialização original ajuda.

# 6. Contribuições

- Mostram que, na poda estruturada, treinar a arquitetura podada do zero é tão bom quanto ou melhor que o ajuste fino, desde que o orçamento de treino seja justo.
- Propõem a leitura da poda automática como busca implícita de arquitetura e o uso de redes podadas uniformemente como linha de base.
- Delimitam o regime em que o bilhete premiado aparece: poda não estruturada com taxa de aprendizado baixa.
- Recomendam linhas de base mais cuidadosas na pesquisa em poda estruturada.

# 7. Limitações

## 7.1 Declaradas pelos autores

- Na poda não estruturada com poda forte ou no ImageNet, o treino do zero não alcança o ajuste fino; a conclusão principal vale para a poda estruturada.
- O ajuste fino continua útil quando já existe um modelo grande treinado ou quando o orçamento de treino é pequeno.

## 7.2 Não declaradas (análise crítica)

- A comparação com a LTH chama de "ótima" a taxa de 0,1, mas a taxa ótima depende do otimizador. Frankle e Carbin usam Adam nas redes rasas; Liu et al. testam só SGD com momentum.
- Os experimentos da LTH são todos no CIFAR-10 e com redes profundas; não há rede totalmente conectada nem dados fora de visão.
- A explicação de que pesos finais ficam perto da inicialização com taxa baixa é uma conjectura; o Apêndice F.5 de Frankle e Carbin mostra que os pesos do bilhete se movem **mais** que os outros, o que complica essa leitura.

# 8. Citações-chave

> "[...] with optimal learning rate, the 'winning ticket' initialization as used in Frankle & Carbin (2019) does not bring improvement over random initialization." (Resumo)

> "In our experiments, we use Scratch-E to denote training the small pruned models for the same epochs, and Scratch-B to denote training for the same amount of computation budget [...]" (Seção 3)

> "Using the winning ticket as initialization only brings improvement when the learning rate is small (0.01), however such small learning rate leads to a lower accuracy than the widely used large learning rate (0.1)." (Legenda da Figura 7 e da Tabela 9)

> "[...] it is also important to evaluate the pruned architectures against uniformly pruned baselines (both training from scratch), to demonstrate the method's value in identifying efficient architectures." (Seção 7)

# 9. Apreciação crítica

- O artigo é, antes de tudo, uma crítica de linhas de base. O argumento é forte porque é simples: se uma rede do tamanho certo, treinada do zero, já chega lá, o mérito do método de poda tem de ser mostrado contra ela.
- A Seção 6 e o artigo de Frankle e Carbin não se contradizem de fato: concordam que, com SGD e taxa alta em redes profundas, a inicialização original não ajuda (Frankle e Carbin, Seção 4). A diferença está em como cada um interpreta isso. Para Liu et al., o bilhete é um artefato da taxa baixa; para Frankle e Carbin, o *warmup* recupera o bilhete com taxa alta. Os trabalhos posteriores sobre *rewinding* e estabilidade (Frankle et al., 2020) acabaram explicando a divergência.
- A recomendação de comparar com redes podadas uniformemente e treinadas do zero é a contribuição mais duradoura para quem estuda bilhetes.

# 10. Uso no projeto LTH tabular

## 10.1 O controle de densa estreita vem daqui

A MLP densa estreita é a linha de base que o artigo recomenda: as três camadas ocultas encolhidas pelo mesmo fator (poda uniforme de neurônios) até o número de pesos do bilhete, treinada do zero. Ela isola o papel do número de parâmetros, que nenhum controle de Frankle e Carbin isola.

## 10.2 Orçamento: usamos Scratch-E

A densa estreita é treinada pelas mesmas 50.000 iterações do bilhete, o que corresponde ao Scratch-E. Como a rede estreita custa menos por iteração, isso lhe dá menos computação que o Scratch-B, ou seja, a escolha é conservadora a favor do bilhete. Mesmo assim, a densa estreita superou o bilhete na rodada 25 em MagicTelescope (−0,039) e electricity (−0,015).

## 10.3 Regime de taxa de aprendizado

Liu et al. mostram que o bilhete só aparece com taxa baixa. A nossa taxa foi escolhida na validação, com a MLP densa, entre 3×10⁻⁴, 10⁻³ e 3×10⁻³, e a menor delas (3×10⁻⁴) venceu nos cinco conjuntos. Estamos, portanto, no regime de Adam com taxa baixa, o mais favorável ao bilhete segundo os dois artigos. Isso fortalece a leitura negativa da H1: se o bilhete só venceu os três controles em 4 de 25 combinações nesse regime, dificilmente venceria em outro.

## 10.4 Leitura dos resultados da H1 à luz do artigo

- Nos nossos resultados, em Pm moderado (rodadas 5 a 15), não se observou vantagem consistente do bilhete sobre a reinicialização e a máscara aleatória. É compatível com o padrão que Liu et al. descrevem (com folga de parâmetros, a inicialização herdada não importa), sem demonstrar que a inicialização não importe no nosso caso.
- Em Pm extremo (rodadas 21 e 25), a acurácia da máscara aleatória cai, mas em geral ao menos um dos outros controles (densa estreita ou reinicialização) não difere do bilhete de forma conclusiva, e a densa estreita chega a vencer. A estrutura encontrada pela poda vale contra uma máscara aleatória, mas não contra uma rede pequena e densa treinada do zero, que é exatamente a linha de base defendida na Seção 7.

## 10.5 Diferenças de contexto a declarar

Liu et al. trabalham com redes convolucionais profundas, SGD com taxa alta e visão computacional; nós, com uma MLP de três camadas ocultas, Adam e dados tabulares. Usamos o artigo pela linha de base e pela leitura do papel da taxa de aprendizado, não como evidência direta sobre MLPs tabulares.

# 11. Parágrafo para o artigo

Liu et al. (2019) mostraram que, em vários métodos de poda estruturada, treinar a arquitetura podada do zero alcança ou supera o ajuste fino com os pesos herdados, e recomendaram comparar as redes podadas com redes reduzidas uniformemente e treinadas do zero. Na comparação com a hipótese do bilhete de loteria, a vantagem da inicialização original só apareceu na poda não estruturada com taxa de aprendizado baixa, regime em que toda a curva de acurácia fica abaixo da obtida com a taxa usual. Seguindo essa recomendação, incluímos como controle uma MLP densa estreita com o mesmo número de pesos do bilhete, treinada do zero pelo mesmo número de iterações (o orçamento Scratch-E, conservador a favor do bilhete). A taxa de aprendizado escolhida na validação foi a menor da grade nos cinco conjuntos, o que coloca o experimento no regime mais favorável ao bilhete.
