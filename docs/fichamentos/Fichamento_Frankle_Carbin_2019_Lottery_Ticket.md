---
title: "Fichamento: The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks"
subtitle: "Frankle e Carbin (ICLR 2019)"
date: "18/11/2026"
---

Este fichamento resume o artigo com foco no projeto. O fichamento de estudo completo, com as perguntas de estudo por seção e os desdobramentos posteriores, está em `Fichamento_Lottery_Ticket_Hypothesis_v2.docx`.

# 1. Referência bibliográfica

FRANKLE, Jonathan; CARBIN, Michael. **The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.** In: *International Conference on Learning Representations* (ICLR), 2019. arXiv:1803.03635v5.

Instituição: MIT CSAIL.

# 2. Tema e problema de pesquisa

## 2.1 Tema central

Poda de redes neurais e treinabilidade de sub-redes esparsas.

## 2.2 Problema

A poda após o treino já removia mais de 90% dos pesos sem perda de acurácia, mas redes esparsas treinadas do zero aprendiam mais devagar e chegavam a acurácias menores. A estrutura esparsa parecia suficiente para **representar** a solução, mas não para **aprendê-la** a partir de uma inicialização qualquer.

## 2.3 A hipótese

> "A randomly-initialized, dense neural network contains a subnetwork that is initialized such that—when trained in isolation—it can match the test accuracy of the original network after training for at most the same number of iterations." (Seção 1)

Essa sub-rede é o **bilhete premiado**. O que a torna especial é a combinação entre a máscara e os valores iniciais θ₀ que ela tinha dentro da rede densa.

# 3. Objetivos

- Propor um algoritmo para encontrar bilhetes premiados: poda iterativa por magnitude com retorno a θ₀.
- Mostrar que eles existem em redes totalmente conectadas e convolucionais (LeNet-300-100 no MNIST; Conv-2/4/6, VGG-19 e ResNet-18 no CIFAR-10).
- Separar o papel da inicialização e o da estrutura com controles de reinicialização e de esparsidade aleatória.
- Investigar a influência da taxa de aprendizado, do *dropout*, do *warmup* e da poda global ou por camada.

# 4. Metodologia

## 4.1 O algoritmo (Seção 1)

1. Inicializar a rede densa com θ₀ e guardar θ₀.
2. Treinar por j iterações, obtendo θⱼ.
3. Podar p% dos pesos de menor magnitude em θⱼ, gerando a máscara m.
4. Voltar os pesos sobreviventes para θ₀.
5. Repetir por n rodadas (versão iterativa).

## 4.2 Configuração da LeNet-300-100 (Seção 2 e Apêndice G)

| Item | Valor |
| --- | --- |
| Rede | Totalmente conectada, 300-100-10, cerca de 266 mil pesos |
| Inicialização | Glorot gaussiana |
| Otimizador | Adam, taxa 1,2×10⁻³, lote 60 |
| Treino | 50.000 iterações por rodada, sem interrupção pelo *early stopping* |
| Poda | Por camada, 20% por rodada; saída a 10% |
| Avaliação | Validação e teste a cada 100 iterações; *early stopping* determinado retroativamente pela menor perda de validação |
| Repetições | 5 execuções por ponto, com barras de mínimo e máximo |

O Apêndice G.1 é explícito: "the network is trained for 50,000 training iterations regardless of when early-stopping occurs; in other words, no validation or test data is taken into account during the training process".

## 4.3 Taxa de poda (Apêndice G.4)

Taxas de 10% e 20% por rodada mantêm acurácia e velocidade até redes menores que taxas de 40% ou mais. A de 20% foi escolhida por manter quase tudo o que a de 10% dá com metade das rodadas. A camada de saída é podada à metade da taxa porque é pequena e chega antes ao ponto de retornos decrescentes.

## 4.4 Controles

| Sub-rede | Máscara | Valores iniciais | O que testa |
| --- | --- | --- | --- |
| Bilhete premiado | Da poda | θ₀ | O bilhete completo |
| Reinicialização aleatória | Da poda | Novo sorteio | O papel de θ₀ |
| Esparsidade aleatória | Sorteada | Novo sorteio | Uma rede esparsa comum |

A comparação entre reinicialização e esparsidade aleatória está no Apêndice E.

## 4.5 Critério de escolha da taxa de aprendizado (Apêndice G.2)

A taxa deve ser boa para a rede densa, permitir igualar a rede original com o menor número de parâmetros e, entre as que cumprem os dois critérios, ficar do lado conservador (mais lento).

# 5. Resultados

## 5.1 LeNet-300-100 (Seção 2)

- O *early stopping* chega 38% mais cedo em Pm = 21,1%, e a acurácia de teste sobe mais de 0,3 ponto percentual em Pm = 13,5%; o bilhete volta ao nível da rede original em Pm = 3,6%.
- A reinicialização perde acurácia já em Pm = 21,1%; o bilhete, só em Pm ≈ 2,9%.
- Na iteração 50.000, com treino em 100%, os bilhetes ainda têm até 0,35 ponto a mais no teste: generalizam melhor.

## 5.2 Conv-2/4/6 (Seção 3)

- Ganhos maiores: até 3,5 vezes mais rápido e até 3,5 pontos a mais de acurácia; acima da rede original enquanto Pm > 2%.
- A reinicialização se mantém ou melhora em podas moderadas; cai mais cedo que o bilhete em podas fortes.
- Poda e *dropout* se complementam.

## 5.3 VGG-19 e ResNet-18 (Seção 4)

- Com SGD e taxa 0,1, a poda iterativa **não** encontra bilhetes; θ₀ não supera a reinicialização.
- Com taxa menor ou com *warmup*, os bilhetes reaparecem (VGG-19 até Pm ≥ 1,5% com *warmup*).

## 5.4 Estrutura × inicialização (Apêndices E e F)

- Na LeNet, a reinicialização supera a esparsidade aleatória: a máscara da poda tem valor próprio. Nas convolucionais, as duas empatam.
- Sortear da distribuição dos pesos do bilhete não basta; o que importa é qual valor está em qual conexão.
- Os bilhetes toleram ruído em θ₀ (até 3σ ainda acima da reinicialização).

# 6. Contribuições

- A hipótese do bilhete de loteria e um procedimento simples para encontrar bilhetes.
- A demonstração de que sub-redes com 10% a 20% dos pesos, ou menos, igualam ou superam a rede densa em redes rasas.
- O desenho de controles que separa inicialização e estrutura.
- A conjectura (declarada como não testada) de que a superparametrização ajuda porque oferece mais sub-redes candidatas.

# 7. Limitações

## 7.1 Declaradas pelos autores (Seção 6)

- Só visão e conjuntos pequenos; a poda iterativa exige treinar a rede 15 vezes ou mais.
- Poda não estruturada: menos parâmetros, mas sem ganho de tempo no hardware atual.
- As propriedades das inicializações vencedoras não são explicadas.
- Nas redes profundas, os bilhetes só aparecem com *warmup*, e o motivo não é explicado.

## 7.2 Não declaradas (análise crítica)

- Não há controle de **rede densa estreita** com o mesmo número de pesos, que é a linha de base recomendada por Liu et al. (2019).
- O efeito depende do regime de taxa de aprendizado, como mostram Liu et al. (2019) e a própria Seção 4.
- Cinco execuções por ponto, sem testes de hipótese ou intervalos de confiança.

# 8. Citações-chave

> "When their parameters are randomly reinitialized [...], our winning tickets no longer match the performance of the original network, offering evidence that these smaller networks do not train effectively unless they are appropriately initialized." (Seção 1)

> "Dense, randomly-initialized networks are easier to train than the sparse networks that result from pruning because there are more possible subnetworks from which training might recover a winning ticket." (Seção 1, conjectura)

> "On each iteration of the lottery ticket experiment, the network is trained for 50,000 training iterations regardless of when early-stopping occurs [...]" (Apêndice G.1)

# 9. Apreciação crítica

- O artigo muda a pergunta da poda: de "qual a menor rede que funciona?" para "a menor rede consegue aprender sozinha desde o início?". O retorno a θ₀ é o experimento.
- O desenho de controles é o principal legado metodológico, mas falta o de número de parâmetros, que Liu et al. acrescentam.
- A dependência da taxa de aprendizado e do *warmup* mostra que o fenômeno é sensível ao regime de treino, o que os trabalhos sobre *rewinding* e estabilidade explicaram depois.

# 10. Uso no projeto LTH tabular

## 10.1 O que reproduzimos

| Elemento | No artigo | No projeto |
| --- | --- | --- |
| Algoritmo | Poda iterativa por magnitude, por camada, com retorno a θ₀ | Igual |
| Taxa de poda | 20% por rodada, saída a 10% (G.4) | Igual |
| Inicialização | Glorot gaussiana | Igual, vieses nulos |
| Otimizador | Adam (LeNet) | Adam |
| Treino | 50.000 iterações sem parada, avaliação a cada 100 (G.1) | Igual |
| Métrica | Pesos e acurácia no ponto de menor perda de validação; poda sobre os pesos finais | Igual |
| Notação | Pm, fração de pesos restantes | Igual: rodadas 5, 10, 15, 21 e 25 = Pm 32,8%, 10,8%, 3,5%, 0,9% e 0,4% |
| Controles | Reinicialização e esparsidade aleatória | Reinicialização, máscara aleatória e densa estreita |
| Repetições | 5 execuções | 5 sementes, com ICs pareados por *bootstrap* |

## 10.2 Onde divergimos

- **Domínio e rede:** MLP 512-256-128 em dados tabulares, em vez de LeNet-300-100 em imagens.
- **Lote e taxa:** lote 512 e taxa 3×10⁻⁴, escolhida na validação entre três valores, seguindo o espírito do Apêndice G.2 (ficar do lado conservador em caso de empate).
- **Máscara aleatória com θ₀:** o controle de esparsidade aleatória de Frankle e Carbin sorteia máscara **e** pesos novos. No nosso, a máscara é sorteada, mas os pesos são os de θ₀; assim, a diferença para o bilhete é só a estrutura, e a reinicialização isola só a inicialização.
- **Terceiro controle:** acrescentamos a densa estreita (Liu et al., 2019), que o artigo não tem.
- **Critério da H1:** exigimos que o bilhete supere os três controles com IC acima de zero. Frankle e Carbin comparam o bilhete com a rede densa (acurácia e velocidade) e mostram os controles por curvas; não testam a diferença estatisticamente.

## 10.3 O que encontramos em relação ao artigo

- O padrão "reinicialização empata em poda moderada, bilhete vence em poda forte" aparece em parte: nos nossos resultados, em Pm moderado, reinicialização e máscara aleatória em geral não diferem do bilhete de forma conclusiva ou o superam; em Pm extremo, a acurácia da máscara aleatória cai e o bilhete a vence por 0,13 a 0,36 na rodada 25, mas em geral ao menos um dos outros controles (reinicialização ou densa estreita) não difere dele de forma conclusiva ou o supera.
- A H1 foi apoiada em 4 de 25 combinações (MagicTelescope nas rodadas 10, 15 e 21; house_16H na 21). Nos nossos experimentos com MLPs tabulares, o bilhete não se distingue de forma consistente de todos os controles.
- Para a H4, usamos o mesmo bilhete em dados com ruído e comparamos com a MLP densa; isso não tem paralelo no artigo.

# 11. Parágrafo para o artigo

Frankle e Carbin (2019) propuseram que redes densas inicializadas aleatoriamente contêm sub-redes que, treinadas isoladamente a partir dos mesmos pesos iniciais, igualam a acurácia da rede original. Para encontrá-las, usaram poda iterativa por magnitude, removendo 20% dos pesos de cada camada por rodada (10% na saída) e voltando os sobreviventes aos valores iniciais, e compararam os bilhetes com a mesma máscara reinicializada e com máscaras aleatórias. Reproduzimos esse procedimento em MLPs para dados tabulares, com a mesma taxa de poda, a mesma inicialização, 50.000 iterações por rodada sem interrupção e a escolha do ponto de parada pela perda de validação. Acrescentamos um terceiro controle, uma MLP densa estreita com o mesmo número de pesos (Liu et al., 2019), e definimos o controle de máscara aleatória com os pesos θ₀, de modo que cada controle difira do bilhete em um único fator.
