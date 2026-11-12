# Emenda ao critério do teto de iterações

- **Redigida:** 11/11/2026, antes do primeiro cálculo do teste (11/11, 23:08).
- **Registrada:** 12/11/2026, depois da verificação com 100.000 iterações e antes da matriz definitiva.
- **Responsável:** Renata Santos.
- **Situação:** em vigor a partir da matriz; será apresentada no Marco 2 (22/11).

## O critério original (notebook 02, seção 13, v4.2)

O teto de 50.000 iterações basta se o early stopping de cada rodada cair antes de 80% de `max_iteracoes` (40.000). Rodadas que não cumprirem têm a velocidade censurada **e saem dos contrastes confirmatórios**, entrando só como descrição.

## O problema

No piloto (electricity, semente 0, RTX 4060), 9 rodadas não cumpriram o critério: 15, 16, 18, 19, 20, 21, 22, 24 e 25. Entre elas estão três das cinco rodadas fixas de avaliação (15, 21 e 25).

Aplicada à acurácia, a regra deixaria a H1 e a H4 confirmatórias só nas rodadas 5 e 10. Nessas podas moderadas, por desenho, as sub-redes ainda têm folga e os métodos empatam. As hipóteses ficariam sem teste exatamente onde as diferenças aparecem.

## A verificação (notebook 07)

Critério fixado antes de rodar, no próprio notebook 07: se o ganho de acurácia de validação com o dobro de iterações for de no máximo 0,005 (o limiar de empate da seleção da taxa) nas três rodadas, o teto de 50.000 basta para a acurácia. O notebook entrou no repositório no commit `aa92eff`, em 11/11, antes do cálculo do teste.

O bilhete das rodadas 18, 21 e 25 foi treinado de novo com 100.000 iterações, com o mesmo θ₀ e a mesma máscara, conferida pelo SHA-256:

| Rodada | Pm | acc val até 50.000 | acc val até 100.000 | Ganho |
|---|---|---|---|---|
| 18 | 1,8% | 0,8054 | 0,8100 | +0,0046 |
| 21 | 0,9% | 0,8042 | 0,8045 | +0,0003 |
| 25 | 0,4% | 0,7944 | 0,7984 | +0,0040 |

Os primeiros 50.000 passos reproduziram o piloto exatamente nas três rodadas. O critério foi cumprido: o ganho máximo é +0,0046, abaixo de 0,005. A rodada 18 ficou perto do limiar, e isso será reportado.

## A emenda

1. O critério dos 80% passa a valer **só para as medidas de velocidade e custo**: a iteração do early stopping, as iterações e os segundos. Nas rodadas que não o cumprirem, essas medidas são reportadas como censuradas, sem contraste.
2. Os contrastes de **acurácia** da H1 e da H4 continuam confirmatórios em todas as rodadas fixas (5, 10, 15, 21 e 25), com a censura relatada ao lado de cada rodada.

## Justificativa

- **O teto basta para a acurácia.** Dobrar o treino muda a acurácia de validação em no máximo 0,0046, dentro do limiar de empate fixado antes de rodar.
- **A direção do viés é conhecida.** Um bilhete com o melhor ponto perto do teto ainda pode estar melhorando. A diferença bilhete − controle é, portanto, conservadora (contra o bilhete) e não infla a H1.
- **A regra original esvaziaria as hipóteses.** Aplicada à acurácia, ela deixaria a H1 e a H4 confirmatórias só nas rodadas 5 e 10.

## O que não muda

- Nenhum treino é refeito. As iterações (50.000), a taxa, as rodadas fixas, os níveis de ruído e os métodos continuam os mesmos.
- O código que produz resultados não mudou. As assinaturas continuam as mesmas, e o experimento continua `piloto_v4_2`.
- O `aggregate.py` nunca excluiu rodadas censuradas. A emenda alinha o texto do protocolo ao que o código já fazia.

## Transparência

A emenda foi motivada pelo piloto: uma semente, observação feita só na validação. A redação e o critério da verificação são anteriores ao primeiro cálculo do teste. O registro formal é anterior à matriz definitiva.
