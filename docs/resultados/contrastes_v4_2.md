# Contrastes confirmatórios — rodada energia_v4_2 (22/11/2026)

Fonte: notebook 06 (célula 1 e células de agregação ao final) sobre `energia_v4_2_*`, 5 sementes, ruído sorteado com a semente, acurácia de teste nos pontos congelados. IC bootstrap 95% (10.000 reamostras). "+": IC inteiro > 0; "−": IC inteiro < 0; "0": IC cruza zero. Valores em pontos percentuais. Tabelas em `results/agregacao_energia_v4_2/`.

## H1 — bilhete acima dos três controles (sem ruído)
| Conjunto | r5 (32,8%) | r10 (10,8%) | r15 (3,5%) | r21 (0,9%) | r25 (0,4%) |
|---|---|---|---|---|---|
| electricity | 0 / − / − | + / 0 / + | + / 0 / 0 | 0 / + / + | − / + / + |
| MagicTelescope | + / 0 / − | **+ / + / +** | **+ / + / +** | **+ / + / +** | − / + / 0 |
| Bioresponse | 0 / 0 / − | + / − / 0 | + / 0 / 0 | +ⁿ / + / 0 | +ⁿ / + / 0 |
| house_16H | + / − / − | 0 / − / − | + / 0 / + | **+ / + / +** | 0 / + / + |
| MiniBooNE | 0 / 0 / − | + / − / − | + / 0 / 0 | 0 / + / 0 | 0 / + / + |

Ordem: densa estreita / máscara aleatória / reinicialização. ⁿ: contraste não informativo (densa estreita degenerada, larguras 8–4–2 e 3–2–1; nota de 14/11), fora da leitura da H1.

- H1 completa (três controles): MagicTelescope (r10–r21) e house_16H (r21). Nos demais, parcial.
- r5: a reinicialização supera o bilhete em todos os 5 conjuntos (0,17 a 0,35 pp em quatro conjuntos e 1,55 pp no Bioresponse).
- Diferenças em geral < 1 pp. Os ganhos grandes contra a máscara aleatória em r21–r25 (+5 a +36 pp) acompanham a queda de acurácia da máscara aleatória e não devem ser lidos como vantagem geral da estrutura do bilhete. Pela regra dos 99%, ela colapsa em uma semente do electricity na r21 e, na r25, em sementes de quatro conjuntos (no Bioresponse, em nenhuma).

## H4 — D = Δruído(MLP densa) − Δruído(bilhete)
| Conjunto | r10 50% / 100% | r15 | r21 | r25 |
|---|---|---|---|---|
| electricity | +0,8+ / +0,8+ | +2,1+ / +2,5+ | +3,2+ / +4,0+ | +4,1+ / +5,2+ |
| MagicTelescope | −0,3 / 0,0 | +0,7+ / +0,8+ | +1,1+ / +1,5+ | +4,4+ / +4,8+ |
| MiniBooNE | +0,1 / +0,2 | +0,6+ / +0,9+ | +1,0+ / +1,4+ | +1,2+ / +1,8+ |
| house_16H | +1,0+ / +1,0+ | +0,2 / +0,5+ | +0,8+ / +1,2+ | +2,2+ / +2,3+ |
| Bioresponse | −1,9− / −3,0− | −2,8− / −2,9− | −4,3− / −4,0− | −3,4− / −4,5− |

r5: IC cruza zero em todos.

- H4 apoiada em 4/5 conjuntos: no electricity e no house_16H a partir da r10 (no house_16H, com +50%, o IC da r15 inclui zero) e no MagicTelescope e no MiniBooNE a partir da r15. O D cresce com a esparsidade no electricity, no MagicTelescope e no MiniBooNE; no house_16H, cai na r15 antes de voltar a subir. Em 15 dos 16 pares de níveis desses quatro conjuntos (r10 a r25), D é maior com +100% que com +50% (exceção: electricity r10).
- Bioresponse: contrária a partir da r10 (IC de D abaixo de zero), isto é, o bilhete perdeu mais acurácia com o ruído que a MLP densa. A alta dimensionalidade relativa (419 atributos para 2.404 linhas de treino) é hipótese, não causa testada.
- Corrigido em 09/12: a versão anterior dizia "a partir de r15–r21, crescendo com a esparsidade e com o nível de ruído" e "a poda amplifica o dano do ruído". A primeira frase não batia com `confirmatorios.csv` nem com a tabela acima; a segunda era uma leitura causal que a nota de 25/11 não permite.

## Exploratório — bilhete × máscara aleatória sob ruído
- D da reinicialização (mesma máscara, outros pesos iniciais) tem magnitude parecida com o D do bilhete (electricity r15: +2,2 vs +2,1).
- D bilhete − D máscara aleatória: IC acima de zero em 4 combinações, incluindo zero em 26, abaixo em 14; 6 não avaliáveis (colapso). MiniBooNE +50% r25 tem só duas sementes. As combinações não são independentes e não há correção para comparações múltiplas: as contagens são descritivas.
- D da densa estreita: IC inclui zero em 36 de 50 pontos, fica abaixo em 9 e acima em 5. Seis desses pontos são não informativos (densa degenerada: Bioresponse r21 e r25 nos dois níveis; MiniBooNE r25 nos dois níveis); entre os 44 informativos, 34 incluem zero, 6 ficam abaixo e 4 acima.
- Leitura: não se observou evidência consistente de vantagem da estrutura selecionada; em parte das combinações a evidência é contrária. Isso não demonstra causalidade da conectividade esparsa nem equivalência entre os métodos ([nota de 25/11](../decisoes/2026-11-25_limites_interpretativos_robustez.md)). O D da máscara aleatória fica acima de zero em 22 combinações, inclui zero em 16 e fica abaixo em 6; no Bioresponse, em nenhuma fica acima.

## Descritivo — posicionamento frente às árvores (sem ruído)
| Conjunto | bilhete escolhido − melhor árvore | MLP densa − melhor árvore | fração fechada |
|---|---|---|---|
| electricity | −4,8 [−5,0; −4,5] | −5,7 | 15% [10; 20] |
| Bioresponse | −0,9 [−1,6; −0,3] | −2,2 | 61% [29; 90] |
| house_16H | −0,1 [−0,6; +0,2] | −0,5 | 78% (IC largo) |
| MagicTelescope | +0,7 [+0,2; +1,2] | −0,1 | não interpretável (denominador ≈ 0) |
| MiniBooNE | +0,1 [+0,0; +0,2] | +0,05 | não interpretável (denominador ≈ 0) |

## Análise de sensibilidade — ruído fixo (matriz original) × ruído por semente
- H1: Bioresponse r21 e r25 têm o contraste com a densa estreita marcado como não informativo (corrigido em 07/12; a leitura não muda, porque o IC contra a reinicialização inclui zero nas duas rodadas). As 75 linhas de contraste são iguais em `confirmatorios.csv` e `confirmatorios_ruido_fixo.csv`. Posicionamento: só há um arquivo agregado, portanto a igualdade não é afirmada aqui.
- H4: **3 de 50 pontos mudam de categoria do IC**, sempre passando por um IC que inclui zero. Em outros **4**, todos na rodada 5 (Bioresponse +50%, electricity +50% e +100%, house_16H +50%), a média de D troca de sinal entre os esquemas, com o IC incluindo zero nos dois (coluna `media_trocou_sinal` em `sensibilidade_H4.csv`). Os dois esquemas compartilham partições e condições, então a concordância não é uma replicação independente. Mudanças de categoria:
  - MagicTelescope 100%, r5: 0 (semente) × − (fixo), D ≈ −0,2 / −0,6 pp.
  - house_16H 100%, r10 e r15: + (semente) × 0 (fixo), D +1,0 / +0,7 e +0,5 / +0,2 pp.
- As médias de D variam até 2,0 pp entre os esquemas (maior: Bioresponse 100% r10, −3,0 × −1,0; depois Bioresponse 100% r21, −4,0 × −2,4). Corrigido em 08/12: a versão anterior dizia ≤ 1,5 pp.
- Exploratórios: contagens próximas nos dois esquemas (D bilhete − D máscara, acima / inclui zero / abaixo: 4/26/14 por semente e 2/26/16 fixo), com mudança em quais combinações são favoráveis.
- Conclusão: a leitura da H4 (4/5 conjuntos, Bioresponse invertido) não muda com o sorteio do ruído. Ruído por semente é a análise principal; ruído fixo vai como sensibilidade.
