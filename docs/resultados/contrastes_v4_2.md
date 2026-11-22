# Contrastes confirmatórios — rodada energia_v4_2 (22/11/2026)

Fonte: notebook 06 (célula 1 e células de agregação ao final) sobre `energia_v4_2_*`, 5 sementes, ruído sorteado com a semente, acurácia de teste nos pontos congelados. IC bootstrap 95% (10.000 reamostras). "+": IC inteiro > 0; "−": IC inteiro < 0; "0": IC cruza zero. Valores em pontos percentuais. Tabelas em `results/agregacao_energia_v4_2/`.

## H1 — bilhete acima dos três controles (sem ruído)
| Conjunto | r5 (32,8%) | r10 (10,8%) | r15 (3,5%) | r21 (0,9%) | r25 (0,4%) |
|---|---|---|---|---|---|
| electricity | 0 / − / − | + / 0 / + | + / 0 / 0 | 0 / + / + | − / + / + |
| MagicTelescope | + / 0 / − | **+ / + / +** | **+ / + / +** | **+ / + / +** | − / + / 0 |
| Bioresponse | 0 / 0 / − | + / − / 0 | + / 0 / 0 | + / + / 0 | + / + / 0 |
| house_16H | + / − / − | 0 / − / − | + / 0 / + | **+ / + / +** | 0 / + / + |
| MiniBooNE | 0 / 0 / − | + / − / − | + / 0 / 0 | 0 / + / 0 | 0 / + / + |

Ordem: densa estreita / máscara aleatória / reinicialização.

- H1 completa (três controles): MagicTelescope (r10–r21) e house_16H (r21). Nos demais, parcial.
- r5: a reinicialização supera o bilhete em todos os 5 conjuntos (~0,2 pp).
- Diferenças em geral < 1 pp. Os ganhos grandes contra a máscara aleatória em r21–r25 (+5 a +36 pp) vêm do colapso da máscara aleatória (prevê a classe majoritária), não de vantagem fina do bilhete.

## H4 — D = Δruído(MLP densa) − Δruído(bilhete)
| Conjunto | r10 50% / 100% | r15 | r21 | r25 |
|---|---|---|---|---|
| electricity | +0,8+ / +0,8+ | +2,1+ / +2,5+ | +3,2+ / +4,0+ | +4,1+ / +5,2+ |
| MagicTelescope | −0,3 / 0,0 | +0,7+ / +0,8+ | +1,1+ / +1,5+ | +4,4+ / +4,8+ |
| MiniBooNE | +0,1 / +0,2 | +0,6+ / +0,9+ | +1,0+ / +1,4+ | +1,2+ / +1,8+ |
| house_16H | +1,0+ / +1,0+ | +0,2 / +0,5+ | +0,8+ / +1,2+ | +2,2+ / +2,3+ |
| Bioresponse | −1,9− / −3,0− | −2,8− / −2,9− | −4,3− / −4,0− | −3,4− / −4,5− |

r5: IC cruza zero em todos.

- H4 apoiada em 4/5 conjuntos a partir de r15–r21, crescendo com a esparsidade e com o nível de ruído.
- Bioresponse inverte (D < 0 a partir de r10): a poda amplifica o dano do ruído (419 atributos reais, n pequeno).

## Exploratório — a robustez é do bilhete ou da esparsidade?
- D da reinicialização (mesma máscara, outros pesos iniciais) tem magnitude parecida com o D do bilhete (electricity r15: +2,2 vs +2,1).
- D bilhete − D máscara aleatória: IC inclui zero ou é negativo na maioria dos pontos até r15.
- D da densa estreita ≈ 0 em quase todos os pontos.
- Leitura: a robustez ao ruído vem da rede esparsa (máscara), não da inicialização específica do bilhete; uma rede densa pequena, com o mesmo número de parâmetros, não a ganha.

## Descritivo — posicionamento frente às árvores (sem ruído)
| Conjunto | bilhete escolhido − melhor árvore | MLP densa − melhor árvore | fração fechada |
|---|---|---|---|
| electricity | −4,8 [−5,0; −4,5] | −5,7 | 15% [10; 20] |
| Bioresponse | −0,9 [−1,6; −0,3] | −2,2 | 61% [29; 90] |
| house_16H | −0,1 [−0,6; +0,2] | −0,5 | 78% (IC largo) |
| MagicTelescope | +0,7 [+0,2; +1,2] | −0,1 | não interpretável (denominador ≈ 0) |
| MiniBooNE | +0,1 [+0,0; +0,2] | +0,05 | não interpretável (denominador ≈ 0) |

## Análise de sensibilidade — ruído fixo (matriz original) × ruído por semente
- H1 e posicionamento: idênticos (resultados sem ruído reproduzidos 100%).
- H4: **3 de 50 pontos mudam de categoria, nenhum inverte o sinal**:
  - MagicTelescope 100%, r5: 0 (semente) × − (fixo), D ≈ −0,2 / −0,6 pp.
  - house_16H 100%, r10 e r15: + (semente) × 0 (fixo), D +1,0 / +0,7 e +0,5 / +0,2 pp.
- As médias de D variam ≤ 1,5 pp entre os esquemas (maior: Bioresponse 100% r21, −4,0 × −2,4).
- Exploratórios (D dos controles, D bilhete − D máscara, densa estreita ≈ 0): mesma leitura nos dois esquemas.
- Conclusão: a H4 (4/5 conjuntos, Bioresponse invertido) e a leitura de que a robustez vem da máscara não dependem de como o ruído foi sorteado. Ruído por semente é a análise principal; ruído fixo vai como sensibilidade.
