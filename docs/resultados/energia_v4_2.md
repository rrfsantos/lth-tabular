# Medição de energia — matriz v4.2 (22/11/2026)

Rodada completa em 22/11 11:25 · commit 44dda39 · ruído sorteado com a semente · RTX 4060 Laptop · CodeCarbon 3.3.2 offline (BRA, 5 s). Tabelas em `results/energia/`.

## Totais
- 3.255 treinos (3.105 redes + 150 buscas de árvores) · **3,09 kWh · 0,304 kg CO2eq** · ~79 h de máquina (o resumo mostra 80,6 h porque a duração da seleção da taxa sai acumulada no CSV; ~250 s contra ~85 s reais).
- As janelas descartadas de 19/11 (dois processos simultâneos e blocos com ruído fixo, movidos para `results/_descartados/`) não entram: o resumo lê só os resultados vigentes.
- Comparação com a matriz: acurácia de validação igual nos 1.435 treinos de redes comparados, diferença máxima 0 (detalhes abaixo).

## Comparação com a matriz
Só valores já gravados, na mesma máquina (RTX 4060 Laptop, PyTorch 2.5.0, CUDA 12.4). As afirmações valem para as métricas da tabela; pesos, máscaras e outros estados internos não foram comparados.

| Comparação | Universo | Métrica | Iguais | Fonte |
|---|---|---|---|---|
| Treinos de redes | 1.435: 35 combinações (conjunto × semente sem ruído = 25; semente 0 com ruído = 10) × 41 treinos | `acc_val_es` | 1.435 | `results/energia/reproducao_acc_val.csv` |
| Pontos de teste | 840: as mesmas 35 combinações × 24 avaliações (770 de redes, 70 de árvores) | `acc_teste` | 840 | `results/{matriz,energia}_v4_2_*/teste/s*/avaliacao.json` |
| Campos de acurácia, só sem ruído | 1.250: 600 `acc_val` + 600 `acc_teste` + 50 `acc_val_reajuste` (árvores) | os três | 1.249 | os mesmos `avaliacao.json` |

- **Inclusão:** casos em que as duas rodadas têm a mesma configuração e as mesmas colunas de ruído (sem ruído, todas as sementes; com ruído, só a semente 0).
- **Exclusão:** com ruído, sementes 1 a 4 (1.640 treinos e 960 pontos de teste): as colunas de ruído são outras e o `bilhete_escolhido` pode ser de outra rodada. Na primeira linha, também os 30 treinos da seleção da taxa e as buscas de árvores.
- **Campo divergente:** `acc_val_reajuste` da Random Forest, MiniBooNE, semente 1, sem ruído (matriz 0,92161; repetição 0,92146; 1 exemplo de 6.570). É a acurácia de **validação** da árvore reajustada na fase de teste, não acurácia de teste; nesse ponto, `acc_teste` coincide. A causa não foi investigada.
- **Compatibilidade:** as verificações não se contradizem. Os 600 `acc_teste` da terceira linha são parte dos 840 da segunda, e todos coincidem; a divergência está numa métrica que a segunda não inclui. O caso mostra que acurácia de teste igual não implica modelo igual.
- Os 840 pontos não são 840 modelos distintos: em 9 das 35 combinações, o `bilhete_escolhido` repete uma rodada fixa.

## Por modelo
| Modelo | n | Wh/treino | Wh total | s/treino |
|---|---|---|---|---|
| Bilhete (IMP, rodadas 1–25) | 1.875 | 0,991 | 1.858,9 | 89,8 |
| Máscara aleatória | 375 | 0,993 | 372,3 | 90,5 |
| Reinicialização | 375 | 0,985 | 369,3 | 88,7 |
| MLP densa (rodada 0) | 75 | 0,979 | 73,4 | 87,4 |
| Densa estreita | 375 | 0,771 | 289,0 | 84,7 |
| Seleção da taxa | 30 | 0,938 | 28,1 | (~85) |
| Random Forest (20 tentativas) | 75 | 1,095 | 82,1 | 84,3 |
| XGBoost (20 tentativas) | 75 | 0,267 | 20,0 | 32,5 |

## Leitura (custo)
- O custo por treino do IMP é constante de 100% a 0,4% dos pesos (0,975–1,010 Wh): a máscara zera pesos, mas a multiplicação continua densa. Podar não economiza energia no treino.
- Achar o bilhete custa um ciclo inteiro: ~15,9 Wh até a rodada 15 e ~25,8 Wh nas 26 rodadas, contra 0,98 Wh de uma rede densa (16× e 26×).
- O estudo mede o custo do treino e da busca executados; ganhos de inferência esparsa exigiriam medição própria.
- A densa estreita gasta 22% menos (0,77 Wh), caindo de 0,85 (r5) para 0,74 Wh (r25); o ganho é limitado porque a GPU fica subutilizada (overhead fixo).
- XGBoost, com a busca de 20 tentativas, gasta 0,27 Wh: ~3,7× menos que um único treino de MLP.
- O ruído aumenta a energia por treino sobretudo no Bioresponse (0,96 → 1,04 → 1,16 Wh; 419 → 838 atributos) e, em menor grau, no MiniBooNE (0,94 → 0,97 → 0,99 Wh, cerca de 5%); nos outros três conjuntos, a variação fica em até 0,02 Wh. Corrigido em 09/12: a versão anterior dizia que só o Bioresponse aumentava (fonte: `results/energia/resumo_por_conjunto_e_ruido.csv`).

## Composição da potência (limitação)
Potência média ~39,7 W por treino: GPU 15,9 W medida por NVML (~40%); CPU ~3,2 W e RAM ~20 W estimadas pelo CodeCarbon (~60%). Os números absolutos dependem dessas estimativas. Como a RAM entra como potência constante e a CPU é estimada, cerca de 60% da energia de cada treino é, na prática, proporcional à duração; as diferenças entre métodos refletem sobretudo a duração do treino e a potência medida da GPU. Não se supõe que o erro dessas estimativas se cancele entre os métodos.

## Limitações dos registros
- **Reajuste de árvore:** na fase de teste da repetição, 1 dos 150 reajustes não conferiu na validação (`validacao_confere = false`; Random Forest, MiniBooNE, semente 1: 0,92161 × 0,92146). Na matriz original, os 150 conferem.
- **Réplica da taxa (25/11, `results/optuna_taxa/`):** `energia.jsonl` soma 10,156 Wh e `codecarbon.csv` registra 10,157 Wh para a execução; use esses. Em `emissions_base_0cf1719a-….csv`, 5 das 10 linhas têm energia zero (soma de 5,09 Wh): é só registro bruto e não entra em totais. A causa não foi confirmada. Em `energia.jsonl`, as duas taxas de cada semente têm o mesmo nome de tarefa (distinga pelo campo `taxa`) e `duracao` não é confiável.
