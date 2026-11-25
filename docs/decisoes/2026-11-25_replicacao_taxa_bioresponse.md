# 2026-11-25 · Réplica da taxa divergente no Bioresponse

**Origem.** No diagnóstico com Optuna (24/11), o Bioresponse foi o único conjunto com veredito "diverge": a melhor
taxa encontrada (1,36e-4) ficou 0,011 acima de 3e-4 na acurácia de validação, com as sementes de seleção 100 e 101.
Como o Optuna escolheu a melhor de 15 tentativas nessas mesmas sementes, o ganho é otimista por construção.

**Decisão.** Antes de rodar, conferir se o ganho se repete em sementes que não participaram da busca.

**Protocolo (definido antes de rodar).**
- MLP densa, dados sem ruído, o mesmo treino da seleção; sementes de inicialização 0 a 4 (as de avaliação).
- Duas taxas por semente: 3e-4 (congelada) e 1,36e-4 (a do Optuna). 10 treinos, medidos com o CodeCarbon.
- Comparação pareada por semente, **só na validação**; o teste não é lido.
- Regra: ganho médio ≤ 0,005 → "não se repete" (a divergência é atribuída ao ruído); ganho > 0,005 → "se repete"
  (a limitação é reforçada no relatório: a taxa pode ter sido subótima no Bioresponse).
- Em nenhum dos casos H1 e H4 são refeitas; é análise de robustez da escolha, declarada como posterior ao teste.
- Conferência: o treino com 3e-4 deve reproduzir exatamente a rodada 0 da matriz (`matriz_v4_2_Bioresponse/imp/s*/rodada_00.json`).

**Código.** `python scripts/diagnostico_optuna.py --replicar Bioresponse 1.36e-4`; resultado em
`results/optuna_taxa/replicacao_Bioresponse.json`.
