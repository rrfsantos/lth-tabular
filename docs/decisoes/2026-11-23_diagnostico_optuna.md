# 2026-11-23 · Diagnóstico da taxa de aprendizado com Optuna

**Origem.** Pergunta do orientador (19/11): por que não usar o Optuna para otimizar hiperparâmetros como a
taxa de aprendizado? A seleção preliminar (lth.selecao, parecer de 3/11) usou a grade (3e-4, 1e-3, 3e-3) e
escolheu 3e-4 nos cinco conjuntos — a ponta de baixo da grade. Resta saber se a grade deixou de fora uma taxa
claramente melhor.

**Decisão.** Rodar, depois da matriz e sem alterá-la, um diagnóstico com Optuna. É análise de robustez da
escolha, não uma nova seleção: H1 e H4 continuam com a taxa congelada.

**Protocolo (definido antes de rodar).**
- Por conjunto, busca TPE na taxa, escala log, de 1e-5 a 1e-2 (duas ordens de grandeza abaixo e uma acima da grade).
- Mesmo treino e mesmo critério da seleção: MLP densa, dados sem ruído, sementes de inicialização 100 e 101,
  objetivo = acurácia média de validação no ponto de early stopping. O teste não é lido.
- Os 3 pontos da grade entram como tentativas já feitas (mesmas sementes, treino determinístico); 12 tentativas
  novas por conjunto (3 aleatórias e 9 guiadas pelo TPE), 24 treinos, ~35 min por conjunto na RTX 4060.
- Cada treino é medido com o CodeCarbon.
- Veredito por conjunto: **confirma** se a melhor taxa supera a escolhida em no máximo 0,005 de acurácia de
  validação (o mesmo limiar de empate da seleção); **diverge** se supera por mais. Registra-se também se a
  melhor taxa ficou na borda do espaço de busca.

**Consequências.**
- "Confirma" nos cinco: a grade não comprometeu a escolha; o relatório responde ao orientador com esse resultado.
- "Diverge" em algum conjunto: vai como limitação, com o ganho de validação observado. A análise confirmatória
  não é refeita (seria escolher a taxa depois de ver resultados); uma rodada de sensibilidade só entra se houver
  tempo e for declarada como exploratória.

**Código.** `src/lth/diagnostico_taxa.py` (regra de decisão, testada em `tests/test_diagnostico_taxa.py`) e
`scripts/diagnostico_optuna.py`. Resultados em `results/optuna_taxa/`.
