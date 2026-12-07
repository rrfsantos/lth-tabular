# Correções a partir do parecer metodológico de 07/12/2026

**Data:** 07/12/2026 · **Momento:** posterior ao teste da matriz (15/11) e da repetição com energia. Nenhum experimento novo; nenhum número de contraste muda.

## O que o parecer apontou e foi confirmado no repositório

1. **Marcas de densa estreita degenerada ausentes.** As células 3 e 4 do notebook 06 geravam `confirmatorios*.csv` e `exploratorios*.csv` sem `anexar_larguras()`; sem a coluna `densa_degenerada`, `_degenerada()` devolvia `False` e nenhuma densa estreita saía marcada (nota de 14/11).
2. **Ruído não aninhado entre níveis.** `somar_atributos_ruido` usa `standard_normal((n_linhas, n_ruido))`; com a mesma semente, a matriz de +50% não é um subconjunto das colunas da de +100%. A decisão de 19/11 dizia o contrário ("os três níveis… continuam usando as mesmas colunas").
3. **"Nenhum inverte o sinal".** Verdadeiro para a categoria do IC; falso para a média: em 4 combinações da rodada 5 a média de D troca de sinal entre ruído fixo e ruído por semente, com IC incluindo zero nos dois esquemas.
4. **Terminologia.** A paciência está desativada na configuração principal: o treino não para antes de 50.000 iterações. "Early stopping" passa a ser "melhor checkpoint de validação".
5. **Energia.** A frase "as comparações entre métodos são robustas porque todos sofrem o mesmo viés" foi retirada: cerca de 60% da potência é estimada (CPU e RAM) e não se supõe cancelamento do erro.

## O que foi feito

- `src/lth/aggregate.py`: aviso (`UserWarning`) quando os contrastes são calculados sem `anexar_larguras`; teste `test_aviso_sem_larguras`.
- Notebook 06, células 3 e 4: chamam `anexar_larguras`; a célula 4 acrescenta a coluna `media_trocou_sinal` em `sensibilidade_H4.csv`. Células 2 a 4 reexecutadas em 07/12.
- CSVs regenerados em `results/agregacao_energia_v4_2/`. Comparados com a versão anterior: todos os valores numéricos idênticos; muda só `nao_informativo` em
  - `confirmatorios*.csv`: Bioresponse r21 e r25, contraste com a densa estreita (H1);
  - `exploratorios*.csv`: D da densa estreita em Bioresponse r21 e r25 e MiniBooNE r25, nos dois níveis.
- A leitura da H1 não muda: no Bioresponse r21 e r25, o IC do contraste com a reinicialização inclui zero.
- Textos corrigidos: `README.md`, `CLAUDE.md`, `docs/resultados/metodologia_e_resultados.md`, `contrastes_v4_2.md`, `energia_v4_2.md`; nota de correção acrescentada ao fim da decisão de 19/11 (texto original preservado).
- Acrescentados à metodologia: H1 como operacionalização própria (Frankle e Carbin definem o bilhete por desempenho comparável, não por superioridade); cronologia da decisão de 19/11; regra de desempate na escolha da taxa; limitações de multiplicidade, tipo de ruído, divisão aleatória e métrica.

Registros históricos (decisões de 12/11 e 23/11, fichamentos) mantêm o termo "early stopping" como foi escrito.
