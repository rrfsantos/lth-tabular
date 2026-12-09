# PENDENCIAS.md — lth-tabular

Informações dinâmicas do projeto. As orientações permanentes estão em [`CLAUDE.md`](CLAUDE.md).

Cada seção é um retrato datado: confira com `git status` e nas fontes antes de agir, e não resolva nenhuma pendência sem
autorização.

## 1. Diagnóstico de 25/11/2026 (texto original)

Transferido da primeira versão do `CLAUDE.md`. As três primeiras subseções são literais (só os títulos mudaram de nível);
"Ambiente" reúne dois trechos que estavam em outras seções.

### Git

- `main` está 1 commit à frente de `origin/main` (`e8c2fc6`); `ruido` também tem 1 commit não enviado.
- `dados`, `protocolo-v2`, `rastreabilidade` e `treino` só existem localmente. Há 1 stash (notebooks do protocolo-v2).
- Réplica do Bioresponse concluída e **não commitada** em `results/optuna_taxa/`: 3 arquivos modificados
  (`codecarbon.csv`, `energia.jsonl`, `log.txt`) e 2 novos (`emissions_base_0cf1719a-….csv`,
  `replicacao_Bioresponse.json`).

### Documentação

- A réplica deu ganho médio de +0,0065 na validação, IC 95% [−0,013; +0,021]. Pela regra fixada, "se repete (reforça a
  limitação)", embora o IC inclua zero. README e documentos de resultados ainda não a registram.
- `contrastes_v4_2.md` diz que, na rodada 5, a reinicialização supera o bilhete por "~0,2 pp" nos cinco conjuntos; o CSV
  (`confirmatorios.csv`) dá de 0,17 a 0,35 pp em quatro conjuntos e 1,55 pp no Bioresponse.

### Manuscrito (Overleaf, `a98af5e`)

- Só a Metodologia está escrita; Resumo, Introdução, Fundamentação, Resultados, Discussão e Conclusão estão vazios.
- A Metodologia descreve só o ruído fixo e lista cinco desvios, "todos anteriores ao teste". Faltam a decisão de 19/11
  (ruído por semente, análise principal), a medição de energia, o diagnóstico de 23/11 e a réplica de 25/11.
- As três figuras têm SHA-256 diferente das de `paper/figuras/` (commit 7a1b01b): foram geradas cerca de 4 minutos antes
  (16/11, 09:00 e 09:04), com largura e texto extraído ligeiramente diferentes. O motivo não foi verificado.
- Edelman et al. (2023) tem fichamento e está no README, mas não em `referencias.bib`.

### Ambiente

- `pdflatex` está disponível; `latexmk` não foi encontrado.
- `checkpoints/` ocupa ≈ 3,7 GB, está fora do Git e foi registrado como existente só nesta máquina (outras cópias não
  foram procuradas).

## 2. Conclusões como registradas em 25/11/2026 (texto original)

Transferidas do `CLAUDE.md`. São as conclusões escritas no README e em `docs/resultados/`, não uma validação delas;
"apoiada" e "contrária" são critérios operacionais. Leia com as ressalvas da seção 3.

- **H1:** apoiada em 4 das 25 combinações: MagicTelescope (rodadas 10, 15 e 21) e house_16H (21).
- **H4:** apoiada nas podas fortes de quatro conjuntos; contrária no Bioresponse (D < 0 a partir da rodada 10).
- **Origem:** a robustez é atribuída à conectividade esparsa, não à estrutura escolhida pela poda.
- **Sensibilidade:** 3 de 50 pontos da H4 mudam de categoria entre os esquemas de ruído; nenhum inverte o sinal.
- **Energia:** 3,09 kWh e 0,304 kg CO2eq; a poda não reduz a energia do treino. Só a GPU é medida; CPU e RAM são
  estimadas.
- **Taxa:** a grade se confirma em 4 de 5 conjuntos; no Bioresponse diverge (+0,011 na validação) → limitação.

## 3. Ressalvas e divergências acrescentadas na revisão de 25/11/2026

Reconferido nesta revisão: estado do Git e do clone do Overleaf igual ao da seção 1, com `CLAUDE.md` e `PENDENCIAS.md`
como únicos arquivos novos.

### 3.1 Réplica do Bioresponse — critério operacional × evidência (local, não versionado)

Fonte: `results/optuna_taxa/replicacao_Bioresponse.json` (25/11/2026, não commitado). Só validação, 309 exemplos.

- **Critério operacional:** ganho médio +0,0065 > 0,005 → "se repete (reforça a limitação)". A regra olha só a média.
- **Evidência:** IC 95% [−0,0129; +0,0207], **que inclui zero**; Wilcoxon p = 0,75; ganho positivo em 3 sementes, nulo em
  1 e negativo em 1 (−0,029). Não é evidência conclusiva em nenhuma direção.
- O ganho de +0,011 do Optuna vem de 2 sementes de seleção, sem IC, e é otimista por construção (nota de 25/11).
- **Decisão necessária:** commit dos arquivos e redação da limitação no manuscrito.

### 3.2 Origem da robustez — protocolo × leitura causal

- **Protocolo:** a nota de 14/11 manda atribuir a robustez à "conectividade esparsa em geral" quando o IC de
  D(bilhete) − D(máscara aleatória) **inclui** zero. A nota não trata do IC abaixo de zero; documentos posteriores
  resumiram a regra como "senão".
- **Evidência** (`results/agregacao_energia_v4_2/`, contraste exploratório, 50 combinações):

| Esquema de ruído | IC acima de zero | IC inclui zero | IC abaixo de zero | Não calculado (colapso) |
|---|---|---|---|---|
| Por semente (`exploratorios.csv`, principal) | 4 | 26 | 14 | 6 |
| Fixo (`exploratorios_ruido_fixo.csv`, sensibilidade) | 2 | 26 | 16 | 6 |

- **Leitura permitida pelo CLAUDE.md:** não há evidência consistente de superioridade do bilhete; isso não demonstra que a
  robustez decorra da conectividade esparsa. Não encontrei correção para comparações múltiplas nos documentos nem no
  código.
- **Trechos com leitura mais forte:** `README.md:32` ("a robustez vem da conectividade esparsa");
  `contrastes_v4_2.md:38` e `:56`; `metodologia_e_resultados.md:17`, `:149` e `:171` ("tão robusta quanto o bilhete, ou
  mais, em 42 das 44", que conta ICs que incluem zero). Também `:169` ("dá a mesma acurácia") e os "empata" da tabela da H1.
- **Manuscrito:** a Metodologia reproduz a regra de 14/11 (`secoes/metodologia.tex:118`).
- **Decisão necessária:** manter a regra como convenção de redação com ressalva, ou registrar nova nota em
  `docs/decisoes/`; e se os trechos acima serão revistos.

### 3.3 Reprodutibilidade — afirmação × evidência

- **Afirmações:** "só se repetem bit a bit na mesma GPU" (`README.md:149`, `metodologia_e_resultados.md:195`); "o mesmo
  treino se repete exatamente na mesma máquina" (`secoes/metodologia.tex:150`); "resultados sem ruído reproduzidos 100%"
  (`contrastes_v4_2.md:50`).
- **Evidência versionada:** `results/energia/reproducao_acc_val.csv`: acurácia de validação (`acc_val_es`) igual em 1.435
  treinos de redes (1.025 sem ruído; 410 com ruído, semente 0), diferença máxima 0.
- **Evidência local, não versionada:** na réplica, a taxa congelada repetiu a acurácia da matriz nas 5 sementes.
- **Relatada em nota:** nos 3 treinos da verificação do teto, "os primeiros 50.000 passos reproduziram o piloto
  exatamente" (nota de 12/11; não reconferido aqui).
- **Alcance:** nesses dois arquivos, compara-se uma métrica, não pesos; a comparação com outra GPU não foi encontrada.
- **Decisão necessária:** se as afirmações serão reformuladas no alcance da evidência.

### 3.4 Reajuste de árvore que não conferiu na repetição com energia

- **Fonte:** `results/energia_v4_2_MiniBooNE/teste/s1/avaliacao.json`, Random Forest, sem ruído:
  `acc_val` 0,92161 × `acc_val_reajuste` 0,92146 (1 exemplo de 6.570); `validacao_confere = false`.
- É 1 dos 150 reajustes da repetição; na matriz original, os 150 conferem. A causa não foi investigada.

### 3.5 Registros de energia da réplica

- `emissions_base_0cf1719a-….csv`: 5 das 10 linhas têm energia zero (soma 5,09 Wh). Não serve para totais.
- `energia.jsonl` soma 10,156 Wh, e `codecarbon.csv` registra 10,157 Wh para a execução.
- Em `energia.jsonl`, as duas taxas de cada semente têm o mesmo nome de tarefa (o script usa `900 + semente` nas duas) e
  `duracao` não é confiável. Que essa repetição de nome seja a causa das linhas zeradas é **hipótese não verificada**.

## 4. Decisões de 25/11/2026

Aplicadas na branch local `revisao-interpretativa-2511`; confira em `git log` o que já foi feito.

| Assunto | Decisão |
|---|---|
| Robustez (3.2) | Nova nota de 25/11, com a de 14/11 preservada; textos reformulados sem leitura causal nem de equivalência |
| Reprodutibilidade (3.3) | Afirmações restritas às métricas comparadas, com universos e exclusões em `docs/resultados/energia_v4_2.md` |
| Réplica do Bioresponse (3.1) | Taxa congelada mantida; cinco arquivos versionados sem edição; `docs/resultados/replica_taxa_bioresponse.md` |
| Registros divergentes (3.4, 3.5) | Documentados; arquivos originais inalterados |
| Manuscrito | Alterações locais preparadas, sem commit no Overleaf |

Continuam em aberto: publicação (push no GitHub e no Overleaf); reescrita das seções de ruído e de execução do manuscrito
para o ruído por semente e a energia; demais seções vazias do manuscrito; figuras divergentes; Edelman et al. na
bibliografia; rótulo "conectividade esparsa" no código da célula 14 do notebook 06 (exige reexecução).

## 5. Parecer metodológico de 07/12/2026

Aplicado em 07/12 ([registro](docs/decisoes/2026-12-07_parecer_metodologico.md)): marcas de densa degenerada nas tabelas, ruído não aninhado entre níveis, frases de sinal, "melhor checkpoint de validação" e frase da energia.

Continuam em aberto para o relatório (15/12): usar a síntese sugerida no parecer; mostrar acurácias absolutas ao lado de D na H4; seções do manuscrito ainda vazias; Edelman et al. na bibliografia.

## 6. Situação em 09/12/2026

- **Nova data de entrega:** relatório no Moodle em 20/12/2026 (antes 15/12); apresentação em 22/12/2026. A menção a 15/12
  na seção 5 fica como registro da data daquele momento.
- **Manuscrito (Overleaf):** as oito seções do modelo do enunciado estão escritas, com resumo, abstract, autores, revisão
  editorial, Tabela 3 reorganizada e figuras H1 e H4 da execução `energia_v4_2`; compila sem erros. Dos itens em aberto
  da seção 5: as acurácias absolutas aparecem ao lado de D (Tabela de acurácias da seção 7) e as seções estão escritas;
  Edelman et al. não entrou na bibliografia; o uso da síntese sugerida no parecer não foi conferido.
- **Repositório:** `4e112ab` (análise exploratória), `a3d3036` (script e figuras de energia) e `209c744` (dois testes da
  auditoria: reset para theta0 e pesos da reinicialização; 105 testes passando).
- **Congelamento:** a tag `entrega-2026-12-15` (no `a3d3036`) foi substituída pela `entrega-2026-12-20`, no commit que
  registra esta seção, para incluir os testes; a seção 6 do relatório cita a tag nova.
