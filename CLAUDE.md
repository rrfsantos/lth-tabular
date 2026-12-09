# CLAUDE.md — lth-tabular

Orientações para o Claude Code neste repositório. Responda em português do Brasil.

Projeto final de Deep Learning (Mestrado em Informática, UNIRIO): a hipótese do bilhete de loteria (Frankle e Carbin,
2019) em MLPs para dados tabulares, nos conjuntos do benchmark de Grinsztajn et al. (2022). **Entrega: 20/12/2026; apresentação em 22/12/2026.**

Este arquivo traz orientações permanentes. O que muda com o tempo (pendências, estado do Git, conclusões do momento)
fica em [`PENDENCIAS.md`](PENDENCIAS.md), com a data do diagnóstico.

## Início de cada sessão

Antes de qualquer trabalho, sem presumir que informações datadas continuam válidas:

1. **Git do projeto:** `git status -sb`, `git log --oneline -5`, `git branch -vv` e `git stash list`.
2. **Git do manuscrito**, se a tarefa o envolver: os mesmos comandos em `~/projects/overleaf/lth-artigo`.
3. **Pendências:** leia `PENDENCIAS.md` e reconfira na fonte os itens que afetam a tarefa.
4. **Documentos:** leia as notas de `docs/decisoes/`, os resultados e o código relevantes. Veja se há notas novas.
5. Relate o que mudou em relação ao registrado antes de prosseguir.

A comparação com `origin/` usa a última referência baixada, que pode estar defasada. Não faça `pull` sem autorização.

## Fontes e divergências

Cada fonte responde a uma pergunta diferente; nenhuma tem precedência automática sobre as outras.

| Natureza | Pergunta | Onde |
|---|---|---|
| Protocolo científico aprovado | O que foi decidido fazer? | `docs/decisoes/` |
| Implementação efetiva | O que o código faz? | `src/lth/`, `scripts/`, notebooks (na versão que gerou o resultado) |
| Evidência empírica | O que foi observado? | arquivos originais em `results/` (JSON, CSV, logs) |
| Interpretação | O que se conclui? | `docs/resultados/`, `README.md` |
| Comunicação científica | O que se afirma ao leitor? | manuscrito no Overleaf |

Ao encontrar uma divergência:

1. **Identifique a natureza dela:**
   - protocolo × implementação: desvio não registrado ou erro de código;
   - implementação × evidência: resultado gerado por outra versão (confira assinatura e commit);
   - evidência × interpretação: erro de transcrição, de arredondamento ou leitura além do que os dados sustentam;
   - interpretação × comunicação: manuscrito ou documento desatualizado;
   - mesma natureza: duas notas, dois arquivos ou dois documentos em conflito.
2. **Mostre os dois lados**, com arquivo, linha ou commit, e o que a divergência afeta.
3. **Não corrija nem escolha um lado em silêncio.** Peça decisão quando ela afetar protocolo, resultado, conclusão ou
   texto do manuscrito; nos demais casos, relate e siga.

Uma nota que revoga ou altera outra expressamente não é divergência: é a história do protocolo.

## Regras que não se quebram

**Só com autorização explícita, pedida a cada vez:**

- executar experimentos: treino, teste, busca de árvores, Optuna, réplicas e execução de notebooks;
- instalar, atualizar ou remover pacotes; criar ambientes virtuais;
- `git commit`, `git push`, `git pull`, `merge`, `rebase`, criação ou troca de branch, abertura de PR;
- sobrescrever, mover ou apagar qualquer coisa em `results/`, `checkpoints/` ou `docs/decisoes/`;
- escrever no Overleaf, no GitHub, no Google Drive ou em outro serviço externo.

**Nunca:**

- `git reset --hard`, `git clean`, `git checkout -- <arquivo>`, `git restore`, `git push --force`,
  `git stash drop/pop/clear` ou `git branch -D`: commits, alterações pendentes, branches e stashes são preservados;
- abrir, imprimir ou copiar credenciais (`~/.git-credentials`, `~/.netrc`, `~/.ssh/`, `~/.config/gh/`, `.env`, tokens);
- enviar resultados brutos (`results/`) ou checkpoints (`checkpoints/`, `*.pt`) ao Overleaf;
- usar `--forcar` nos scripts, que ignora as travas de git e de hardware;
- inventar resultados, números, citações ou referências.

Estas regras valem para todos os arquivos, inclusive os não rastreados: resultado local não versionado pode não ter
outra cópia.

## Ambiente

- WSL Ubuntu e VS Code. GPU NVIDIA RTX 4060 Laptop, 8 GB.
- Ambiente virtual **compartilhado** por todos os projetos do mestrado: mudar uma dependência afeta os outros.
- Interpretador obrigatório, sempre pelo caminho absoluto: `/home/suncell13/projects/.python3_12/bin/python`
  - Python 3.12.3, PyTorch 2.5.0 (`2.5.0+cu124`), CUDA 12.4.
  - `lth` está instalado em modo editável, apontando para `src/` deste repositório.
- O `python3` do shell é `/usr/bin/python3`, sem torch nem numpy: não use.
- A seção "Instalação" do README (`python -m venv`, `pip install`) é para outras máquinas; **não a siga aqui**. Os
  comandos `python …` e `pytest` do README devem ser lidos com o interpretador acima (`… -m pytest`).
- A matriz foi gerada nesta GPU e nestas versões (`results/matriz_hardware.json`); não misture com outro hardware.

## Integrações

| Recurso | Onde | Observação |
|---|---|---|
| GitHub | `rrfsantos/lth-tabular` (privado) | remoto `origin`, branch principal `main` |
| Código local | `~/projects/Mestrado/lth-tabular` | repositório próprio, ignorado pelo Git da pasta `Mestrado` |
| Manuscrito | `~/projects/overleaf/lth-artigo` | clone Git do Overleaf; `push` publica no projeto compartilhado |
| Google Drive | conector MCP | só leitura, salvo autorização |

Há um rascunho antigo em `paper/main.tex`; o manuscrito vigente é o do Overleaf. `~/projects/overleaf/sinan-artigo` é
de outro projeto.

## Hipóteses

Reorganizadas em 11/11/2026, antes da matriz (`docs/decisoes/2026-11-11_reorganizacao_hipoteses.md`). A numeração
segue a proposta original.

| | Hipótese | Tipo | Critério |
|---|---|---|---|
| H1 | O bilhete (poda iterativa com volta a θ₀) supera três controles com o mesmo número de pesos: reinicialização, máscara aleatória com θ₀ e MLP densa estreita | Confirmatória | Apoiada, por conjunto e rodada, se os três IC 95% ficam acima de zero |
| H4 | Com +50% e +100% de atributos gaussianos de ruído, o bilhete perde menos acurácia que a MLP densa | Confirmatória (principal) | D = Δruído(MLP densa) − Δruído(bilhete); apoiada se o IC 95% fica acima de zero, contrária se abaixo |
| — | Distância até XGBoost e Random Forest (antiga H2) | Descritiva | Sem afirmação de apoio ou rejeição |
| H5 | Poda barata (one-shot, SNIP) | Fora do escopo | Código mantido |

A antiga H3 (densa estreita) é hoje o terceiro controle da H1.

## Protocolo vigente (v4.2)

- **Conjuntos (OpenML):** electricity 44120, MagicTelescope 44125, house_16H 44123, MiniBooNE 44128, Bioresponse 45019.
- **Partição:** 70% treino (máx. 10.000); o restante, 30% validação e 70% teste (máx. 50.000 cada). Aleatória, não
  estratificada, `semente_divisao = 0`. Transformação quantílica normal ajustada só no treino.
- **Sementes:** inicialização 0 a 4 na avaliação; 100 e 101 reservadas à seleção da taxa.
- **Ruído:** 0, +50% e +100%. Há dois esquemas, **que não se misturam**:
  - por semente (`semente_ruido = semente`), em `energia_v4_2_*`: **análise principal da H4** desde 19/11;
  - fixo (`semente_ruido = 0`), em `matriz_v4_2_*`: análise de sensibilidade.
- **Rede:** MLP 512–256–128, ReLU, Glorot gaussiana, Adam, lote 512, 50.000 iterações sem parada antecipada, validação
  a cada 100. Métricas e pesos do teste vêm do ponto de menor perda de validação; a poda usa os pesos finais.
- **Taxa:** 3×10⁻⁴ nos cinco conjuntos, escolhida na validação entre 3×10⁻⁴, 10⁻³ e 3×10⁻³ (empate até 0,005; vence a
  menor). **Congelada.**
- **Poda:** 25 rodadas, 20% por camada oculta e 10% na saída, vieses fora. Rodadas fixas 5, 10, 15, 21 e 25 (Pm 32,8%,
  10,8%, 3,5%, 0,9% e 0,4%).
- **Árvores:** 20 configurações por busca aleatória, escolhidas na validação.
- **Estatística:** diferenças de acurácia de teste pareadas por semente, por conjunto; IC 95% por bootstrap percentil
  (10.000 reamostragens). Wilcoxon só descritivo (com 5 pares, menor p bilateral = 0,0625).

Regras de leitura:

- **Colapso:** método que prevê uma só classe em ≥ 99% da validação sem ruído não tem D calculado na rodada.
- **Densa estreita degenerada:** última camada oculta com ≤ 2 unidades → contraste não informativo, fora da leitura da
  H1 (reportado também como sensibilidade).
- **Origem da robustez (nota de 14/11, exploratória):** a estrutura do bilhete só é mencionada como origem se o IC de
  D(bilhete) − D(máscara aleatória) ficar acima de zero; se o IC **inclui** zero, a nota manda atribuir à conectividade
  esparsa em geral; ela não trata do IC abaixo de zero. Leia com a nota de 25/11 (limites interpretativos, posterior ao
  teste): é uma regra de redação, não uma demonstração causal (ver "Interpretação dos resultados").
- **Censura:** melhor checkpoint de validação depois de 40.000 iterações censura só velocidade e custo, não a acurácia.

### Separação entre seleção e teste

- Toda escolha usa só a validação. O teste é calculado uma única vez por experimento, depois do `congelamento.json`:
  em 15/11 para `matriz_v4_2_*`, e uma vez, com plano próprio, para `energia_v4_2_*`. **Não recalcule.**
- Mudança de protocolo exige nota datada em `docs/decisoes/`, redigida **antes** do resultado que ela afeta. Não edite
  notas antigas; crie uma nova.
- Análises posteriores ao teste (19, 23 e 25/11) são sempre declaradas como posteriores. O diagnóstico Optuna e a
  réplica do Bioresponse são robustez da escolha da taxa: não refazem H1 nem H4.

## Interpretação dos resultados

**Critério operacional não é evidência conclusiva.** "Apoiada", "contrária", "confirma", "diverge" e "se repete" são
rótulos de regras fixadas antes. Ao usá-los:

- diga qual regra foi atendida e, ao lado, a estimativa, o IC 95%, o número de sementes e a partição;
- se o IC inclui zero, diga isso explicitamente, mesmo que a regra (por exemplo, sobre a média) tenha sido atendida;
- não troque o rótulo por "comprovado", "demonstrado" ou "confirmado estatisticamente";
- lembre as limitações: cinco sementes, uma única partição por conjunto, IC por bootstrap percentil.

Caso de referência: na réplica do Bioresponse, o ganho médio passou do limiar de 0,005 e o veredito operacional foi "se
repete (reforça a limitação)", mas **o IC 95% inclui zero**: a réplica não é evidência estatística conclusiva de que a
outra taxa é melhor, nem de que não é. Cite sempre as duas coisas. Valores em `PENDENCIAS.md`.

**Ausência de evidência não é evidência de ausência.**

- IC que inclui zero não mostra igualdade nem equivalência. Prefira "não se observou diferença conclusiva" a "empata",
  "dá a mesma acurácia" ou "é tão robusto quanto".
- Não observar superioridade do bilhete sobre a máscara aleatória **não demonstra** que a robustez decorra da
  conectividade esparsa. Escreva, por exemplo: "não se observou evidência consistente de que a estrutura selecionada
  pela poda explique a robustez; os dados são compatíveis com um papel da conectividade esparsa, que este desenho não
  isola causalmente".
- Separe os três casos ao relatar um contraste: IC acima de zero, IC que inclui zero e IC abaixo de zero. Um IC abaixo
  de zero é um indício na direção oposta naquele ponto, não ausência de evidência.
- Contrastes exploratórios são apresentados como tal, com a quantidade de comparações feitas. As combinações de conjunto,
  nível e rodada não são observações independentes: contagens delas são descritivas.

## Reprodutibilidade

- Não afirme reprodutibilidade "bit a bit", "exata" ou "100%" sem dizer **o que** foi comparado, em quantos casos, em
  qual ambiente e em qual arquivo. Igualdade de uma métrica não prova igualdade de pesos; o SHA-256 conferido na fase de
  teste prova a integridade dos pesos gravados, não que um novo treino os repita.
- Evidência disponível: `results/energia/reproducao_acc_val.csv` (acurácia de validação da repetição × matriz). Formule
  no alcance dela: "a acurácia de validação coincidiu nos 1.435 treinos comparados, no mesmo equipamento". Os universos e
  as exclusões de cada comparação estão em `docs/resultados/energia_v4_2.md`.
- O código configura o cuDNN como determinístico (`src/lth/train.py`); isso favorece a repetição, mas não a comprova.
- O hash do código de vários módulos de `src/lth/` entra na assinatura dos resultados (`MODULOS` em
  `src/lth/registro.py`). **Mudar até um comentário neles bloqueia a retomada**; as menções antigas a H2 e H3 em
  `baselines.py`, `avaliacao.py` e `metrics.py` são intencionais.
- `ruido.py` e `aggregate.py` ficam fora das assinaturas, mas o que muda neles muda a análise.
- Não edite JSON, CSV, logs, `hashes.json` ou `configuracao.json` à mão.
- `pytest` precisa passar antes de qualquer commit em `src/`. Os testes com internet (`-m rede`) não rodam por padrão.
- Só um processo de medição por vez: o CodeCarbon mede a máquina inteira.

Efeito dos scripts (execute sempre da raiz, com o interpretador absoluto):

| Comando | Efeito |
|---|---|
| `scripts/rodar_matriz.py --status`, `scripts/medir_energia.py --status` | só mostra o que já foi feito |
| `scripts/medir_energia.py --resumo`, `scripts/diagnostico_optuna.py --resumo` | **regrava** tabelas em `results/` |
| `scripts/rodar_matriz.py --fase treino` ou `--fase teste` | **experimento** |
| `scripts/medir_energia.py` e `scripts/diagnostico_optuna.py` **sem argumentos** | **experimento**: começam a treinar |
| `scripts/medir_energia.py --teste`, `scripts/diagnostico_optuna.py --replicar …` ou `--teste-rapido` | **experimento** |

Legado, sem uso na matriz: `scripts/run.py`, `scripts/aggregate.py`, `scripts/plots.py`, `configs/exemplo.yaml`.

## Organização dos resultados

| Caminho | Conteúdo | No Git |
|---|---|---|
| `results/matriz_v4_2_<conjunto>[_ruido050\|_ruido100]/` | Matriz com ruído fixo (12 a 15/11) | sim |
| `results/energia_v4_2_<conjunto>[_ruido050\|_ruido100]/` | Repetição com energia e ruído por semente (18 a 22/11) | sim |
| `<experimento>/<método>/s<semente>/` | `configuracao.json` e um JSON por rodada | sim |
| `<experimento>/congelamento.json`, `teste/s*/avaliacao.json` | Plano congelado e teste (75 arquivos por matriz) | sim |
| `results/agregacao_energia_v4_2/` | CSVs dos contrastes; `*_ruido_fixo.csv` = sensibilidade | sim |
| `results/energia/` | Tabelas de energia e CO2eq | sim |
| `results/optuna_taxa/` | Diagnóstico da taxa e réplica do Bioresponse | sim |
| `results/verificacao_teto/` | Verificação com 100.000 iterações | sim |
| `results/piloto*/`, `results/_descartados/` | Pilotos e descartes; **não usar como resultado** | não |
| `checkpoints/` | Máscaras e pesos, **fora do Git**: trate como cópia única | não |

Notebooks: 06 agrega (contrastes, leituras e sensibilidade) e 08 gera as figuras de `paper/figuras/matriz_*`. O 08 lê
`matriz_v4_2_*`, portanto suas figuras são do **ruído fixo**.

As conclusões do momento estão em `docs/resultados/`, com um retrato datado em `PENDENCIAS.md`. Não as reescreva de
memória: confira na evidência original.

## Rastreabilidade entre resultados e manuscrito

1. Todo número, tabela ou figura do manuscrito tem origem identificada: arquivo em `results/` ou `docs/resultados/`,
   commit e, quando houver, notebook. Registre-a num comentário LaTeX junto ao trecho
   (ex.: `% fonte: results/agregacao_energia_v4_2/confirmatorios.csv, commit 3e7913f`).
2. Resultado ainda não commitado **pode ser analisado**, desde que identificado sempre como **"local, não versionado"**,
   com o caminho e a data do arquivo. Para usá-lo na versão definitiva do manuscrito, peça autorização antes.
3. Diga sempre o esquema de ruído (por semente ou fixo), a partição (validação ou teste) e o tipo da análise
   (confirmatória, exploratória, descritiva ou posterior ao teste). Siga "Interpretação dos resultados".
4. Transcreva com arredondamento coerente e unidade explícita: os CSVs estão em fração; `contrastes_v4_2.md`, em pontos
   percentuais.
5. Para o Overleaf vão apenas texto, tabelas agregadas, figuras finais e bibliografia.
6. Ao atualizar uma figura, compare o SHA-256 com `paper/figuras/`.
7. Referências: só as de `referencias.bib` ou de `docs/fichamentos/`. Não complete DOI, página ou autor de memória;
   uma referência nova é conferida na fonte e proposta antes de entrar.
8. Não afirme o que os dados não sustentam: resultado nulo ou contrário é relatado como tal.

## Informações dinâmicas

Pendências, divergências em aberto, estado do Git e do manuscrito e conclusões do momento ficam em
[`PENDENCIAS.md`](PENDENCIAS.md). Cada registro tem data e pode estar vencido: reconfira antes de agir e não resolva
nenhuma pendência sem autorização. Não registre estados passageiros neste arquivo.
