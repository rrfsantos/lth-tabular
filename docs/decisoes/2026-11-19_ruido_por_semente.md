# 2026-11-19 · Colunas de ruído sorteadas com a semente de inicialização (H4)

## Contexto

Na matriz v4.2, as colunas de ruído da H4 foram sorteadas uma única vez (`semente_ruido = 0`) e repetidas nas cinco sementes de inicialização. Assim, os intervalos de confiança pareados da H4 refletem só a variação da inicialização e do treino, e não a de qual conjunto de colunas de ruído foi sorteado.

Em 19/11/2026, o orientador (Prof. Pedro Moura) observou que o ideal é gerar os atributos de ruído com várias sementes, para que o intervalo de confiança inclua essa variação.

## Decisão

Nos níveis com ruído (+50% e +100%), a semente do ruído passa a ser a semente de inicialização: `semente_ruido = semente` (0 a 4). Dentro de cada semente, os três níveis e todos os modelos continuam usando as mesmas colunas, e o desenho continua pareado.

- **O que não muda:** o nível sem ruído (H1) e a semente 0 em todos os níveis, cujos treinos são idênticos aos da matriz v4.2.
- **O que é novo:** os níveis +50% e +100% das sementes 1 a 4. Eles são treinados na repetição com medição de energia (`scripts/medir_energia.py`, pastas `energia_v4_2_*`) e têm fase de teste própria (`--teste`).
- **Critério da H4:** sem mudança. D = Δ_ruído(MLP densa) − Δ_ruído(bilhete), IC 95% por bootstrap pareado entre sementes; apoiada se o IC ficar acima de zero, contrária se ficar abaixo. As regras de colapso, da densa estreita degenerada e de atribuição da robustez (14/11) continuam valendo.

## Implementação

- `src/lth/ruido.py`, `config_do_nivel()`: com `ruido_por_semente` na configuração, os níveis com ruído usam `semente_ruido = semente`. O módulo não entra na assinatura do código, e o campo `sementes.ruido` da assinatura muda só onde o sorteio muda, de modo que a semente 0 e o nível 0 continuam reconhecidos como já feitos.
- `scripts/medir_energia.py`: liga `ruido_por_semente`, tira os níveis com ruído das sementes 1 a 4 da conferência de reprodução e acrescenta a opção `--teste`.
- A matriz v4.2 (`matriz_v4_2_*`) e o teste de 15/11 não são alterados.
- Os treinos de electricity s1 com ruído já feitos na repetição (com o ruído antigo) foram movidos para `_descartados/` e são refeitos.

## Como relatar

- É um desvio do protocolo decidido depois do teste de 15/11, por sugestão do orientador, sem mudança de critério. Entra na tabela de desvios do relatório.
- A H4 com ruído por semente passa a ser a análise principal; a da matriz v4.2 (ruído fixo) fica como análise de sensibilidade.
- A H1 (sem ruído) não é afetada.

---

**Correção de 07/12/2026** ([registro](2026-12-07_parecer_metodologico.md)). A frase "os três níveis e todos os modelos continuam usando as mesmas colunas" é imprecisa quanto aos níveis: dentro de cada semente e de cada nível, todos os modelos usam as mesmas colunas, mas as colunas de +50% não são um subconjunto das de +100%, porque `standard_normal((n_linhas, n_ruido))` gera realizações diferentes para larguras diferentes. O pareamento entre métodos continua valendo em cada nível; a progressão entre níveis mistura quantidade e realização do ruído.
