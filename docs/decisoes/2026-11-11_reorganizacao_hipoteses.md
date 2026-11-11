# Decisão: reorganização das hipóteses (v4.2)

- **Data:** 11/11/2026, antes de rodar a matriz definitiva (prevista para 23/11 a 5/12).
- **Responsável:** Renata Santos.
- **Situação:** registrada no repositório; será apresentada ao professor no Marco 2 (22/11) como reorganização, não como corte de experimento.

## O que muda

| Antes (proposta aprovada) | Agora | Experimentos |
|---|---|---|
| H1: bilhete contra reinicialização e máscara aleatória | **H1:** bilhete contra **três** controles: reinicialização, máscara aleatória e MLP densa estreita com o mesmo número de parâmetros ativos | os mesmos |
| H2: fração da distância até as árvores fechada pelo bilhete | **Análise descritiva** de posicionamento frente às árvores (fração da distância e diferença absoluta), sem contraste confirmatório | os mesmos |
| H3: bilhete contra MLP densa estreita | Terceiro controle da H1. A análise por custo efetivo continua descritiva | os mesmos |
| H4: robustez a atributos de ruído (principal) | **H4**, sem mudança | os mesmos |

A numeração original (H1 e H4) é mantida para preservar a correspondência com a proposta aprovada e com o parecer.

## Por quê

1. **A densa estreita responde à mesma pergunta da H1.** A pergunta é se o bilhete é especial ou se qualquer rede com o mesmo número de pesos chegaria lá. A reinicialização e a máscara aleatória atacam a pergunta pelo lado de Frankle e Carbin (2019), e a densa estreita pelo lado de Liu et al. (2019). Juntas, as três tornam a H1 mais exigente: o bilhete precisa vencer as três.
2. **A distância até as árvores depende de uma escolha do protocolo.** O resultado varia com o esforço de busca das árvores (20 tentativas, contra cerca de 400 em Grinsztajn et al.). Um contraste confirmatório que muda com o orçamento de ajuste é frágil. Além disso, a LTH não prevê que a poda feche essa distância. Como contexto, a análise continua no artigo.
3. **Menos contrastes confirmatórios.** Com cinco sementes por conjunto, reduzir as comparações múltiplas melhora a leitura dos intervalos de confiança. O parecer também pediu foco ("concentrar o esforço na qualidade da experimentação").

## O que não muda

- Nenhum treino é removido nem acrescentado: conjuntos, sementes, rodadas fixas, níveis de ruído (0, +50% e +100%), controles, densa estreita e árvores continuam iguais.
- O código que produz resultados não mudou. As assinaturas de `mlp`, `controle`, `densa_estreita`, `arvores`, `selecao_taxa` e `avaliacao` continuam as mesmas, e o experimento continua `piloto_v4_2`.
- Só mudaram a agregação (`src/lth/aggregate.py`, que não entra em nenhuma assinatura), os testes dela e os textos dos notebooks 03 a 06.
- Os comentários dentro de `baselines.py`, `avaliacao.py` e `metrics.py` ainda citam H2 e H3. Eles não foram editados de propósito: esses arquivos entram na assinatura, e mudar até um comentário bloquearia a retomada.

## Critérios de leitura (fixados agora)

- **H1** é apoiada num conjunto quando o IC de 95% das três diferenças pareadas (bilhete − controle) fica acima de zero na mesma rodada fixa. Se o bilhete ganhar só de alguns controles, o artigo diz de quais.
- **H4** é apoiada num conjunto quando o IC de 95% de D = Δ_ruído(MLP densa) − Δ_ruído(bilhete) fica acima de zero. Os D dos controles, o R_ruído e os testes de permutação continuam exploratórios.
- **Árvores:** reportar a fração da distância fechada e a diferença absoluta, sem afirmar apoio ou rejeição.
