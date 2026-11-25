# 2026-11-25 · Limites interpretativos do critério de origem da robustez

- **Data:** 25/11/2026, **depois** do teste da matriz (15/11) e do teste da repetição com energia.
- **Responsável:** Renata Santos.
- **Situação:** revisão interpretativa posterior ao teste. Complementa a nota de 14/11
  (`2026-11-14_leitura_robustez_mascara_aleatoria.md`), que é preservada integralmente.

## Contexto

A nota de 14/11 criou o contraste exploratório D(bilhete) − D(máscara aleatória) e uma regra de redação: com IC 95%
acima de zero, o texto pode atribuir a robustez à estrutura selecionada pela poda; com IC que inclui zero, atribui-a à
conectividade esparsa em geral. A nota não trata do IC abaixo de zero. Documentos posteriores resumiram a segunda parte
como "senão" e, em alguns trechos, como conclusão causal ("a robustez vem da conectividade esparsa").

## Esclarecimento

1. A regra de 14/11 é um **critério operacional de redação**. Não é teste de causalidade nem de equivalência.
2. O contraste é lido em quatro categorias, sempre por conjunto, nível e rodada:

| IC 95% de D(bilhete) − D(máscara aleatória) | Evidência sobre a vantagem da estrutura selecionada | Redação |
|---|---|---|
| Acima de zero | Favorável naquele ponto | "o bilhete degradou menos que a máscara aleatória" |
| Abaixo de zero | Contrária naquele ponto | "a máscara aleatória degradou menos que o bilhete" |
| Inclui zero | Inconclusiva | "não se observou diferença conclusiva" |
| Não calculado (colapso) | Não avaliável | "não avaliável: colapso" |

3. **Inconclusivo não é equivalente.** Não se afirma que os métodos empatam, são iguais ou igualmente robustos.
4. **Ausência de superioridade do bilhete não demonstra que a robustez decorra da conectividade esparsa.** A hipótese é
   compatível com parte dos dados. O contraste que a examina mais diretamente é o D da própria máscara aleatória contra
   a MLP densa, também exploratório, e ele não identifica o mecanismo.
5. **As 50 combinações não são observações estatisticamente independentes.** Combinações do mesmo conjunto compartilham a
   partição, as sementes e a MLP densa de referência; os dois níveis de ruído compartilham as redes sem ruído; e as
   rodadas de uma mesma poda derivam umas das outras. As contagens desta nota são **descritivas**: não são teste,
   proporção com inferência nem medida de força da evidência.
6. Os contrastes exploratórios **não receberam correção para comparações múltiplas**. Pontos com menos de cinco sementes,
   por exclusão de colapso, são identificados.
7. Nos textos, esta leitura substitui as formulações causais. Não substitui o critério da H4 (decisão de 11/11).

## Evidência (`results/agregacao_energia_v4_2/`, acurácia de teste, 50 combinações)

| Contraste e esquema de ruído | Acima | Inclui zero | Abaixo | Não avaliável |
|---|---|---|---|---|
| D(bilhete) − D(máscara), por semente (principal) | 4 | 26 | 14 | 6 |
| — só com as cinco sementes | 3 | 24 | 13 | — |
| D(bilhete) − D(máscara), ruído fixo (sensibilidade) | 2 | 26 | 16 | 6 |
| — só com as cinco sementes | 1 | 24 | 15 | — |
| D(máscara aleatória), por semente | 22 | 16 | 6 | 6 |

- **Por rodada** (por semente; acima / inclui zero / abaixo): r5 1/4/5; r10 2/2/6; r15 0/10/0; r21 0/7/3; r25 1/3/0 e 6
  não avaliáveis.
- **Favoráveis** (por semente): Bioresponse +50% r5; house_16H +50% e +100% r10; MiniBooNE +50% r25, este com **duas**
  sementes.
- **Bioresponse:** o D da máscara aleatória não fica acima de zero em nenhuma combinação (5 incluem zero, 5 abaixo).

## O que não muda

- Nenhum experimento, treino, teste, resultado, assinatura ou código. Nada é recalculado.
- Os critérios e as leituras da H1 e da H4, as regras de colapso e da densa estreita degenerada, e o texto de 14/11.

## Transparência

Esta revisão foi escrita com os resultados de teste conhecidos. Ela restringe o que se afirma e não cria critério novo
de apoio. Limitações: cinco sementes, uma partição por conjunto e IC por bootstrap percentil.
