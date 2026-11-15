# Nota de leitura: robustez da máscara aleatória e a interpretação da H4

- **Data:** 14/11/2026, com a matriz em andamento (16 de 25 combinações completas) e **antes de qualquer cálculo do teste da matriz**.
- **Responsável:** Renata Santos.
- **Situação:** em vigor; registrar como desvio do protocolo na Metodologia.

## A observação (validação, 3 a 4 sementes por conjunto)

Com +100% de atributos de ruído, a máscara aleatória perde tanto quanto o bilhete, ou menos, nas podas moderadas. Na rodada 15, a perda de acurácia de validação foi:

| Conjunto | MLP densa | Bilhete | Máscara aleatória | Densa estreita |
|---|---|---|---|---|
| electricity | −0,034 | −0,008 | −0,007 | −0,040 |
| MagicTelescope | −0,017 | −0,011 | −0,002 | −0,023 |
| house_16H | −0,016 | −0,005 | −0,002 | −0,019 |
| MiniBooNE | −0,017 | −0,009 | −0,009 | −0,019 |

A densa estreita, com o mesmo número de pesos, perde como a MLP densa. Então a robustez não vem do número de pesos, mas também não parece exclusiva do bilhete: uma rede larga com poucas conexões, mesmo sorteadas, já é robusta nessas podas. O que o bilhete tem de próprio aparece nas podas extremas (r21 e r25), onde a máscara aleatória colapsa.

## A decisão

1. **O critério confirmatório da H4 não muda** (decisão de 11/11): a H4 é apoiada num conjunto quando o IC de 95% de D = Δ_ruído(MLP densa) − Δ_ruído(bilhete) fica acima de zero.
2. **Acrescenta-se um contraste exploratório, pré-especificado agora:** D(bilhete) − D(máscara aleatória), por rodada fixa e nível de ruído, pareado por semente, com o mesmo IC por bootstrap e o mesmo teste de Wilcoxon dos outros contrastes. Rodadas em que a máscara aleatória colapsou seguem a regra de exclusão por colapso já em vigor.
3. **Regra de redação, fixada antes do teste:**
   - Se o IC de D(bilhete) − D(máscara aleatória) ficar acima de zero numa rodada, o texto pode atribuir a robustez à **estrutura selecionada pela poda** naquela rodada.
   - Se o IC incluir zero, o texto atribui a robustez à **conectividade esparsa em geral**, e não à seleção feita pelo bilhete.
   - A afirmação de "seletividade estrutural" (o bilhete preservar preferencialmente conexões de atributos informativos) só é feita com base na fração de conexões de ruído que sobrevivem, já calculada como descritiva, e não a partir de D.
4. **Bioresponse:** na validação, o bilhete perde mais que a MLP densa em todas as sementes (D < 0). Nada muda no protocolo. Se o teste confirmar, a H4 é reportada como **não apoiada** nesse conjunto, com a hipótese (não testada) de que a poda por magnitude não separa ruído de atributos reais quando há muitos atributos e poucas linhas.

## O que não muda

- Nenhum treino, código de treino ou assinatura. O novo contraste é calculado no notebook 06 (`aggregate.py`, que não entra em nenhuma assinatura).
- Os critérios da H1 e da H4 (decisão de 11/11) e a emenda do teto (12/11).

## Transparência

A observação vem da **validação** de 3 a 4 sementes. O **teste** da matriz ainda não foi calculado. O contraste novo é exploratório e não altera o que conta como apoio à H4.
