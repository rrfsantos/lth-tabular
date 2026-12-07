# LTH tabular: Metodologia e Resultados

16/11/2026 · Renata Santos

> **Atualização (24/11/2026).** Este documento descreve a matriz v4.2 com as colunas de ruído fixas
> (`semente_ruido = 0`). Desde 19/11, a análise principal da H4 usa a repetição com energia, em que as colunas de
> ruído são sorteadas com a semente de inicialização; os números dessa análise, a sensibilidade com o ruído fixo e a
> energia estão em [`contrastes_v4_2.md`](contrastes_v4_2.md) e [`energia_v4_2.md`](energia_v4_2.md). As leituras
> da H1 e da H4 se mantêm: na H4, 3 de 50 pontos mudam de categoria do IC entre os dois esquemas; em outros 4, todos na rodada 5, a média de D troca de sinal com o IC
> incluindo zero nos dois esquemas. A
> interpretação da origem da robustez segue a
> [nota de 25/11](../decisoes/2026-11-25_limites_interpretativos_robustez.md), posterior ao teste.

## Resumo

A H1 (bilhete premiado) só foi apoiada em MagicTelescope (rodadas 10, 15 e 21) e house_16H (rodada 21); a H4 (robustez a ruído) foi apoiada em quatro dos cinco conjuntos nas podas fortes e foi contrária no Bioresponse. A matriz definitiva cobriu 5 conjuntos × 5 sementes × 3 níveis de ruído (3.105 treinos de redes e 150 buscas de árvores, cerca de 76 h numa RTX 4060), com o teste calculado uma única vez em 15/11/2026, depois de congeladas as escolhas.

- **H1:** o bilhete raramente vence os três controles ao mesmo tempo. Em Pm moderado (rodadas 5 a 15) a reinicialização e a máscara aleatória em geral não diferem dele de forma conclusiva ou o superam; em Pm extremo (rodadas 21 e 25) ele vence as máscaras, mas a densa estreita ou a reinicialização em geral não diferem dele de forma conclusiva ou o superam.
- **H4:** o bilhete degrada menos que a MLP densa com +50% e +100% de atributos de ruído a partir da rodada 10 (electricity) ou 15 (MagicTelescope, MiniBooNE) e na 21 e 25 (house_16H). No Bioresponse (419 atributos, 2.404 exemplos de treino) degrada mais.
- **Bilhete × máscara aleatória (exploratório, ruído fixo):** o IC de D(bilhete) − D(máscara aleatória) fica acima de zero em 2 combinações, inclui zero em 26 e fica abaixo em 16; isso não demonstra equivalência nem causalidade da conectividade esparsa.
- **Árvores (descritivo):** o bilhete escolhido pela validação fica acima da melhor árvore em MagicTelescope (+0,007) e MiniBooNE (+0,001), não difere de forma conclusiva em house_16H e fica abaixo em electricity (−0,048) e Bioresponse (−0,009).

Neste documento, a numeração das hipóteses segue a proposta e o repositório (H1 e H4).

## Metodologia

O estudo repete, em dados tabulares, o experimento central de Frankle e Carbin (2019): treinar uma rede densa, podar os pesos de menor magnitude, voltar os sobreviventes aos valores iniciais θ₀ e treinar de novo a sub-rede. Os dados e a divisão seguem o benchmark de Grinsztajn et al. (2022). Todas as escolhas usam só a validação; o teste é calculado uma única vez, depois de congeladas as escolhas.

### Hipóteses

Duas hipóteses são confirmatórias, avaliadas em cada conjunto por contrastes pareados entre sementes, definidos antes da matriz.

- **H1 (bilhete premiado).** A sub-rede encontrada pela poda iterativa (o bilhete), treinada a partir de θ₀, supera três controles com o mesmo número de pesos ativos: a mesma máscara com pesos reinicializados, uma máscara aleatória com θ₀ e uma MLP densa estreita. É uma operacionalização própria deste projeto: Frankle e Carbin (2019) definem o bilhete pela capacidade de igualar a rede densa original em número semelhante de iterações, não pela superioridade simultânea sobre controles. O apoio ou a falta de apoio à H1 se refere a esse critério mais exigente.
- **H4 (robustez a atributos irrelevantes).** Com atributos gaussianos de ruído acrescentados aos dados, o bilhete perde menos acurácia que a MLP densa sem poda.

A numeração segue a proposta original, que tinha cinco hipóteses. A reorganização de 11/11/2026, feita antes da matriz, incorporou a antiga H3 (densa estreita) à H1 e transformou a antiga H2 (distância até as árvores) em análise descritiva; a H5 (métodos de poda baratos) ficou fora do escopo.

### Conjuntos de dados e partições

Cinco conjuntos de classificação binária com atributos numéricos, da versão processada do benchmark no OpenML, cobrindo de 7 a 419 atributos. O Bioresponse tem razão atributos/exemplos de cerca de 0,12, acima do limite de 0,1 do benchmark, e entra como caso deliberado de alta dimensionalidade relativa.

| Conjunto | OpenML | Exemplos | Atributos | Treino | Validação | Teste |
| --- | --- | --- | --- | --- | --- | --- |
| electricity | 44120 | 38.474 | 7 | 10.000 | 3.463 | 8.079 |
| MagicTelescope | 44125 | 13.376 | 10 | 9.363 | 1.204 | 2.809 |
| house_16H | 44123 | 13.488 | 16 | 9.442 | 1.214 | 2.832 |
| MiniBooNE | 44128 | 72.998 | 50 | 10.000 | 6.570 | 15.329 |
| Bioresponse | 45019 | 3.434 | 419 | 2.404 | 309 | 721 |

A divisão segue o benchmark: 70% das linhas para treino, truncado em 10.000; os 30% restantes divididos em validação (30%) e teste (70%), cada um truncado em 50.000. A divisão é aleatória, não estratificada, com semente fixa (`semente_divisao = 0`), e todos os métodos e sementes veem as mesmas linhas. No electricity, que tem ordem temporal, isso mede desempenho no regime IID da amostra, não previsão do futuro. Os atributos passam por transformação quantílica para normal, ajustada só no treino.

### Atributos de ruído (H4)

Cada conjunto é repetido com +50% e +100% de atributos de ruído: colunas gaussianas padrão, independentes do alvo, em número igual a metade ou ao total dos atributos originais (de 7 para 11 e 14 no electricity; de 419 para 629 e 838 no Bioresponse). As colunas são geradas com semente fixa (`semente_ruido = 0`), antes da divisão e da normalização, e são as mesmas para as cinco sementes. Na repetição com energia (desde 19/11), as colunas passam a ser sorteadas com a semente de inicialização, para que o intervalo de confiança inclua a variação do ruído; essa mudança foi decidida em 19/11, depois do teste da matriz (15/11). Em ambos os esquemas, as colunas de +50% não são um subconjunto das de +100%: `standard_normal((n_linhas, n_ruido))` preenche a matriz linha a linha, e a mesma semente gera realizações diferentes para larguras diferentes. O pareamento entre métodos vale dentro de cada nível; na progressão de +50% para +100%, variam a quantidade e a realização do ruído. Na repetição com energia, a semente do treino e a do ruído variam juntas, e suas contribuições à dispersão não se separam. Todo o experimento (poda, controles, densa estreita e árvores) é repetido em cada nível.

### Modelo e treinamento

MLP com camadas ocultas de 512, 256 e 128 neurônios, ReLU, saída de duas classes, pesos Glorot gaussiana e vieses nulos. Adam, entropia cruzada, lotes de 512 e 50.000 iterações sem parada antecipada (paciência desativada), com a validação avaliada a cada 100 iterações. O ponto de menor perda de validação (o melhor checkpoint de validação; em registros antigos, "early stopping") fornece as métricas e os pesos usados no teste; a poda usa os pesos finais, como no artigo original. Na fase piloto, dobrar o treino nas podas mais fortes mudou a acurácia de validação em no máximo 0,0046, abaixo do limiar de 0,005 fixado antes.

A taxa de aprendizado é escolhida por conjunto, só na validação, entre 3×10⁻⁴, 10⁻³ e 3×10⁻³, com a MLP densa sem ruído e duas sementes reservadas (100 e 101). Taxas a até 0,005 da melhor contam como empate, e vence a menor. A escolhida foi 3×10⁻⁴ nos cinco conjuntos, a menor taxa da grade, em parte por efeito dessa regra de desempate; o diagnóstico com Optuna (23/11) examinou taxas abaixo e acima da grade. Cada configuração usa cinco sementes de inicialização (0 a 4); a variabilidade relatada é a do treino sob uma partição fixa, não a incerteza total de amostragem.

### Poda iterativa com reinicialização

Por 25 rodadas: treinar a partir de θ₀ com a máscara atual; remover, em cada camada, 20% dos pesos ativos de menor valor absoluto (10% na saída); voltar os sobreviventes a θ₀. Os vieses não são podados. As comparações usam cinco rodadas fixas, definidas antes dos resultados:

| Rodada | 5 | 10 | 15 | 21 | 25 |
| --- | --- | --- | --- | --- | --- |
| Pm (pesos restantes) | 32,8% | 10,8% | 3,5% | 0,9% | 0,4% |

Como a poda é por camada, o Pm de uma rodada praticamente não muda entre níveis de ruído (diferença máxima de 0,01 ponto percentual).

### Controles

- **Reinicialização:** mesma máscara do bilhete, pesos novos sorteados. Isola o papel de θ₀.
- **Máscara aleatória:** pesos θ₀, máscara sorteada com o mesmo número de pesos por camada. Isola o papel da estrutura encontrada pela poda.
- **MLP densa estreita:** rede sem poda com as três camadas ocultas encolhidas pelo mesmo fator até ter o mesmo número de pesos do bilhete, treinada do zero por 50.000 iterações (Liu et al., 2019). Isola o papel do número de parâmetros.

### Árvores (análise descritiva)

XGBoost e Random Forest com busca aleatória de 20 configurações cada, escolhidas pela validação. O orçamento é bem menor que o do benchmark, por isso a comparação é só descritiva: a distância entre o bilhete escolhido pela validação (rodada de maior acurácia de validação) e a melhor árvore pela validação.

### Separação entre seleção e teste

Os pesos do melhor checkpoint de validação de cada rede são gravados com hash SHA-256. Concluídos os treinos, o plano de avaliação é congelado em arquivo e só então o teste é calculado: cada rede é reconstruída, o hash conferido e a acurácia de validação recalculada precisa coincidir com a do treino; as árvores são reajustadas com os hiperparâmetros gravados e conferidas na validação. São 72 pontos de teste por conjunto e semente.

### Contrastes e análise estatística

Todos os contrastes são diferenças de acurácia de teste pareadas por semente, em cada conjunto, sem combinar conjuntos. Para cada um são relatados média, desvio e IC 95% por bootstrap percentil (10.000 reamostragens das sementes). O Wilcoxon é só descritivo: com cinco pares, o menor p bilateral possível é 0,0625.

- **H1:** em cada rodada fixa, sem ruído, calculam-se bilhete − reinicialização, bilhete − máscara aleatória e bilhete − densa estreita. Apoiada quando os três ICs ficam inteiramente acima de zero.
- **H4:** D = Δruído(MLP densa) − Δruído(bilhete), em que Δruído é a perda de acurácia entre o nível sem ruído e o nível com ruído, e a MLP densa é a rodada 0. D > 0 indica que o bilhete degrada menos. Apoiada quando o IC de D fica acima de zero; contrária quando fica abaixo.
- **Exploratórias:** o D de cada controle e o contraste D(bilhete) − D(máscara aleatória).

Regras de leitura, fixadas antes do cálculo do teste:

1. **Colapso:** um método que, sem ruído, prevê uma única classe em 99% ou mais da validação está colapsado naquela rodada, e seu D não é calculado.
2. **Densa estreita degenerada:** com a última camada oculta de 2 unidades ou menos, o contraste bilhete − densa estreita é não informativo e fica fora da leitura da H1 (que também é apresentada com ele, como sensibilidade). Sem ruído, atinge só o Bioresponse nas rodadas 21 e 25 (larguras 8–4–2 e 3–2–1). Com ruído, nos D exploratórios, atinge também o Bioresponse (r21 e r25) e o MiniBooNE na rodada 25 (larguras 10–5–2 e 8–4–2). Até 07/12, as tabelas geradas pelas primeiras células do notebook 06 não traziam essas marcas; os números não mudaram.
3. **Origem da robustez (nota de 14/11):** o IC de D(bilhete) − D(máscara aleatória) acima de zero permite atribuí-la à estrutura do bilhete; o IC que inclui zero leva, por regra de redação, à conectividade esparsa em geral. A nota de 25/11, posterior ao teste, esclarece que isso não demonstra causalidade nem equivalência e separa evidência favorável, contrária e inconclusiva.

Rodadas cujo melhor checkpoint de validação cai depois de 40.000 iterações (80% do teto) têm velocidade e custo relatados como censurados; os contrastes de acurácia não são afetados.

### Desvios do protocolo

Os de 11 a 14/11 foram registrados no repositório antes do cálculo do teste da matriz; os de 19, 23 e 25/11 são posteriores ao teste, declarados como tal.

| Data | Decisão | Motivo e momento |
| --- | --- | --- |
| 07/12/2026 | Correções do parecer metodológico: marcas de densa degenerada nas tabelas, ruído não aninhado entre níveis, terminologia e frases de sinal | Posterior ao teste; nenhum número de contraste muda ([registro](../decisoes/2026-12-07_parecer_metodologico.md)) |
| 25/11/2026 | Limites interpretativos da regra de origem da robustez | Posterior ao teste; preserva a nota de 14/11 e não altera experimentos |
| 25/11/2026 | Réplica da taxa no Bioresponse (sementes 0 a 4, só validação) | Posterior ao teste, com regra fixada antes da execução; taxa congelada mantida, H1 e H4 inalteradas |
| 23/11/2026 | Diagnóstico da taxa de aprendizado com Optuna (TPE de 10⁻⁵ a 10⁻², mesmo critério da seleção) | Pergunta do orientador; depois do teste, sem alterar H1 nem H4 (análise de robustez da escolha) |
| 19/11/2026 | Colunas de ruído sorteadas com a semente de inicialização, na repetição com energia | Sugestão do orientador; experimento novo com teste próprio, depois do teste da matriz; ruído fixo fica como sensibilidade |
| 14/11/2026 | Contraste exploratório D(bilhete) − D(máscara aleatória) e regra de atribuição da robustez | Observação na validação, com a matriz em andamento; o critério confirmatório da H4 não mudou |
| 14/11/2026 | Regra da densa estreita degenerada | Larguras visíveis no registro do treino; depois da validação de 3 a 4 sementes, antes do teste |
| 12/11/2026 | Inclusão de house_16H e MiniBooNE (cinco conjuntos em vez de três) | Recomendação da seleção de conjuntos de 03/11; antes de qualquer resultado deles |
| 12/11/2026 | Emenda ao critério do teto: a censura dos 80% vale só para velocidade e custo | A regra original tiraria das hipóteses as rodadas 15, 21 e 25; antes da matriz |
| 11/11/2026 | Reorganização das hipóteses: densa estreita como terceiro controle da H1; distância até as árvores como descritiva | Concentrar os contrastes confirmatórios; antes da matriz |

## Resultados

Os 1.800 pontos de teste (5 conjuntos × 5 sementes × 3 níveis × 24 avaliações) passaram nas conferências de hash e de recálculo da validação a partir dos pesos gravados (redes) ou do reajuste (árvores). Todos os valores abaixo são acurácia de teste; os intervalos são IC 95% por bootstrap sobre as cinco sementes.

### H1: bilhete contra os três controles

A H1 foi apoiada em 4 das 25 combinações de conjunto e rodada: MagicTelescope nas rodadas 10, 15 e 21 e house_16H na 21. Nas demais, pelo menos um controle não difere de forma conclusiva (IC contendo zero) ou fica acima do bilhete (IC abaixo de zero).

| Conjunto | Rodada 5 (Pm 32,8%) | Rodada 10 (10,8%) | Rodada 15 (3,5%) | Rodada 21 (0,9%) | Rodada 25 (0,4%) |
| --- | --- | --- | --- | --- | --- |
| MagicTelescope | Não: empata MA; perde RE | **Apoiada** | **Apoiada** | **Apoiada** | Não: empata RE; perde DE |
| house_16H | Não: perde MA, RE | Não: empata DE; perde MA, RE | Não: empata MA | **Apoiada** | Não: empata DE |
| electricity | Não: empata DE; perde MA, RE | Não: empata MA | Não: empata MA, RE | Não: empata DE | Não: perde DE |
| MiniBooNE | Não: empata DE, MA; perde RE | Não: perde MA, RE | Não: empata MA, RE | Não: empata DE, RE | Não: empata DE |
| Bioresponse | Não: empata DE, MA; perde RE | Não: empata RE; perde MA | Não: empata MA, RE | Não: empata RE (DE não informativa) | Não: empata RE (DE não informativa) |

RE = reinicialização; MA = máscara aleatória; DE = MLP densa estreita. "Perde" = IC do contraste inteiramente abaixo de zero. "Empata" = IC inclui zero: ausência de diferença conclusiva, não equivalência.

- **Pm moderado (rodadas 5 a 15):** as diferenças são pequenas (em geral abaixo de 0,01) e a reinicialização e a máscara aleatória em geral não diferem do bilhete de forma conclusiva ou o superam. Na rodada 5, a reinicialização fica acima do bilhete nos cinco conjuntos (−0,0017 a −0,0155).
- **Pm extremo (rodadas 21 e 25):** a máscara aleatória colapsa (acurácia média de 0,49 a 0,62 na rodada 25) e o bilhete a vence por 0,13 a 0,36. O que impede a H1 é a densa estreita, que na rodada 25 supera o bilhete em MagicTelescope (−0,039) e electricity (−0,015), ou a reinicialização, cujo IC inclui zero.
- **Sensibilidade:** incluir as densas estreitas degeneradas do Bioresponse não muda nenhuma leitura, porque a reinicialização já tem IC que inclui zero nessas rodadas.

### H4: robustez a atributos de ruído

A H4 foi apoiada nas rodadas de poda forte em quatro conjuntos e foi contrária no Bioresponse, nos dois níveis de ruído. D cresce com a poda: o bilhete da rodada 25 perde de 0,013 a 0,054 menos acurácia que a MLP densa nesses quatro conjuntos.

![D = perda da MLP densa com ruído − perda do bilhete, média e IC 95% por conjunto, nível de ruído e rodada](figuras/h4_D_por_rodada.png)

*Fonte: fase de teste de 15/11/2026 (results/matriz_v4_2_\*), 5 conjuntos × 2 níveis × 5 rodadas.*

- **Apoiada:** electricity a partir da rodada 10; MagicTelescope e MiniBooNE a partir da 15; house_16H nas rodadas 21 e 25 (e na 10, com +50%).
- **Contrária:** Bioresponse a partir da rodada 10, com D entre −0,010 e −0,042; e MagicTelescope com +100% na rodada 5 (D = −0,006).
- **Inconclusiva:** a rodada 5 em quase todos os conjuntos, a rodada 10 em MagicTelescope e MiniBooNE e, em house_16H, a rodada 15 e a 10 com +100%.

### Origem da robustez (exploratório)

Pela nota de 25/11, o contraste é lido como favorável, contrário, inconclusivo ou não avaliável; as combinações não são independentes e as contagens são descritivas. Das 44 combinações em que o contraste D(bilhete) − D(máscara aleatória) pôde ser calculado, o IC ficou acima de zero em só 2 (Bioresponse +100% na rodada 5; MiniBooNE +50% na rodada 25, com duas sementes), incluiu zero em 26 (inconclusivas) e ficou abaixo de zero em 16, 12 delas nas rodadas 5 e 10: ali a máscara aleatória degradou menos que o bilhete. As 6 combinações restantes ficam de fora porque, na rodada 25, a máscara aleatória colapsa sem ruído em MagicTelescope, electricity e house_16H.

### Comparação com as árvores (descritiva)

Sem ruído, o bilhete escolhido pela validação fecha parte da distância entre a MLP densa e a melhor árvore, mas só a supera onde a MLP densa já tinha desempenho próximo (diferença média de até 0,001).

| Conjunto | MLP densa − melhor árvore | Bilhete escolhido − melhor árvore | IC 95% (bilhete) |
| --- | --- | --- | --- |
| MagicTelescope | −0,001 | +0,007 | [+0,002; +0,012] |
| MiniBooNE | +0,000 | +0,001 | [+0,000; +0,002] |
| house_16H | −0,005 | −0,001 | [−0,006; +0,002] |
| Bioresponse | −0,022 | −0,009 | [−0,016; −0,003] |
| electricity | −0,057 | −0,048 | [−0,050; −0,045] |

Com busca de 20 configurações por árvore, estas distâncias tendem a favorecer as redes em relação ao benchmark original.

## Discussão e limitações

Em dados tabulares, a poda iterativa produz sub-redes muito esparsas que treinam bem e resistem melhor a atributos irrelevantes, mas o "bilhete premiado" no sentido estrito, que vence os três controles, aparece só em faixas estreitas de Pm em dois conjuntos.

- **Em Pm moderado não se observou vantagem consistente de θ₀ nem da máscara.** Até a rodada 15, os contrastes com a reinicialização e com a máscara aleatória variam entre favoráveis, inconclusivos e contrários. O padrão é compatível com o que Liu et al. (2019) observaram em visão com taxas de aprendizado maiores, sem demonstrar equivalência.
- **Na poda extrema, o bilhete supera a máscara aleatória, cuja acurácia cai** (na rodada 25, com colapso em sementes de quatro conjuntos); a vantagem sobre a MLP densa estreita não é consistente.
- **Não se observou evidência consistente de que a estrutura da poda explique a robustez.** Das 44 combinações avaliáveis (ruído fixo), 2 são favoráveis, 26 inconclusivas e 16 contrárias. Os dados são compatíveis com um papel da conectividade esparsa, que este desenho não isola causalmente.
- **Bioresponse é a exceção:** com 419 atributos e 2.404 exemplos de treino, o bilhete perde mais acurácia com ruído que a MLP densa.

Limitações:

- Cinco sementes e uma única partição por conjunto: os ICs refletem a variabilidade do treino, não a da amostra.
- Uma única arquitetura (512–256–128) e uma única taxa de aprendizado (3×10⁻⁴), escolhida na MLP densa sem ruído; o diagnóstico com Optuna (23/11) confere se a grade deixou de fora uma taxa melhor. No Bioresponse, a [réplica](replica_taxa_bioresponse.md) de 25/11 atendeu ao critério operacional (ganho médio de +0,0065 > 0,005), mas o IC 95% inclui zero.
- Árvores com busca de 20 configurações, bem menor que a do benchmark; orçamentos e espaços de busca diferem dos das redes, por isso a comparação usa diferenças absolutas.
- 25 combinações na H1 e 50 na H4, sem correção por multiplicidade; o critério é o IC 95% de cada contraste, não significância global a 5%.
- Resultado específico a atributos gaussianos acrescentados ao treino e à avaliação, a uma divisão aleatória (no electricity, que tem ordem temporal, isso mede interpolação e não previsão futura) e à acurácia como métrica.
- Duas regras de leitura (densa degenerada e origem da robustez) foram fixadas em 14/11, com a matriz em andamento, embora antes do teste. A nota de 25/11 sobre os limites da regra de robustez é posterior ao teste.

## Reprodutibilidade

Todos os números deste documento vêm do repositório privado rrfsantos/lth-tabular, no commit 7a1b01b (16/11/2026), e são regenerados pelo notebook 06.

| Item | Onde está |
| --- | --- |
| Execução da matriz | `scripts/rodar_matriz.py`; registro em `results/matriz_log.txt`; equipamento em `results/matriz_hardware.json` |
| Resultados de teste | `results/matriz_v4_2_*/teste/s0` a `s4/avaliacao.json` (75 arquivos, commit 12276a3) |
| Plano congelado | `results/matriz_v4_2_*/congelamento.json` (15/11/2026, 15:25) |
| Contrastes e leituras | `notebooks/06_agregacao.ipynb` e `src/lth/aggregate.py` (commits 465bf9c e 8ac2e76) |
| Figuras | `notebooks/08_figuras.ipynb` e `paper/figuras/matriz_*.pdf` (commit 7a1b01b) |
| Decisões e desvios | `docs/decisoes/` (11/11, 12/11, 14/11, 19/11, 23/11 e 25/11) |
| Repetição com energia | `results/energia_v4_2_*`, `results/energia/` e `docs/resultados/energia_v4_2.md` (commit 5965f98) |

Para regenerar: rodar o notebook 06 e depois o 08, na raiz do repositório. A matriz foi gerada na RTX 4060 Laptop (PyTorch 2.5.0, CUDA 12.4). Nesse equipamento, a acurácia de validação coincidiu nos 1.435 treinos comparados com a repetição; não se afirma igualdade de pesos, de máscaras nem entre equipamentos. Também coincidiu a acurácia de teste nos 840 pontos comparáveis; um reajuste de Random Forest divergiu na validação.

## Referências

- Frankle, J.; Carbin, M. The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks. ICLR, 2019.
- Grinsztajn, L.; Oyallon, E.; Varoquaux, G. Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks, 2022.
- Liu, Z.; Sun, M.; Zhou, T.; Huang, G.; Darrell, T. Rethinking the Value of Network Pruning. ICLR, 2019.
