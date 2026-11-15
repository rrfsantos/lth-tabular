# Nota de leitura: densa estreita degenerada (Bioresponse, rodadas 21 e 25)

- **Data:** 14/11/2026, com a matriz em andamento (16 de 25 combinações completas) e **antes de qualquer cálculo do teste da matriz**.
- **Responsável:** Renata Santos.
- **Situação:** em vigor; registrar como desvio do protocolo na Metodologia.

## O problema

A densa estreita (terceiro controle da H1) tem as três camadas ocultas encolhidas pelo mesmo fator, até ter o mesmo número de pesos do bilhete. Quando a entrada tem muitos atributos, a primeira camada concentra quase todos os pesos, e a rede afunila. No Bioresponse (419 atributos), sem ruído:

| Rodada | Pm | Larguras da densa estreita | Pesos |
|---|---|---|---|
| 15 | 3,5% | 30, 15, 8 | 13.156 |
| 21 | 0,9% | 8, 4, **2** | 3.396 |
| 25 | 0,4% | 3, 2, **1** | 1.267 |

Com uma ou duas unidades na última camada oculta, a rede quase não tem capacidade de representação: na rodada 25 ela colapsou numa das três sementes na validação (0,453) e ficou em 0,68–0,69 nas outras duas, contra 0,74–0,77 do bilhete. O bilhete, com o mesmo número de pesos, mantém as 512, 256 e 128 unidades e distribui as conexões entre elas. Nessas rodadas, a comparação mede a arquitetura degenerada, e não a diferença entre o bilhete e uma rede pequena treinada do zero.

## A regra

1. **Critério, igual para todos os conjuntos:** a densa estreita de uma rodada é **degenerada** quando sua última camada oculta tem **2 unidades ou menos**.
2. **Consequência na H1:** o contraste "bilhete − densa estreita" numa rodada degenerada é reportado na tabela, marcado como **não informativo**, e não entra na leitura confirmatória da H1 daquele conjunto. Nas demais rodadas, a regra da H1 (decisão de 11/11) não muda.
3. **Quais casos a regra atinge (sem ruído, onde a H1 é avaliada):** só o Bioresponse nas rodadas 21 e 25. Nos outros quatro conjuntos, a última camada oculta tem de 3 (MiniBooNE, r25) a 11 unidades.
4. **Nos níveis com ruído** (D da densa estreita na H4, que é exploratório), a mesma marca aparece nas tabelas. Ela atinge o Bioresponse nas rodadas 21 e 25, e o MiniBooNE na rodada 25 com +50% e +100%.
5. **Análise de sensibilidade:** a H1 do Bioresponse também é reportada com os contrastes degenerados incluídos, para mostrar que a conclusão não depende da regra.

## Por que uma regra mecânica e não um corte só no Bioresponse

Excluir "o Bioresponse nas rodadas extremas" pela observação seria uma escolha caso a caso. A regra é definida pela arquitetura (largura da última camada oculta, conhecida antes do treino a partir do número de pesos) e vale para qualquer conjunto.

## O que não muda

- Nenhum treino é refeito nem acrescentado. A densa estreita continua com o mesmo desenho em todos os conjuntos.
- Um desenho alternativo (por exemplo, largura mínima nas camadas e ajuste do número de pesos só na primeira) exigiria novos treinos. Fica registrado como limitação e possível extensão.

## Transparência

A regra foi redigida depois de ver a **validação** de 3 a 4 sementes. O problema, porém, é visível só pelas larguras, que o log mostra antes de qualquer acurácia. O **teste** da matriz ainda não foi calculado (a fase de teste só roda depois de todos os treinos).
