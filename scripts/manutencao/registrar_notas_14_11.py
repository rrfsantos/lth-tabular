#!/usr/bin/env python3
"""Registra duas notas de leitura (14/11/2026), antes da fase de teste da matriz.

Rode na raiz do repositório:  python3 registrar_notas_14_11.py
Cria em docs/decisoes/:
  2026-11-14_densa_estreita_degenerada.md
  2026-11-14_leitura_robustez_mascara_aleatoria.md
Não muda nenhum código nem treino. Se um arquivo já existir, é mantido como está.
"""
import sys
from pathlib import Path

RAIZ = Path.cwd()
PASTA = RAIZ / "docs" / "decisoes"
if not (RAIZ / "src" / "lth").is_dir():
    sys.exit("Rode este script na raiz do repositório lth-tabular.")

NOTA_DENSA = """# Nota de leitura: densa estreita degenerada (Bioresponse, rodadas 21 e 25)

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
"""

NOTA_ALEATORIA = """# Nota de leitura: robustez da máscara aleatória e a interpretação da H4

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
"""

PASTA.mkdir(parents=True, exist_ok=True)
for nome, texto in (("2026-11-14_densa_estreita_degenerada.md", NOTA_DENSA),
                    ("2026-11-14_leitura_robustez_mascara_aleatoria.md", NOTA_ALEATORIA)):
    arq = PASTA / nome
    if arq.exists():
        print(f"já existe, mantido: {arq.relative_to(RAIZ)}")
    else:
        arq.write_text(texto, encoding="utf-8")
        print(f"criado: {arq.relative_to(RAIZ)}")
print("Pronto. Agora faça o commit e o push (antes da fase de teste).")
