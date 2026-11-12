#!/usr/bin/env python3
"""Registra a emenda do critério do teto (12/11/2026).

Rode na raiz do repositório lth-tabular:  python registrar_emenda.py

1. cria docs/decisoes/2026-11-12_emenda_criterio_teto.md;
2. atualiza o texto da seção 13 do notebook 02 (markdown e a mensagem impressa).

Não muda nenhum módulo de src/ (as assinaturas continuam as mesmas) e não mexe em saídas de notebook:
depois, rode o 02 de novo para que a saída da seção 13 mostre a mensagem nova (tudo é lido do disco).
"""
import json
import sys
from pathlib import Path

RAIZ = Path.cwd()
NB = RAIZ / "notebooks" / "02_treino_e_poda.ipynb"
DOC = RAIZ / "docs" / "decisoes" / "2026-11-12_emenda_criterio_teto.md"

if not (RAIZ / "src" / "lth").is_dir() or not NB.exists():
    sys.exit("Rode este script na raiz do repositório lth-tabular.")

DOC_TEXTO = """# Emenda ao critério do teto de iterações

- **Redigida:** 11/11/2026, antes do primeiro cálculo do teste (11/11, 23:08).
- **Registrada:** 12/11/2026, depois da verificação com 100.000 iterações e antes da matriz definitiva.
- **Responsável:** Renata Santos.
- **Situação:** em vigor a partir da matriz; será apresentada no Marco 2 (22/11).

## O critério original (notebook 02, seção 13, v4.2)

O teto de 50.000 iterações basta se o early stopping de cada rodada cair antes de 80% de `max_iteracoes` (40.000). Rodadas que não cumprirem têm a velocidade censurada **e saem dos contrastes confirmatórios**, entrando só como descrição.

## O problema

No piloto (electricity, semente 0, RTX 4060), 9 rodadas não cumpriram o critério: 15, 16, 18, 19, 20, 21, 22, 24 e 25. Entre elas estão três das cinco rodadas fixas de avaliação (15, 21 e 25).

Aplicada à acurácia, a regra deixaria a H1 e a H4 confirmatórias só nas rodadas 5 e 10. Nessas podas moderadas, por desenho, as sub-redes ainda têm folga e os métodos empatam. As hipóteses ficariam sem teste exatamente onde as diferenças aparecem.

## A verificação (notebook 07)

Critério fixado antes de rodar, no próprio notebook 07: se o ganho de acurácia de validação com o dobro de iterações for de no máximo 0,005 (o limiar de empate da seleção da taxa) nas três rodadas, o teto de 50.000 basta para a acurácia. O notebook entrou no repositório no commit `aa92eff`, em 11/11, antes do cálculo do teste.

O bilhete das rodadas 18, 21 e 25 foi treinado de novo com 100.000 iterações, com o mesmo θ₀ e a mesma máscara, conferida pelo SHA-256:

| Rodada | Pm | acc val até 50.000 | acc val até 100.000 | Ganho |
|---|---|---|---|---|
| 18 | 1,8% | 0,8054 | 0,8100 | +0,0046 |
| 21 | 0,9% | 0,8042 | 0,8045 | +0,0003 |
| 25 | 0,4% | 0,7944 | 0,7984 | +0,0040 |

Os primeiros 50.000 passos reproduziram o piloto exatamente nas três rodadas. O critério foi cumprido: o ganho máximo é +0,0046, abaixo de 0,005. A rodada 18 ficou perto do limiar, e isso será reportado.

## A emenda

1. O critério dos 80% passa a valer **só para as medidas de velocidade e custo**: a iteração do early stopping, as iterações e os segundos. Nas rodadas que não o cumprirem, essas medidas são reportadas como censuradas, sem contraste.
2. Os contrastes de **acurácia** da H1 e da H4 continuam confirmatórios em todas as rodadas fixas (5, 10, 15, 21 e 25), com a censura relatada ao lado de cada rodada.

## Justificativa

- **O teto basta para a acurácia.** Dobrar o treino muda a acurácia de validação em no máximo 0,0046, dentro do limiar de empate fixado antes de rodar.
- **A direção do viés é conhecida.** Um bilhete com o melhor ponto perto do teto ainda pode estar melhorando. A diferença bilhete − controle é, portanto, conservadora (contra o bilhete) e não infla a H1.
- **A regra original esvaziaria as hipóteses.** Aplicada à acurácia, ela deixaria a H1 e a H4 confirmatórias só nas rodadas 5 e 10.

## O que não muda

- Nenhum treino é refeito. As iterações (50.000), a taxa, as rodadas fixas, os níveis de ruído e os métodos continuam os mesmos.
- O código que produz resultados não mudou. As assinaturas continuam as mesmas, e o experimento continua `piloto_v4_2`.
- O `aggregate.py` nunca excluiu rodadas censuradas. A emenda alinha o texto do protocolo ao que o código já fazia.

## Transparência

A emenda foi motivada pelo piloto: uma semente, observação feita só na validação. A redação e o critério da verificação são anteriores ao primeiro cálculo do teste. O registro formal é anterior à matriz definitiva.
"""

ANTIGO_MD = ("Critério, fixado antes de rodar: o teto basta se o early stopping de cada rodada cair antes de 80% de "
             "`max_iteracoes` (40.000). Rodadas que não cumprirem têm a velocidade censurada e saem dos contrastes "
             "confirmatórios, entrando só como descrição.")
NOVO_MD = ("Critério, fixado antes de rodar: o teto basta se o early stopping de cada rodada cair antes de 80% de "
           "`max_iteracoes` (40.000). Rodadas que não cumprirem têm a **velocidade** censurada (iteração do early "
           "stopping, iterações e segundos): essas medidas entram só como descrição.\n"
           "\n"
           "**Emenda (redigida em 11/11, registrada em 12/11, antes da matriz).** Na redação original, as rodadas "
           "censuradas também saíam dos contrastes de **acurácia**. No piloto, isso tiraria as rodadas fixas 15, 21 e "
           "25 e deixaria a H1 e a H4 sem teste onde as diferenças aparecem. A verificação com 100.000 iterações "
           "(notebook 07, critério fixado antes de rodar: ganho ≤ 0,005) deu ganho máximo de +0,0046. O teto basta para a "
           "acurácia, e os contrastes de acurácia continuam confirmatórios em todas as rodadas fixas, com a censura "
           "relatada ao lado. Ver `docs/decisoes/2026-11-12_emenda_criterio_teto.md`.")

ANTIGO_PY = '"Nelas a velocidade é censurada; elas saem dos contrastes confirmatórios e entram como descrição.")'
NOVO_PY = ('"Nelas a velocidade (iteração do ES, iterações, segundos) é censurada e entra só como descrição; "\n'
           '          "os contrastes de acurácia continuam confirmatórios, com a censura relatada "\n'
           '          "(emenda de 12/11: docs/decisoes/2026-11-12_emenda_criterio_teto.md).")')

# 1. documento da decisão
DOC.parent.mkdir(parents=True, exist_ok=True)
if DOC.exists():
    print(f"já existe, mantido: {DOC.relative_to(RAIZ)}")
else:
    DOC.write_text(DOC_TEXTO, encoding="utf-8")
    print(f"criado: {DOC.relative_to(RAIZ)}")

# 2. notebook 02: só o texto da seção 13 (markdown e a mensagem impressa)
nb = json.loads(NB.read_text(encoding="utf-8"))
trocas = {"markdown": (ANTIGO_MD, NOVO_MD), "code": (ANTIGO_PY, NOVO_PY)}
feito = {"markdown": False, "code": False}
for celula in nb["cells"]:
    texto = "".join(celula["source"])
    tipo = celula["cell_type"]
    if tipo not in trocas:
        continue
    antigo, novo = trocas[tipo]
    if novo in texto:
        feito[tipo] = "já estava"
    elif antigo in texto:
        if tipo == "code" and texto.lstrip().startswith("%%writefile"):
            continue  # nunca mexe em módulos de src/
        celula["source"] = texto.replace(antigo, novo).splitlines(keepends=True)
        feito[tipo] = True

for tipo, estado in feito.items():
    if estado is False:
        sys.exit(f"Não achei o texto antigo da seção 13 ({tipo}) no notebook 02. Nada foi gravado no notebook.")

NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"notebook 02, seção 13: markdown {feito['markdown']}, mensagem {feito['code']}")
print("Pronto. Agora rode o 02 de novo (tudo vem do disco) e faça o commit.")
