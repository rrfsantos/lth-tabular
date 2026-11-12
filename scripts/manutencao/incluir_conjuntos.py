#!/usr/bin/env python3
"""Inclui house_16H e MiniBooNE na matriz (12/11/2026), como recomendado na seleção de datasets de 03/11.

Rode na raiz do repositório:  python3 incluir_conjuntos.py
1. cria docs/decisoes/2026-11-12_inclusao_house16H_MiniBooNE.md;
2. troca a lista CONJUNTOS em scripts/rodar_matriz.py (não mexe em src/: nenhuma assinatura muda).
"""
import sys
from pathlib import Path

RAIZ = Path.cwd()
EXEC = RAIZ / "scripts" / "rodar_matriz.py"
DOC = RAIZ / "docs" / "decisoes" / "2026-11-12_inclusao_house16H_MiniBooNE.md"
if not EXEC.exists():
    sys.exit("Rode este script na raiz do repositório lth-tabular.")

ANTIGA = 'CONJUNTOS = ["electricity", "MagicTelescope", "Bioresponse"]'
NOVA = 'CONJUNTOS = ["electricity", "MagicTelescope", "Bioresponse", "house_16H", "MiniBooNE"]'

TEXTO = """# Decisão: inclusão de house_16H e MiniBooNE na matriz

- **Data:** 12/11/2026, com a matriz em andamento (electricity s0 concluído; MagicTelescope s0 em curso).
- **Responsável:** Renata Santos.
- **Situação:** em vigor; será apresentada no Marco 2 (22/11).

## O que muda

A matriz passa de três para os **cinco conjuntos principais** recomendados na seleção de datasets de 03/11/2026:

| Conjunto | OpenML | Exemplos | Atributos | Papel (seleção de 03/11) |
|---|---|---|---|---|
| electricity | 44120 | 38.474 | 7 | reprodução do piloto, controles e robustez |
| MagicTelescope | 44125 | 13.376 | 10 | replicabilidade entre conjuntos |
| Bioresponse | 45019 | 3.434 | 419 | seletividade das máscaras e limites da H4 |
| **house_16H** | 44123 | 13.488 | 16 | condição intermediária de dimensionalidade |
| **MiniBooNE** | 44128 | 72.998 | 50 | mais atributos com amostra ampla |

Higgs (44129) continua como extensão opcional, só depois da matriz principal e da auditoria.

## Protocolo nos conjuntos novos

Exatamente o mesmo dos três primeiros: 5 sementes (0 a 4), ruído 0, +50% e +100%, poda 25 / 0,20 / 0,10, 50.000 iterações, rodadas fixas 5, 10, 15, 21 e 25, os três controles da H1 (reinicialização, máscara aleatória e densa estreita), árvores com 20 tentativas, taxa escolhida na validação com as sementes 100 e 101. Experimentos `matriz_v4_2_house_16H` e `matriz_v4_2_MiniBooNE`, na mesma RTX 4060.

A seleção de 03/11 sugeria concentrar a densa estreita (então H3) nos três essenciais. Desde a reorganização de 11/11, a densa estreita é o terceiro controle da H1. Para que a H1 seja a mesma hipótese nos cinco conjuntos, ela roda em todos. O custo é pequeno (5 treinos por nível de ruído).

## Por quê

1. **A recomendação é anterior aos resultados.** A seleção de 03/11 já indicava os cinco conjuntos como núcleo. A matriz começou com três porque o plano deixava a decisão de quantos conjuntos entrariam para o Marco 2 (22/11), conforme o custo medido.
2. **O custo medido cabe no prazo.** São cerca de 3,1 h por (semente, conjunto) na RTX 4060, ou ~31 h para os dois conjuntos novos. A matriz completa termina antes do Marco 2 e bem antes do congelamento (09/12).
3. **Cobertura da dimensionalidade.** Com 7, 10, 16, 50 e 419 atributos, a H4 fica avaliada numa progressão sem o salto de 10 para 419.

## Transparência

A decisão foi tomada depois de ver a validação do electricity com a semente 0. Nenhum resultado de house_16H e MiniBooNE tinha sido produzido. Nenhum conjunto sai da matriz, e os critérios de leitura da H1 e da H4 (decisão de 11/11) não mudam. A H1 e a H4 serão relatadas por conjunto, com os cinco conjuntos.

## O que não muda

- O código de `src/` não muda. Só a lista de conjuntos do executor (`scripts/rodar_matriz.py`), que não entra em nenhuma assinatura.
- Os resultados já produzidos (electricity s0 e o que houver do MagicTelescope s0) continuam válidos e são retomados do disco.
"""

DOC.parent.mkdir(parents=True, exist_ok=True)
if DOC.exists():
    print(f"já existe, mantido: {DOC.relative_to(RAIZ)}")
else:
    DOC.write_text(TEXTO, encoding="utf-8")
    print(f"criado: {DOC.relative_to(RAIZ)}")

s = EXEC.read_text(encoding="utf-8")
if NOVA in s:
    print("scripts/rodar_matriz.py: já estava com os cinco conjuntos")
elif ANTIGA in s:
    EXEC.write_text(s.replace(ANTIGA, NOVA), encoding="utf-8")
    print("scripts/rodar_matriz.py: CONJUNTOS agora tem os cinco conjuntos")
else:
    sys.exit("Não achei a lista CONJUNTOS original em scripts/rodar_matriz.py. Nada foi trocado no executor.")
