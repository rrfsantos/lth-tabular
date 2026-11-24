# Diagnóstico da taxa de aprendizado com Optuna (23/11/2026; registro em docs/decisoes/2026-11-23_diagnostico_optuna.md).
#
# Pergunta (do orientador): a grade (3e-4, 1e-3, 3e-3) da seleção preliminar deixou de fora uma taxa claramente
# melhor? A taxa escolhida foi 3e-4 nos 5 conjuntos, que é a ponta de baixo da grade.
#
# Protocolo, definido antes de rodar:
#   - por conjunto, uma busca TPE (Optuna, semente 0) na taxa, em escala log, de 1e-5 a 1e-2;
#   - mesmo treino e mesmo critério da seleção (lth.selecao): MLP densa, dados sem ruído, sementes de
#     inicialização 100 e 101, objetivo = acurácia média de validação no ponto de early stopping;
#   - os 3 pontos da grade entram no estudo como tentativas já feitas (lidas de matriz_v4_2_*/selecao_taxa,
#     mesmas sementes e treino determinístico), e o TPE faz N_NOVAS tentativas novas;
#   - o teste não é lido;
#   - veredito por conjunto: "confirma" se a melhor taxa do Optuna supera a escolhida por no máximo EMPATE
#     (0,005, o mesmo limiar da seleção); "diverge" se supera por mais. Um "diverge" não muda a análise
#     confirmatória (H1, H4), que segue com a taxa congelada; vai para o relatório como limitação.
#
# Este módulo só tem a parte que não treina (decisão e leitura da grade), para poder ser testada sozinha.

import json
from pathlib import Path

from lth.selecao import EMPATE, SEMENTES

LIMITES = (1e-5, 1e-2)   # espaço de busca da taxa (escala log)
N_NOVAS = 12             # tentativas novas do TPE por conjunto (24 treinos)


def tentativas_da_grade(pasta_selecao):
    # Lê a escolha da seleção preliminar e devolve [(taxa, acc_val média), ...] e a taxa escolhida.
    escolha = json.loads((Path(pasta_selecao) / "escolha.json").read_text(encoding="utf-8"))
    if list(escolha["sementes_selecao"]) != list(SEMENTES):
        raise ValueError(f"sementes da seleção {escolha['sementes_selecao']} diferentes de {list(SEMENTES)}")
    grade = [(float(l["taxa"]), float(l["acc_val"])) for l in escolha["tabela"]]
    return grade, float(escolha["taxa"])


def veredito(acc_melhor, acc_escolhida, empate=EMPATE):
    # "confirma" quando a melhor taxa encontrada não supera a escolhida por mais que o limiar de empate.
    ganho = acc_melhor - acc_escolhida
    return ("confirma" if ganho <= empate + 1e-12 else "diverge"), ganho


def na_borda(taxa, limites=LIMITES, fator=1.5):
    # A melhor taxa ficou colada num extremo do espaço de busca? (então o espaço também pode ter sido curto)
    return taxa <= limites[0] * fator or taxa >= limites[1] / fator
