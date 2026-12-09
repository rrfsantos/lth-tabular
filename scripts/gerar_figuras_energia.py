"""Figuras H1 e H4 do relatório a partir da rodada energia_v4_2 (ruído por semente).

Reaproveita as funções do notebook 08 (célula 4), trocando só: a lista de experimentos (energia_v4_2_* em vez
de matriz_v4_2_*), os nomes de saída (energia_*), o título (a legenda do LaTeX descreve a figura) e o eixo y,
que passa a % (H1) e pontos percentuais (H4), com marcas em passos redondos, para casar com as tabelas do texto.
Só lê results/; não treina nada. Rodar da raiz do repositório:
    /home/suncell13/projects/.python3_12/bin/python scripts/gerar_figuras_energia.py [SAIDA]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.ticker import FuncFormatter, MaxNLocator

saida = sys.argv[1] if len(sys.argv) > 1 else "paper/figuras"
s = "".join(json.load(open("notebooks/08_figuras.ipynb"))["cells"][4]["source"])
s = s.replace('EXPERIMENTOS = [f"matriz_v4_2_{c}" for c in CONJUNTOS]',
              'EXPERIMENTOS = [f"energia_v4_2_{c}" for c in CONJUNTOS]')
s = s.replace('SAIDA = "paper/figuras"', f'SAIDA = "{saida}"')
for a in ("matriz_h1_acuracia_pm", "matriz_h4_robustez_ruido"):
    s = s.replace(a, a.replace("matriz_", "energia_"))
s = s.replace("fig.suptitle(", "(lambda *a, **k: None)(")
G = {}
exec(s, G)


def eixo_em_pontos(fig):
    for ax in fig.axes:
        if not ax.has_data():
            continue
        h1 = "Pesos restantes" in ax.get_xlabel()
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        casas = 0 if h1 else 1
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _, k=casas: f"{v * 100:.{k}f}".replace(".", ",").replace("-", "−")))
        if ax.get_ylabel():
            ax.set_ylabel("Acurácia de teste (%)" if h1 else
                          "D com +100% de ruído (pp)\n(> 0: perde menos que a MLP densa)")


G["_virgula"] = eixo_em_pontos
import lth.aggregate as ag  # noqa: E402

G["estilo"]()
av = ag.anexar_larguras(ag.ler_avaliacoes(".", experimentos=G["EXPERIMENTOS"]), ".")
assert len(av) == 1800, len(av)
G["figura_h1"](av)
G["figura_h4"](av)
print("figuras gravadas em", saida)
