"""Análise exploratória dos cinco conjuntos (seção 3 do relatório).

Só lê dados: não treina nada. Usa o mesmo carregamento dos experimentos (lth.data.carregar_conjunto),
com a partição da matriz (semente_divisao = 0) e, para o ruído, semente_ruido = 0.
Grava em results/exploratoria/ (pasta nova) e imprime um resumo.

Rodar da raiz do repositório:
    /home/suncell13/projects/.python3_12/bin/python scripts/analise_exploratoria.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from lth.data import baixar_openml, carregar_conjunto, dividir

CONJUNTOS = ["electricity", "MagicTelescope", "house_16H", "MiniBooNE", "Bioresponse"]
SAIDA = Path("results/exploratoria")


def corr_alvo(X, y):
    # |correlação ponto-bisserial| de cada coluna com a classe (y binário 0/1).
    y = np.asarray(y).astype(float)
    yc = y - y.mean()
    Xc = X - X.mean(axis=0)
    num = (Xc * yc[:, None]).sum(axis=0)
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(num / den)


def resumo_conjunto(nome):
    d = carregar_conjunto(nome)                                   # sem ruído, entradas já transformadas
    linhas = {}
    linhas["conjunto"] = nome
    linhas["atributos"] = d["n_atributos"]
    for parte in ("treino", "val", "teste"):
        y = np.asarray(d[f"y_{parte}"])
        linhas[f"n_{parte}"] = len(y)
        linhas[f"classe1_{parte}"] = float(np.mean(y == np.unique(y)[-1]))

    # Distribuições antes da transformação quantílica, só nas linhas de treino (mesma partição dos experimentos).
    Xb, yb = baixar_openml(nome)
    tr, _, _ = dividir(Xb, yb)
    Xb = Xb[tr]
    linhas["mediana_abs_assimetria_bruta"] = float(np.nanmedian(np.abs(stats.skew(Xb, axis=0, nan_policy="omit"))))
    linhas["frac_abs_assimetria_bruta_acima_1"] = float(np.mean(np.abs(stats.skew(Xb, axis=0, nan_policy="omit")) > 1))
    linhas["frac_valores_faltantes"] = float(np.mean(np.isnan(Xb)))

    X = d["X_treino"]
    n_distintos = np.array([len(np.unique(X[:, j])) for j in range(X.shape[1])])
    linhas["frac_atributos_ate_10_valores"] = float(np.mean(n_distintos <= 10))
    assim = stats.skew(X, axis=0, nan_policy="omit")
    linhas["mediana_abs_assimetria_transformada"] = float(np.nanmedian(np.abs(assim)))

    r = corr_alvo(X, d["y_treino"])
    ordem = np.argsort(-np.nan_to_num(r))
    linhas["max_abs_corr_alvo"] = float(np.nanmax(r))
    linhas["mediana_abs_corr_alvo"] = float(np.nanmedian(r))
    linhas["top3_corr_alvo"] = ";".join(f"{j}:{r[j]:.3f}" for j in ordem[:3])

    if X.shape[1] > 1:
        C = np.corrcoef(X, rowvar=False)
        iu = np.triu_indices_from(C, k=1)
        c = np.abs(C[iu])
        linhas["pares_corr_acima_0_9"] = int(np.sum(c > 0.9))
        linhas["frac_pares_corr_acima_0_9"] = float(np.mean(c > 0.9))
        linhas["mediana_abs_corr_entre_atributos"] = float(np.nanmedian(c))

    # Efeito do ruído: correlação das colunas de ruído com o alvo, no treino (+100%, semente_ruido = 0).
    dr = carregar_conjunto(nome, atributos_ruido=1.0, semente_ruido=0)
    idx = np.asarray(dr["indices_ruido"])
    rr = corr_alvo(dr["X_treino"], dr["y_treino"])
    linhas["n_ruido_100"] = len(idx)
    linhas["max_abs_corr_alvo_ruido"] = float(np.nanmax(rr[idx]))
    linhas["mediana_abs_corr_alvo_ruido"] = float(np.nanmedian(rr[idx]))
    linhas["frac_reais_acima_max_ruido"] = float(np.mean(r > np.nanmax(rr[idx])))
    return linhas


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame([resumo_conjunto(c) for c in CONJUNTOS])
    tab.to_csv(SAIDA / "resumo_exploratorio.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.T.to_string())
    print(f"\nGravado em {SAIDA / 'resumo_exploratorio.csv'}")


if __name__ == "__main__":
    main()
