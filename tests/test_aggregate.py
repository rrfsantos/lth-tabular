import numpy as np
import pandas as pd
import pytest

from lth.aggregate import contrastes_confirmatorios, contrastes_exploratorios, posicionamento_arvores, resumo_pareado


def avaliacoes_sinteticas(n_sementes=5):
    # bilhete 0,80 na rodada 5 sem ruído e 0,79 com ruído; MLP densa 0,80 e 0,77; controles abaixo.
    rng = np.random.default_rng(0)
    linhas = []
    for s in range(n_sementes):
        e = rng.normal(0, 0.002)
        def add(nivel, metodo, rodada, acc, val=None, frac=0.5):
            linhas.append({"conjunto": "sintetico", "semente": s, "nivel": nivel, "metodo": metodo, "rodada": rodada,
                           "Pm": 1.0, "acc_teste": acc + e, "acc_val": acc if val is None else val,
                           "fracao_classe_mais_prevista_val": frac})
        add(0.0, "bilhete", 0, 0.80); add(1.0, "bilhete", 0, 0.77)
        add(0.0, "bilhete", 5, 0.81); add(1.0, "bilhete", 5, 0.80)
        add(0.0, "reinicializacao", 5, 0.79); add(1.0, "reinicializacao", 5, 0.78)
        add(0.0, "mascara_aleatoria", 5, 0.50, frac=1.0); add(1.0, "mascara_aleatoria", 5, 0.70)
        add(0.0, "densa_estreita", 5, 0.80); add(1.0, "densa_estreita", 5, 0.77)
        add(0.0, "bilhete_escolhido", 5, 0.81)
        add(0.0, "xgboost", None, 0.85, val=0.86); add(0.0, "random_forest", None, 0.86, val=0.85)
    return pd.DataFrame(linhas)


def test_resumo_pareado():
    r = resumo_pareado([0.01, 0.02, 0.03, 0.02, 0.02])
    assert r["n_sementes"] == 5 and r["media"] == pytest.approx(0.02)
    assert r["ic_inf"] <= r["media"] <= r["ic_sup"]
    assert r["wilcoxon_p"] == pytest.approx(0.0625)          # o menor p bilateral com 5 pares
    assert np.isnan(resumo_pareado([0.01])["ic_inf"])


def test_contrastes_confirmatorios():
    c = contrastes_confirmatorios(avaliacoes_sinteticas()).set_index(["hipotese", "contraste", "nivel"])
    assert c.loc[("H1", "bilhete - reinicialização", 0.0), "media"].item() == pytest.approx(0.02)
    assert c.loc[("H1", "bilhete - densa estreita (parâmetros)", 0.0), "media"].item() == pytest.approx(0.01)
    # D = Δ densa (0,03) - Δ bilhete (0,01)
    assert c.loc[("H4", "D bilhete", 1.0), "media"].item() == pytest.approx(0.02)
    # v4.2: só H1 e H4 são confirmatórias; as árvores ficam na análise descritiva
    assert set(c.index.get_level_values("hipotese")) == {"H1", "H4"}


def test_posicionamento_arvores_descritivo():
    p = posicionamento_arvores(avaliacoes_sinteticas()).set_index("contraste")
    # a melhor árvore pela VALIDAÇÃO é o XGBoost (0,85 no teste): fecha (0,81-0,80)/(0,85-0,80) = 20%
    assert p.loc["fração da distância fechada", "media"] == pytest.approx(0.2)
    assert p.loc["bilhete escolhido - melhor árvore", "media"] == pytest.approx(-0.04)
    assert p.loc["MLP densa - melhor árvore", "media"] == pytest.approx(-0.05)
    assert (p["analise"] == "descritiva (árvores)").all()


def test_exploratorios_excluem_colapso():
    e = contrastes_exploratorios(avaliacoes_sinteticas()).set_index("contraste")
    assert e.loc["D mascara_aleatoria", "sementes_excluidas_por_colapso"] == 5
    assert e.loc["D mascara_aleatoria", "n_sementes"] == 0
    assert e.loc["D reinicializacao", "media"] == pytest.approx(0.02)
