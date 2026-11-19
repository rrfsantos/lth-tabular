import numpy as np
import pytest

from lth.data import carregar_conjunto
from lth.ruido import nome_experimento, perda_com_ruido, perda_em_pm_fixo, rodar_niveis, sobrevivencia


def config_pequena():
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [32, 16]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 300, "avaliar_a_cada": 50},
        "poda": {"rodadas": 4, "taxa_oculta": 0.3, "taxa_saida": 0.1},
        "avaliacao": {"rodadas_fixas": [0, 2, 4], "niveis_ruido": [0.0, 1.0]},
    }


def carregar_sintetico(nivel):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao", atributos_ruido=nivel, semente_ruido=0)


@pytest.fixture(scope="module")
def resultados(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("ruido")
    res = rodar_niveis(config_pequena(), [0.0, 1.0], raiz=raiz, n_iter_arvores=1, rodadas_densa=[2, 4],
                       carregar=carregar_sintetico, log=lambda *_: None)
    return raiz, res


@pytest.fixture(scope="module")
def teste(resultados):
    from lth.avaliacao import avaliar_final, congelar
    raiz, _ = resultados
    congelar(config_pequena(), raiz=raiz)
    return avaliar_final(config_pequena(), raiz=raiz, carregar=carregar_sintetico, log=lambda *_: None)


def test_nome_experimento():
    assert nome_experimento("piloto", 0.5) == "piloto_ruido050"


def test_niveis_tem_atributos_certos(resultados):
    _, res = resultados
    assert res[0.0]["n_atributos"] == 4 and len(res[0.0]["indices_ruido"]) == 0
    assert res[1.0]["n_atributos"] == 8 and list(res[1.0]["indices_ruido"]) == [4, 5, 6, 7]


def test_sobrevivencia_por_rodada(resultados):
    raiz, res = resultados
    tab, por_atr = sobrevivencia(config_pequena(), 1.0, res[1.0]["indices_ruido"], raiz=raiz, n_perm=200)
    assert list(tab["rodada"]) == [1, 2, 3, 4]
    assert (tab["Pm_1a_camada"].diff().dropna() < 0).all()
    assert len(por_atr[4]) == 8
    assert tab["R_ruido"].notna().all() and tab["p_permutacao"].between(0, 1).all()


def test_sem_ruido_nao_calcula_razao(resultados):
    raiz, res = resultados
    tab, _ = sobrevivencia(config_pequena(), 0.0, res[0.0]["indices_ruido"], raiz=raiz, n_perm=10)
    assert tab["R_ruido"].isna().all()


def test_perda_com_ruido(teste):
    acc, delta = perda_com_ruido(teste)
    assert list(acc.index) == [0.0, 1.0]
    assert (delta.loc[0.0] == 0).all()
    assert {"MLP densa", "XGBoost", "Random Forest"} <= set(delta.columns)


def test_controles_e_densa_rodam_em_cada_nivel(resultados):
    _, res = resultados
    for nivel in (0.0, 1.0):
        assert set(res[nivel]["controles"]) == {"reinicializacao", "mascara_aleatoria"}
        assert [r["rodada"] for r in res[nivel]["controles"]["mascara_aleatoria"]] == [1, 2, 3, 4]
        assert [r["rodada"] for r in res[nivel]["densa"]] == [2, 4]


def test_perda_em_pm_fixo_compara_a_mesma_rodada(teste):
    tab = perda_em_pm_fixo(teste, rodadas=[0, 2, 4])
    assert ("bilhete", 0) in tab.index and ("bilhete", 4) in tab.index
    assert ("mascara_aleatoria", 2) in tab.index and ("densa_estreita", 4) in tab.index
    linha = tab.loc[("bilhete", 2)]
    assert linha["Δ +100%"] == pytest.approx(linha["acc +0%"] - linha["acc +100%"])
    # os controles não têm rodada 0 (a rodada 0 é a MLP densa, só no bilhete)
    assert ("reinicializacao", 0) not in tab.index


def test_pm_efetivo_de_cada_nivel_e_contraste_D(teste):
    from lth.ruido import conferir_pm
    tab = perda_em_pm_fixo(teste, rodadas=[0, 2, 4])
    assert "Pm +100%" in tab.columns
    # D = Δ da MLP densa - Δ do método; na própria MLP densa, D = 0
    assert tab.loc[("bilhete", 0), "D +100%"] == pytest.approx(0)
    linha = tab.loc[("reinicializacao", 2)]
    if not linha["colapsado sem ruído"]:
        assert linha["D +100%"] == pytest.approx(tab.loc[("bilhete", 0), "Δ +100%"] - linha["Δ +100%"])
    pms = conferir_pm(teste, rodadas=[2, 4])
    assert pms.loc[("bilhete", 2), "diferença relativa máx."] < 0.05   # poda por camada: Pm quase igual


def test_regra_de_exclusao_por_colapso():
    import pandas as pd
    linhas = []
    for nivel, acc_b0, acc_ma in ((0.0, 0.80, 0.50), (1.0, 0.77, 0.70)):
        linhas += [{"nivel": nivel, "metodo": "bilhete", "rodada": 0, "Pm": 1.0, "acc_teste": acc_b0,
                    "fracao_classe_mais_prevista_val": 0.5},
                   {"nivel": nivel, "metodo": "mascara_aleatoria", "rodada": 21, "Pm": 0.01, "acc_teste": acc_ma,
                    "fracao_classe_mais_prevista_val": 1.0 if nivel == 0 else 0.6}]
    tab = perda_em_pm_fixo(pd.DataFrame(linhas))
    assert tab.loc[("mascara_aleatoria", 21), "colapsado sem ruído"]
    assert pd.isna(tab.loc[("mascara_aleatoria", 21), "D +100%"])


def test_curva_de_validacao_nao_tem_teste(resultados):
    from lth.ruido import tabela_longa
    _, res = resultados
    longa = tabela_longa(res)
    assert "acc_teste" not in longa.columns and longa["acc_val"].between(0, 1).all()


def test_controles_so_nas_rodadas_fixas(tmp_path):
    res = rodar_niveis(config_pequena(), [0.0], raiz=tmp_path, n_iter_arvores=0, rodadas_controles=[2, 4],
                       carregar=carregar_sintetico, log=lambda *_: None)
    assert [r["rodada"] for r in res[0.0]["controles"]["reinicializacao"]] == [2, 4]
    assert len(res[0.0]["imp"]) == 5   # a poda iterativa continua com todas as rodadas


def test_config_do_nivel_ruido_por_semente():
    # 19/11/2026: com ruido_por_semente, só os níveis com ruído usam semente_ruido = semente.
    from lth.ruido import config_do_nivel
    base = {"conjunto": "x", "experimento": "e_x", "semente": 3, "semente_ruido": 0}
    assert config_do_nivel(base, 0.5)["semente_ruido"] == 0                     # sem a opção: como antes
    com = {**base, "ruido_por_semente": True}
    assert config_do_nivel(com, 0.0)["semente_ruido"] == 0                      # nível 0 não muda
    assert config_do_nivel(com, 0.5)["semente_ruido"] == 3
    assert config_do_nivel(com, 1.0)["experimento"] == "e_x_ruido100"
    assert config_do_nivel({**com, "semente": 0}, 1.0)["semente_ruido"] == 0    # semente 0 não muda
