import numpy as np
import pytest

from lth.data import carregar_conjunto
from lth.ruido import nome_experimento, perda_com_ruido, rodar_niveis, sobrevivencia


def config_pequena():
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [32, 16]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 300, "avaliar_a_cada": 50},
        "poda": {"rodadas": 4, "taxa_oculta": 0.3, "taxa_saida": 0.1},
    }


def carregar_sintetico(nivel):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] - X[:, 2] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao", atributos_ruido=nivel, semente_ruido=0)


@pytest.fixture(scope="module")
def resultados(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("ruido")
    res = rodar_niveis(config_pequena(), [0.0, 1.0], raiz=raiz, n_iter_arvores=1,
                       carregar=carregar_sintetico, log=lambda *_: None)
    return raiz, res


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


def test_perda_com_ruido(resultados):
    _, res = resultados
    acc, delta = perda_com_ruido(res)
    assert list(acc.index) == [0.0, 1.0]
    assert (delta.loc[0.0] == 0).all()
    assert {"MLP densa", "XGBoost", "Random Forest"} <= set(delta.columns)
