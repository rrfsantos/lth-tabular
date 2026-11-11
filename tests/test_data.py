import numpy as np
import pytest

from lth.data import carregar_conjunto, carregar_dados, dividir, sementes, somar_atributos_ruido


def dados_falsos(n=20_000, d=5, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    return X, y


def test_divisao_sem_sobreposicao_e_com_limites():
    tr, va, te = dividir(np.zeros(100_000), np.zeros(100_000), semente_divisao=0)
    assert len(tr) == 10_000                      # 70% truncado em 10 mil
    assert len(va) == 9_000                       # 30% de 30.000
    assert len(te) == 21_000                      # 70% de 30.000
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))


def test_limite_de_validacao_e_teste():
    tr, va, te = dividir(np.zeros(1_000_000), np.zeros(1_000_000), semente_divisao=0)
    assert len(va) == 50_000 and len(te) == 50_000


def test_mesma_semente_mesma_divisao():
    a = dividir(np.zeros(5_000), np.zeros(5_000), semente_divisao=3)
    b = dividir(np.zeros(5_000), np.zeros(5_000), semente_divisao=3)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_conjunto_pequeno_nao_trunca():
    tr, va, te = dividir(np.zeros(3_434), np.zeros(3_434), semente_divisao=0)
    assert len(tr) == round(0.7 * 3_434)
    assert len(tr) + len(va) + len(te) == 3_434


@pytest.mark.parametrize("metodo", ["quantil", "padrao"])
def test_carregar_conjunto_com_dados_passados(metodo):
    X, y = dados_falsos()
    d = carregar_conjunto("falso", X=X, y=y, normalizacao=metodo)
    assert d["X_treino"].shape == (10_000, 5)
    assert d["X_treino"].dtype == np.float32
    assert abs(d["X_treino"].mean()) < 0.1        # normalizado no treino
    assert d["n_classes"] == 2


def test_ruido_entra_antes_da_divisao_e_fica_marcado():
    X, y = dados_falsos(d=4)
    d = carregar_conjunto("falso", X=X, y=y, atributos_ruido=0.5)
    assert d["X_treino"].shape[1] == 6
    assert list(d["indices_ruido"]) == [4, 5]


def test_somar_atributos_ruido_sem_ruido():
    X = np.zeros((3, 4), dtype=np.float32)
    X2, idx = somar_atributos_ruido(X, 0.0, semente=0)
    assert X2 is X and len(idx) == 0


def test_sementes_separadas_com_padroes():
    assert sementes({"semente": 3}) == {"divisao": 0, "inicializacao": 3, "ruido": 0}
    assert sementes({"semente": 3, "semente_divisao": 1, "semente_ruido": 7}) == \
        {"divisao": 1, "inicializacao": 3, "ruido": 7}


def test_carregar_dados_separa_sementes_de_divisao_e_ruido(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    import lth.data
    monkeypatch.setattr(lth.data, "baixar_openml", lambda nome: (X, y))
    base = {"conjunto": "sintetico", "semente": 0, "atributos_ruido": 1.0}
    a = carregar_dados(base)
    b = carregar_dados({**base, "semente": 4})                  # outra inicialização: dados idênticos
    c = carregar_dados({**base, "semente_ruido": 1})            # outro ruído: mesmas linhas, ruído diferente
    assert np.array_equal(a["X_treino"], b["X_treino"])
    assert np.array_equal(a["y_treino"], c["y_treino"])
    assert np.array_equal(a["X_treino"][:, :4], c["X_treino"][:, :4])
    assert not np.array_equal(a["X_treino"][:, 4:], c["X_treino"][:, 4:])


@pytest.mark.rede
def test_baixar_electricity_do_openml():
    # Precisa de internet: rode com  pytest -m rede
    d = carregar_conjunto("electricity")
    assert d["X_treino"].shape == (10_000, 7)
    assert set(np.unique(d["y_treino"])) == {0, 1}
