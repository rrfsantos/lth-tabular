import pytest
import torch

from lth.masks import carregar_mascara
from lth.models import nova_rede
from lth.pruning.controles import rodar_controle
from lth.pruning.imp import pastas, rodar_imp
import numpy as np

from lth.data import carregar_conjunto


def dados_sinteticos(n=3000, d=6, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao")


def config_pequena():
    return {
        "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 300, "avaliar_a_cada": 50},
        "poda": {"rodadas": 2, "taxa_oculta": 0.2, "taxa_saida": 0.1},
    }


@pytest.fixture(scope="module")
def ambiente(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("ctrl")
    d, cfg = dados_sinteticos(), config_pequena()
    imp = rodar_imp(cfg, d, raiz=raiz, log=lambda *_: None)
    return raiz, d, cfg, imp


@pytest.mark.parametrize("tipo", ["reinicializacao", "mascara_aleatoria"])
def test_controle_tem_o_mesmo_pm_do_bilhete(ambiente, tipo):
    raiz, d, cfg, imp = ambiente
    ctrl = rodar_controle(cfg, d, tipo, raiz=raiz, log=lambda *_: None)
    assert [r["rodada"] for r in ctrl] == [1, 2]
    assert [r["Pm"] for r in ctrl] == pytest.approx([r["Pm"] for r in imp[1:]])


def test_reinicializacao_usa_pesos_diferentes_de_theta0():
    a = nova_rede(6, (16, 8), 2, semente=0)
    b = nova_rede(6, (16, 8), 2, semente=10_000 + 1)
    assert not torch.equal(a.rede[0].weight, b.rede[0].weight)


def test_mascara_aleatoria_difere_da_do_bilhete(ambiente):
    raiz, d, cfg, _ = ambiente
    from lth.masks import mascara_aleatoria
    _, ck = pastas(cfg, raiz)
    m = carregar_mascara(ck / "mascara_02.pt")
    a = mascara_aleatoria(m, semente=2)
    assert any(not torch.equal(m[k], a[k]) for k in m)


def test_controle_retoma_sem_treinar(ambiente, monkeypatch):
    import lth.pruning.controles as ctrl
    raiz, d, cfg, _ = ambiente
    ctrl.rodar_controle(cfg, d, "reinicializacao", raiz=raiz, log=lambda *_: None)
    monkeypatch.setattr(ctrl, "treinar", lambda *a, **k: (_ for _ in ()).throw(AssertionError("treinou de novo")))
    ctrl.rodar_controle(cfg, d, "reinicializacao", raiz=raiz, log=lambda *_: None)
