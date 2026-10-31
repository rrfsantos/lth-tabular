import numpy as np
import pytest
import torch

from lth.data import carregar_conjunto
from lth.masks import mascara_cheia, pesos_podaveis, podar_por_magnitude
from lth.models import nova_rede
from lth.train import treinar


def dados_sinteticos(n=3000, d=6, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao")


def config_pequena(**poda):
    return {
        "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 300, "avaliar_a_cada": 50},
        "poda": {"rodadas": 2, "taxa_oculta": 0.2, "taxa_saida": 0.1, **poda},
    }


def test_treino_aprende():
    d, cfg = dados_sinteticos(), config_pequena()
    rede = nova_rede(6, (16, 8), 2, semente=0)
    _, resumo, hist = treinar(rede, mascara_cheia(rede), d, cfg)
    assert resumo["acc_teste_es"] > 0.9
    assert resumo["iteracoes"] == 300 and len(hist) == 6
    assert resumo["Pm"] == 1.0


def test_pesos_podados_continuam_zero_depois_do_treino():
    d, cfg = dados_sinteticos(), config_pequena()
    rede = nova_rede(6, (16, 8), 2, semente=0)
    mascara = podar_por_magnitude(rede, mascara_cheia(rede))
    rede, _, _ = treinar(rede, mascara, d, cfg)
    for n, w in pesos_podaveis(rede).items():
        assert torch.all(w[mascara[n] == 0] == 0)


def test_paciencia_interrompe():
    d, cfg = dados_sinteticos(), config_pequena()
    cfg["treino"].update(max_iteracoes=5000, paciencia=2)
    rede = nova_rede(6, (16, 8), 2, semente=0)
    _, resumo, _ = treinar(rede, mascara_cheia(rede), d, cfg)
    assert resumo["iteracoes"] < 5000


def test_imp_reduz_pm_e_salva(tmp_path):
    from lth.pruning.imp import rodar_imp

    d, cfg = dados_sinteticos(), config_pequena()
    resumos = rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)
    pms = [r["Pm"] for r in resumos]
    assert len(pms) == 3 and pms[0] == 1.0 and pms[0] > pms[1] > pms[2]
    assert len(list((tmp_path / "results").rglob("rodada_*.json"))) == 3


def test_imp_retoma_sem_treinar_de_novo(tmp_path, monkeypatch):
    import lth.pruning.imp as imp

    d, cfg = dados_sinteticos(), config_pequena()
    primeira = imp.rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)

    def nao_pode_treinar(*a, **k):
        raise AssertionError("treinou de novo uma rodada já salva")

    monkeypatch.setattr(imp, "treinar", nao_pode_treinar)
    segunda = imp.rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)
    assert [r["Pm"] for r in segunda] == pytest.approx([r["Pm"] for r in primeira])
