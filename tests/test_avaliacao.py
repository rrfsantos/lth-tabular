import json

import numpy as np
import pytest
import torch

from lth.avaliacao import avaliar_final, congelar
from lth.baselines import rodar_arvores, rodar_densa_estreita
from lth.data import carregar_conjunto
from lth.pruning.controles import rodar_controle
from lth.pruning.imp import pastas, rodar_imp
from lth.registro import ConfiguracaoDiferente

SILENCIO = dict(log=lambda *_: None)


def dados_sinteticos():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2500, 5)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao")


def config_pequena():
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 150, "avaliar_a_cada": 50},
        "densa_estreita": {"max_iteracoes": 150},
        "poda": {"rodadas": 3, "taxa_oculta": 0.3, "taxa_saida": 0.1},
        "avaliacao": {"rodadas_fixas": [0, 2, 3], "niveis_ruido": [0.0]},
    }


@pytest.fixture(scope="module")
def treinado(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("aval")
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=raiz, **SILENCIO)
    for tipo in ("reinicializacao", "mascara_aleatoria"):
        rodar_controle(cfg, d, tipo, raiz=raiz, rodadas=[2, 3], **SILENCIO)
    rodar_densa_estreita(cfg, d, [2, 3], raiz=raiz, **SILENCIO)
    rodar_arvores(cfg, d, n_iter=1, raiz=raiz, **SILENCIO)
    return raiz, d, cfg


def test_sem_congelamento_nao_calcula_o_teste(treinado, tmp_path):
    _, d, cfg = treinado
    with pytest.raises(ConfiguracaoDiferente, match="congelamento"):
        avaliar_final(cfg, raiz=tmp_path, carregar=lambda n: d, **SILENCIO)


def test_avaliacao_final_nos_pontos_congelados(treinado):
    raiz, d, cfg = treinado
    congelar(cfg, raiz=raiz)
    t = avaliar_final(cfg, raiz=raiz, carregar=lambda n: d, **SILENCIO)
    pontos = set(zip(t["metodo"], t["rodada"].astype("object")))
    assert {("bilhete", 0), ("bilhete", 2), ("bilhete", 3), ("reinicializacao", 2), ("mascara_aleatoria", 3),
            ("densa_estreita", 2)} <= pontos
    assert ("bilhete", 1) not in pontos                          # rodada fora do plano: sem teste
    assert (t["metodo"] == "bilhete_escolhido").sum() == 1
    assert t["acc_teste"].between(0, 1).all()
    arv = t[t["metodo"].isin(["xgboost", "random_forest"])]
    assert len(arv) == 2 and arv["validacao_confere"].all()     # o reajuste reproduz a validação


def test_plano_congelado_nao_muda(treinado):
    raiz, d, cfg = treinado
    congelar(cfg, raiz=raiz)
    outro = {**cfg, "avaliacao": {"rodadas_fixas": [0, 1], "niveis_ruido": [0.0]}}
    with pytest.raises(ConfiguracaoDiferente, match="outro plano"):
        congelar(outro, raiz=raiz)
    with pytest.raises(ConfiguracaoDiferente, match="difere do congelado"):
        avaliar_final(outro, raiz=raiz, carregar=lambda n: d, **SILENCIO)


def test_pesos_alterados_sao_recusados(tmp_path):
    d, cfg = dados_sinteticos(), config_pequena()
    cfg["avaliacao"] = {"rodadas_fixas": [0], "niveis_ruido": [0.0], "metodos": ["bilhete"], "arvores": False}
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    _, ck = pastas(cfg, tmp_path)
    estado = torch.load(ck / "pesos_es_00.pt", weights_only=True)
    k = next(iter(estado))
    estado[k] = estado[k] + 1
    torch.save(estado, ck / "pesos_es_00.pt")
    congelar(cfg, raiz=tmp_path)
    with pytest.raises(ConfiguracaoDiferente):
        avaliar_final(cfg, raiz=tmp_path, carregar=lambda n: d, **SILENCIO)


def test_avaliacao_e_lida_do_disco_na_segunda_vez(treinado, monkeypatch):
    import lth.avaliacao as av
    raiz, d, cfg = treinado
    congelar(cfg, raiz=raiz)
    a = avaliar_final(cfg, raiz=raiz, carregar=lambda n: d, **SILENCIO)
    monkeypatch.setattr(av, "avaliar_nivel", lambda *x, **k: (_ for _ in ()).throw(AssertionError("recalculou")))
    b = avaliar_final(cfg, raiz=raiz, carregar=lambda n: d, **SILENCIO)
    assert list(a["acc_teste"]) == list(b["acc_teste"])

def test_sementes_diferentes_nao_colidem(tmp_path):
    # Matriz: cada semente grava o próprio teste (results/<exp>/teste/s<semente>/avaliacao.json).
    d = dados_sinteticos()
    for s in (0, 1):
        cfg = {**config_pequena(), "semente": s,
               "avaliacao": {"rodadas_fixas": [0, 2], "niveis_ruido": [0.0], "metodos": ["bilhete"], "arvores": False}}
        rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
        congelar(cfg, raiz=tmp_path)
        t = avaliar_final(cfg, raiz=tmp_path, carregar=lambda n: d, **SILENCIO)
        assert set(t["semente"]) == {s}
    assert len(list(tmp_path.glob("results/teste/teste/s*/avaliacao.json"))) == 2
