import numpy as np
import pytest

from lth.baselines import (buscar_arvore, larguras_mesmo_numero_de_pesos, n_pesos, rodar_arvores,
                           rodar_densa_estreita)
from lth.data import carregar_conjunto
from lth.pruning.imp import rodar_imp
from lth.registro import ConfiguracaoDiferente


def dados_sinteticos(n=3000, d=6, semente=0):
    rng = np.random.default_rng(semente)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao")


def config_pequena():
    return {
        "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 200, "avaliar_a_cada": 50},
        "poda": {"rodadas": 3, "taxa_oculta": 0.2, "taxa_saida": 0.1},
    }


def test_n_pesos():
    assert n_pesos(7, (512, 256, 128), 2) == 7 * 512 + 512 * 256 + 256 * 128 + 128 * 2


@pytest.mark.parametrize("fracao", [0.5, 0.1, 0.01])
def test_larguras_chegam_perto_do_alvo(fracao):
    total = n_pesos(7, (512, 256, 128), 2)
    alvo = round(fracao * total)
    larg = larguras_mesmo_numero_de_pesos(7, (512, 256, 128), 2, alvo)
    assert abs(n_pesos(7, larg, 2) - alvo) / alvo < 0.05


@pytest.mark.parametrize("metodo", ["random_forest", "xgboost"])
def test_arvores_aprendem(metodo):
    resumo, tentativas = buscar_arvore(metodo, dados_sinteticos(), n_iter=2, log=lambda *_: None)
    assert len(tentativas) == 2 and resumo["acc_val"] > 0.85 and "acc_teste" not in resumo


def test_densa_estreita_usa_pesos_e_orcamento_do_bilhete(tmp_path):
    d, cfg = dados_sinteticos(), config_pequena()
    imp = rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)
    res = rodar_densa_estreita(cfg, d, [2], raiz=tmp_path, log=lambda *_: None)[0]
    total = n_pesos(6, (16, 8), 2)
    assert abs(res["pesos"] - imp[2]["Pm"] * total) / (imp[2]["Pm"] * total) < 0.2
    assert res["iteracoes_gastas_bilhete"] == sum(r["iteracoes"] for r in imp[:3])
    # sem densa_estreita.max_iteracoes, a densa recebe o orçamento total da busca do bilhete
    assert res["max_iteracoes_densa"] == res["iteracoes_gastas_bilhete"]
    assert res["iteracoes"] <= res["max_iteracoes_densa"]


def test_arvores_retomam(tmp_path):
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_arvores(cfg, d, n_iter=1, raiz=tmp_path, log=lambda *_: None)
    out = rodar_arvores(cfg, d, n_iter=1, raiz=tmp_path, log=lambda *_: None)
    assert set(out) == {"xgboost", "random_forest"}


# ------------------------------------------------------------------ rastreabilidade (lth.registro)
def _dados_reg(semente_divisao=0):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao", semente_divisao=semente_divisao)


def _config_reg(**treino):
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 100, "avaliar_a_cada": 50, **treino},
        "poda": {"rodadas": 2, "taxa_oculta": 0.2, "taxa_saida": 0.1},
    }


SILENCIO = dict(log=lambda *_: None)


def test_densa_estreita_tem_paciencia_propria_e_custo_separado(tmp_path):
    d = _dados_reg()
    cfg = _config_reg()
    cfg["densa_estreita"] = {"paciencia": 2}
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    res = rodar_densa_estreita(cfg, d, [2], raiz=tmp_path, **SILENCIO)[0]
    assert res["paciencia"] == 2
    for chave in ("max_iteracoes_densa", "iteracoes_gastas_densa", "iteracoes_gastas_bilhete",
                  "segundos_gastos_densa", "segundos_gastos_bilhete", "assinatura"):
        assert chave in res
    # Mudar só a paciência da densa não invalida a poda iterativa, mas cria outra assinatura para a densa
    cfg["densa_estreita"]["paciencia"] = 5
    with pytest.raises(ConfiguracaoDiferente, match="paciencia"):
        rodar_densa_estreita(cfg, d, [2], raiz=tmp_path, **SILENCIO)


def test_arvores_recusam_outro_numero_de_tentativas(tmp_path):
    d, cfg = _dados_reg(), _config_reg()
    rodar_arvores(cfg, d, n_iter=1, raiz=tmp_path, **SILENCIO)
    with pytest.raises(ConfiguracaoDiferente, match="n_iter"):
        rodar_arvores(cfg, d, n_iter=2, raiz=tmp_path, **SILENCIO)


def test_densa_estreita_sem_paciencia_com_iteracoes_fixas(tmp_path):
    # Protocolo v2: nenhuma paciência; a densa treina as mesmas iterações de uma rodada do bilhete.
    d = _dados_reg()
    cfg = _config_reg()
    cfg["densa_estreita"] = {"max_iteracoes": 100, "paciencia": None}
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    res = rodar_densa_estreita(cfg, d, [2], raiz=tmp_path, **SILENCIO)[0]
    assert res["iteracoes"] == res["max_iteracoes_densa"] == 100
    assert res["iteracoes_gastas_bilhete"] == 300            # 3 rodadas de 100 iterações
    assert res["paciencia"] is None
