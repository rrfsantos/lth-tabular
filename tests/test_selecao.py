import numpy as np
import pytest

from lth.data import carregar_conjunto
from lth.registro import ConfiguracaoDiferente
import pandas as pd

from lth.selecao import EMPATE, com_taxa, decidir_taxa, escolher_taxa

SILENCIO = dict(log=lambda *_: None)


def dados_sinteticos():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao")


def config_pequena(**treino):
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.001, "batch": 128, "max_iteracoes": 100, "avaliar_a_cada": 50, **treino},
        "poda": {"rodadas": 2, "taxa_oculta": 0.2, "taxa_saida": 0.1},
    }


def test_escolhe_uma_taxa_da_grade_sem_ler_o_teste(tmp_path):
    d = {k: v for k, v in dados_sinteticos().items() if not k.endswith("_teste")}
    e = escolher_taxa(config_pequena(), d, grade=(1e-4, 1e-2), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)
    assert e["taxa"] in (1e-4, 1e-2) and e["treinos"] == 2 and e["iteracoes"] == 200 and e["segundos"] > 0
    assert e["taxa"] == 1e-2          # com 100 iterações, a taxa maior aprende mais


def test_selecao_independe_da_semente_e_da_taxa_da_avaliacao(tmp_path, monkeypatch):
    import lth.selecao as sel
    d = dados_sinteticos()
    a = escolher_taxa(config_pequena(), d, grade=(1e-3,), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)
    monkeypatch.setattr(sel, "treinar", lambda *x, **k: (_ for _ in ()).throw(AssertionError("treinou de novo")))
    outra = {**config_pequena(taxa=0.05), "semente": 3}
    b = escolher_taxa(outra, d, grade=(1e-3,), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)
    assert a["taxa"] == b["taxa"]


def test_selecao_recusa_outra_grade_na_mesma_pasta(tmp_path):
    d = dados_sinteticos()
    escolher_taxa(config_pequena(), d, grade=(1e-3,), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)
    with pytest.raises(ConfiguracaoDiferente, match="grade"):
        escolher_taxa(config_pequena(), d, grade=(1e-3, 3e-3), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)


def test_com_taxa_congela_e_confere_o_conjunto():
    cfg = com_taxa(config_pequena(), {"conjunto": "sintetico", "taxa": 3e-3})
    assert cfg["treino"]["taxa"] == 3e-3
    with pytest.raises(ValueError):
        com_taxa(config_pequena(), {"conjunto": "outro", "taxa": 3e-3})


def test_selecao_so_sem_ruido(tmp_path):
    with pytest.raises(ValueError, match="sem ruído"):
        escolher_taxa({**config_pequena(), "atributos_ruido": 1.0}, dados_sinteticos(), raiz=tmp_path, **SILENCIO)


def test_desempate_fica_com_a_menor_taxa():
    # Os números do piloto v4 no electricity: 3e-4 fica a 0,0028 da melhor (empate) e 1e-3 a 0,0053 (fora).
    tabela = pd.DataFrame({"taxa": [3e-4, 1e-3, 3e-3], "acc_val": [0.8046, 0.8021, 0.8074]})
    taxa, empatadas = decidir_taxa(tabela)
    assert taxa == 3e-4 and empatadas == [3e-4, 3e-3]


def test_vence_a_melhor_quando_a_diferenca_passa_do_empate():
    tabela = pd.DataFrame({"taxa": [3e-4, 1e-3, 3e-3], "acc_val": [0.790, 0.800, 0.812]})
    taxa, empatadas = decidir_taxa(tabela)
    assert taxa == 3e-3 and empatadas == [3e-3]


def test_limite_do_empate_e_inclusivo():
    tabela = pd.DataFrame({"taxa": [1e-3, 3e-3], "acc_val": [0.800, 0.800 + EMPATE]})
    assert decidir_taxa(tabela)[0] == 1e-3


def test_escolha_registra_criterio_e_empatadas(tmp_path):
    d = dados_sinteticos()
    e = escolher_taxa(config_pequena(), d, grade=(1e-3,), sementes_sel=(100,), raiz=tmp_path, **SILENCIO)
    assert e["empatadas"] == [1e-3] and "menor taxa" in e["criterio"]
