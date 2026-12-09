import numpy as np
import pytest
import torch

from lth.masks import carregar_mascara
from lth.models import nova_rede
from lth.pruning.controles import rodar_controle
from lth.pruning.imp import pastas, rodar_imp
from lth.registro import ConfiguracaoDiferente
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


def test_controle_recusa_mascaras_de_outra_configuracao(tmp_path):
    d = _dados_reg()
    rodar_imp(_config_reg(), d, raiz=tmp_path, **SILENCIO)
    with pytest.raises(ConfiguracaoDiferente, match="máscaras"):
        rodar_controle(_config_reg(max_iteracoes=200), d, "reinicializacao", raiz=tmp_path, **SILENCIO)


# ------------------------------------------------------------------ v3: níveis fixos e repetições
def test_controle_so_nas_rodadas_pedidas(tmp_path):
    d, cfg = _dados_reg(), _config_reg()
    cfg["poda"]["rodadas"] = 3
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    ctrl = rodar_controle(cfg, d, "mascara_aleatoria", raiz=tmp_path, rodadas=[3, 1], **SILENCIO)
    assert [r["rodada"] for r in ctrl] == [1, 3]
    assert not (tmp_path / "results" / "teste" / "mascara_aleatoria" / "s0" / "rodada_02.json").exists()


def test_repeticoes_da_mascara_aleatoria_sao_independentes(tmp_path):
    from lth.pruning.controles import pasta_controle, semente_controle
    d, cfg = _dados_reg(), _config_reg()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    a = rodar_controle(cfg, d, "mascara_aleatoria", raiz=tmp_path, rodadas=[2], **SILENCIO)[0]
    b = rodar_controle(cfg, d, "mascara_aleatoria", raiz=tmp_path, rodadas=[2], repeticao=1, **SILENCIO)[0]
    assert a["repeticao"] == 0 and b["repeticao"] == 1 and a["semente_controle"] != b["semente_controle"]
    assert a["Pm"] == pytest.approx(b["Pm"])
    assert pasta_controle(cfg, "mascara_aleatoria", 1, tmp_path).name == "s0"
    assert pasta_controle(cfg, "mascara_aleatoria", 1, tmp_path).parent.name == "mascara_aleatoria_rep1"
    # a repetição 0 mantém as sementes do protocolo v2
    assert semente_controle("mascara_aleatoria", 0, 2) == 2
    assert semente_controle("reinicializacao", 1, 2) == 10_102


def test_controle_recusa_mascara_alterada(tmp_path):
    from lth.registro import MascaraAlterada
    d, cfg = _dados_reg(), _config_reg()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    _, ck = pastas(cfg, tmp_path)
    m = torch.load(ck / "mascara_02.pt", weights_only=True)
    k = next(iter(m))
    m[k][0, 0] = ~m[k][0, 0]
    torch.save(m, ck / "mascara_02.pt")
    with pytest.raises(MascaraAlterada):
        rodar_controle(cfg, d, "reinicializacao", raiz=tmp_path, rodadas=[2], **SILENCIO)


def test_controle_registra_hash_da_mascara(tmp_path):
    from lth.registro import conferir_mascara
    d, cfg = _dados_reg(), _config_reg()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    r = rodar_controle(cfg, d, "reinicializacao", raiz=tmp_path, rodadas=[1], **SILENCIO)[0]
    _, ck = pastas(cfg, tmp_path)
    assert r["sha256_mascara_bilhete"] == conferir_mascara(ck / "mascara_01.pt")


def test_controle_religado_usa_so_neuronios_do_bilhete(tmp_path):
    from lth.masks import mascara_religada
    d, cfg = _dados_reg(), _config_reg()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    _, ck = pastas(cfg, tmp_path)
    m = carregar_mascara(ck / "mascara_02.pt")
    rel = mascara_religada(m, semente=2)
    for k in m:
        assert rel[k].sum() == m[k].sum()
        assert not (rel[k].bool().any(1) & ~m[k].bool().any(1)).any()   # nenhuma linha nova
        assert not (rel[k].bool().any(0) & ~m[k].bool().any(0)).any()   # nenhuma coluna nova
    r = rodar_controle(cfg, d, "religada", raiz=tmp_path, rodadas=[2], **SILENCIO)[0]
    assert r["metodo"] == "religada" and r["Pm"] == pytest.approx(rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)[2]["Pm"])


# ------------------------------------------------------------------ auditoria de 09/12: pesos da reinicialização
def test_reinicializacao_treina_com_pesos_novos_e_mascara_do_bilhete(tmp_path, monkeypatch):
    # O controle de reinicialização entra no treino com a máscara do bilhete e com os pesos de
    # nova_rede(semente_controle), diferentes de theta_0.
    import lth.pruning.controles as controles

    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)
    entradas, ocultas = d["X_treino"].shape[1], tuple(cfg["modelo"]["ocultas"])
    theta0 = nova_rede(entradas, ocultas, d["n_classes"], semente=cfg["semente"]).state_dict()
    vistos = []
    treinar_original = controles.treinar

    def espiao(rede, mascara, *a, **k):
        vistos.append(({n: t.detach().clone() for n, t in rede.state_dict().items()},
                       {n: m.detach().clone() for n, m in mascara.items()}))
        return treinar_original(rede, mascara, *a, **k)

    monkeypatch.setattr(controles, "treinar", espiao)
    rodar_controle(cfg, d, "reinicializacao", raiz=tmp_path, rodadas=[1, 2], log=lambda *_: None)
    _, ck = pastas(cfg, tmp_path)
    assert len(vistos) == 2
    for r, (estado, mascara) in zip([1, 2], vistos):
        s_ctrl = controles.semente_controle("reinicializacao", cfg["semente"], r)
        esperado = nova_rede(entradas, ocultas, d["n_classes"], semente=s_ctrl).state_dict()
        assert all(torch.equal(estado[n], esperado[n]) for n in esperado)
        assert not torch.equal(estado["rede.0.weight"], theta0["rede.0.weight"])
        bilhete = carregar_mascara(ck / f"mascara_{r:02d}.pt")
        assert all(torch.equal(mascara[n], bilhete[n]) for n in bilhete)
