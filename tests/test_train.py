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
    assert resumo["acc_val_es"] > 0.9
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


# ------------------------------------------------------------------ v4: o treino nunca lê o teste
def test_treino_nao_le_o_teste():
    d, cfg = dados_sinteticos(), config_pequena()
    d = {k: v for k, v in d.items() if not k.endswith("_teste")}   # sem o teste nos dados: não pode ser lido
    rede = nova_rede(6, (16, 8), 2, semente=0)
    _, resumo, hist = treinar(rede, mascara_cheia(rede), d, cfg)
    assert not any("teste" in k for k in resumo) and all(not any("teste" in k for k in p) for p in hist)


def test_pesos_do_melhor_ponto_sao_gravados_e_a_rede_volta_com_os_finais(tmp_path):
    from lth.registro import conferir_arquivo
    from lth.train import avaliar, carregar_pesos
    d, cfg = dados_sinteticos(), config_pequena()
    cfg["treino"]["max_iteracoes"] = 600
    rede = nova_rede(6, (16, 8), 2, semente=0)
    m = podar_por_magnitude(rede, mascara_cheia(rede), 0.8, 0.5)   # esparsa: pesos gravados em formato esparso
    rede, resumo, hist = treinar(rede, m, d, cfg, salvar_pesos_em=tmp_path / "pesos_es_00.pt")
    X, y = torch.as_tensor(d["X_val"]), torch.as_tensor(d["y_val"])
    assert avaliar(rede, X, y)[1] == pytest.approx(hist[-1]["acc_val"])   # pesos finais
    assert resumo["sha256_pesos_es"] == conferir_arquivo(tmp_path / "pesos_es_00.pt")
    melhor = nova_rede(6, (16, 8), 2, semente=5)
    melhor.load_state_dict(carregar_pesos(tmp_path / "pesos_es_00.pt"))
    assert avaliar(melhor, X, y)[1] == pytest.approx(resumo["acc_val_es"])   # pesos do melhor ponto
    assert resumo["acc_val_es"] == max(hist, key=lambda p: -p["perda_val"])["acc_val"]


def test_diagnostico_de_saidas_detecta_previsao_constante():
    from lth.train import diagnostico_saidas
    rede = nova_rede(6, (16, 8), 2, semente=0)
    with torch.no_grad():
        for p in rede.parameters():
            p.zero_()
        rede.rede[-1].bias[1] = 1.0                       # sempre a classe 1
    diag = diagnostico_saidas(rede, torch.randn(100, 6))
    assert diag["fracao_classe_mais_prevista"] == 1.0 and diag["desvio_margem"] == pytest.approx(0, abs=1e-6)


def test_neuronios_inativos_por_camada():
    from lth.masks import mascara_cheia as cheia
    d, cfg = dados_sinteticos(), config_pequena()
    rede = nova_rede(6, (16, 8), 2, semente=0)
    m = cheia(rede)
    m["rede.0.weight"].zero_()                     # nenhuma entrada chega à 1ª camada oculta
    _, resumo, _ = treinar(rede, m, d, cfg)
    assert len(resumo["neuronios_inativos"]) == 2
    assert all(0 <= f <= 1 for f in resumo["neuronios_inativos"])


# ------------------------------------------------------------------ auditoria de 09/12: reset dentro da poda iterativa
def test_imp_comeca_cada_rodada_em_theta0(tmp_path, monkeypatch):
    # Toda rodada da poda iterativa entra no treino com os pesos de theta_0 (antes da máscara),
    # e não com os pesos finais da rodada anterior.
    import lth.pruning.imp as imp

    d, cfg = dados_sinteticos(), config_pequena()
    theta0 = nova_rede(d["X_treino"].shape[1], tuple(cfg["modelo"]["ocultas"]), d["n_classes"],
                       semente=cfg["semente"]).state_dict()
    entradas = []
    treinar_original = imp.treinar

    def espiao(rede, mascara, *a, **k):
        entradas.append({n: t.detach().clone() for n, t in rede.state_dict().items()})
        return treinar_original(rede, mascara, *a, **k)

    monkeypatch.setattr(imp, "treinar", espiao)
    imp.rodar_imp(cfg, d, raiz=tmp_path, log=lambda *_: None)
    assert len(entradas) == cfg["poda"]["rodadas"] + 1
    for estado in entradas:
        for n, t in theta0.items():
            assert torch.equal(estado[n], t), n
