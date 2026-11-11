import copy
import json

import numpy as np
import pytest

from lth.data import carregar_conjunto
from lth.pruning.imp import pastas, rodar_imp
from lth.registro import ConfiguracaoDiferente, assinatura, conferir_pasta, diferencas

SILENCIO = dict(log=lambda *_: None)


def dados_sinteticos(semente_divisao=0, n=2000, d=5):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, d)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] > 0).astype(np.int64)
    return carregar_conjunto("sintetico", X=X, y=y, normalizacao="padrao", semente_divisao=semente_divisao)


def config_pequena(**treino):
    return {
        "experimento": "teste", "conjunto": "sintetico", "semente": 0,
        "modelo": {"ocultas": [16, 8]},
        "treino": {"taxa": 0.01, "batch": 128, "max_iteracoes": 100, "avaliar_a_cada": 50, **treino},
        "poda": {"rodadas": 2, "taxa_oculta": 0.2, "taxa_saida": 0.1},
    }


# ------------------------------------------------------------------ assinatura
def test_assinatura_estavel_e_sensivel_ao_que_importa():
    a = assinatura(config_pequena())
    assert a["hash"] == assinatura(copy.deepcopy(config_pequena()))["hash"]
    assert a["hash"] != assinatura(config_pequena(max_iteracoes=200))["hash"]
    assert a["hash"] != assinatura(config_pequena(paciencia=30))["hash"]
    outra = config_pequena()
    outra["semente_divisao"] = 1
    assert a["hash"] != assinatura(outra)["hash"]


def test_numero_de_rodadas_fica_fora_da_assinatura():
    # Estender a poda de 2 para 4 rodadas reaproveita as rodadas já feitas.
    mais = config_pequena()
    mais["poda"]["rodadas"] = 4
    assert assinatura(config_pequena())["hash"] == assinatura(mais)["hash"]


def test_diferencas_legiveis():
    a, b = assinatura(config_pequena()), assinatura(config_pequena(max_iteracoes=200))
    assert diferencas(a["campos"], b["campos"]) == ["treino.max_iteracoes: 100 -> 200"]


# ------------------------------------------------------------------ bloqueio da retomada
def test_retomada_com_mesma_configuracao_funciona(tmp_path):
    d = dados_sinteticos()
    primeira = rodar_imp(config_pequena(), d, raiz=tmp_path, **SILENCIO)
    segunda = rodar_imp(config_pequena(), d, raiz=tmp_path, **SILENCIO)
    assert [r["acc_val_es"] for r in primeira] == [r["acc_val_es"] for r in segunda]
    assert all(r["assinatura"] == assinatura(config_pequena(), "mlp", d)["hash"] for r in segunda)


def test_retomada_recusa_outra_configuracao(tmp_path):
    # É exatamente o caso do piloto: mesmas pastas, outro número de iterações.
    d = dados_sinteticos()
    rodar_imp(config_pequena(), d, raiz=tmp_path, **SILENCIO)
    with pytest.raises(ConfiguracaoDiferente, match="max_iteracoes"):
        rodar_imp(config_pequena(max_iteracoes=200), d, raiz=tmp_path, **SILENCIO)


def test_retomada_recusa_outros_dados(tmp_path):
    rodar_imp(config_pequena(), dados_sinteticos(semente_divisao=0), raiz=tmp_path, **SILENCIO)
    with pytest.raises(ConfiguracaoDiferente, match="impressao_dados"):
        rodar_imp(config_pequena(), dados_sinteticos(semente_divisao=1), raiz=tmp_path, **SILENCIO)


def test_pasta_com_resultados_sem_assinatura_e_recusada(tmp_path):
    cfg = config_pequena()
    pasta_res, _ = pastas(cfg, tmp_path)
    pasta_res.mkdir(parents=True)
    (pasta_res / "rodada_00.json").write_text(json.dumps({"resumo": {"Pm": 1.0}}), encoding="utf-8")
    with pytest.raises(ConfiguracaoDiferente, match="sem assinatura"):
        rodar_imp(cfg, dados_sinteticos(), raiz=tmp_path, **SILENCIO)


def test_json_trocado_dentro_da_pasta_e_recusado(tmp_path):
    # Mesmo com o manifesto certo, um JSON copiado de outro experimento é detectado.
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    pasta_res, _ = pastas(cfg, tmp_path)
    arq = pasta_res / "rodada_01.json"
    conteudo = json.loads(arq.read_text(encoding="utf-8"))
    conteudo["resumo"]["assinatura"] = "outra"
    arq.write_text(json.dumps(conteudo), encoding="utf-8")
    with pytest.raises(ConfiguracaoDiferente, match="rodada_01"):
        rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)


def test_conferir_pasta_grava_manifesto(tmp_path):
    a = assinatura(config_pequena())
    m = conferir_pasta(tmp_path / "nova", a, raiz=tmp_path)
    salvo = json.loads((tmp_path / "nova" / "configuracao.json").read_text(encoding="utf-8"))
    assert salvo["hash"] == a["hash"] == m["hash"]


# ------------------------------------------------------------------ v2: código, partições e máscaras
def test_mudar_o_codigo_muda_a_assinatura(monkeypatch):
    import lth.registro as reg
    antes = assinatura(config_pequena())
    original = reg._fonte
    monkeypatch.setattr(reg, "_fonte", lambda m: original(m) + ("\n# mudou" if m == "lth.train" else ""))
    depois = assinatura(config_pequena())
    assert antes["hash"] != depois["hash"]
    assert [d.split(":")[0] for d in diferencas(antes["campos"], depois["campos"])] == ["codigo.lth.train"]


def test_metricas_entram_em_todas_as_assinaturas():
    from lth.registro import MODULOS
    assert all("lth.metrics" in mods for mods in MODULOS.values())
    assert "lth.pruning.controles" in MODULOS["controle"] and "lth.pruning.controles" not in MODULOS["mlp"]


def test_retomada_recusa_codigo_alterado(tmp_path, monkeypatch):
    import lth.registro as reg
    d = dados_sinteticos()
    rodar_imp(config_pequena(), d, raiz=tmp_path, **SILENCIO)
    original = reg._fonte
    monkeypatch.setattr(reg, "_fonte", lambda m: original(m) + ("\n# mudou" if m == "lth.masks" else ""))
    with pytest.raises(ConfiguracaoDiferente, match="codigo.lth.masks"):
        rodar_imp(config_pequena(), d, raiz=tmp_path, **SILENCIO)


def test_manifesto_tem_hash_de_cada_particao(tmp_path):
    from lth.registro import impressao_particoes
    d = dados_sinteticos()
    a = assinatura(config_pequena(), "mlp", d)
    assert set(a["campos"]["particoes"]) == {"treino", "val", "teste"}
    outro = {**d, "X_teste": d["X_teste"] + 1}
    p1, p2 = impressao_particoes(d), impressao_particoes(outro)
    assert p1["treino"] == p2["treino"] and p1["val"] == p2["val"] and p1["teste"] != p2["teste"]


def test_mascara_alterada_e_recusada(tmp_path):
    import torch
    from lth.registro import MascaraAlterada, conferir_mascara
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    _, ck = pastas(cfg, tmp_path)
    arq = ck / "mascara_01.pt"
    assert len(conferir_mascara(arq)) == 64
    m = torch.load(arq, weights_only=True)
    primeira = next(iter(m))
    m[primeira][0, 0] = ~m[primeira][0, 0]
    torch.save(m, arq)
    with pytest.raises(MascaraAlterada, match="mudou"):
        conferir_mascara(arq)
    with pytest.raises(MascaraAlterada):
        rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)   # a retomada lê a máscara e confere


def test_mascara_sem_hash_registrado_e_recusada(tmp_path):
    from lth.registro import INDICE_MASCARAS, MascaraAlterada, conferir_mascara
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    _, ck = pastas(cfg, tmp_path)
    (ck / INDICE_MASCARAS).unlink()
    with pytest.raises(MascaraAlterada, match="não tem hash"):
        conferir_mascara(ck / "mascara_01.pt")


def test_manifesto_registra_classes_e_ambiente(tmp_path):
    d, cfg = dados_sinteticos(), config_pequena()
    rodar_imp(cfg, d, raiz=tmp_path, **SILENCIO)
    pasta_res, _ = pastas(cfg, tmp_path)
    manifesto = json.loads((pasta_res / "configuracao.json").read_text(encoding="utf-8"))
    assert set(manifesto["campos"]["classe_1_por_particao"]) == {"treino", "val", "teste"}
    assert manifesto["ambiente"]["torch"] and "cudnn_deterministico" in manifesto["ambiente"]
