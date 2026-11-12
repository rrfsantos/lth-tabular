# Avaliação final no conjunto de teste (v4, Opção A da auditoria de 3/11).
#
# Regra: nenhuma escolha usa o teste. O treino (lth.train) só lê treino e validação e grava os pesos do melhor
# ponto da validação de cada rede. Depois que as escolhas estão CONGELADAS, este módulo calcula o teste uma
# vez, só nos pontos definidos antes de rodar (o plano, em config["avaliacao"]):
#   - bilhete, reinicialização, máscara aleatória e densa estreita nas rodadas fixas de Pm;
#   - o bilhete escolhido pela validação em cada nível de ruído (H2);
#   - XGBoost e Random Forest: o modelo escolhido pela validação é reajustado com os hiperparâmetros gravados,
#     a acurácia de validação é conferida e só então o teste é calculado.
# congelar() grava o plano em results/<experimento>/congelamento.json; avaliar_final() recusa rodar sem ele
# ou com um plano diferente. Cada rede é reconstruída a partir dos pesos gravados (SHA-256 conferido), e a
# acurácia de validação recalculada precisa bater com a gravada no treino.
# Os resultados ficam em results/<experimento do nível>/teste/s<semente>/avaliacao.json (um por semente;
# antes de 12/11 era um arquivo por experimento, o que fazia a semente 1 colidir com a semente 0).

import datetime
import json
from pathlib import Path

import pandas as pd
import torch

from lth.baselines import ajustar_arvore
from lth.data import carregar_dados
from lth.models import nova_rede
from lth.pruning.controles import pasta_controle
from lth.pruning.imp import pastas
from lth.registro import (ConfiguracaoDiferente, assinatura, carimbar, commit_atual, conferir_arquivo,
                          conferir_resultado, sementes)
from lth.ruido import config_do_nivel
from lth.train import avaliar, carregar_pesos

METODOS = ("bilhete", "reinicializacao", "mascara_aleatoria", "densa_estreita")
ARVORES = ("xgboost", "random_forest")
TOLERANCIA_VAL = 1e-6


def plano(config):
    a = config.get("avaliacao", {})
    return {"rodadas_fixas": [int(r) for r in a.get("rodadas_fixas", [0, 5, 10, 15, 21, 25])],
            "niveis_ruido": [float(n) for n in a.get("niveis_ruido", [0.0])],
            "metodos": list(a.get("metodos", METODOS)),
            "arvores": bool(a.get("arvores", True)),
            "bilhete_escolhido_pela_validacao": True}


def _base(config):
    return config.get("experimento", config["conjunto"])


def congelar(config, raiz=".", descricao=None):
    # Grava (ou confere) o plano da avaliação final. Depois de congelado, o plano não muda.
    arq = Path(raiz) / "results" / _base(config) / "congelamento.json"
    p = plano(config)
    if arq.exists():
        salvo = json.loads(arq.read_text(encoding="utf-8"))
        if salvo["plano"] != p:
            raise ConfiguracaoDiferente(f"{arq} congelou outro plano de avaliação:\n  {salvo['plano']}\nagora:\n  {p}")
        return salvo
    arq.parent.mkdir(parents=True, exist_ok=True)
    conteudo = {"plano": p, "conjunto": config["conjunto"], "sementes": sementes(config),
                "criado_em": datetime.datetime.now().isoformat(timespec="seconds"), "commit": commit_atual(raiz),
                "descricao": descricao}
    arq.write_text(json.dumps(conteudo, ensure_ascii=False, indent=1), encoding="utf-8")
    return conteudo


def _ler(arq, assin):
    return conferir_resultado(json.loads(Path(arq).read_text(encoding="utf-8"))["resumo"], assin, arq)


def _rede_testada(resumo, arq_pesos, entradas, ocultas, saidas, T, dispositivo):
    # Reconstrói a rede do melhor ponto da validação, confere o hash e a validação, e calcula o teste.
    if resumo.get("sha256_pesos_es") != conferir_arquivo(arq_pesos):
        raise ConfiguracaoDiferente(f"{arq_pesos} não é o arquivo de pesos registrado no resultado do treino")
    rede = nova_rede(entradas, ocultas, saidas, semente=0).to(dispositivo)
    rede.load_state_dict(carregar_pesos(arq_pesos, dispositivo))
    acc_val = avaliar(rede, *T["val"])[1]
    if abs(acc_val - resumo["acc_val_es"]) > TOLERANCIA_VAL:
        raise ConfiguracaoDiferente(f"{arq_pesos}: acurácia de validação recalculada {acc_val:.6f} difere da "
                                    f"gravada no treino {resumo['acc_val_es']:.6f}")
    return avaliar(rede, *T["teste"])[1]


def avaliar_nivel(config, nivel, dados, raiz=".", dispositivo="cpu"):
    cfg = config_do_nivel(config, nivel)
    p = plano(config)
    semente = sementes(cfg)["inicializacao"]
    T = {k: (torch.as_tensor(dados[f"X_{k}"], device=dispositivo), torch.as_tensor(dados[f"y_{k}"], device=dispositivo))
         for k in ("val", "teste")}
    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(cfg["modelo"]["ocultas"])
    linhas = []

    def linha(metodo, rodada, resumo, acc_teste, **extra):
        linhas.append({"conjunto": cfg["conjunto"], "semente": semente, "experimento": _base(config),
                       "nivel": nivel, "metodo": metodo, "rodada": rodada,
                       "Pm": resumo.get("Pm_equivalente", resumo.get("Pm")), "acc_val": resumo.get("acc_val_es", resumo.get("acc_val")),
                       "acc_teste": acc_teste,
                       "fracao_classe_mais_prevista_val": resumo.get("fracao_classe_mais_prevista"), **extra})

    # bilhete: rodadas fixas + o escolhido pela validação
    pasta_res, pasta_ck = pastas(cfg, raiz)
    a_mlp = assinatura(cfg, "mlp", dados)
    todos = {int(a.stem.split("_")[1]): _ler(a, a_mlp) for a in sorted(pasta_res.glob("rodada_*.json"))}
    if "bilhete" in p["metodos"]:
        for r in p["rodadas_fixas"]:
            acc = _rede_testada(todos[r], pasta_ck / f"pesos_es_{r:02d}.pt", entradas, ocultas, saidas, T, dispositivo)
            linha("bilhete", r, todos[r], acc)
    if p["bilhete_escolhido_pela_validacao"]:
        r = max(todos, key=lambda k: todos[k]["acc_val_es"])
        acc = _rede_testada(todos[r], pasta_ck / f"pesos_es_{r:02d}.pt", entradas, ocultas, saidas, T, dispositivo)
        linha("bilhete_escolhido", r, todos[r], acc)

    # controles principais nas rodadas fixas
    a_ctrl = assinatura(cfg, "controle", dados)
    for tipo in ("reinicializacao", "mascara_aleatoria"):
        if tipo not in p["metodos"]:
            continue
        pres, pck = pasta_controle(cfg, tipo, 0, raiz), pasta_controle(cfg, tipo, 0, raiz, topo="checkpoints")
        for r in p["rodadas_fixas"]:
            if r == 0:
                continue
            resumo = _ler(pres / f"rodada_{r:02d}.json", a_ctrl)
            acc = _rede_testada(resumo, pck / f"pesos_es_{r:02d}.pt", entradas, ocultas, saidas, T, dispositivo)
            linha(tipo, r, resumo, acc)

    # densa estreita nas rodadas fixas
    if "densa_estreita" in p["metodos"]:
        a_densa = assinatura(cfg, "densa_estreita", dados)
        base = Path(raiz) / "results" / cfg["experimento"] / "densa_estreita" / f"s{semente}"
        base_ck = Path(raiz) / "checkpoints" / cfg["experimento"] / "densa_estreita" / f"s{semente}"
        for r in p["rodadas_fixas"]:
            if r == 0:
                continue
            resumo = _ler(base / f"rodada_{r:02d}.json", a_densa)
            acc = _rede_testada(resumo, base_ck / f"pesos_es_{r:02d}.pt", entradas, tuple(resumo["larguras"]), saidas,
                                T, dispositivo)
            linha("densa_estreita", r, resumo, acc, pesos=resumo["pesos"])

    # árvores: reajuste do modelo escolhido, conferência da validação, teste
    if p["arvores"]:
        for metodo in ARVORES:
            arq = Path(raiz) / "results" / cfg["experimento"] / metodo / f"s{semente}" / "resultado.json"
            resumo = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            m = ajustar_arvore(metodo, resumo["melhores_params"], dados, semente)
            acc_val = float((m.predict(dados["X_val"]) == dados["y_val"]).mean())
            acc = float((m.predict(dados["X_teste"]) == dados["y_teste"]).mean())
            linha(metodo, None, {"acc_val": resumo["acc_val"]}, acc, acc_val_reajuste=acc_val,
                  validacao_confere=abs(acc_val - resumo["acc_val"]) <= TOLERANCIA_VAL)
    return linhas


def avaliar_final(config, niveis=None, raiz=".", dispositivo="cpu", carregar=None, log=print):
    # Devolve um DataFrame com uma linha por ponto avaliado: nivel, metodo, rodada, Pm, acc_val, acc_teste.
    congelamento = Path(raiz) / "results" / _base(config) / "congelamento.json"
    if not congelamento.exists():
        raise ConfiguracaoDiferente("Sem congelamento: rode avaliacao.congelar(config) antes de calcular o teste.")
    salvo = json.loads(congelamento.read_text(encoding="utf-8"))
    if salvo["plano"] != plano(config):
        raise ConfiguracaoDiferente("O plano da configuração difere do congelado; não calculo o teste.")
    p = plano(config)
    niveis = p["niveis_ruido"] if niveis is None else [float(n) for n in niveis]
    fora = [n for n in niveis if n not in p["niveis_ruido"]]
    if fora:
        raise ValueError(f"níveis fora do plano congelado: {fora}")
    carregar = carregar or (lambda nivel: carregar_dados(config_do_nivel(config, nivel)))
    todas = []
    for nivel in niveis:
        cfg = config_do_nivel(config, nivel)
        dados = carregar(nivel)
        assin = assinatura(cfg, "avaliacao", dados, extra={"plano": p})
        arq = Path(raiz) / "results" / cfg["experimento"] / "teste" / f"s{sementes(cfg)['inicializacao']}" / "avaliacao.json"
        if arq.exists():
            salvo_nivel = json.loads(arq.read_text(encoding="utf-8"))
            if salvo_nivel.get("assinatura") == assin["hash"]:
                todas += salvo_nivel["linhas"]
                log(f"ruído {nivel:.0%}: avaliação final já feita, lida do disco")
                continue
            raise ConfiguracaoDiferente(f"{arq} foi produzido com outra assinatura; não sobrescrevo o teste.")
        linhas = avaliar_nivel(config, nivel, dados, raiz, dispositivo)
        conteudo = carimbar({"linhas": linhas, "congelamento": salvo["criado_em"]}, assin, raiz)
        arq.parent.mkdir(parents=True, exist_ok=True)
        arq.write_text(json.dumps(conteudo, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        log(f"ruído {nivel:.0%}: teste calculado em {len(linhas)} pontos")
        todas += linhas
    return pd.DataFrame(todas)
