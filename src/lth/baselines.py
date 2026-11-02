# Linhas de base do projeto.
#
#   XGBoost e Random Forest (H2): mesma busca aleatória pequena para os dois, escolha pela acurácia
#   de validação, acurácia de teste reportada no modelo escolhido.
#   MLP densa estreita (H3): rede densa com o mesmo número de pesos que o bilhete de uma rodada,
#   treinada com orçamento igual ao total de iterações que a poda iterativa gastou até aquela rodada.

import json
import time
from pathlib import Path

import numpy as np

from lth.masks import mascara_cheia, pesos_podaveis
from lth.models import nova_rede
from lth.train import treinar


# ------------------------------------------------------------------ árvores
def _sortear(espaco, rng):
    return {k: (v[int(rng.integers(len(v)))] if isinstance(v, list) else v(rng)) for k, v in espaco.items()}


ESPACO_RF = {
    "n_estimators": [100, 250, 500],
    "max_depth": [None, 5, 10, 20, 30],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", 0.5, 1.0],
    "criterion": ["gini", "entropy"],
}

ESPACO_XGB = {
    "learning_rate": lambda r: float(10 ** r.uniform(-3, np.log10(0.3))),
    "max_depth": [2, 3, 4, 6, 8, 10],
    "subsample": lambda r: float(r.uniform(0.5, 1.0)),
    "colsample_bytree": lambda r: float(r.uniform(0.5, 1.0)),
    "min_child_weight": lambda r: float(10 ** r.uniform(0, 2)),
    "reg_lambda": lambda r: float(10 ** r.uniform(-3, 1)),
}


def _modelo(nome, params, semente):
    if nome == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**params, n_jobs=-1, random_state=semente)
    if nome == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params, n_estimators=1000, early_stopping_rounds=50, tree_method="hist",
                             eval_metric="logloss", random_state=semente, n_jobs=-1)
    raise ValueError(nome)


def buscar_arvore(nome, dados, n_iter=20, semente=0, log=print):
    # Busca aleatória; devolve o resumo do melhor modelo pela acurácia de validação.
    espaco = ESPACO_RF if nome == "random_forest" else ESPACO_XGB
    rng = np.random.default_rng(semente)
    Xtr, ytr, Xva, yva, Xte, yte = (dados[k] for k in ("X_treino", "y_treino", "X_val", "y_val", "X_teste", "y_teste"))
    tentativas, melhor = [], None
    inicio = time.perf_counter()
    for i in range(n_iter):
        params = _sortear(espaco, rng)
        m = _modelo(nome, params, semente)
        if nome == "xgboost":
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            m.fit(Xtr, ytr)
        acc_val = float((m.predict(Xva) == yva).mean())
        t = {"tentativa": i, "params": params, "acc_val": acc_val}
        tentativas.append(t)
        if melhor is None or acc_val > melhor["acc_val"]:
            melhor = {**t, "acc_teste": float((m.predict(Xte) == yte).mean()),
                      "acc_treino": float((m.predict(Xtr) == ytr).mean())}
    resumo = {"metodo": nome, "acc_teste": melhor["acc_teste"], "acc_val": melhor["acc_val"],
              "acc_treino": melhor["acc_treino"], "melhores_params": melhor["params"],
              "n_iter": n_iter, "segundos": time.perf_counter() - inicio}
    log(f"{nome}: acc teste = {resumo['acc_teste']:.3f} (val {resumo['acc_val']:.3f}) em {resumo['segundos']:.0f} s")
    return resumo, tentativas


def rodar_arvores(config, dados, n_iter=20, raiz=".", retomar=True, log=print):
    nome_exp, semente = config.get("experimento", config["conjunto"]), config["semente"]
    saida = {}
    for metodo in ("xgboost", "random_forest"):
        arq = Path(raiz) / "results" / nome_exp / metodo / f"s{semente}" / "resultado.json"
        if retomar and arq.exists():
            saida[metodo] = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            log(f"{metodo}: já feito, lido do disco")
            continue
        resumo, tentativas = buscar_arvore(metodo, dados, n_iter, semente, log)
        resumo.update({"conjunto": config["conjunto"], "semente": semente})
        arq.parent.mkdir(parents=True, exist_ok=True)
        arq.write_text(json.dumps({"resumo": resumo, "tentativas": tentativas}, ensure_ascii=False, indent=1,
                                  default=str), encoding="utf-8")
        saida[metodo] = resumo
    return saida


# ------------------------------------------------------------------ MLP densa estreita (H3)
def n_pesos(entradas, ocultas, saidas):
    dims = [entradas, *ocultas, saidas]
    return sum(a * b for a, b in zip(dims[:-1], dims[1:]))


def larguras_mesmo_numero_de_pesos(entradas, ocultas, saidas, alvo):
    # Encolhe todas as camadas ocultas pelo mesmo fator f até o número de pesos chegar ao alvo.
    def largura(f):
        return tuple(max(1, round(f * h)) for h in ocultas)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        f = (lo + hi) / 2
        if n_pesos(entradas, largura(f), saidas) < alvo:
            lo = f
        else:
            hi = f
    candidatas = {largura(lo), largura(hi)}
    return min(candidatas, key=lambda o: abs(n_pesos(entradas, o, saidas) - alvo))


def rodar_densa_estreita(config, dados, rodadas, dispositivo="cpu", raiz=".", retomar=True, log=print):
    # Para cada rodada pedida, lê o bilhete salvo, monta a densa com o mesmo número de pesos e treina
    # com max_iteracoes = soma das iterações da poda iterativa nas rodadas 0..r.
    nome_exp, semente = config.get("experimento", config["conjunto"]), config["semente"]
    pasta_imp = Path(raiz) / "results" / nome_exp / "imp" / f"s{semente}"
    pasta = Path(raiz) / "results" / nome_exp / "densa_estreita" / f"s{semente}"
    pasta.mkdir(parents=True, exist_ok=True)
    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(config["modelo"]["ocultas"])
    total = n_pesos(entradas, ocultas, saidas)

    resumos = []
    for r in rodadas:
        arq = pasta / f"rodada_{r:02d}.json"
        if retomar and arq.exists():
            resumos.append(json.loads(arq.read_text(encoding="utf-8"))["resumo"])
            log(f"densa estreita (rodada {r:2d}): já feita, lida do disco")
            continue
        bilhetes = [json.loads((pasta_imp / f"rodada_{k:02d}.json").read_text(encoding="utf-8"))["resumo"]
                    for k in range(r + 1)]
        alvo = round(bilhetes[-1]["Pm"] * total)
        orcamento = int(sum(b["iteracoes"] for b in bilhetes))
        larg = larguras_mesmo_numero_de_pesos(entradas, ocultas, saidas, alvo)

        cfg = {**config, "treino": {**config["treino"], "max_iteracoes": orcamento}}
        rede = nova_rede(entradas, larg, saidas, semente=semente)
        rede, resumo, historico = treinar(rede, mascara_cheia(rede), dados, cfg, dispositivo, semente)
        resumo.update({"rodada": r, "metodo": "densa_estreita", "conjunto": config["conjunto"], "semente": semente,
                       "larguras": list(larg), "pesos": n_pesos(entradas, larg, saidas), "pesos_alvo": alvo,
                       "Pm_equivalente": n_pesos(entradas, larg, saidas) / total, "orcamento_iteracoes": orcamento})
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"densa estreita (rodada {r:2d}): larguras {larg}, {resumo['pesos']} pesos, orçamento {orcamento} it.; "
            f"acc teste (ES) = {resumo['acc_teste_es']:.3f}, ES na it. {resumo['iteracao_early_stopping']}, "
            f"{resumo['segundos']:.0f} s")
    return resumos
