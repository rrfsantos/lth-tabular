# Linhas de base do projeto.
#
#   XGBoost e Random Forest (H2): mesma busca aleatória pequena para os dois, escolha pela acurácia
#   de validação. O teste NÃO é lido aqui (v4, Opção A): o resultado guarda os hiperparâmetros escolhidos, e
#   a avaliação final (lth.avaliacao) reajusta o modelo escolhido, confere a acurácia de validação e só
#   então calcula o teste.
#   MLP densa estreita (H3): rede densa com o mesmo número de pesos que o bilhete de uma rodada.
#   Treino definido em config["densa_estreita"]:
#     max_iteracoes : iterações de treino da densa (protocolo v2: 12.000, as mesmas de cada rodada do bilhete);
#                     None = orçamento total da busca do bilhete (soma das iterações das rodadas 0..r);
#     paciencia     : None no protocolo v2 (nenhuma rede para cedo; o early stopping só lê o melhor ponto).
#   O custo da busca do bilhete e o custo da densa são registrados em colunas separadas.
#
# Rastreabilidade (lth.registro): cada pasta tem configuracao.json; a densa estreita só usa orçamentos de uma
# poda iterativa com a mesma assinatura de MLP. O resumo separa pesos, iterações gastas, orçamento e tempo.

import json
import time
from pathlib import Path

import numpy as np

from lth.masks import mascara_cheia, pesos_podaveis
from lth.models import nova_rede
from lth.registro import (assinatura, carimbar, conferir_pasta, conferir_resultado, exigir_mesma_origem,
                          sementes)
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


def ajustar_arvore(nome, params, dados, semente=0):
    # Ajusta uma árvore com os hiperparâmetros dados (o XGBoost usa a validação para o early stopping).
    m = _modelo(nome, params, semente)
    if nome == "xgboost":
        m.fit(dados["X_treino"], dados["y_treino"], eval_set=[(dados["X_val"], dados["y_val"])], verbose=False)
    else:
        m.fit(dados["X_treino"], dados["y_treino"])
    return m


def buscar_arvore(nome, dados, n_iter=20, semente=0, log=print):
    # Busca aleatória; devolve o resumo do melhor modelo pela acurácia de validação.
    espaco = ESPACO_RF if nome == "random_forest" else ESPACO_XGB
    rng = np.random.default_rng(semente)
    Xtr, ytr, Xva, yva = (dados[k] for k in ("X_treino", "y_treino", "X_val", "y_val"))
    tentativas, melhor, modelo_melhor = [], None, None
    inicio = time.perf_counter()
    for i in range(n_iter):
        params = _sortear(espaco, rng)
        m = ajustar_arvore(nome, params, dados, semente)
        acc_val = float((m.predict(Xva) == yva).mean())
        t = {"tentativa": i, "params": params, "acc_val": acc_val}
        tentativas.append(t)
        if melhor is None or acc_val > melhor["acc_val"]:
            melhor, modelo_melhor = t, m
    melhor = {**melhor, "acc_treino": float((modelo_melhor.predict(Xtr) == ytr).mean())}
    resumo = {"metodo": nome, "acc_val": melhor["acc_val"],
              "acc_treino": melhor["acc_treino"], "melhores_params": melhor["params"],
              "n_iter": n_iter, "segundos": time.perf_counter() - inicio}
    log(f"{nome}: acc val = {resumo['acc_val']:.3f} em {resumo['segundos']:.0f} s")
    return resumo, tentativas


def rodar_arvores(config, dados, n_iter=20, raiz=".", retomar=True, log=print):
    nome_exp, semente = config.get("experimento", config["conjunto"]), sementes(config)["inicializacao"]
    assin = assinatura(config, "arvores", dados, extra={"n_iter": n_iter})
    saida = {}
    for metodo in ("xgboost", "random_forest"):
        pasta = Path(raiz) / "results" / nome_exp / metodo / f"s{semente}"
        conferir_pasta(pasta, assin, raiz, descricao=f"linha de base: {metodo}")
        arq = pasta / "resultado.json"
        if retomar and arq.exists():
            resumo = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            saida[metodo] = conferir_resultado(resumo, assin, arq)
            log(f"{metodo}: já feito, lido do disco")
            continue
        resumo, tentativas = buscar_arvore(metodo, dados, n_iter, semente, log)
        resumo.update({"conjunto": config["conjunto"], "semente": semente})
        carimbar(resumo, assin, raiz)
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
    # Para cada rodada pedida, lê o bilhete salvo e monta a densa com o mesmo número de pesos. Ela treina
    # densa_estreita.max_iteracoes iterações ou, se None, a soma das iterações da poda nas rodadas 0..r.
    nome_exp, semente = config.get("experimento", config["conjunto"]), sementes(config)["inicializacao"]
    pasta_imp = Path(raiz) / "results" / nome_exp / "imp" / f"s{semente}"
    pasta = Path(raiz) / "results" / nome_exp / "densa_estreita" / f"s{semente}"
    pasta_pesos = Path(raiz) / "checkpoints" / nome_exp / "densa_estreita" / f"s{semente}"
    exigir_mesma_origem(pasta_imp, assinatura(config, "mlp", dados), "os orçamentos da poda iterativa")
    assin = assinatura(config, "densa_estreita", dados)
    conferir_pasta(pasta, assin, raiz, descricao="linha de base: MLP densa estreita")
    cfg_densa = config.get("densa_estreita", {})
    paciencia = cfg_densa.get("paciencia", config["treino"].get("paciencia"))
    max_it_densa = cfg_densa.get("max_iteracoes")   # None = orçamento total da busca do bilhete
    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(config["modelo"]["ocultas"])
    total = n_pesos(entradas, ocultas, saidas)

    resumos = []
    for r in rodadas:
        arq = pasta / f"rodada_{r:02d}.json"
        pesos = pasta_pesos / f"pesos_es_{r:02d}.pt"
        if retomar and arq.exists() and pesos.exists():
            resumo = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            resumos.append(conferir_resultado(resumo, assin, arq))
            log(f"densa estreita (rodada {r:2d}): já feita, lida do disco")
            continue
        bilhetes = [json.loads((pasta_imp / f"rodada_{k:02d}.json").read_text(encoding="utf-8"))["resumo"]
                    for k in range(r + 1)]
        alvo = round(bilhetes[-1]["Pm"] * total)
        custo_busca = int(sum(b["iteracoes"] for b in bilhetes))     # iterações gastas para achar o bilhete
        max_it = int(max_it_densa) if max_it_densa else custo_busca
        larg = larguras_mesmo_numero_de_pesos(entradas, ocultas, saidas, alvo)

        cfg = {**config, "treino": {**config["treino"], "max_iteracoes": max_it, "paciencia": paciencia}}
        rede = nova_rede(entradas, larg, saidas, semente=semente)
        rede, resumo, historico = treinar(rede, mascara_cheia(rede), dados, cfg, dispositivo, semente,
                                          salvar_pesos_em=pesos)
        resumo.update({"rodada": r, "metodo": "densa_estreita", "conjunto": config["conjunto"], "semente": semente,
                       "larguras": list(larg), "pesos": n_pesos(entradas, larg, saidas), "pesos_alvo": alvo,
                       "Pm_equivalente": n_pesos(entradas, larg, saidas) / total,
                       # custo em colunas separadas (parecer): reservado x gasto, pelos dois métodos
                       "max_iteracoes_densa": max_it,
                       "iteracoes_gastas_densa": resumo["iteracoes"],
                       "iteracoes_gastas_bilhete": custo_busca,
                       "segundos_gastos_densa": resumo["segundos"],
                       "segundos_gastos_bilhete": float(sum(b["segundos"] for b in bilhetes)),
                       "paciencia": paciencia})
        carimbar(resumo, assin, raiz)
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"densa estreita (rodada {r:2d}): larguras {larg}, {resumo['pesos']} pesos, {max_it} it. (bilhete: {custo_busca}); "
            f"acc val (ES) = {resumo['acc_val_es']:.3f}, ES na it. {resumo['iteracao_early_stopping']}, "
            f"{resumo['segundos']:.0f} s")
    return resumos
