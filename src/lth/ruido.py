# H4: atributos de ruído.
#
# Para cada nível de ruído (fração de colunas gaussianas somadas aos atributos reais):
#   1. roda a poda iterativa e as árvores nos mesmos dados com ruído;
#   2. mede, em cada rodada, quanto das conexões da 1ª camada sobrevive em cada atributo (s_j) e
#      compara atributos de ruído com atributos reais: R_ruido = média de s_j no ruído / média nos reais,
#      com teste de permutação (R < 1 e p pequeno = a poda descarta mais o ruído).
# A divisão treino/validação/teste é a mesma em todos os níveis (mesma semente de divisão).

from pathlib import Path

import numpy as np
import pandas as pd

from lth.baselines import rodar_arvores
from lth.data import carregar_conjunto
from lth.masks import carregar_mascara
from lth.metrics import razao_ruido, sobrevivencia_por_atributo, teste_permutacao
from lth.pruning.imp import pastas, rodar_imp


def nome_experimento(base, nivel):
    return f"{base}_ruido{int(round(100 * nivel)):03d}"


def config_do_nivel(config, nivel):
    base = config.get("experimento", config["conjunto"])
    return {**config, "experimento": nome_experimento(base, nivel), "atributos_ruido": nivel}


def rodar_niveis(config, niveis, dispositivo="cpu", raiz=".", n_iter_arvores=20, carregar=None, log=print):
    # Devolve {nivel: {"imp": [...], "arvores": {...}, "indices_ruido": array, "n_atributos": int}}.
    carregar = carregar or (lambda nivel: carregar_conjunto(config["conjunto"], semente_divisao=0,
                                                            atributos_ruido=nivel, semente_ruido=config["semente"]))
    saida = {}
    for nivel in niveis:
        cfg = config_do_nivel(config, nivel)
        dados = carregar(nivel)
        log(f"--- ruído {nivel:.0%}: {dados['n_atributos']} atributos ({len(dados['indices_ruido'])} de ruído) ---")
        imp = rodar_imp(cfg, dados, dispositivo=dispositivo, raiz=raiz, log=log)
        arv = rodar_arvores(cfg, dados, n_iter=n_iter_arvores, raiz=raiz, log=log) if n_iter_arvores else {}
        saida[nivel] = {"imp": imp, "arvores": arv, "indices_ruido": np.asarray(dados["indices_ruido"]),
                        "n_atributos": dados["n_atributos"]}
    return saida


def primeira_camada(mascara):
    return next(iter(mascara.values())).cpu().numpy()


def sobrevivencia(config, nivel, indices_ruido, raiz=".", n_perm=10_000):
    # Uma linha por rodada (1..R): Pm da 1ª camada, s médio nos reais e no ruído, R_ruido e p.
    # Também devolve {rodada: vetor s_j} para gráficos por atributo.
    cfg = config_do_nivel(config, nivel)
    _, pasta_ck = pastas(cfg, raiz)
    linhas, por_atributo = [], {}
    for r in range(1, cfg["poda"]["rodadas"] + 1):
        arq = pasta_ck / f"mascara_{r:02d}.pt"
        if not arq.exists():
            break
        s = sobrevivencia_por_atributo(primeira_camada(carregar_mascara(arq)))
        por_atributo[r] = s
        ruido = np.zeros(len(s), dtype=bool)
        ruido[np.asarray(indices_ruido, dtype=int)] = True
        linha = {"nivel": nivel, "rodada": r, "Pm_1a_camada": float(s.mean()),
                 "s_reais": float(s[~ruido].mean()),
                 "s_ruido": float(s[ruido].mean()) if ruido.any() else np.nan}
        if ruido.any() and s[~ruido].mean() > 0:
            linha["R_ruido"] = razao_ruido(s, indices_ruido)
            linha["p_permutacao"] = teste_permutacao(s, indices_ruido, n=n_perm, semente=r)
        else:
            linha["R_ruido"], linha["p_permutacao"] = np.nan, np.nan
        linhas.append(linha)
    return pd.DataFrame(linhas), por_atributo


def perda_com_ruido(resultados):
    # Δ_ruido por modelo: acurácia sem ruído menos acurácia com ruído (positivo = perdeu com o ruído).
    # O bilhete de cada nível é a rodada de maior acurácia de VALIDAÇÃO.
    linhas = []
    for nivel, res in resultados.items():
        imp = pd.DataFrame(res["imp"])
        escolhido = imp.loc[imp["acc_val_es"].idxmax()]
        linha = {"nivel": nivel, "MLP densa": imp["acc_teste_es"].iloc[0],
                 "bilhete (escolhido pela validação)": escolhido["acc_teste_es"],
                 "Pm do bilhete escolhido": escolhido["Pm"]}
        for k, rotulo in (("xgboost", "XGBoost"), ("random_forest", "Random Forest")):
            if k in res["arvores"]:
                linha[rotulo] = res["arvores"][k]["acc_teste"]
        linhas.append(linha)
    acc = pd.DataFrame(linhas).set_index("nivel").sort_index()
    modelos = [c for c in acc.columns if c != "Pm do bilhete escolhido"]
    delta = acc[modelos].iloc[0] - acc[modelos]
    return acc, delta
