# H4: atributos de ruído.
#
# Para cada nível de ruído (fração de colunas gaussianas somadas aos atributos reais):
#   1. roda a poda iterativa, os controles (reinicialização e máscara aleatória), a MLP densa estreita
#      e as árvores, todos nos mesmos dados com ruído;
#   2. mede, em cada rodada, quanto das conexões da 1ª camada sobrevive em cada atributo (s_j) e
#      compara atributos de ruído com atributos reais: R_ruido = média de s_j no ruído / média nos reais,
#      com teste de permutação (R < 1 e p pequeno = a poda descarta mais o ruído).
# A comparação principal é em Pm FIXO (mesma rodada em todos os níveis), para não misturar o efeito do
# ruído com o do grau de poda; e é feita também para os controles, para separar seleção de atributos de
# simples redução de capacidade (recomendações do parecer da fase piloto).
# A divisão treino/validação/teste e as colunas de ruído vêm das sementes da configuração (lth.data).
#
# Pm efetivo (auditoria de 3/11): a poda é por camada (mesma fração de cada camada em qualquer nível de
# ruído), mas o ruído aumenta a 1ª camada, então a fração GLOBAL de pesos na mesma rodada pode diferir um
# pouco entre os níveis. perda_em_pm_fixo() mostra o Pm de cada nível e conferir_pm() mede a diferença.
# Análise principal da H4: D = Δ_ruído(MLP densa) - Δ_ruído(bilhete) em cada nível fixo de Pm (D > 0 = o
# bilhete degrada menos). R_ruido é a medida estrutural complementar.
# Os testes de permutação por rodada são EXPLORATÓRIOS (rodadas dependentes, muitos testes); os contrastes
# principais da H4 são definidos antes da matriz completa (aggregate.py).
#
# v4 (Opção A): as tabelas da H4 usam o teste da avaliação final (lth.avaliacao), que só existe nos pontos
# congelados. tabela_longa() monta a curva de VALIDAÇÃO por rodada a partir dos resultados do treino.
# Regra de exclusão (definida antes da matriz): um método que, sem ruído, prevê uma única classe em 99% ou
# mais das linhas da validação está colapsado; o contraste D dele naquela rodada não é calculado.

from pathlib import Path

import numpy as np
import pandas as pd

from lth.baselines import rodar_arvores, rodar_densa_estreita
from lth.data import carregar_dados
from lth.metrics import razao_ruido, sobrevivencia_por_atributo, teste_permutacao
from lth.pruning.controles import PRINCIPAIS as CONTROLES
from lth.pruning.controles import rodar_controle
from lth.pruning.imp import pastas, rodar_imp
from lth.registro import carregar_mascara_conferida


def nome_experimento(base, nivel):
    return f"{base}_ruido{int(round(100 * nivel)):03d}"


def config_do_nivel(config, nivel):
    # O nível 0 usa o próprio experimento base: são os mesmos treinos dos notebooks 02 a 04 (mesma
    # assinatura), então nada é treinado de novo. Os níveis com ruído ganham o sufixo _ruidoNNN.
    # ruido_por_semente (decisão de 19/11/2026, sugestão do orientador): nos níveis com ruído, as colunas de
    # ruído passam a ser sorteadas com a semente de inicialização (semente_ruido = semente), para que o IC
    # entre sementes inclua a variação do sorteio do ruído. A semente 0 e o nível 0 não mudam.
    base = config.get("experimento", config["conjunto"])
    nome = base if nivel == 0 else nome_experimento(base, nivel)
    cfg = {**config, "experimento": nome, "atributos_ruido": float(nivel)}
    if nivel != 0 and config.get("ruido_por_semente"):
        cfg["semente_ruido"] = int(config["semente"])
    return cfg


def rodar_niveis(config, niveis, dispositivo="cpu", raiz=".", n_iter_arvores=20, controles=CONTROLES,
                 rodadas_densa=(), rodadas_controles=None, carregar=None, log=print):
    # Devolve {nivel: {"imp": [...], "controles": {tipo: [...]}, "densa": [...], "arvores": {...},
    #                  "indices_ruido": array, "n_atributos": int}}.
    # controles=() e rodadas_densa=() desligam essas partes (por exemplo, para um teste rápido).
    # rodadas_controles: None = controles em todas as rodadas; uma lista = só nessas (níveis fixos de Pm).
    carregar = carregar or (lambda nivel: carregar_dados(config_do_nivel(config, nivel)))
    saida = {}
    for nivel in niveis:
        cfg = config_do_nivel(config, nivel)
        dados = carregar(nivel)
        log(f"--- ruído {nivel:.0%}: {dados['n_atributos']} atributos ({len(dados['indices_ruido'])} de ruído) ---")
        imp = rodar_imp(cfg, dados, dispositivo=dispositivo, raiz=raiz, log=log)
        ctrl = {tipo: rodar_controle(cfg, dados, tipo, dispositivo=dispositivo, raiz=raiz,
                                     rodadas=rodadas_controles, log=log)
                for tipo in controles}
        densa = (rodar_densa_estreita(cfg, dados, list(rodadas_densa), dispositivo=dispositivo, raiz=raiz, log=log)
                 if rodadas_densa else [])
        arv = rodar_arvores(cfg, dados, n_iter=n_iter_arvores, raiz=raiz, log=log) if n_iter_arvores else {}
        saida[nivel] = {"imp": imp, "controles": ctrl, "densa": densa, "arvores": arv,
                        "indices_ruido": np.asarray(dados["indices_ruido"]), "n_atributos": dados["n_atributos"]}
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
        s = sobrevivencia_por_atributo(primeira_camada(carregar_mascara_conferida(arq)))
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


COLAPSO = 0.99   # fração da validação na classe mais prevista a partir da qual a rede está colapsada


def tabela_longa(resultados):
    # Curva de VALIDAÇÃO: uma linha por (nível, método, rodada) com Pm, acurácia de validação e o diagnóstico de
    # colapso. Métodos: bilhete (poda iterativa), controles e densa_estreita. Não contém teste.
    linhas = []
    for nivel, res in resultados.items():
        fontes = [("bilhete", res["imp"])] + list(res.get("controles", {}).items()) + [("densa_estreita", res.get("densa", []))]
        for metodo, resumos in fontes:
            for r in resumos:
                linhas.append({"nivel": nivel, "metodo": metodo, "rodada": int(r["rodada"]),
                               "Pm": r.get("Pm_equivalente", r.get("Pm")), "acc_val": r["acc_val_es"],
                               "fracao_classe_mais_prevista_val": r.get("fracao_classe_mais_prevista")})
    return pd.DataFrame(linhas)


def perda_em_pm_fixo(teste, rodadas=None, coluna="acc_teste"):
    # Δ_ruido na MESMA rodada (mesmo Pm) para cada método: acurácia sem ruído - acurácia com ruído (positivo =
    # perdeu com o ruído) e o contraste principal D = Δ_ruído(MLP densa, rodada 0 do bilhete) - Δ_ruído(método).
    # teste: o DataFrame de lth.avaliacao.avaliar_final (coluna="acc_teste") ou tabela_longa (coluna="acc_val").
    # "colapsado sem ruído" marca a regra de exclusão; nessas linhas D fica vazio.
    longa = teste[teste["metodo"].isin(["bilhete", "reinicializacao", "mascara_aleatoria", "densa_estreita"])].copy()
    longa["rodada"] = longa["rodada"].astype(int)
    if rodadas is not None:
        longa = longa[longa["rodada"].isin(list(rodadas))]
    niveis = sorted(longa["nivel"].unique())
    acc = longa.pivot_table(index=["metodo", "rodada"], columns="nivel", values=coluna)
    pms = longa.pivot_table(index=["metodo", "rodada"], columns="nivel", values="Pm")
    tabela = pd.DataFrame({"Pm": pms[niveis[0]]})
    for n in niveis[1:]:
        tabela[f"Pm +{n:.0%}"] = pms[n]
    for n in niveis:
        tabela[f"acc +{n:.0%}"] = acc[n]
    for n in niveis[1:]:
        tabela[f"Δ +{n:.0%}"] = acc[niveis[0]] - acc[n]
    sem_ruido = longa[longa["nivel"] == niveis[0]].set_index(["metodo", "rodada"])
    tabela["colapsado sem ruído"] = (sem_ruido["fracao_classe_mais_prevista_val"].reindex(tabela.index)
                                     .fillna(0) >= COLAPSO)
    if ("bilhete", 0) in tabela.index:
        for n in niveis[1:]:
            d = tabela.loc[("bilhete", 0), f"Δ +{n:.0%}"] - tabela[f"Δ +{n:.0%}"]
            tabela[f"D +{n:.0%}"] = d.where(~tabela["colapsado sem ruído"])
    ordem = {"bilhete": 0, "reinicializacao": 1, "mascara_aleatoria": 2, "densa_estreita": 3}
    tabela = tabela.reset_index()
    tabela["_o"] = tabela["metodo"].map(ordem).fillna(9)
    return tabela.sort_values(["_o", "rodada"]).drop(columns="_o").set_index(["metodo", "rodada"])


def conferir_pm(tabela, rodadas=None):
    # Pm efetivo por nível na mesma rodada (tabela_longa ou a avaliação final): o Pm de cada nível e a maior
    # diferença relativa ao nível sem ruído. É descritivo: reportar os valores observados; se a diferença for
    # relevante, fazer análise de sensibilidade (comparar por Pm interpolado).
    longa = tabela[tabela["metodo"].isin(["bilhete", "reinicializacao", "mascara_aleatoria", "densa_estreita"])]
    if rodadas is not None:
        longa = longa[longa["rodada"].isin(list(rodadas))]
    pms = longa.pivot_table(index=["metodo", "rodada"], columns="nivel", values="Pm")
    base = pms[pms.columns.min()]
    pms["diferença relativa máx."] = pms.drop(columns=pms.columns.min()).sub(base, axis=0).abs().max(axis=1) / base
    return pms


def perda_com_ruido(teste):
    # Visão complementar (avaliação final): o bilhete de cada nível é o escolhido pela VALIDAÇÃO, então os
    # bilhetes comparados podem ter esparsidades diferentes. Use perda_em_pm_fixo para a análise principal.
    linhas = []
    for nivel, t in teste.groupby("nivel"):
        def acc(metodo, rodada=None):
            sel = t[t["metodo"] == metodo]
            if rodada is not None:
                sel = sel[sel["rodada"] == rodada]
            return float(sel["acc_teste"].iloc[0]) if len(sel) else float("nan")
        escolhido = t[t["metodo"] == "bilhete_escolhido"]
        linhas.append({"nivel": nivel, "MLP densa": acc("bilhete", 0),
                       "bilhete (escolhido pela validação)": acc("bilhete_escolhido"),
                       "Pm do bilhete escolhido": float(escolhido["Pm"].iloc[0]) if len(escolhido) else float("nan"),
                       "XGBoost": acc("xgboost"), "Random Forest": acc("random_forest")})
    acc = pd.DataFrame(linhas).set_index("nivel").sort_index()
    modelos = [c for c in acc.columns if c != "Pm do bilhete escolhido"]
    delta = acc[modelos].iloc[0] - acc[modelos]
    return acc, delta
