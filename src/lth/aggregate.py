# Agregação dos resultados definitivos: contrastes confirmatórios pré-especificados, pareados entre sementes.
#
# Lê as avaliações finais (results/<experimento>/teste/s<semente>/avaliacao.json, produzidas por lth.avaliacao depois do
# congelamento) e calcula, por conjunto de dados, os contrastes CONFIRMATÓRIOS definidos antes da matriz:
#   H1  bilhete - reinicialização, bilhete - máscara aleatória e bilhete - MLP densa estreita (mesmo número de
#       parâmetros ativos), nas rodadas fixas (sem ruído);
#   H4  D = Δ_ruído(MLP densa) - Δ_ruído(bilhete), em cada rodada fixa e nível de ruído (principal).
# Reorganização de 11/11 (v4.2), registrada antes da matriz: a densa estreita (antes H3) virou o terceiro
# controle da H1, e a distância até as árvores (antes H2) virou análise DESCRITIVA (posicionamento_arvores),
# fora dos contrastes confirmatórios. Nenhum experimento saiu.
# Cada contraste é uma diferença pareada por semente (mesma semente de inicialização nos dois métodos). Para
# cada um: média, desvio, intervalo de confiança bootstrap de 95% (percentil, reamostrando sementes) e o
# p-valor do teste de Wilcoxon só como descritivo (com 5 pares, o menor p bilateral possível é 0,0625).
# Os D dos controles e as demais tabelas são exploratórios (contrastes_exploratorios).
# Notas de leitura de 14/11 (docs/decisoes/2026-11-14_*.md), registradas antes do teste da matriz:
#   - densa estreita DEGENERADA quando a última camada oculta tem 2 unidades ou menos: o contraste
#     bilhete - densa estreita é reportado, marcado como não informativo, e fica fora da leitura da H1
#     (leitura_h1 mostra também a versão com esses contrastes incluídos, como sensibilidade);
#   - contraste exploratório D(bilhete) - D(máscara aleatória), com a regra de exclusão por colapso.

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lth.ruido import COLAPSO

N_BOOTSTRAP = 10_000
NIVEL_CONFIANCA = 0.95
LARGURA_MINIMA_DENSA = 2   # nota de 14/11: última camada oculta com 2 unidades ou menos = densa degenerada


def ler_avaliacoes(raiz=".", experimentos=None):
    # Junta todas as avaliações finais em um DataFrame. experimentos: lista de nomes-base a incluir (None = todos).
    linhas = []
    for arq in sorted(Path(raiz).glob("results/*/teste/s*/avaliacao.json")):
        for linha in json.loads(arq.read_text(encoding="utf-8"))["linhas"]:
            if experimentos is None or linha.get("experimento") in experimentos:
                linhas.append(linha)
    return pd.DataFrame(linhas)


def nome_do_nivel(experimento, nivel):
    # Pasta de resultados de um nível de ruído (mesma regra de lth.ruido.config_do_nivel).
    return experimento if nivel == 0 else f"{experimento}_ruido{round(nivel * 100):03d}"


def anexar_larguras(avaliacoes, raiz="."):
    # Acrescenta às linhas da densa estreita as larguras usadas no treino (lidas de
    # results/<experimento do nível>/densa_estreita/s<semente>/rodada_XX.json) e a marca densa_degenerada.
    # As larguras dependem só do número de pesos e do número de atributos, então são as mesmas entre sementes.
    a = avaliacoes.copy()
    larg, degen = [], []
    for _, l in a.iterrows():
        if l["metodo"] != "densa_estreita":
            larg.append(None); degen.append(False)
            continue
        arq = (Path(raiz) / "results" / nome_do_nivel(l["experimento"], l["nivel"]) / "densa_estreita"
               / f"s{int(l['semente'])}" / f"rodada_{int(l['rodada']):02d}.json")
        w = json.loads(arq.read_text(encoding="utf-8"))["resumo"]["larguras"] if arq.exists() else None
        larg.append(tuple(w) if w else None)
        degen.append(bool(w) and w[-1] <= LARGURA_MINIMA_DENSA)
    a["larguras"], a["densa_degenerada"] = larg, degen
    return a


def _avisar_sem_larguras(avaliacoes):
    # Parecer de 07/12: sem anexar_larguras, nenhuma densa estreita sai marcada como degenerada.
    if "densa_degenerada" not in avaliacoes and (avaliacoes.get("metodo") == "densa_estreita").any():
        warnings.warn("avaliações sem a coluna densa_degenerada: chame anexar_larguras antes, senão nenhuma "
                      "densa estreita é marcada como não informativa (nota de 14/11)", stacklevel=3)


def _degenerada(df, rodada):
    # A densa estreita da rodada é degenerada se alguma semente estiver marcada (as larguras são as mesmas).
    if "densa_degenerada" not in df:
        return False
    sel = df[(df["metodo"] == "densa_estreita") & (df["rodada"] == rodada)]
    return bool(sel["densa_degenerada"].any())


def resumo_pareado(diferencas, semente=0):
    d = np.asarray([x for x in diferencas if not pd.isna(x)], dtype=float)
    saida = {"n_sementes": len(d), "media": float(d.mean()) if len(d) else np.nan,
             "desvio": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
             "ic_inf": np.nan, "ic_sup": np.nan, "wilcoxon_p": np.nan}
    if len(d) > 1:
        rng = np.random.default_rng(semente)
        medias = rng.choice(d, size=(N_BOOTSTRAP, len(d)), replace=True).mean(axis=1)
        a = (1 - NIVEL_CONFIANCA) / 2
        saida["ic_inf"], saida["ic_sup"] = (float(x) for x in np.quantile(medias, [a, 1 - a]))
        if np.any(d != 0):
            from scipy.stats import wilcoxon
            saida["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    return saida


def _acc(t, metodo, rodada=None):
    sel = t[t["metodo"] == metodo]
    if rodada is not None:
        sel = sel[sel["rodada"] == rodada]
    return sel.set_index("semente")


def _diferencas_por_semente(conjunto_df):
    # Uma linha por (contraste, nível, rodada, semente) com a diferença pareada.
    linhas = []
    sem = conjunto_df[conjunto_df["nivel"] == 0.0]
    rodadas = sorted(int(r) for r in sem.loc[sem["metodo"] == "bilhete", "rodada"].dropna().unique())

    def soltar(hipotese, contraste, nivel, rodada, serie, nao_informativo=False):
        for s, v in serie.dropna().items():
            linhas.append({"hipotese": hipotese, "contraste": contraste, "nivel": nivel, "rodada": rodada,
                           "semente": s, "diferenca": float(v), "nao_informativo": nao_informativo})

    for r in [r for r in rodadas if r > 0]:
        b = _acc(sem, "bilhete", r)["acc_teste"]
        for ctrl, nome in (("reinicializacao", "bilhete - reinicialização"), ("mascara_aleatoria", "bilhete - máscara aleatória")):
            soltar("H1", nome, 0.0, r, b - _acc(sem, ctrl, r)["acc_teste"])
        soltar("H1", "bilhete - densa estreita (parâmetros)", 0.0, r, b - _acc(sem, "densa_estreita", r)["acc_teste"],
               nao_informativo=_degenerada(sem, r))

    # H4: D = Δ(MLP densa) - Δ(bilhete)
    for nivel in sorted(n for n in conjunto_df["nivel"].unique() if n > 0):
        com = conjunto_df[conjunto_df["nivel"] == nivel]
        delta_densa = _acc(sem, "bilhete", 0)["acc_teste"] - _acc(com, "bilhete", 0)["acc_teste"]
        for r in [r for r in rodadas if r > 0]:
            delta_b = _acc(sem, "bilhete", r)["acc_teste"] - _acc(com, "bilhete", r)["acc_teste"]
            soltar("H4", "D bilhete", nivel, r, delta_densa - delta_b)
    return pd.DataFrame(linhas)


def contrastes_confirmatorios(avaliacoes):
    # Uma linha por (conjunto, hipótese, contraste, nível, rodada) com média, IC 95% e Wilcoxon descritivo.
    _avisar_sem_larguras(avaliacoes)
    saida = []
    for conjunto, df in avaliacoes.groupby("conjunto"):
        difs = _diferencas_por_semente(df)
        if difs.empty:
            continue
        for chave, g in difs.groupby(["hipotese", "contraste", "nivel", "rodada"], dropna=False):
            saida.append({"conjunto": conjunto, "hipotese": chave[0], "contraste": chave[1], "nivel": chave[2],
                          "rodada": chave[3], **resumo_pareado(g["diferenca"]),
                          "nao_informativo": bool(g["nao_informativo"].any())})
    return pd.DataFrame(saida)


CONTRASTES_H1 = {"bilhete - reinicialização", "bilhete - máscara aleatória", "bilhete - densa estreita (parâmetros)"}


def _conferir_grupo_h1(g, conjunto, rodada):
    # Revisão de código de 08/12: com um controle ausente ou repetido, a leitura poderia sair "apoiada" com
    # menos de três contrastes (por exemplo, numa cópia parcial dos resultados). Exige os três, uma vez cada.
    nomes = g["contraste"]
    if nomes.duplicated().any() or set(nomes) != CONTRASTES_H1:
        raise ValueError(f"H1 em {conjunto}, rodada {rodada}: esperados os três contrastes {sorted(CONTRASTES_H1)}, "
                         f"encontrados {sorted(nomes)}")


def leitura_h1(conf, incluir_nao_informativos=False):
    # Leitura da H1 por (conjunto, rodada): apoiada quando o IC 95% inteiro fica acima de zero nos TRÊS
    # controles (decisão de 11/11). Contrastes não informativos (densa degenerada, nota de 14/11) ficam de
    # fora, a não ser em incluir_nao_informativos=True (análise de sensibilidade).
    h1 = conf[conf["hipotese"] == "H1"]
    saida = []
    for (conjunto, rodada), g in h1.groupby(["conjunto", "rodada"]):
        _conferir_grupo_h1(g, conjunto, rodada)
        validos = g if incluir_nao_informativos else g[~g["nao_informativo"]]
        acima = validos.set_index("contraste")["ic_inf"] > 0
        n_fora = len(g) - len(validos)
        if n_fora:
            situacao = ("apoiada nos controles informativos" if acima.all() else "não apoiada") + \
                       f" ({n_fora} contraste não informativo)"
        else:
            situacao = "apoiada" if acima.all() else "não apoiada"
        saida.append({"conjunto": conjunto, "rodada": rodada, "situacao": situacao,
                      "controles_vencidos": ", ".join(c.replace("bilhete - ", "") for c, v in acima.items() if v) or "—"})
    return pd.DataFrame(saida)


def leitura_h4(conf):
    # Leitura da H4 por (conjunto, nível, rodada): apoiada quando o IC 95% de D(bilhete) fica acima de zero.
    h4 = conf[conf["hipotese"] == "H4"].copy()
    h4["situacao"] = np.where(h4["ic_inf"] > 0, "apoiada", np.where(h4["ic_sup"] < 0, "contrária", "inconclusiva"))
    return h4[["conjunto", "nivel", "rodada", "media", "ic_inf", "ic_sup", "situacao"]]


def posicionamento_arvores(avaliacoes):
    # Análise DESCRITIVA (antes H2): distância entre o bilhete escolhido pela validação e a melhor árvore
    # escolhida pela validação, sem ruído. Mesmo formato dos contrastes, mas fora dos confirmatórios: o
    # resultado depende do esforço de busca das árvores (20 tentativas), que é uma escolha do protocolo.
    saida = []
    for conjunto, df in avaliacoes.groupby("conjunto"):
        sem = df[df["nivel"] == 0.0]
        arv = sem[sem["metodo"].isin(["xgboost", "random_forest"])]
        if not len(arv):
            continue
        melhor = arv.loc[arv.groupby("semente")["acc_val"].idxmax()].set_index("semente")["acc_teste"]
        densa = _acc(sem, "bilhete", 0)["acc_teste"]
        escolhido = _acc(sem, "bilhete_escolhido")["acc_teste"]
        for nome, d in (("bilhete escolhido - melhor árvore", escolhido - melhor),
                        ("MLP densa - melhor árvore", densa - melhor),
                        ("fração da distância fechada", (escolhido - densa) / (melhor - densa))):
            saida.append({"conjunto": conjunto, "analise": "descritiva (árvores)", "contraste": nome,
                          **resumo_pareado(d.dropna())})
    return pd.DataFrame(saida)


def contrastes_exploratorios(avaliacoes):
    # D dos controles e da densa estreita (exploratório), com a regra de exclusão de colapso sem ruído.
    _avisar_sem_larguras(avaliacoes)
    saida = []
    for conjunto, df in avaliacoes.groupby("conjunto"):
        sem = df[df["nivel"] == 0.0]
        for nivel in sorted(n for n in df["nivel"].unique() if n > 0):
            com = df[df["nivel"] == nivel]
            delta_densa = _acc(sem, "bilhete", 0)["acc_teste"] - _acc(com, "bilhete", 0)["acc_teste"]
            for metodo in ("reinicializacao", "mascara_aleatoria", "densa_estreita"):
                for r in sorted(int(x) for x in sem.loc[sem["metodo"] == metodo, "rodada"].dropna().unique()):
                    a0, a1 = _acc(sem, metodo, r), _acc(com, metodo, r)
                    colapso = a0["fracao_classe_mais_prevista_val"].fillna(0) >= COLAPSO
                    d = (delta_densa - (a0["acc_teste"] - a1["acc_teste"])).where(~colapso)
                    saida.append({"conjunto": conjunto, "contraste": f"D {metodo}", "nivel": nivel, "rodada": r,
                                  "sementes_excluidas_por_colapso": int(colapso.sum()), **resumo_pareado(d),
                                  "nao_informativo": metodo == "densa_estreita" and (_degenerada(sem, r) or _degenerada(com, r))})
                    if metodo == "mascara_aleatoria":
                        # Nota de 14/11: D(bilhete) - D(máscara aleatória) = Δ(aleatória) - Δ(bilhete), pareado.
                        delta_b = _acc(sem, "bilhete", r)["acc_teste"] - _acc(com, "bilhete", r)["acc_teste"]
                        dd = ((a0["acc_teste"] - a1["acc_teste"]) - delta_b).where(~colapso)
                        saida.append({"conjunto": conjunto, "contraste": "D bilhete - D mascara_aleatoria",
                                      "nivel": nivel, "rodada": r,
                                      "sementes_excluidas_por_colapso": int(colapso.sum()), **resumo_pareado(dd),
                                      "nao_informativo": False})
    return pd.DataFrame(saida)
