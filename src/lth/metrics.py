# Métricas do projeto, incluindo as do mecanismo (H4).

import numpy as np


def acuracia(y_verdadeiro, y_previsto):
    y_verdadeiro, y_previsto = np.asarray(y_verdadeiro), np.asarray(y_previsto)
    return float((y_verdadeiro == y_previsto).mean())


def sobrevivencia_por_atributo(mascara_primeira_camada):
    # s_j = pesos da 1ª camada ligados ao atributo j que sobrevivem / pesos originais ligados a j.
    # A 1ª camada Linear tem forma [saídas, entradas]: a coluna j sai do atributo j.
    m = np.asarray(mascara_primeira_camada, dtype=float)
    return m.mean(axis=0)


def razao_ruido(sobrevivencia, indices_ruido):
    # R_ruido = média de s_j nos atributos de ruído / média nos atributos reais. R < 1 apoia H4.
    s = np.asarray(sobrevivencia, dtype=float)
    ruido = np.zeros(len(s), dtype=bool)
    ruido[np.asarray(indices_ruido, dtype=int)] = True
    return float(s[ruido].mean() / s[~ruido].mean())


def teste_permutacao(sobrevivencia, indices_ruido, n=10_000, semente=0):
    # p-valor unilateral: os atributos de ruído sobrevivem menos que os reais?
    s = np.asarray(sobrevivencia, dtype=float)
    ruido = np.zeros(len(s), dtype=bool)
    ruido[np.asarray(indices_ruido, dtype=int)] = True
    observado = s[~ruido].mean() - s[ruido].mean()
    rng = np.random.default_rng(semente)
    k = int(ruido.sum())
    contagem = 0
    for _ in range(n):
        perm = rng.permutation(len(s))
        r = np.zeros(len(s), dtype=bool)
        r[perm[:k]] = True
        if s[~r].mean() - s[r].mean() >= observado:
            contagem += 1
    return (contagem + 1) / (n + 1)


def jaccard(mascara_a, mascara_b):
    # Semelhança entre as máscaras de duas sementes (análise extra).
    a = np.concatenate([np.asarray(v, dtype=bool).ravel() for v in mascara_a.values()])
    b = np.concatenate([np.asarray(v, dtype=bool).ravel() for v in mascara_b.values()])
    uniao = (a | b).sum()
    return float((a & b).sum() / uniao) if uniao else 1.0
