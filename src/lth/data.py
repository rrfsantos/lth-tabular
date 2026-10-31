# Carga dos conjuntos do benchmark e divisão treino/validação/teste.
# Tarefa: "Pipeline de dados com o protocolo do benchmark" (semana 1).
#
# Protocolo de Grinsztajn et al. (2022):
#   - treino truncado em 10.000 linhas;
#   - 70% treino; os 30% restantes divididos em validação (30%) e teste (70%);
#   - alvo binarizado nas duas classes mais frequentes, balanceadas;
#   - linhas com dados faltantes removidas.
# A mesma divisão vale para todos os métodos (mesma semente de divisão).

import numpy as np


def carregar_conjunto(nome, semente_divisao=0, max_treino=10_000, frac_treino=0.7, frac_validacao=0.3):
    # Devolve um dicionário com X_treino, y_treino, X_val, y_val, X_teste, y_teste (numpy, float32).
    raise NotImplementedError("Implementar na semana 1: baixar do OpenML e aplicar o protocolo")


def somar_atributos_ruido(X, fracao, semente):
    # H4: soma colunas gaussianas padronizadas, independentes do alvo.
    # Devolve (X_com_ruido, indices_das_colunas_de_ruido).
    if fracao <= 0:
        return X, np.array([], dtype=int)
    rng = np.random.default_rng(semente)
    n_ruido = int(round(fracao * X.shape[1]))
    ruido = rng.standard_normal((X.shape[0], n_ruido)).astype(X.dtype)
    X_novo = np.concatenate([X, ruido], axis=1)
    return X_novo, np.arange(X.shape[1], X_novo.shape[1])
