# Carga dos conjuntos do benchmark e divisão treino/validação/teste.
#
# Protocolo de Grinsztajn et al. (2022):
#   - 70% para treino, truncado em 10.000 linhas;
#   - os 30% restantes divididos em validação (30%) e teste (70%), cada um truncado em 50.000 linhas;
#   - alvo binarizado e balanceado, faltantes removidos: já vem feito nas versões do OpenML abaixo.
# A mesma semente de divisão vale para todos os métodos, então todos veem exatamente as mesmas linhas.
# sementes(config) separa as sementes de divisão, inicialização e ruído; carregar_dados(config) usa as três.

import numpy as np

# Conjuntos da suíte de classificação com atributos numéricos (versão processada do benchmark).
OPENML_IDS = {
    "electricity": 44120,
    "covertype": 44121,
    "pol": 44122,
    "house_16H": 44123,
    "MagicTelescope": 44125,
    "bank-marketing": 44126,
    "MiniBooNE": 44128,
    "Higgs": 44129,
    "eye_movements": 44130,
    "credit": 44089,
    "Bioresponse": 45019,
    "default-of-credit-card-clients": 45020,
    "jannis": 45021,
    "Diabetes130US": 45022,
    "heloc": 45026,
    "california": 45028,
}


def baixar_openml(nome):
    # Baixa (ou lê do cache do openml) e devolve X float32 e y inteiro 0/1.
    import openml

    if nome not in OPENML_IDS:
        raise KeyError(f"Conjunto desconhecido: {nome}. Opções: {sorted(OPENML_IDS)}")
    ds = openml.datasets.get_dataset(
        OPENML_IDS[nome], download_data=True,
        download_qualities=False, download_features_meta_data=False,
    )
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    X = X.to_numpy(dtype=np.float32)
    _, y = np.unique(np.asarray(y), return_inverse=True)
    return X, y.astype(np.int64)


def dividir(X, y, semente_divisao=0, frac_treino=0.7, frac_validacao=0.3,
            max_treino=10_000, max_val_teste=50_000):
    # Divisão do protocolo. Devolve índices (treino, validação, teste).
    n = len(y)
    rng = np.random.default_rng(semente_divisao)
    ordem = rng.permutation(n)
    n_treino = int(round(frac_treino * n))
    resto = ordem[n_treino:]
    treino = ordem[:n_treino][:max_treino]
    n_val = int(round(frac_validacao * len(resto)))
    val = resto[:n_val][:max_val_teste]
    teste = resto[n_val:][:max_val_teste]
    return treino, val, teste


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


def normalizar(X_treino, *outros, metodo="quantil", semente=0):
    # Ajusta só no treino e aplica em todos. "quantil" = transformação para distribuição normal
    # por quantis; "padrao" = média 0 e desvio 1.
    if metodo == "quantil":
        from sklearn.preprocessing import QuantileTransformer
        t = QuantileTransformer(output_distribution="normal",
                                n_quantiles=min(1000, len(X_treino)), random_state=semente)
    elif metodo == "padrao":
        from sklearn.preprocessing import StandardScaler
        t = StandardScaler()
    else:
        raise ValueError(f"Método de normalização desconhecido: {metodo}")
    t.fit(X_treino)
    return [t.transform(X_treino).astype(np.float32)] + [t.transform(o).astype(np.float32) for o in outros]


def carregar_conjunto(nome, semente_divisao=0, max_treino=10_000, frac_treino=0.7,
                      frac_validacao=0.3, max_val_teste=50_000, atributos_ruido=0.0,
                      semente_ruido=0, normalizacao="quantil", X=None, y=None):
    # Devolve um dicionário com X_treino, y_treino, X_val, y_val, X_teste, y_teste e metadados.
    # X e y podem ser passados direto (testes, ou um conjunto fora do OpenML).
    if X is None or y is None:
        X, y = baixar_openml(nome)

    X, idx_ruido = somar_atributos_ruido(X, atributos_ruido, semente_ruido)
    tr, va, te = dividir(X, y, semente_divisao, frac_treino, frac_validacao, max_treino, max_val_teste)
    X_tr, X_va, X_te = normalizar(X[tr], X[va], X[te], metodo=normalizacao, semente=semente_divisao)

    return {
        "nome": nome,
        "X_treino": X_tr, "y_treino": y[tr],
        "X_val": X_va, "y_val": y[va],
        "X_teste": X_te, "y_teste": y[te],
        "indices_ruido": idx_ruido,
        "n_atributos": X.shape[1],
        "n_classes": int(len(np.unique(y))),
    }


def sementes(config):
    # Três sementes independentes (recomendação do parecer):
    #   divisao       : quais linhas vão para treino, validação e teste (fixa entre as 5 sementes);
    #   inicializacao : pesos iniciais theta_0 (é a "semente" do experimento, a pasta s<semente>);
    #   ruido         : colunas gaussianas da H4 (fixa entre as 5 sementes, para variar só a inicialização).
    return {
        "divisao": int(config.get("semente_divisao", 0)),
        "inicializacao": int(config["semente"]),
        "ruido": int(config.get("semente_ruido", 0)),
    }


def carregar_dados(config, **kw):
    # Carrega o conjunto exatamente como a configuração manda (sementes, ruído, normalização, truncamento).
    # É a forma recomendada nos notebooks e scripts: a assinatura de configuração (lth.registro) confere
    # que os dados passados ao treino são estes.
    s = sementes(config)
    dados_cfg = config.get("dados", {})
    return carregar_conjunto(
        config["conjunto"],
        semente_divisao=s["divisao"],
        atributos_ruido=config.get("atributos_ruido", 0.0),
        semente_ruido=s["ruido"],
        max_treino=dados_cfg.get("max_treino", 10_000),
        normalizacao=dados_cfg.get("normalizacao", "quantil"),
        **kw,
    )


if __name__ == "__main__":
    # Conferência rápida: python src/lth/data.py electricity
    import sys

    nome = sys.argv[1] if len(sys.argv) > 1 else "electricity"
    d = carregar_conjunto(nome)
    print(nome)
    for parte in ("treino", "val", "teste"):
        X, y = d[f"X_{parte}"], d[f"y_{parte}"]
        print(f"  {parte:6s} {X.shape[0]:>6d} linhas  {X.shape[1]:>4d} atributos  "
              f"classe 1 = {y.mean():.1%}")
