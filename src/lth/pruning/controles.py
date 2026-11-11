# Controles de Frankle e Carbin (2019) para a poda iterativa.
#
# Para cada rodada r >= 1 da poda iterativa (as máscaras ficam em checkpoints/<exp>/imp/s<semente>/):
#   reinicializacao   : mesma máscara do bilhete, pesos novos sorteados (testa a importância de theta_0);
#   mascara_aleatoria : pesos theta_0 do bilhete, máscara sorteada com a mesma densidade por camada
#                       (testa a importância da estrutura encontrada pela poda);
#   religada          : (exploratório) pesos theta_0, mesmo número de pesos por camada sorteados só entre os
#                       neurônios que o bilhete mantém ligados (separa "quais neurônios" de "quais conexões").
# Resultados em results/<exp>/<tipo>/s<semente>/rodada_rr.json, com retomada como na poda iterativa.
#
# Sementes dos sorteios (para a Metodologia), com s = semente de inicialização, r = rodada, k = repetição:
#   reinicializacao   : pesos novos com nova_rede(semente = 10.000 + 100·s + r + 1.000·k)
#   mascara_aleatoria : mascara_aleatoria(semente = 100·s + r + 1.000·k), que usa torch.Generator(10.000 + semente)
#   religada          : mascara_religada(semente = 100·s + r + 1.000·k), que usa torch.Generator(20.000 + semente)
# Os pesos do melhor ponto da validação de cada treino vão para checkpoints/<exp>/<pasta>/s<semente>/
# pesos_es_rr.pt, com SHA-256; o teste só é calculado na avaliação final (lth.avaliacao).
# A repetição k = 0 é o controle principal (pasta <tipo>); k >= 1 são sorteios independentes extras, usados
# nas podas extremas para medir a variabilidade do controle (pasta <tipo>_rep<k>).
# rodadas=None roda todas as rodadas 1..R; uma lista roda só essas (por exemplo, os níveis fixos de Pm).
#
# Rastreabilidade: as máscaras só são usadas se a poda iterativa tiver a MESMA assinatura de configuração e
# de código (tipo "mlp") e se o SHA-256 de cada máscara for o registrado pela poda; a pasta do controle tem
# o seu próprio configuracao.json (tipo "controle", que inclui também o código deste módulo).

import json
from pathlib import Path

from lth.masks import carregar_mascara, mascara_aleatoria, mascara_religada
from lth.models import nova_rede
from lth.pruning.imp import pastas
from lth.registro import (assinatura, carimbar, conferir_mascara, conferir_pasta, conferir_resultado,
                          exigir_mesma_origem, sementes)
from lth.train import treinar

TIPOS = ("reinicializacao", "mascara_aleatoria", "religada")
PRINCIPAIS = ("reinicializacao", "mascara_aleatoria")   # os controles da matriz; "religada" é exploratório


def nome_pasta(tipo, repeticao=0):
    return tipo if repeticao == 0 else f"{tipo}_rep{repeticao}"


def pasta_controle(config, tipo, repeticao=0, raiz=".", topo="results"):
    nome = config.get("experimento", config["conjunto"])
    return Path(raiz) / topo / nome / nome_pasta(tipo, repeticao) / f"s{sementes(config)['inicializacao']}"


def semente_controle(tipo, semente, r, repeticao=0):
    base = 10_000 + 100 * semente + r if tipo == "reinicializacao" else 100 * semente + r
    return base + 1_000 * repeticao


def rodar_controle(config, dados, tipo, dispositivo="cpu", raiz=".", retomar=True, rodadas=None, repeticao=0,
                   log=print):
    # Devolve a lista de resumos, um por rodada pedida (todas as rodadas 1..R se rodadas=None).
    if tipo not in TIPOS:
        raise ValueError(f"tipo deve ser um de {TIPOS}")
    semente, R = sementes(config)["inicializacao"], config["poda"]["rodadas"]
    rodadas = list(range(1, R + 1)) if rodadas is None else sorted(int(r) for r in rodadas if 1 <= int(r) <= R)
    _, pasta_ck_imp = pastas(config, raiz)
    exigir_mesma_origem(pasta_ck_imp, assinatura(config, "mlp", dados), "as máscaras da poda iterativa")
    assin = assinatura(config, "controle", dados)
    pasta_res = pasta_controle(config, tipo, repeticao, raiz)
    pasta_pesos = pasta_controle(config, tipo, repeticao, raiz, topo="checkpoints")
    rotulo = tipo if repeticao == 0 else f"{tipo} (repetição {repeticao})"
    conferir_pasta(pasta_res, assin, raiz, descricao=f"controle: {rotulo}")

    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(config["modelo"]["ocultas"])
    resumos = []
    for r in rodadas:
        arq = pasta_res / f"rodada_{r:02d}.json"
        pesos = pasta_pesos / f"pesos_es_{r:02d}.pt"
        if retomar and arq.exists() and pesos.exists():
            resumo = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            resumos.append(conferir_resultado(resumo, assin, arq))
            log(f"{rotulo} rodada {r:2d}: já feita, lida do disco")
            continue
        arq_mascara = pasta_ck_imp / f"mascara_{r:02d}.pt"
        if not arq_mascara.exists():
            raise FileNotFoundError(f"Máscara da rodada {r} não encontrada: rode a poda iterativa antes ({arq_mascara})")
        hash_mascara = conferir_mascara(arq_mascara)
        mascara_bilhete = carregar_mascara(arq_mascara)

        s_ctrl = semente_controle(tipo, semente, r, repeticao)
        if tipo == "reinicializacao":
            rede = nova_rede(entradas, ocultas, saidas, semente=s_ctrl)
            mascara = mascara_bilhete
        else:
            rede = nova_rede(entradas, ocultas, saidas, semente=semente)  # mesmos pesos theta_0 do bilhete
            sortear = mascara_aleatoria if tipo == "mascara_aleatoria" else mascara_religada
            mascara = sortear(mascara_bilhete, semente=s_ctrl)

        rede, resumo, historico = treinar(rede, mascara, dados, config, dispositivo, semente, salvar_pesos_em=pesos)
        resumo.update({"rodada": r, "conjunto": config["conjunto"], "metodo": tipo, "semente": semente,
                       "repeticao": repeticao, "semente_controle": s_ctrl, "sha256_mascara_bilhete": hash_mascara})
        carimbar(resumo, assin, raiz)
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"{rotulo} rodada {r:2d}: Pm = {resumo['Pm']:6.1%}  acc val (ES) = {resumo['acc_val_es']:.3f}  "
            f"ES na it. {resumo['iteracao_early_stopping']:5d}  {resumo['segundos']:5.1f} s")
    return resumos
