# Controles de Frankle e Carbin (2019) para a poda iterativa.
#
# Para cada rodada r >= 1 da poda iterativa (as máscaras ficam em checkpoints/<exp>/imp/s<semente>/):
#   reinicializacao   : mesma máscara do bilhete, pesos novos sorteados (testa a importância de theta_0);
#   mascara_aleatoria : pesos theta_0 do bilhete, máscara sorteada com a mesma densidade por camada
#                       (testa a importância da estrutura encontrada pela poda).
# Resultados em results/<exp>/<tipo>/s<semente>/rodada_rr.json, com retomada como na poda iterativa.

import json
from pathlib import Path

from lth.masks import carregar_mascara, mascara_aleatoria
from lth.models import nova_rede
from lth.pruning.imp import pastas
from lth.train import treinar

TIPOS = ("reinicializacao", "mascara_aleatoria")


def rodar_controle(config, dados, tipo, dispositivo="cpu", raiz=".", retomar=True, log=print):
    # Devolve a lista de resumos, um por rodada (a partir da rodada 1).
    if tipo not in TIPOS:
        raise ValueError(f"tipo deve ser um de {TIPOS}")
    semente, rodadas = config["semente"], config["poda"]["rodadas"]
    _, pasta_ck_imp = pastas(config, raiz)
    nome = config.get("experimento", config["conjunto"])
    pasta_res = Path(raiz) / "results" / nome / tipo / f"s{semente}"
    pasta_res.mkdir(parents=True, exist_ok=True)

    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(config["modelo"]["ocultas"])
    resumos = []
    for r in range(1, rodadas + 1):
        arq = pasta_res / f"rodada_{r:02d}.json"
        if retomar and arq.exists():
            resumos.append(json.loads(arq.read_text(encoding="utf-8"))["resumo"])
            log(f"{tipo} rodada {r:2d}: já feita, lida do disco")
            continue
        arq_mascara = pasta_ck_imp / f"mascara_{r:02d}.pt"
        if not arq_mascara.exists():
            raise FileNotFoundError(f"Máscara da rodada {r} não encontrada: rode a poda iterativa antes ({arq_mascara})")
        mascara_bilhete = carregar_mascara(arq_mascara)

        if tipo == "reinicializacao":
            rede = nova_rede(entradas, ocultas, saidas, semente=10_000 + 100 * semente + r)
            mascara = mascara_bilhete
        else:
            rede = nova_rede(entradas, ocultas, saidas, semente=semente)  # mesmos pesos theta_0 do bilhete
            mascara = mascara_aleatoria(mascara_bilhete, semente=100 * semente + r)

        rede, resumo, historico = treinar(rede, mascara, dados, config, dispositivo, semente)
        resumo.update({"rodada": r, "conjunto": config["conjunto"], "metodo": tipo, "semente": semente})
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"{tipo} rodada {r:2d}: Pm = {resumo['Pm']:6.1%}  acc teste (ES) = {resumo['acc_teste_es']:.3f}  "
            f"ES na it. {resumo['iteracao_early_stopping']:5d}  {resumo['segundos']:5.1f} s")
    return resumos
