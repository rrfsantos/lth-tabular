# Poda iterativa por magnitude com reset para theta_0 (Frankle e Carbin, 2019).
#
# Rodada r: volta os pesos para theta_0, treina com a máscara atual, salva o resumo em
# results/<experimento>/imp/s<semente>/rodada_rr.json e poda os pesos finais para obter a
# máscara da rodada seguinte, salva em checkpoints/ (para retomar se o Colab cair).

import copy
import json
from pathlib import Path

from lth.masks import carregar_mascara, mascara_cheia, podar_por_magnitude, salvar_mascara
from lth.models import nova_rede
from lth.train import treinar


def pastas(config, raiz="."):
    nome = config.get("experimento", config["conjunto"])
    sufixo = Path(nome) / "imp" / f"s{config['semente']}"
    return Path(raiz) / "results" / sufixo, Path(raiz) / "checkpoints" / sufixo


def rodar_imp(config, dados, dispositivo="cpu", raiz=".", retomar=True, log=print):
    # Devolve a lista de resumos, um por rodada (rodada 0 = rede densa).
    semente, poda = config["semente"], config["poda"]
    rodadas = poda["rodadas"]
    rede = nova_rede(dados["X_treino"].shape[1], tuple(config["modelo"]["ocultas"]),
                     dados["n_classes"], semente=semente)
    theta0 = copy.deepcopy(rede.state_dict())
    pasta_res, pasta_ck = pastas(config, raiz)
    pasta_res.mkdir(parents=True, exist_ok=True)
    pasta_ck.mkdir(parents=True, exist_ok=True)

    mascara = mascara_cheia(rede)
    resumos = []
    for r in range(rodadas + 1):
        arq = pasta_res / f"rodada_{r:02d}.json"
        prox = pasta_ck / f"mascara_{r + 1:02d}.pt"
        if retomar and arq.exists() and (r == rodadas or prox.exists()):
            resumos.append(json.loads(arq.read_text(encoding="utf-8"))["resumo"])
            if r < rodadas:
                mascara = carregar_mascara(prox)
            log(f"rodada {r:2d}: já feita, lida do disco")
            continue

        rede.load_state_dict(theta0)  # reset para theta_0
        rede, resumo, historico = treinar(rede, mascara, dados, config, dispositivo, semente)
        resumo.update({"rodada": r, "conjunto": config["conjunto"], "metodo": "imp", "semente": semente})
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"rodada {r:2d}: Pm = {resumo['Pm']:6.1%}  acc teste (ES) = {resumo['acc_teste_es']:.3f}  "
            f"ES na it. {resumo['iteracao_early_stopping']:5d}  {resumo['segundos']:5.1f} s")

        if r < rodadas:
            mascara = podar_por_magnitude(rede, mascara, poda["taxa_oculta"], poda["taxa_saida"])
            salvar_mascara(mascara, prox)
    return resumos
