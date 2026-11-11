# Poda iterativa por magnitude com reset para theta_0 (Frankle e Carbin, 2019).
#
# Rodada r: volta os pesos para theta_0, treina com a máscara atual, salva o resumo em
# results/<experimento>/imp/s<semente>/rodada_rr.json e poda os pesos finais para obter a
# máscara da rodada seguinte, salva em checkpoints/ (para retomar se o Colab cair).
#
# Rastreabilidade (lth.registro): as duas pastas guardam configuracao.json com a assinatura da
# configuração; cada rodada guarda a assinatura e o commit. A retomada só reaproveita rodadas da
# MESMA configuração e do MESMO código; qualquer diferença (iterações, paciência, taxa, sementes, dados,
# código de treino ou de poda...) para o código. Cada máscara salva tem o SHA-256 registrado em
# hashes.json e é conferida antes de ser lida de novo. Os pesos do melhor ponto da validação de cada rodada
# (pesos_es_rr.pt) ficam na mesma pasta, também com SHA-256: são eles que a avaliação final (lth.avaliacao)
# usa para calcular o teste, depois do congelamento. O treino não lê o teste.
#
# Retomada com mais rodadas: passar de R para R' > R rodadas reaproveita as rodadas 0..R-1 e treina de novo
# a rodada R, porque a última rodada de uma execução não poda (falta a máscara R+1).

import copy
import json
from pathlib import Path

from lth.masks import mascara_cheia, podar_por_magnitude, salvar_mascara
from lth.models import nova_rede
from lth.registro import (assinatura, carimbar, carregar_mascara_conferida, conferir_pasta, conferir_resultado,
                          registrar_mascara, sementes)
from lth.train import treinar


def pastas(config, raiz="."):
    nome = config.get("experimento", config["conjunto"])
    sufixo = Path(nome) / "imp" / f"s{config['semente']}"
    return Path(raiz) / "results" / sufixo, Path(raiz) / "checkpoints" / sufixo


def rodar_imp(config, dados, dispositivo="cpu", raiz=".", retomar=True, log=print):
    # Devolve a lista de resumos, um por rodada (rodada 0 = rede densa).
    semente = sementes(config)["inicializacao"]
    poda = config["poda"]
    rodadas = poda["rodadas"]
    assin = assinatura(config, "mlp", dados)
    pasta_res, pasta_ck = pastas(config, raiz)
    conferir_pasta(pasta_res, assin, raiz, descricao="poda iterativa: resultados por rodada")
    conferir_pasta(pasta_ck, assin, raiz, descricao="poda iterativa: máscaras")

    rede = nova_rede(dados["X_treino"].shape[1], tuple(config["modelo"]["ocultas"]),
                     dados["n_classes"], semente=semente)
    theta0 = copy.deepcopy(rede.state_dict())

    mascara = mascara_cheia(rede)
    resumos = []
    for r in range(rodadas + 1):
        arq = pasta_res / f"rodada_{r:02d}.json"
        prox = pasta_ck / f"mascara_{r + 1:02d}.pt"
        pesos = pasta_ck / f"pesos_es_{r:02d}.pt"
        if retomar and arq.exists() and pesos.exists() and (r == rodadas or prox.exists()):
            resumo = json.loads(arq.read_text(encoding="utf-8"))["resumo"]
            resumos.append(conferir_resultado(resumo, assin, arq))
            if r < rodadas:
                mascara = carregar_mascara_conferida(prox)
            log(f"rodada {r:2d}: já feita, lida do disco (assinatura {assin['hash']})")
            continue

        rede.load_state_dict(theta0)  # reset para theta_0
        rede, resumo, historico = treinar(rede, mascara, dados, config, dispositivo, semente, salvar_pesos_em=pesos)
        resumo.update({"rodada": r, "conjunto": config["conjunto"], "metodo": "imp", "semente": semente})
        carimbar(resumo, assin, raiz)
        arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        resumos.append(resumo)
        log(f"rodada {r:2d}: Pm = {resumo['Pm']:6.1%}  acc val (ES) = {resumo['acc_val_es']:.3f}  "
            f"ES na it. {resumo['iteracao_early_stopping']:5d}  {resumo['segundos']:5.1f} s")

        if r < rodadas:
            mascara = podar_por_magnitude(rede, mascara, poda["taxa_oculta"], poda["taxa_saida"])
            salvar_mascara(mascara, prox)
            registrar_mascara(prox)
    return resumos
