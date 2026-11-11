# Seleção da taxa de aprendizado por conjunto de dados: etapa preliminar, antes da avaliação definitiva.
#
# Protocolo definido antes de rodar (parecer de 3/11):
#   - uma taxa por CONJUNTO (não por semente), escolhida só pela validação e congelada para as 5 sementes
#     da avaliação, para todos os métodos (bilhete, controles, densa estreita) e todos os níveis de ruído;
#   - grade GRADE = (3e-4, 1e-3, 3e-3);
#   - rede: MLP densa (sem poda), arquitetura comum do projeto, o mesmo treino do protocolo
#     (max_iteracoes, avaliar_a_cada, sem paciência), nos dados SEM ruído;
#   - sementes de inicialização da seleção: SEMENTES = (100, 101), separadas das sementes de avaliação
#     (0 a 4), para que a escolha não use as inicializações avaliadas depois;
#   - critério: maior acurácia média de validação no ponto de early stopping; empate (diferença menor que
#     EMPATE) fica com a menor perda média de validação;
#   - o conjunto de teste não é lido (o treino nunca lê o teste);
#   - o custo (iterações e segundos) é registrado.
#
# Resultados em results/<experimento>/selecao_taxa/: uma tentativa por (taxa, semente) e escolha.json, com
# assinatura e retomada como no resto do projeto.

import json
from pathlib import Path

import pandas as pd

from lth.masks import mascara_cheia
from lth.models import nova_rede
from lth.registro import assinatura, carimbar, conferir_pasta, conferir_resultado
from lth.train import treinar

GRADE = (3e-4, 1e-3, 3e-3)
SEMENTES = (100, 101)
EMPATE = 0.001


def pasta_selecao(config, raiz="."):
    return Path(raiz) / "results" / config.get("experimento", config["conjunto"]) / "selecao_taxa"


def _assinatura(config, dados, grade, sementes_sel):
    cfg = {**config, "semente": 0, "atributos_ruido": 0.0}   # a semente de avaliação não participa
    return assinatura(cfg, "selecao_taxa", dados,
                      extra={"grade": [float(t) for t in grade], "sementes_selecao": list(sementes_sel),
                             "criterio": "acc_val_es média; empate < %g: perda_val_es média" % EMPATE})


def escolher_taxa(config, dados, grade=GRADE, sementes_sel=SEMENTES, dispositivo="cpu", raiz=".", retomar=True,
                  log=print):
    # Devolve {"taxa": escolhida, "tabela": [...], "iteracoes": custo total, "segundos": custo total, ...}.
    if config.get("atributos_ruido", 0):
        raise ValueError("a seleção da taxa é feita nos dados sem ruído (atributos_ruido = 0)")
    assin = _assinatura(config, dados, grade, sementes_sel)
    pasta = pasta_selecao(config, raiz)
    conferir_pasta(pasta, assin, raiz, descricao="seleção da taxa de aprendizado (etapa preliminar)")
    entradas, saidas = dados["X_treino"].shape[1], dados["n_classes"]
    ocultas = tuple(config["modelo"]["ocultas"])

    tentativas = []
    for taxa in grade:
        for s in sementes_sel:
            arq = pasta / f"taxa_{taxa:g}_s{s}.json"
            if retomar and arq.exists():
                resumo = conferir_resultado(json.loads(arq.read_text(encoding="utf-8"))["resumo"], assin, arq)
                log(f"taxa {taxa:g}, semente {s}: já feita, lida do disco")
            else:
                cfg = {**config, "treino": {**config["treino"], "taxa": float(taxa)}}
                rede = nova_rede(entradas, ocultas, saidas, semente=s)
                _, resumo, historico = treinar(rede, mascara_cheia(rede), dados, cfg, dispositivo, s)
                resumo.update({"taxa": float(taxa), "semente": s, "conjunto": config["conjunto"],
                               "metodo": "selecao_taxa"})
                carimbar(resumo, assin, raiz)
                arq.write_text(json.dumps({"resumo": resumo, "historico": historico}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
                log(f"taxa {taxa:g}, semente {s}: acc val (ES) = {resumo['acc_val_es']:.3f}, "
                    f"ES na it. {resumo['iteracao_early_stopping']}, {resumo['segundos']:.0f} s")
            tentativas.append(resumo)

    t = pd.DataFrame(tentativas)
    tabela = (t.groupby("taxa").agg(acc_val=("acc_val_es", "mean"), perda_val=("perda_val_es", "mean"),
                                     iteracao_es=("iteracao_early_stopping", "mean"))
              .reset_index())
    melhor_acc = tabela["acc_val"].max()
    empatadas = tabela[tabela["acc_val"] >= melhor_acc - EMPATE]
    taxa = float(empatadas.sort_values("perda_val").iloc[0]["taxa"])
    escolha = {"conjunto": config["conjunto"], "taxa": taxa, "tabela": tabela.to_dict("records"),
               "grade": [float(g) for g in grade], "sementes_selecao": list(sementes_sel),
               "iteracoes": int(t["iteracoes"].sum()), "segundos": float(t["segundos"].sum()),
               "treinos": len(t)}
    carimbar(escolha, assin, raiz)
    (pasta / "escolha.json").write_text(json.dumps(escolha, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"{config['conjunto']}: taxa escolhida {taxa:g} ({len(t)} treinos, {escolha['segundos'] / 60:.1f} min)")
    return escolha


def com_taxa(config, escolha):
    # Configuração da avaliação definitiva com a taxa congelada da seleção.
    if escolha["conjunto"] != config["conjunto"]:
        raise ValueError(f"a taxa foi escolhida em {escolha['conjunto']}, não em {config['conjunto']}")
    return {**config, "treino": {**config["treino"], "taxa": float(escolha["taxa"])}}
