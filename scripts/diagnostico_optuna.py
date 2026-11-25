#!/usr/bin/env python3
"""Diagnóstico da taxa de aprendizado com Optuna (pergunta do orientador, 19/11; protocolo em
docs/decisoes/2026-11-23_diagnostico_optuna.md e src/lth/diagnostico_taxa.py).

Para cada conjunto: busca TPE na taxa (1e-5 a 1e-2, escala log) com o mesmo treino e o mesmo critério da
seleção preliminar (MLP densa, sem ruído, sementes 100 e 101, acurácia média de validação). Os 3 pontos da
grade original entram como tentativas já feitas; o TPE faz 12 novas (24 treinos, ~35 min por conjunto na
RTX 4060). Cada treino é medido com o CodeCarbon, como na rodada de energia. O teste não é lido.

Nada da matriz nem da rodada de energia é alterado: os resultados ficam em results/optuna_taxa/.

Uso, na raiz do repositório (venv ativado; pip install optuna antes):
  python scripts/diagnostico_optuna.py --teste-rapido            # 1 tentativa curta em electricity, na CPU serve
  python scripts/diagnostico_optuna.py                           # os 5 conjuntos (retoma se cair)
  python scripts/diagnostico_optuna.py --conjuntos Bioresponse   # um conjunto
  python scripts/diagnostico_optuna.py --resumo                  # tabela e veredito (sem treinar)
  python scripts/diagnostico_optuna.py --replicar Bioresponse 1.36e-4   # réplica em sementes novas (25/11)

Saídas em results/optuna_taxa/:
  estudos.db             armazenamento do Optuna (SQLite; permite retomar)
  <conjunto>/t<NN>.json  uma tentativa nova: taxa, acc por semente, iterações, segundos, energia
  energia.jsonl          energia de cada treino (CodeCarbon)
  tentativas.csv         todas as tentativas (grade + novas), gerado pelo --resumo
  resumo.csv             melhor taxa × taxa escolhida e veredito por conjunto
  log.txt                registro da execução
  replicacao_<conjunto>.json   réplica da taxa divergente nas sementes de avaliação (só validação)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import rodar_matriz as rm  # noqa: E402  (mesma configuração da matriz)

PASTA = RAIZ / "results" / "optuna_taxa"
ARQ_LOG = PASTA / "log.txt"
ARQ_ENERGIA = PASTA / "energia.jsonl"
_rastreador = None


def log(msg=""):
    linha = f"[{dt.datetime.now():%d/%m %H:%M:%S}] {msg}"
    print(linha, flush=True)
    PASTA.mkdir(parents=True, exist_ok=True)
    with ARQ_LOG.open("a", encoding="utf-8") as f:
        f.write(linha + "\n")


def iniciar_rastreador(intervalo=5.0):
    global _rastreador
    from codecarbon import OfflineEmissionsTracker
    PASTA.mkdir(parents=True, exist_ok=True)
    _rastreador = OfflineEmissionsTracker(
        country_iso_code="BRA", project_name="lth-tabular diagnostico optuna", output_dir=str(PASTA),
        output_file="codecarbon.csv", measure_power_secs=intervalo, log_level="error", save_to_file=True,
        allow_multiple_runs=True)
    _rastreador.start()
    log(f"CodeCarbon iniciado (BRA, medida a cada {intervalo} s)")


def treinar_medido(conjunto, taxa, semente, dados, cfg, dispositivo, numero):
    from lth.masks import mascara_cheia
    from lth.models import nova_rede
    from lth.train import treinar

    cfg = {**cfg, "treino": {**cfg["treino"], "taxa": float(taxa)}}
    rede = nova_rede(dados["X_treino"].shape[1], tuple(cfg["modelo"]["ocultas"]), dados["n_classes"], semente=semente)
    nome = f"optuna/{conjunto}/t{numero:02d}/s{semente}"
    if _rastreador is not None:
        _rastreador.start_task(nome)
    try:
        _, resumo, _ = treinar(rede, mascara_cheia(rede), dados, cfg, dispositivo, semente)
    except BaseException:
        if _rastreador is not None:
            try:
                _rastreador.stop_task(nome)
            except Exception:
                pass
        raise
    energia = {}
    if _rastreador is not None:
        d = _rastreador.stop_task(nome)
        energia = {"Wh": float(d.energy_consumed) * 1000, "g_CO2eq": float(d.emissions) * 1000,
                   "duracao": float(d.duration), "gpu_W": float(d.gpu_power), "cpu_W": float(d.cpu_power)}
        with ARQ_ENERGIA.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"tarefa": nome, "conjunto": conjunto, "taxa": float(taxa), "semente": semente,
                                **energia}, ensure_ascii=False) + "\n")
    return resumo, energia


def estudar(conjunto, n_novas, dispositivo, teste_rapido=False):
    import optuna
    import lth.data as data
    from lth.diagnostico_taxa import LIMITES, tentativas_da_grade
    from lth.selecao import SEMENTES

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = rm.config_de(conjunto, 0)
    if teste_rapido:
        cfg["treino"] = {**cfg["treino"], "max_iteracoes": 300, "avaliar_a_cada": 100}
    dados = data.carregar_dados(cfg)

    PASTA.mkdir(parents=True, exist_ok=True)
    nome_estudo = f"taxa_{conjunto}" + ("_teste" if teste_rapido else "")
    estudo = optuna.create_study(study_name=nome_estudo, storage=f"sqlite:///{PASTA / 'estudos.db'}",
                                 direction="maximize", load_if_exists=True)
    dist = {"taxa": optuna.distributions.FloatDistribution(*LIMITES, log=True)}
    # TPE com semente fixa; a semente avança com o número de tentativas para que uma retomada não repita
    # as mesmas taxas. As 3 da grade contam como tentativas iniciais: 3 novas aleatórias e o resto guiado.
    estudo.sampler = optuna.samplers.TPESampler(seed=len(estudo.trials), n_startup_trials=6)

    # 1) a grade original entra como tentativas já feitas (uma vez só)
    if not any(t.user_attrs.get("origem") == "grade" for t in estudo.trials) and not teste_rapido:
        grade, escolhida = tentativas_da_grade(RAIZ / "results" / f"matriz_v4_2_{conjunto}" / "selecao_taxa")
        for taxa, acc in grade:
            estudo.add_trial(optuna.trial.create_trial(
                params={"taxa": taxa}, distributions=dist, value=acc,
                user_attrs={"origem": "grade", "escolhida": taxa == escolhida}))
        log(f"{conjunto}: grade original adicionada ({', '.join(f'{t:g}→{a:.4f}' for t, a in grade)}; "
            f"escolhida {escolhida:g})")

    # 2) tentativas novas do TPE (retoma de onde parou)
    feitas = sum(1 for t in estudo.trials if t.user_attrs.get("origem") == "tpe"
                 and t.state == optuna.trial.TrialState.COMPLETE)
    faltam = max(0, n_novas - feitas)
    log(f"{conjunto}: {feitas} tentativas novas já feitas, faltam {faltam}")

    def objetivo(trial):
        taxa = trial.suggest_float("taxa", *LIMITES, log=True)
        numero = trial.number
        inicio = time.time()
        accs, its, wh = {}, {}, 0.0
        for s in SEMENTES:
            resumo, energia = treinar_medido(conjunto, taxa, s, dados, cfg, dispositivo, numero)
            accs[s], its[s] = float(resumo["acc_val_es"]), int(resumo["iteracao_early_stopping"])
            wh += energia.get("Wh", 0.0)
        valor = sum(accs.values()) / len(accs)
        trial.set_user_attr("origem", "tpe")
        trial.set_user_attr("acc_por_semente", {str(k): v for k, v in accs.items()})
        trial.set_user_attr("iteracao_es", {str(k): v for k, v in its.items()})
        trial.set_user_attr("Wh", wh)
        registro = {"conjunto": conjunto, "tentativa": numero, "taxa": taxa, "acc_val": valor,
                    "acc_por_semente": accs, "iteracao_es": its, "Wh": wh, "segundos": time.time() - inicio}
        (PASTA / conjunto).mkdir(parents=True, exist_ok=True)
        (PASTA / conjunto / f"t{numero:02d}{'_teste' if teste_rapido else ''}.json").write_text(
            json.dumps(registro, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{conjunto} t{numero:02d}: taxa {taxa:.2e} · acc val {valor:.4f} "
            f"({' / '.join(f'{v:.3f}' for v in accs.values())}) · {wh:.2f} Wh · {time.time() - inicio:.0f} s")
        return valor

    if faltam:
        estudo.optimize(objetivo, n_trials=faltam)
    melhor = estudo.best_trial
    log(f"{conjunto}: melhor taxa {melhor.params['taxa']:.2e} (acc val {melhor.value:.4f}, "
        f"origem {melhor.user_attrs.get('origem')})")


def replicar(conjunto, taxa_nova, sementes, dispositivo):
    """Réplica de 25/11 (docs/decisoes/2026-11-25_replicacao_taxa_bioresponse.md): MLP densa com a taxa congelada e
    com a taxa divergente nas sementes de avaliação, comparação pareada SÓ na validação (o teste não é lido)."""
    import lth.data as data
    from lth.aggregate import resumo_pareado
    from lth.diagnostico_taxa import tentativas_da_grade, veredito

    _, escolhida = tentativas_da_grade(RAIZ / "results" / f"matriz_v4_2_{conjunto}" / "selecao_taxa")
    cfg = rm.config_de(conjunto, 0)
    dados = data.carregar_dados(cfg)
    linhas = []
    for s in sementes:
        acc = {}
        for rotulo, taxa in (("congelada", escolhida), ("nova", taxa_nova)):
            resumo, energia = treinar_medido(conjunto, taxa, s, dados, cfg, dispositivo, 900 + s)
            acc[rotulo] = float(resumo["acc_val_es"])
            log(f"{conjunto} réplica s{s} taxa {taxa:.2e} ({rotulo}): acc val {acc[rotulo]:.4f} · "
                f"ES na it. {resumo['iteracao_early_stopping']} · {energia.get('Wh', 0):.2f} Wh")
        matriz = RAIZ / "results" / f"matriz_v4_2_{conjunto}" / "imp" / f"s{s}" / "rodada_00.json"
        acc_matriz = (json.loads(matriz.read_text(encoding="utf-8"))["resumo"]["acc_val_es"]
                      if matriz.exists() else None)
        linhas.append({"semente": s, "acc_congelada": acc["congelada"], "acc_nova": acc["nova"],
                       "diferenca": acc["nova"] - acc["congelada"], "acc_congelada_na_matriz": acc_matriz})
    r = resumo_pareado([l["diferenca"] for l in linhas])
    v0, _ = veredito(r["media"], 0.0)          # ganho médio pareado contra o limiar de empate
    v = "não se repete (ruído)" if v0 == "confirma" else "se repete (reforça a limitação)"
    saida = {"conjunto": conjunto, "taxa_congelada": escolhida, "taxa_nova": taxa_nova, "sementes": list(sementes),
             "linhas": linhas, "diferenca_pareada": r, "veredito": v,
             "regra": "ganho médio <= 0,005 na validação: não se repete (ruído); > 0,005: reforça a limitação"}
    (PASTA / f"replicacao_{conjunto}.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    reproduz = all(l["acc_congelada_na_matriz"] is None or abs(l["acc_congelada"] - l["acc_congelada_na_matriz"]) < 1e-12
                   for l in linhas)
    log(f"{conjunto} réplica: ganho médio {r['media']:+.4f} (IC 95% {r['ic_inf']:+.4f} a {r['ic_sup']:+.4f}), "
        f"veredito {v}; taxa congelada reproduz a matriz: {'sim' if reproduz else 'NÃO'}")


def resumo():
    import optuna
    import pandas as pd
    from lth.diagnostico_taxa import na_borda, veredito

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    arq = PASTA / "estudos.db"
    if not arq.exists():
        sys.exit("Nenhum estudo ainda (results/optuna_taxa/estudos.db não existe).")
    linhas, tabela = [], []
    for s in optuna.get_all_study_summaries(storage=f"sqlite:///{arq}"):
        if s.study_name.endswith("_teste"):
            continue
        conjunto = s.study_name.removeprefix("taxa_")
        estudo = optuna.load_study(study_name=s.study_name, storage=f"sqlite:///{arq}")
        ts = [t for t in estudo.trials if t.state == optuna.trial.TrialState.COMPLETE]
        for t in ts:
            linhas.append({"conjunto": conjunto, "tentativa": t.number, "origem": t.user_attrs.get("origem"),
                           "taxa": t.params["taxa"], "acc_val": t.value, "Wh": t.user_attrs.get("Wh")})
        esc = next(t for t in ts if t.user_attrs.get("escolhida"))
        melhor = max(ts, key=lambda t: t.value)
        v, ganho = veredito(melhor.value, esc.value)
        novas = [t for t in ts if t.user_attrs.get("origem") == "tpe"]
        tabela.append({"conjunto": conjunto, "taxa_escolhida": esc.params["taxa"], "acc_escolhida": esc.value,
                       "melhor_taxa": melhor.params["taxa"], "acc_melhor": melhor.value,
                       "origem_melhor": melhor.user_attrs.get("origem"), "ganho": ganho, "veredito": v,
                       "melhor_na_borda": na_borda(melhor.params["taxa"]), "tentativas_novas": len(novas),
                       "Wh_novas": sum(t.user_attrs.get("Wh", 0.0) for t in novas)})
    pd.DataFrame(linhas).sort_values(["conjunto", "taxa"]).to_csv(PASTA / "tentativas.csv", index=False)
    r = pd.DataFrame(tabela)
    r.to_csv(PASTA / "resumo.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nTotal das tentativas novas: {r['Wh_novas'].sum():.1f} Wh. "
          f"Tabelas em {PASTA}/resumo.csv e tentativas.csv")


def main():
    ap = argparse.ArgumentParser(description="Diagnóstico da taxa de aprendizado com Optuna.")
    ap.add_argument("--conjuntos", nargs="+", default=rm.CONJUNTOS)
    ap.add_argument("--novas", type=int, default=None, help="tentativas novas por conjunto (padrão: 12)")
    ap.add_argument("--resumo", action="store_true", help="só a tabela e o veredito")
    ap.add_argument("--teste-rapido", action="store_true", help="1 tentativa de 300 iterações em electricity")
    ap.add_argument("--sem-energia", action="store_true", help="não mede com o CodeCarbon")
    ap.add_argument("--cpu", action="store_true", help="permite rodar sem GPU")
    ap.add_argument("--replicar", nargs=2, metavar=("CONJUNTO", "TAXA"),
                    help="réplica da taxa divergente nas sementes de avaliação (só validação)")
    ap.add_argument("--sementes", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="sementes da réplica")
    args = ap.parse_args()

    if args.resumo:
        resumo()
        return

    import torch
    from lth.diagnostico_taxa import N_NOVAS
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    if dispositivo == "cpu" and not (args.cpu or args.teste_rapido):
        sys.exit("Sem GPU. Use --cpu só para testar.")
    import subprocess
    sujos = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=RAIZ,
                           capture_output=True, text=True).stdout.strip()
    if sujos and not args.teste_rapido:
        sys.exit("Há alterações não commitadas em src/ ou scripts/. Faça o commit antes de rodar:\n" + sujos)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ,
                            capture_output=True, text=True).stdout.strip()
    if args.replicar:
        conjunto, taxa = args.replicar[0], float(args.replicar[1])
        log(f"=== réplica da taxa · commit {commit} · {dispositivo} · {conjunto} · {taxa:.2e} · sementes {args.sementes}")
        if not args.sem_energia:
            iniciar_rastreador()
        try:
            replicar(conjunto, taxa, args.sementes, dispositivo)
        finally:
            if _rastreador is not None:
                _rastreador.stop()
        log("=== réplica concluída")
        return
    conjuntos = ["electricity"] if args.teste_rapido else args.conjuntos
    n = 1 if args.teste_rapido else (args.novas or N_NOVAS)
    log(f"=== diagnóstico Optuna · commit {commit} · {dispositivo} · conjuntos {conjuntos} · {n} tentativas novas")
    if not args.sem_energia:
        iniciar_rastreador()
    try:
        for c in conjuntos:
            inicio = time.time()
            estudar(c, n, dispositivo, teste_rapido=args.teste_rapido)
            log(f"--- {c}: {(time.time() - inicio) / 60:.0f} min")
    finally:
        if _rastreador is not None:
            _rastreador.stop()
    log("=== diagnóstico concluído")


if __name__ == "__main__":
    main()
