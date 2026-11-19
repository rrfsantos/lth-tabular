#!/usr/bin/env python3
"""Repete a matriz v4.2 inteira medindo energia e emissões de cada treino com o CodeCarbon (Green AI).

O enunciado do Projeto Final pede, para cada experimento, o consumo de energia e as emissões de CO2eq medidos
com o CodeCarbon. A matriz original (matriz_v4_2_*) não foi medida. Este script refaz todos os treinos da fase
de treino com exatamente o mesmo código e a mesma configuração (é o próprio scripts/rodar_matriz.py, chamado
por dentro), em pastas separadas (energia_v4_2_*), e mede cada treino como uma tarefa do CodeCarbon:

  - cada chamada de treinar() (seleção da taxa, poda iterativa, controles e MLP densa estreita);
  - cada busca de árvore (XGBoost e Random Forest, 20 tentativas cada).

Nada em results/matriz_v4_2_* é lido para treinar nem alterado: a matriz e o teste de 15/11 ficam como estão.
Como bônus, --resumo confere se a acurácia de validação de cada treino repetido coincide com a da matriz
(mesma GPU e determinismo ligado: deveria coincidir).

Mudança de 19/11/2026 (sugestão do orientador; docs/decisoes/2026-11-19_ruido_por_semente.md): nos níveis com
ruído, as colunas de ruído passam a ser sorteadas com a semente de inicialização (semente_ruido = semente).
A semente 0 e o nível sem ruído continuam idênticos à matriz; os níveis +50% e +100% das sementes 1 a 4 são
experimentos novos, com teste próprio (--teste), e ficam fora da conferência de reprodução.

Uso, na raiz do repositório (com a GPU e o venv ativado; pip install codecarbon antes):
  python scripts/medir_energia.py --status                # o que já foi medido
  python scripts/medir_energia.py                         # mede tudo o que falta (retoma se cair)
  python scripts/medir_energia.py --conjuntos electricity --sementes 0     # um pedaço
  python scripts/medir_energia.py --resumo                # tabelas para o relatório (sem treinar)
  python scripts/medir_energia.py --teste                 # fase de teste, depois de todos os treinos

Saídas:
  results/energia/tarefas.jsonl     uma linha por treino medido (rótulo, energia, emissões, potências, duração)
  results/energia/codecarbon.csv    o arquivo do próprio CodeCarbon (uma linha por execução do script)
  results/energia/resumo_*.csv      tabelas do --resumo
  results/energia_log.txt           registro da execução

Medição: OfflineEmissionsTracker com o fator de emissão da rede elétrica do Brasil (country_iso_code="BRA"),
sem acesso à internet. A GPU é medida pelo NVML. No WSL o CodeCarbon não lê o RAPL da CPU e estima a potência
da CPU pelo TDP do modelo (ou por um valor padrão); isso vai como limitação no relatório.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import rodar_matriz as rm  # noqa: E402  (mesmo executor, mesmas travas, mesma configuração)

PREFIXO_ENERGIA = "energia_v4_2"
PASTA = RAIZ / "results" / "energia"
ARQ_TAREFAS = PASTA / "tarefas.jsonl"
CAMPOS = ("duration", "energy_consumed", "cpu_energy", "gpu_energy", "ram_energy", "cpu_power", "gpu_power",
          "ram_power", "emissions", "emissions_rate", "cpu_model", "gpu_model", "cpu_count", "ram_total_size",
          "country_iso_code", "tracking_mode", "codecarbon_version")

# o executor passa a gravar em energia_v4_2_<conjunto> e em outro log
rm.PREFIXO = PREFIXO_ENERGIA
# 19/11/2026: nos níveis com ruído, as colunas de ruído são sorteadas com a semente de inicialização
# (docs/decisoes/2026-11-19_ruido_por_semente.md). Só vale para esta repetição; a matriz v4.2 fica como estava.
rm.CONFIG_BASE["ruido_por_semente"] = True
rm.ARQ_LOG = RAIZ / "results" / "energia_log.txt"
log = rm.log

_rastreador = None
_contexto = {"experimento": None}


# ------------------------------------------------------------------ rótulos
def rotulo_treino(config, semente, salvar_pesos_em):
    """Identifica o treino: experimento, tipo (imp, reinicializacao, ...), semente e rodada."""
    exp = config.get("experimento", config.get("conjunto"))
    if salvar_pesos_em is None:            # só a seleção da taxa treina sem gravar pesos
        return {"experimento": exp, "tipo": "selecao_taxa", "semente": int(semente), "rodada": 0,
                "taxa": config["treino"]["taxa"]}
    p = Path(salvar_pesos_em)              # checkpoints/<experimento>/<tipo>/s<semente>/pesos_es_XX.pt
    rodada = int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else None
    return {"experimento": exp, "tipo": p.parent.parent.name, "semente": int(semente), "rodada": rodada}


def _registrar(rotulo, dados_cc, extra):
    linha = {"quando": dt.datetime.now().isoformat(timespec="seconds"), **rotulo, **extra}
    for c in CAMPOS:
        linha[c] = getattr(dados_cc, c, None)
    PASTA.mkdir(parents=True, exist_ok=True)
    with ARQ_TAREFAS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(linha, ensure_ascii=False, default=str) + "\n")
    log(f"  energia {rotulo['tipo']} r{rotulo.get('rodada')}: {linha['energy_consumed'] * 1000:.2f} Wh, "
        f"{linha['emissions'] * 1000:.3f} g CO2eq, {linha['duration']:.0f} s")


def _medir(nome_tarefa, funcao, *args, **kw):
    _rastreador.start_task(nome_tarefa)
    try:
        saida = funcao(*args, **kw)
    except BaseException:
        try:
            _rastreador.stop_task(nome_tarefa)   # descarta a medida de um treino interrompido
        except Exception:
            pass
        raise
    return saida, _rastreador.stop_task(nome_tarefa)


# ------------------------------------------------------------------ embrulhos
def instalar_medicao():
    """Troca treinar() e buscar_arvore() nos módulos que as chamam por versões medidas.

    O código-fonte dos módulos não muda (as assinaturas dos resultados continuam as mesmas da matriz)."""
    import lth.baselines as baselines
    import lth.pruning.controles as controles
    import lth.pruning.imp as imp
    import lth.selecao as selecao
    import lth.train as train

    treinar_original = train.treinar
    buscar_original = baselines.buscar_arvore

    def treinar_medido(rede, mascara, dados, config, dispositivo="cpu", semente=0, salvar_pesos_em=None):
        rot = rotulo_treino(config, semente, salvar_pesos_em)
        _contexto["experimento"] = rot["experimento"]
        nome = f"{rot['experimento']}/{rot['tipo']}/s{rot['semente']}/r{rot['rodada']}"
        saida, d = _medir(nome, treinar_original, rede, mascara, dados, config, dispositivo, semente,
                          salvar_pesos_em=salvar_pesos_em)
        resumo = saida[1]
        _registrar(rot, d, {"acc_val_es": resumo.get("acc_val_es"), "Pm": resumo.get("Pm"),
                            "iteracoes": resumo.get("iteracoes"), "segundos_treino": resumo.get("segundos")})
        return saida

    def buscar_medido(nome, dados, n_iter=20, semente=0, log=print):
        rot = {"experimento": _contexto["experimento"], "tipo": nome, "semente": int(semente), "rodada": None}
        saida, d = _medir(f"{rot['experimento']}/{nome}/s{semente}", buscar_original, nome, dados, n_iter,
                          semente, log)
        _registrar(rot, d, {"acc_val_es": saida[0].get("acc_val"), "n_iter": n_iter,
                            "segundos_treino": saida[0].get("segundos")})
        return saida

    for modulo in (imp, controles, baselines, selecao):
        modulo.treinar = treinar_medido
    baselines.buscar_arvore = buscar_medido


def iniciar_rastreador(intervalo):
    global _rastreador
    from codecarbon import OfflineEmissionsTracker
    PASTA.mkdir(parents=True, exist_ok=True)
    _rastreador = OfflineEmissionsTracker(
        country_iso_code="BRA", project_name="lth-tabular matriz v4.2", output_dir=str(PASTA),
        output_file="codecarbon.csv", measure_power_secs=intervalo, log_level="error", save_to_file=True,
        allow_multiple_runs=True)
    _rastreador.start()
    hw = _rastreador.get_detected_hardware() if hasattr(_rastreador, "get_detected_hardware") else {}
    log(f"CodeCarbon iniciado (BRA, medida a cada {intervalo} s): {hw}")


# ------------------------------------------------------------------ resumo
def _ler_tarefas():
    import pandas as pd
    if not ARQ_TAREFAS.exists():
        sys.exit(f"Nada medido ainda ({ARQ_TAREFAS} não existe).")
    df = pd.read_json(ARQ_TAREFAS, lines=True)
    df["conjunto"] = df["experimento"].str.replace(f"{PREFIXO_ENERGIA}_", "", regex=False).str.replace(
        r"_ruido\d+$", "", regex=True)
    df["nivel_ruido"] = df["experimento"].str.extract(r"_ruido(\d+)$")[0].fillna("000").astype(int).map(
        lambda v: f"+{v}%")
    df["Wh"] = df["energy_consumed"] * 1000
    df["g_CO2eq"] = df["emissions"] * 1000
    # um treino refeito depois de uma queda aparece uma vez só: vale a última medida
    return df.drop_duplicates(subset=["experimento", "tipo", "semente", "rodada", "taxa"], keep="last") \
        if "taxa" in df else df.drop_duplicates(subset=["experimento", "tipo", "semente", "rodada"], keep="last")


def conferir_reproducao():
    """Acurácia de validação de cada treino repetido contra a da matriz original."""
    import pandas as pd
    linhas = []
    for arq in (RAIZ / "results").glob(f"{PREFIXO_ENERGIA}_*/*/s*/rodada_*.json"):
        exp, sem = arq.parts[-4], arq.parts[-2]
        if re.search(r"_ruido\d+$", exp) and sem != "s0":
            continue                     # ruído sorteado com a semente (19/11): não é repetição da matriz
        orig = RAIZ / "results" / arq.relative_to(RAIZ / "results").as_posix().replace(
            PREFIXO_ENERGIA, rm.PREFIXO_ORIGINAL, 1)
        if not orig.exists():
            continue
        a = json.loads(arq.read_text(encoding="utf-8"))["resumo"].get("acc_val_es")
        b = json.loads(orig.read_text(encoding="utf-8"))["resumo"].get("acc_val_es")
        if a is not None and b is not None:
            linhas.append({"arquivo": arq.relative_to(RAIZ).as_posix(), "acc_energia": a, "acc_matriz": b,
                           "diferenca": a - b})
    return pd.DataFrame(linhas)


def resumo():
    import pandas as pd
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    df = _ler_tarefas()
    nomes = {"selecao_taxa": "seleção da taxa", "imp": "MLP densa (r0) e bilhete (r>0)",
             "reinicializacao": "reinicialização", "mascara_aleatoria": "máscara aleatória",
             "densa_estreita": "MLP densa estreita", "xgboost": "XGBoost (20 tentativas)",
             "random_forest": "Random Forest (20 tentativas)"}
    df["modelo"] = df["tipo"].map(nomes).fillna(df["tipo"])
    df.loc[(df["tipo"] == "imp") & (df["rodada"] == 0), "modelo"] = "MLP densa (rodada 0)"
    df.loc[(df["tipo"] == "imp") & (df["rodada"] > 0), "modelo"] = "bilhete (poda iterativa)"

    agg = dict(n=("Wh", "size"), Wh_medio=("Wh", "mean"), Wh_total=("Wh", "sum"), gCO2eq_medio=("g_CO2eq", "mean"),
               gCO2eq_total=("g_CO2eq", "sum"), segundos_medio=("duration", "mean"),
               gpu_W_medio=("gpu_power", "mean"), cpu_W_medio=("cpu_power", "mean"))
    por_modelo = df.groupby(["modelo"], dropna=False).agg(**agg).round(3)
    por_rodada = df[df["tipo"].isin(["imp", "reinicializacao", "mascara_aleatoria", "densa_estreita"])] \
        .groupby(["modelo", "rodada"]).agg(**agg).round(3)
    por_conjunto = df.groupby(["conjunto", "nivel_ruido"]).agg(**agg).round(3)
    total = df[["Wh", "g_CO2eq", "duration"]].sum()

    PASTA.mkdir(parents=True, exist_ok=True)
    por_modelo.to_csv(PASTA / "resumo_por_modelo.csv")
    por_rodada.to_csv(PASTA / "resumo_por_modelo_e_rodada.csv")
    por_conjunto.to_csv(PASTA / "resumo_por_conjunto_e_ruido.csv")
    print(f"{len(df)} treinos medidos · total {total['Wh'] / 1000:.2f} kWh · {total['g_CO2eq'] / 1000:.3f} kg CO2eq · "
          f"{total['duration'] / 3600:.1f} h")
    print("\nPor modelo:\n", por_modelo)
    print("\nPor modelo e rodada (redes podadas e controles):\n", por_rodada)
    print("\nPor conjunto e nível de ruído:\n", por_conjunto)

    rep = conferir_reproducao()
    if len(rep):
        rep.to_csv(PASTA / "reproducao_acc_val.csv", index=False)
        iguais = (rep["diferenca"].abs() < 1e-12).mean()
        print(f"\nReprodução da acurácia de validação: {len(rep)} treinos comparados com a matriz; "
              f"{iguais:.1%} idênticos; maior diferença absoluta {rep['diferenca'].abs().max():.2e}")
    print(f"\nTabelas gravadas em {PASTA.relative_to(RAIZ)}")


# ------------------------------------------------------------------ principal
rm.PREFIXO_ORIGINAL = "matriz_v4_2"


def main():
    ap = argparse.ArgumentParser(description="Repete a matriz v4.2 medindo energia com o CodeCarbon.")
    ap.add_argument("--status", action="store_true", help="só mostra o que já foi medido")
    ap.add_argument("--resumo", action="store_true", help="só gera as tabelas a partir do que já foi medido")
    ap.add_argument("--teste", action="store_true",
                    help="fase de teste dos experimentos medidos (depois de todos os treinos; plano congelado antes)")
    ap.add_argument("--conjuntos", nargs="+", default=rm.CONJUNTOS)
    ap.add_argument("--sementes", nargs="+", type=int, default=rm.SEMENTES)
    ap.add_argument("--intervalo", type=float, default=5.0, help="segundos entre medidas de potência (padrão 5)")
    ap.add_argument("--cpu", action="store_true", help="permite rodar sem GPU (só para testar o script)")
    ap.add_argument("--forcar", action="store_true", help="ignora as travas de git e de hardware (registra no log)")
    args = ap.parse_args()

    if args.resumo:
        resumo()
        return
    if args.status:
        rm.mostrar_status(args.conjuntos, args.sementes)
        return

    import torch
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    if dispositivo == "cpu" and not args.cpu:
        sys.exit("Sem GPU. Ative a GPU (ou use --cpu só para testar o script).")
    commit = rm.conferir_git(args.forcar)
    hw = rm.conferir_hardware(dispositivo, args.forcar)   # mesma GPU da matriz (results/matriz_hardware.json)
    if args.teste:
        log(f"=== fase teste (ruído por semente) · commit {commit} · {hw['gpu']}")
        rm.testar(args.conjuntos, args.sementes, dispositivo)
        log("=== fase teste concluída")
        return
    log(f"=== medição de energia · commit {commit} · {hw['gpu']} · conjuntos {args.conjuntos} · "
        f"sementes {args.sementes} · ruído sorteado com a semente")
    iniciar_rastreador(args.intervalo)
    instalar_medicao()
    try:
        for s in args.sementes:
            for c in args.conjuntos:
                _, completo, _ = rm.status_de(c, s)
                if completo:
                    log(f"{c} s{s}: já medido, pulando")
                    continue
                inicio = time.time()
                log(f"--- {c} s{s}: início")
                rm.treinar_uma(c, s, dispositivo, exploratorio=False)
                log(f"--- {c} s{s}: concluído em {(time.time() - inicio) / 60:.0f} min")
    finally:
        _rastreador.stop()
    log("=== medição de energia concluída")
    rm.mostrar_status(args.conjuntos, args.sementes)


if __name__ == "__main__":
    main()
