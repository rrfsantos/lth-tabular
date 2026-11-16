#!/usr/bin/env python3
"""Executor da matriz definitiva: conjuntos × sementes × níveis de ruído, sem editar notebooks.

Faz, para cada (semente, conjunto), exatamente o que os notebooks 02 a 05 fazem, chamando os mesmos módulos de
src/lth (o código e as assinaturas são os dos notebooks; este script não grava nenhum módulo):

  02  seleção da taxa (uma vez por conjunto, sementes 100 e 101) e poda iterativa (26 rodadas)
  03  reinicialização e máscara aleatória nas rodadas fixas (+ exploratórios, com --exploratorio)
  04  árvores (20 tentativas) e MLP densa estreita nas rodadas fixas
  05  os mesmos treinos nos níveis de ruído +50% e +100%
  --  avaliação final no teste (fase separada, só depois de todos os treinos)

Uso, na raiz do repositório (com a GPU):
  python scripts/rodar_matriz.py --status                 # o que já está feito, sem treinar nada
  python scripts/rodar_matriz.py --fase treino            # treina tudo o que falta (retoma se cair)
  python scripts/rodar_matriz.py --fase teste             # congela o plano e calcula o teste de tudo
  python scripts/rodar_matriz.py --conjuntos electricity --sementes 0 1 --fase treino   # um pedaço

Ordem: semente por fora, conjunto por dentro. Se o tempo acabar, as sementes já feitas estão completas nos três
conjuntos. O teste só é calculado na fase "teste", e ela recusa rodar enquanto faltar algum treino da matriz pedida.

Travas:
  - o código de src/ precisa estar commitado (senão os resultados sairiam marcados "+modificado");
  - a GPU fica registrada em results/matriz_hardware.json na primeira execução; outra GPU é recusada
    (resultados de hardwares diferentes não se misturam na mesma matriz);
  - a retomada e as assinaturas são as dos módulos: mudar configuração ou código é recusado por eles.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

PREFIXO = "matriz_v4_2"                       # experimento = matriz_v4_2_<conjunto>
CONJUNTOS = ["electricity", "MagicTelescope", "Bioresponse", "house_16H", "MiniBooNE"]
SEMENTES = [0, 1, 2, 3, 4]
N_ITER_ARVORES = 20

# A mesma configuração dos notebooks 02 a 05 (v4.2). Só "experimento", "conjunto" e "semente" variam.
CONFIG_BASE = {
    "semente_divisao": 0,          # mesmas linhas de treino, validação e teste para as 5 sementes
    "semente_ruido": 0,            # mesmas colunas de ruído para as 5 sementes
    "modelo": {"ocultas": [512, 256, 128]},
    "treino": {"taxa": 0.001, "batch": 512, "max_iteracoes": 50000, "avaliar_a_cada": 100, "paciencia": None},
    "densa_estreita": {"max_iteracoes": 50000, "paciencia": None},
    "poda": {"rodadas": 25, "taxa_oculta": 0.20, "taxa_saida": 0.10},
    "avaliacao": {"rodadas_fixas": [0, 5, 10, 15, 21, 25], "niveis_ruido": [0.0, 0.5, 1.0]},
}
# Exploratórios do notebook 03 (só no nível sem ruído, com --exploratorio)
RODADAS_EXPLORATORIAS = list(range(15, 26))
RODADAS_EXTREMAS = [21, 25]
REPETICOES = 4
RODADAS_RELIGADA = [15, 21, 25]

ARQ_LOG = RAIZ / "results" / "matriz_log.txt"
ARQ_HARDWARE = RAIZ / "results" / "matriz_hardware.json"


# ------------------------------------------------------------------ utilidades
def log(msg=""):
    linha = f"[{dt.datetime.now():%d/%m %H:%M:%S}] {msg}"
    print(linha, flush=True)
    ARQ_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ARQ_LOG.open("a", encoding="utf-8") as f:
        f.write(linha + "\n")


def config_de(conjunto, semente):
    cfg = copy.deepcopy(CONFIG_BASE)
    cfg.update({"experimento": f"{PREFIXO}_{conjunto}", "conjunto": conjunto, "semente": int(semente)})
    return cfg


def rodadas_fixas(cfg):
    return [r for r in cfg["avaliacao"]["rodadas_fixas"] if r > 0]


def conferir_git(forcar):
    r = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=RAIZ, capture_output=True, text=True)
    sujos = [l for l in r.stdout.splitlines() if l.strip() and "__pycache__" not in l and not l.endswith(".pyc")]
    if sujos:
        msg = "Há alterações não commitadas em src/:\n" + "\n".join(sujos) + "\n" + "Faça o commit antes de treinar."
        if not forcar:
            sys.exit(msg)
        log("AVISO (--forcar): " + msg.replace("\n", " "))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True, text=True)
    return commit.stdout.strip()


def conferir_hardware(dispositivo, forcar):
    import torch
    gpu = torch.cuda.get_device_name(0) if dispositivo == "cuda" else "cpu"
    atual = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda}
    if ARQ_HARDWARE.exists():
        salvo = json.loads(ARQ_HARDWARE.read_text(encoding="utf-8"))
        if salvo["gpu"] != atual["gpu"] or salvo["torch"] != atual["torch"]:
            msg = (f"A matriz começou em {salvo['gpu']} (torch {salvo['torch']}) e agora o hardware é {atual['gpu']} "
                   f"(torch {atual['torch']}). Resultados de hardwares diferentes não se misturam.")
            if not forcar:
                sys.exit(msg)
            log("AVISO (--forcar): " + msg)
    else:
        ARQ_HARDWARE.parent.mkdir(parents=True, exist_ok=True)
        ARQ_HARDWARE.write_text(json.dumps({**atual, "inicio": dt.datetime.now().isoformat(timespec="seconds")},
                                           indent=1), encoding="utf-8")
    return atual


# ------------------------------------------------------------------ fase de treino
def treinar_uma(conjunto, semente, dispositivo, exploratorio):
    import lth.baselines as baselines
    import lth.data as data
    import lth.pruning.controles as controles
    import lth.pruning.imp as imp
    import lth.ruido as ruido
    import lth.selecao as selecao

    cfg = config_de(conjunto, semente)
    escolha = selecao.escolher_taxa(cfg, data.carregar_dados(cfg), dispositivo=dispositivo, raiz=str(RAIZ), log=log)
    cfg = selecao.com_taxa(cfg, escolha)
    log(f"{conjunto} s{semente}: taxa congelada {cfg['treino']['taxa']:g}")
    fixas = rodadas_fixas(cfg)

    # 02 a 05 em uma chamada: o nível 0 é o próprio experimento base (poda, controles, densa e árvores);
    # os níveis com ruído repetem tudo nos dados com ruído.
    ruido.rodar_niveis(cfg, cfg["avaliacao"]["niveis_ruido"], dispositivo=dispositivo, raiz=str(RAIZ),
                       n_iter_arvores=N_ITER_ARVORES, rodadas_densa=fixas, rodadas_controles=fixas, log=log)

    if exploratorio:   # notebook 03: limiar de degradação da máscara aleatória (só sem ruído)
        dados = data.carregar_dados(cfg)
        controles.rodar_controle(cfg, dados, "mascara_aleatoria", dispositivo=dispositivo, raiz=str(RAIZ),
                                 rodadas=sorted(set(fixas) | set(RODADAS_EXPLORATORIAS)), log=log)
        for k in range(1, REPETICOES + 1):
            controles.rodar_controle(cfg, dados, "mascara_aleatoria", dispositivo=dispositivo, raiz=str(RAIZ),
                                     rodadas=RODADAS_EXTREMAS, repeticao=k, log=log)
        controles.rodar_controle(cfg, dados, "religada", dispositivo=dispositivo, raiz=str(RAIZ),
                                 rodadas=RODADAS_RELIGADA, log=log)
    _ = (imp, baselines)  # importados para falhar cedo se algum módulo não existir


# ------------------------------------------------------------------ status
def status_de(conjunto, semente):
    from lth.pruning.controles import pasta_controle
    from lth.pruning.imp import pastas
    from lth.ruido import config_do_nivel

    cfg = config_de(conjunto, semente)
    fixas = rodadas_fixas(cfg)
    R = cfg["poda"]["rodadas"]
    linha, completo = {}, True
    for nivel in cfg["avaliacao"]["niveis_ruido"]:
        c = config_do_nivel(cfg, nivel)
        res_imp, _ = pastas(c, str(RAIZ))
        n_imp = sum((res_imp / f"rodada_{r:02d}.json").exists() for r in range(R + 1))
        n_ctrl = sum((pasta_controle(c, t, 0, str(RAIZ)) / f"rodada_{r:02d}.json").exists()
                     for t in ("reinicializacao", "mascara_aleatoria") for r in fixas)
        base = RAIZ / "results" / c["experimento"]
        n_densa = sum((base / "densa_estreita" / f"s{semente}" / f"rodada_{r:02d}.json").exists() for r in fixas)
        n_arv = sum((base / m / f"s{semente}" / "resultado.json").exists() for m in ("xgboost", "random_forest"))
        ok = n_imp == R + 1 and n_ctrl == 2 * len(fixas) and n_densa == len(fixas) and n_arv == 2
        completo &= ok
        linha[f"+{nivel:.0%}"] = f"poda {n_imp:2d}/{R + 1} ctrl {n_ctrl:2d}/{2 * len(fixas)} densa {n_densa}/{len(fixas)} árv {n_arv}/2"
    teste = all((RAIZ / "results" / config_do_nivel(cfg, n)["experimento"] / "teste" / f"s{semente}"
                 / "avaliacao.json").exists() for n in cfg["avaliacao"]["niveis_ruido"])
    return linha, completo, teste


def mostrar_status(conjuntos, sementes_):
    total, prontos, testados = 0, 0, 0
    for s in sementes_:
        for c in conjuntos:
            linha, completo, teste = status_de(c, s)
            total += 1
            prontos += completo
            testados += teste
            print(f"s{s} {c:15s} {'PRONTO' if completo else 'falta '} {'teste ok' if teste else 'sem teste'} | "
                  + " | ".join(f"{k}: {v}" for k, v in linha.items()))
    print(f"\n{prontos}/{total} combinações (semente, conjunto) com todos os treinos feitos; "
          f"{testados}/{total} com o teste calculado nos três níveis.")
    return prontos == total


# ------------------------------------------------------------------ fase de teste
def testar(conjuntos, sementes_, dispositivo):
    import lth.avaliacao as avaliacao
    if not mostrar_status(conjuntos, sementes_):
        sys.exit("\nAinda faltam treinos. O teste só é calculado depois de todos os treinos da matriz pedida.")
    for c in conjuntos:
        for s in sementes_:
            cfg = config_de(c, s)
            # a taxa entra na assinatura da avaliação: lê a escolha já feita (não treina nada)
            import lth.data as data
            import lth.selecao as selecao
            escolha = selecao.escolher_taxa(cfg, data.carregar_dados(cfg), dispositivo=dispositivo, raiz=str(RAIZ),
                                            log=lambda *_: None)
            cfg = selecao.com_taxa(cfg, escolha)
            congel = avaliacao.congelar(cfg, raiz=str(RAIZ), descricao="matriz v4.2: plano da avaliação final")
            t = avaliacao.avaliar_final(cfg, raiz=str(RAIZ), dispositivo=dispositivo, log=log)
            log(f"{c} s{s}: teste em {len(t)} pontos (plano congelado em {congel['criado_em']})")


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description="Executor da matriz definitiva (v4.2).")
    ap.add_argument("--fase", choices=["treino", "teste"], help="treino: tudo o que falta; teste: avaliação final")
    ap.add_argument("--status", action="store_true", help="só mostra o que já está feito")
    ap.add_argument("--conjuntos", nargs="+", default=CONJUNTOS)
    ap.add_argument("--sementes", nargs="+", type=int, default=SEMENTES)
    ap.add_argument("--exploratorio", action="store_true",
                    help="também os exploratórios do 03 (máscara aleatória 15-25, repetições, religada): +17 treinos por combinação")
    ap.add_argument("--cpu", action="store_true", help="permite rodar sem GPU (só para testar o script)")
    ap.add_argument("--forcar", action="store_true", help="ignora as travas de git e de hardware (registra no log)")
    args = ap.parse_args()

    if args.status or not args.fase:
        mostrar_status(args.conjuntos, args.sementes)
        return

    import torch
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    if dispositivo == "cpu" and not args.cpu:
        sys.exit("Sem GPU. Ative a GPU (ou use --cpu só para testar o script).")
    commit = conferir_git(args.forcar)
    hw = conferir_hardware(dispositivo, args.forcar)
    log(f"=== fase {args.fase} · commit {commit} · {hw['gpu']} · conjuntos {args.conjuntos} · sementes {args.sementes}")

    if args.fase == "teste":
        testar(args.conjuntos, args.sementes, dispositivo)
        log("=== fase teste concluída")
        return

    for s in args.sementes:                    # semente por fora: sementes completas nos três conjuntos
        for c in args.conjuntos:
            _, completo, _ = status_de(c, s)
            if completo and not args.exploratorio:
                log(f"{c} s{s}: já completo, pulando")
                continue
            inicio = time.time()
            log(f"--- {c} s{s}: início")
            treinar_uma(c, s, dispositivo, args.exploratorio)
            log(f"--- {c} s{s}: concluído em {(time.time() - inicio) / 60:.0f} min")
    log("=== fase treino concluída")
    mostrar_status(args.conjuntos, args.sementes)


if __name__ == "__main__":
    main()
