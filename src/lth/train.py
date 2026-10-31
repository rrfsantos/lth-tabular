# Treino com a máscara aplicada a cada passo, early stopping pela perda de validação e registro de custo.
#
# Como em Frankle e Carbin (2019): a rede treina até max_iteracoes (ou até a paciência esgotar) e
# os pesos FINAIS são os usados para podar. As métricas são lidas no ponto de menor perda de
# validação (o "early stopping"), que também mede a velocidade de aprendizado.

import time

import torch
from torch import nn

from lth.masks import aplicar_mascara, fracao_restante


def _sincronizar(dispositivo):
    if str(dispositivo).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def avaliar(rede, X, y, lote=8192):
    # Devolve (perda média, acurácia).
    rede.eval()
    perda, acertos = 0.0, 0
    for i in range(0, len(y), lote):
        saida = rede(X[i:i + lote])
        perda += nn.functional.cross_entropy(saida, y[i:i + lote], reduction="sum").item()
        acertos += (saida.argmax(1) == y[i:i + lote]).sum().item()
    rede.train()
    return perda / len(y), acertos / len(y)


def treinar(rede, mascara, dados, config, dispositivo="cpu", semente=0):
    # Devolve (rede treinada, resumo, histórico).
    cfg = config["treino"]
    torch.manual_seed(semente)
    rede.to(dispositivo)
    mascara = {k: v.to(dispositivo) for k, v in mascara.items()}
    aplicar_mascara(rede, mascara)

    T = {p: (torch.as_tensor(dados[f"X_{p}"], device=dispositivo),
             torch.as_tensor(dados[f"y_{p}"], device=dispositivo))
         for p in ("treino", "val", "teste")}
    X_tr, y_tr = T["treino"]
    n = len(y_tr)
    lote = min(cfg["batch"], n)
    max_it, a_cada = cfg["max_iteracoes"], cfg["avaliar_a_cada"]
    paciencia = cfg.get("paciencia")

    opt = torch.optim.Adam(rede.parameters(), lr=cfg["taxa"])
    gerador = torch.Generator().manual_seed(semente)
    ordem, pos = torch.randperm(n, generator=gerador).to(dispositivo), 0

    historico, melhor, sem_melhora, it = [], None, 0, 0
    _sincronizar(dispositivo)
    inicio = time.perf_counter()
    while it < max_it:
        if pos + lote > n:
            ordem, pos = torch.randperm(n, generator=gerador).to(dispositivo), 0
        idx = ordem[pos:pos + lote]
        pos += lote

        perda = nn.functional.cross_entropy(rede(X_tr[idx]), y_tr[idx])
        opt.zero_grad(set_to_none=True)
        perda.backward()
        opt.step()
        aplicar_mascara(rede, mascara)  # pesos podados continuam em zero
        it += 1

        if it % a_cada == 0 or it == max_it:
            _, acc_tr = avaliar(rede, *T["treino"])
            perda_val, acc_val = avaliar(rede, *T["val"])
            _, acc_te = avaliar(rede, *T["teste"])
            ponto = {"iteracao": it, "perda_val": perda_val, "acc_treino": acc_tr,
                     "acc_val": acc_val, "acc_teste": acc_te}
            historico.append(ponto)
            if melhor is None or perda_val < melhor["perda_val"]:
                melhor, sem_melhora = ponto, 0
            else:
                sem_melhora += 1
                if paciencia and sem_melhora >= paciencia:
                    break
    _sincronizar(dispositivo)
    segundos = time.perf_counter() - inicio

    final = historico[-1]
    resumo = {
        "Pm": fracao_restante(mascara),
        "iteracao_early_stopping": melhor["iteracao"],
        "acc_teste_es": melhor["acc_teste"],
        "acc_val_es": melhor["acc_val"],
        "acc_treino_es": melhor["acc_treino"],
        "diferenca_treino_teste_es": melhor["acc_treino"] - melhor["acc_teste"],
        "acc_teste_final": final["acc_teste"],
        "iteracoes": it,
        "segundos": segundos,
        "dispositivo": str(dispositivo),
    }
    return rede, resumo, historico
