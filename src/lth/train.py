# Treino com a máscara aplicada a cada passo, early stopping pela perda de validação e registro de custo.
#
# Como em Frankle e Carbin (2019): a rede treina até max_iteracoes (ou até a paciência esgotar) e
# os pesos FINAIS são os usados para podar. As métricas são lidas no ponto de menor perda de
# validação (o "early stopping"), que também mede a velocidade de aprendizado.
#
# Conjunto de teste (v4, Opção A da auditoria de 3/11): o treino NUNCA lê o teste. Os pesos do melhor ponto
# da validação são gravados (salvar_pesos_em) com SHA-256, e o teste só é calculado depois do congelamento
# das escolhas, em lth.avaliacao, nos pontos definidos antes de rodar.
#
# Determinismo: cuDNN determinístico e sementes fixas. O treino se repete na mesma máquina e versão das
# bibliotecas; a igualdade numérica exata entre máquinas (GPU, CUDA, versões) não é garantida.
#
# Diagnóstico de colapso: no melhor ponto, mede a fração de neurônios ReLU que não ativam para nenhuma
# linha da validação (neuronios_inativos, uma fração por camada oculta).

import copy
import time
from pathlib import Path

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


@torch.no_grad()
def neuronios_inativos(rede, X, lote=8192):
    # Fração de neurônios de cada camada ReLU que não ativam (saída > 0) para nenhuma linha de X.
    relus = [m for m in rede.modules() if isinstance(m, nn.ReLU)]
    ativou = [None] * len(relus)

    def gancho(k):
        def f(_m, _e, saida):
            a = (saida > 0).any(0)
            ativou[k] = a if ativou[k] is None else ativou[k] | a
        return f

    ganchos = [m.register_forward_hook(gancho(k)) for k, m in enumerate(relus)]
    rede.eval()
    try:
        for i in range(0, len(X), lote):
            rede(X[i:i + lote])
    finally:
        for g in ganchos:
            g.remove()
        rede.train()
    return [float(1 - a.float().mean()) for a in ativou]


def configurar_determinismo():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def diagnostico_saidas(rede, X, lote=8192):
    # Colapso funcional: fração das linhas na classe mais prevista (1,0 = previsão constante) e desvio-padrão
    # da margem de decisão (logit da classe 1 menos o da classe 0; perto de 0 = saída quase constante).
    rede.eval()
    saidas = torch.cat([rede(X[i:i + lote]) for i in range(0, len(X), lote)])
    rede.train()
    previsto = saidas.argmax(1)
    contagem = torch.bincount(previsto, minlength=saidas.shape[1]).float()
    margem = saidas[:, -1] - saidas[:, 0]
    return {"fracao_classe_mais_prevista": float(contagem.max() / len(previsto)),
            "desvio_margem": float(margem.std())}


def salvar_pesos(estado, caminho):
    # Pesos do melhor ponto da validação. Matrizes com menos da metade dos pesos vivos vão em formato esparso.
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    saida = {}
    for k, v in estado.items():
        v = v.detach().cpu()
        if v.dim() == 2 and (v != 0).float().mean() < 0.5:
            saida[k] = v.to_sparse()
        else:
            saida[k] = v
    torch.save(saida, caminho)


def carregar_pesos(caminho, dispositivo="cpu"):
    import warnings
    with warnings.catch_warnings():   # aviso informativo do PyTorch ao validar tensores esparsos
        warnings.simplefilter("ignore", UserWarning)
        estado = torch.load(caminho, map_location="cpu", weights_only=True)
    return {k: (v.to_dense() if v.is_sparse else v).to(dispositivo) for k, v in estado.items()}


def treinar(rede, mascara, dados, config, dispositivo="cpu", semente=0, salvar_pesos_em=None):
    # Devolve (rede treinada com os pesos FINAIS, resumo, histórico). O teste não é lido.
    # salvar_pesos_em: caminho para gravar os pesos do melhor ponto da validação (com SHA-256 registrado).
    configurar_determinismo()
    cfg = config["treino"]
    torch.manual_seed(semente)
    rede.to(dispositivo)
    mascara = {k: v.to(dispositivo) for k, v in mascara.items()}
    aplicar_mascara(rede, mascara)

    T = {p: (torch.as_tensor(dados[f"X_{p}"], device=dispositivo),
             torch.as_tensor(dados[f"y_{p}"], device=dispositivo))
         for p in ("treino", "val")}
    X_tr, y_tr = T["treino"]
    n = len(y_tr)
    lote = min(cfg["batch"], n)
    max_it, a_cada = cfg["max_iteracoes"], cfg["avaliar_a_cada"]
    paciencia = cfg.get("paciencia")

    opt = torch.optim.Adam(rede.parameters(), lr=cfg["taxa"])
    gerador = torch.Generator().manual_seed(semente)
    ordem, pos = torch.randperm(n, generator=gerador).to(dispositivo), 0

    historico, melhor, pesos_melhor, sem_melhora, it = [], None, None, 0, 0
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
            ponto = {"iteracao": it, "perda_val": perda_val, "acc_treino": acc_tr, "acc_val": acc_val}
            historico.append(ponto)
            if melhor is None or perda_val < melhor["perda_val"]:
                melhor, sem_melhora = ponto, 0
                pesos_melhor = copy.deepcopy(rede.state_dict())
            else:
                sem_melhora += 1
                if paciencia and sem_melhora >= paciencia:
                    break
    _sincronizar(dispositivo)
    segundos = time.perf_counter() - inicio

    # Diagnósticos no melhor ponto (só validação); depois a rede volta aos pesos finais, que a poda usa.
    pesos_finais = copy.deepcopy(rede.state_dict())
    rede.load_state_dict(pesos_melhor)
    inativos = neuronios_inativos(rede, T["val"][0])
    saidas = diagnostico_saidas(rede, T["val"][0])
    rede.load_state_dict(pesos_finais)

    resumo = {
        "Pm": fracao_restante(mascara),
        "iteracao_early_stopping": melhor["iteracao"],
        "acc_val_es": melhor["acc_val"],
        "perda_val_es": melhor["perda_val"],
        "acc_treino_es": melhor["acc_treino"],
        "diferenca_treino_val_es": melhor["acc_treino"] - melhor["acc_val"],
        "acc_val_final": historico[-1]["acc_val"],
        "neuronios_inativos": inativos,
        **saidas,
        "iteracoes": it,
        "segundos": segundos,
        "dispositivo": str(dispositivo),
    }
    if salvar_pesos_em is not None:
        from lth.registro import registrar_arquivo
        salvar_pesos(pesos_melhor, salvar_pesos_em)
        resumo["sha256_pesos_es"] = registrar_arquivo(salvar_pesos_em)
    return rede, resumo, historico
