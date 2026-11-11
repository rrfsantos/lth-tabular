# Máscaras: criar, aplicar, podar por magnitude, sortear e salvar.
# Adaptado do notebook da Conv-2 para MLPs (só os pesos das camadas Linear são podados; vieses não).

import torch
from torch import nn


def pesos_podaveis(rede):
    # {nome: tensor de pesos} de cada camada Linear, na ordem da rede.
    return {f"{n}.weight": m.weight for n, m in rede.named_modules() if isinstance(m, nn.Linear)}


def nome_saida(rede):
    return list(pesos_podaveis(rede))[-1]


def mascara_cheia(rede):
    return {n: torch.ones_like(w) for n, w in pesos_podaveis(rede).items()}


@torch.no_grad()
def aplicar_mascara(rede, mascara):
    # Zera os pesos podados. Chamar depois de cada passo do otimizador.
    for n, w in pesos_podaveis(rede).items():
        w.mul_(mascara[n])


@torch.no_grad()
def podar_por_magnitude(rede_treinada, mascara, taxa_oculta=0.20, taxa_saida=0.10):
    # Poda por camada: remove a fração `taxa` dos pesos ainda vivos de menor magnitude.
    saida = nome_saida(rede_treinada)
    nova = {}
    for n, w in pesos_podaveis(rede_treinada).items():
        m = mascara[n].to(w.device)  # a máscara pode estar no CPU e a rede na GPU
        vivos = w[m.bool()].abs()
        taxa = taxa_saida if n == saida else taxa_oculta
        k = int(round(taxa * vivos.numel()))
        if k == 0:
            nova[n] = m.clone()
            continue
        limiar = torch.kthvalue(vivos.flatten().cpu(), k).values.item()
        nova[n] = ((w.abs() > limiar) & m.bool()).float()
    return nova


def mascara_aleatoria(mascara_ref, semente):
    # Controle: mesmo número de pesos por camada que a referência, posições sorteadas.
    g = torch.Generator().manual_seed(10_000 + semente)
    nova = {}
    for n, m in mascara_ref.items():
        k = int(m.sum().item())
        idx = torch.randperm(m.numel(), generator=g)[:k]
        flat = torch.zeros(m.numel())
        flat[idx] = 1
        nova[n] = flat.view_as(m).to(m.device)
    return nova


def mascara_religada(mascara_ref, semente):
    # Controle exploratório "religado": em cada camada, o mesmo número de pesos da referência, sorteados só
    # entre os neurônios que a referência mantém ligados (linhas e colunas com alguma conexão viva). Mantém
    # QUAIS neurônios a poda usa e embaralha AS CONEXÕES entre eles.
    g = torch.Generator().manual_seed(20_000 + semente)
    nova = {}
    for n, m in mascara_ref.items():
        mb = m.bool().cpu()
        k = int(mb.sum().item())
        linhas = mb.any(1).nonzero().flatten()
        colunas = mb.any(0).nonzero().flatten()
        permitidas = (linhas[:, None] * m.shape[1] + colunas[None, :]).flatten()
        idx = permitidas[torch.randperm(len(permitidas), generator=g)[:k]]
        flat = torch.zeros(m.numel())
        flat[idx] = 1
        nova[n] = flat.view_as(m).to(m.device)
    return nova


def fracao_restante(mascara):
    # Pm = ||m||_0 / |theta|, contando pesos (não neurônios).
    vivos = sum(m.sum().item() for m in mascara.values())
    total = sum(m.numel() for m in mascara.values())
    return vivos / total


def salvar_mascara(mascara, caminho):
    torch.save({k: v.bool().cpu() for k, v in mascara.items()}, caminho)


def carregar_mascara(caminho, dispositivo="cpu"):
    m = torch.load(caminho, map_location=dispositivo, weights_only=True)
    return {k: v.float().to(dispositivo) for k, v in m.items()}
