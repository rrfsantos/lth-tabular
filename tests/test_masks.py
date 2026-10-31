import copy

import torch

from lth.masks import (aplicar_mascara, fracao_restante, mascara_aleatoria, mascara_cheia,
                       podar_por_magnitude, pesos_podaveis)
from lth.models import nova_rede


def test_mascara_mantem_zeros_depois_de_um_passo():
    rede = nova_rede(10, (32, 16), 2, semente=0)
    mascara = podar_por_magnitude(rede, mascara_cheia(rede))
    aplicar_mascara(rede, mascara)
    opt = torch.optim.Adam(rede.parameters(), lr=0.01)
    perda = rede(torch.randn(64, 10)).sum()
    perda.backward()
    opt.step()
    aplicar_mascara(rede, mascara)
    for n, w in pesos_podaveis(rede).items():
        assert torch.all(w[mascara[n] == 0] == 0)


def test_taxa_de_poda_por_camada():
    rede = nova_rede(10, (32, 16), 2, semente=0)
    mascara = podar_por_magnitude(rede, mascara_cheia(rede), taxa_oculta=0.2, taxa_saida=0.1)
    pesos = pesos_podaveis(rede)
    nomes = list(pesos)
    for n in nomes[:-1]:
        assert abs(mascara[n].mean().item() - 0.8) < 0.01
    assert abs(mascara[nomes[-1]].mean().item() - 0.9) < 0.04


def test_reset_devolve_theta0():
    rede = nova_rede(10, (32, 16), 2, semente=0)
    theta0 = copy.deepcopy(rede.state_dict())
    with torch.no_grad():
        for p in rede.parameters():
            p.add_(1.0)
    rede.load_state_dict(theta0)
    for k, v in rede.state_dict().items():
        assert torch.equal(v, theta0[k])


def test_mascara_aleatoria_mesma_densidade():
    rede = nova_rede(10, (32, 16), 2, semente=0)
    mascara = podar_por_magnitude(rede, mascara_cheia(rede))
    aleatoria = mascara_aleatoria(mascara, semente=1)
    for n in mascara:
        assert mascara[n].sum() == aleatoria[n].sum()
    assert abs(fracao_restante(mascara) - fracao_restante(aleatoria)) < 1e-9


def test_pm_depois_de_15_rodadas():
    rede = nova_rede(20, (64, 32), 2, semente=0)
    mascara = mascara_cheia(rede)
    for _ in range(15):
        mascara = podar_por_magnitude(rede, mascara)
    assert 0.02 < fracao_restante(mascara) < 0.06
