# MLP do projeto: camadas ocultas com ReLU, inicialização Glorot gaussiana (como no artigo).

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, entradas, ocultas=(512, 256, 128), saidas=2):
        super().__init__()
        dims = [entradas, *ocultas]
        camadas = []
        for a, b in zip(dims[:-1], dims[1:]):
            camadas += [nn.Linear(a, b), nn.ReLU()]
        camadas.append(nn.Linear(dims[-1], saidas))
        self.rede = nn.Sequential(*camadas)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.rede(x)


def nova_rede(entradas, ocultas=(512, 256, 128), saidas=2, semente=0):
    torch.manual_seed(semente)
    return MLP(entradas, ocultas, saidas)
