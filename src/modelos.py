"""As três arquiteturas: autoencoder denso, convolucional e convolucional com skips.

Todas recebem um tensor (lote, 1, altura, largura) em [0, 1] e devolvem os logits, do mesmo
tamanho; `restaurada` os leva para [0, 1].
"""
from math import isqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


def restaurada(logits, perda):
    """Saída final em [0, 1]: Sigmoid, ou corte simples se a rede tem saída linear."""
    return logits.clamp(0, 1) if perda == "mse_linear" else torch.sigmoid(logits)


class AEDenso(nn.Module):
    """patch² -> h -> gargalo -> h -> patch², com h na média geométrica dos vizinhos.

    Imagens inteiras são cortadas em patches lado a lado, restauradas e remontadas.
    """

    def __init__(self, patch, gargalo):
        super().__init__()
        self.patch = patch
        n = patch * patch
        h = isqrt(n * gargalo)
        self.rede = nn.Sequential(
            nn.Linear(n, h), nn.ReLU(), nn.Linear(h, gargalo), nn.ReLU(),
            nn.Linear(gargalo, h), nn.ReLU(), nn.Linear(h, n),
        )

    def forward(self, x):
        p = self.patch
        a, l = x.shape[-2:]
        x = F.pad(x, (0, -l % p, 0, -a % p), mode="reflect")
        A, L = x.shape[-2] // p, x.shape[-1] // p
        blocos = x.reshape(-1, A, p, L, p).transpose(2, 3).reshape(-1, p * p)
        y = self.rede(blocos).reshape(-1, A, L, p, p).transpose(2, 3).reshape(-1, 1, A * p, L * p)
        return y[..., :a, :l]


class AEConv(nn.Module):
    """Totalmente convolucional. Com skips=True, vira a variante no estilo U-Net."""

    def __init__(self, largura, niveis, skips=False):
        super().__init__()
        self.niveis, self.skips = niveis, skips
        c = [largura * 2**k for k in range(niveis + 1)]
        self.entrada = nn.Sequential(nn.Conv2d(1, c[0], 3, padding=1), nn.ReLU())
        self.desce = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c[k], c[k + 1], 3, stride=2, padding=1), nn.ReLU(),
                          nn.Conv2d(c[k + 1], c[k + 1], 3, padding=1), nn.ReLU())
            for k in range(niveis))
        # kernel 4 com stride 2: divisível pelo stride, para reduzir os artefatos em xadrez
        self.sobe = nn.ModuleList(
            nn.Sequential(nn.ConvTranspose2d(c[k + 1], c[k], 4, stride=2, padding=1), nn.ReLU())
            for k in reversed(range(niveis)))
        self.junta = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c[k] * (2 if skips else 1), c[k], 3, padding=1), nn.ReLU())
            for k in reversed(range(niveis)))
        self.saida = nn.Conv2d(c[0], 1, 3, padding=1)

    def forward(self, x):
        a, l = x.shape[-2:]
        m = 2**self.niveis
        x = self.entrada(F.pad(x, (0, -l % m, 0, -a % m), mode="reflect"))
        mapas = []
        for desce in self.desce:
            mapas.append(x)
            x = desce(x)
        for sobe, junta, mapa in zip(self.sobe, self.junta, reversed(mapas)):
            x = sobe(x)
            x = junta(torch.cat([x, mapa], 1) if self.skips else x)
        return self.saida(x)[..., :a, :l]


def criar_modelo(cfg):
    if cfg["modelo"] == "denso":
        return AEDenso(cfg["patch"], cfg["gargalo"])
    return AEConv(cfg["largura"], cfg["niveis"], skips=cfg["modelo"] == "skip")


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def campo_receptivo(modelo, lado=256):
    """Lado da região da entrada que influencia o pixel central da saída (medido pelo gradiente)."""
    x = torch.rand(1, 1, lado, lado, requires_grad=True)
    pesos = {k: v.clone() for k, v in modelo.state_dict().items()}
    with torch.no_grad():
        for p in modelo.parameters():  # pesos positivos: nenhum caminho se anula nem morre na ReLU
            p.fill_(1 / p[0].numel())
    modelo(x)[0, 0, lado // 2, lado // 2].backward()
    modelo.load_state_dict(pesos)
    modelo.zero_grad()
    linhas = x.grad[0, 0].abs().sum(1).nonzero()
    return int(linhas.max() - linhas.min() + 1)
