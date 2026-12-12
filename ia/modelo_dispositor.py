"""Dispositor (modelo de zonas): U-Net pequeña, desde cero, de la familia Versus. Entra una página en gris (1 x H x W, 0..1) y sale un mapa de
probabilidad por clase de bloque (7 canales, multietiqueta) a la MITAD de la resolución. Totalmente convolucional."""
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASES = ['titulo', 'parrafo', 'lista', 'tabla', 'imagen', 'pie_de_foto', 'encabezado_pie']


def bloque(i, o, n=2, dilatacion=1):
    capas = []
    for k in range(n):
        capas += [nn.Conv2d(i if k == 0 else o, o, 3, padding=dilatacion, dilation=dilatacion, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
    return nn.Sequential(*capas)


class Dispositor(nn.Module):
    def __init__(self, c=(24, 48, 64, 96, 128), clases=len(CLASES)):
        super().__init__()
        self.entrada = nn.Sequential(nn.Conv2d(1, c[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True))   # 1/2
        self.e1 = bloque(c[0], c[0], 1)
        self.e2 = bloque(c[0], c[1])                          # 1/4
        self.e3 = bloque(c[1], c[2])                          # 1/8
        self.e4 = bloque(c[2], c[3])                          # 1/16
        self.e5 = nn.Sequential(bloque(c[3], c[4], 1), bloque(c[4], c[4], 1, 2), bloque(c[4], c[4], 1, 4), bloque(c[4], c[4], 1, 8))   # 1/32, campo grande
        self.d4 = bloque(c[4] + c[3], c[3], 1)
        self.d3 = bloque(c[3] + c[2], c[2], 1)
        self.d2 = bloque(c[2] + c[1], c[1], 1)
        self.d1 = bloque(c[1] + c[0], c[0], 1)
        self.salida = nn.Conv2d(c[0], clases, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), value=1.0)
        a0 = self.e1(self.entrada(x))
        a1 = self.e2(F.max_pool2d(a0, 2))
        a2 = self.e3(F.max_pool2d(a1, 2))
        a3 = self.e4(F.max_pool2d(a2, 2))
        a4 = self.e5(F.max_pool2d(a3, 2))
        s = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        d = self.d4(torch.cat([s(a4, a3), a3], 1))
        d = self.d3(torch.cat([s(d, a2), a2], 1))
        d = self.d2(torch.cat([s(d, a1), a1], 1))
        d = self.d1(torch.cat([s(d, a0), a0], 1))
        return self.salida(d)[:, :, :(h + 1) // 2, :(w + 1) // 2]


def parametros(m):
    return sum(p.numel() for p in m.parameters())
