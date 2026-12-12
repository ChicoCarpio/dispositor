"""Muestras de entrenamiento de Dispositor: páginas sintéticas (png + json del generador) puestas en un lienzo cuadrado, con degradaciones de
escáner (las de Versus) y una inclinación pequeña. Objetivo: un mapa por clase a la mitad de resolución, con cada caja ENCOGIDA 2 px (a resolución
del lienzo) por lado, para que dos bloques vecinos queden separados por un hueco."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, __import__('os').environ.get('VERSUS_CODIGO', '../versus'))   # paginas.py: degradaciones de escáner de Versus
from paginas import degradar_pagina, polaridad_mixta, girar  # noqa: E402
from modelo_dispositor import CLASES  # noqa: E402

LADO = 768
ENCOGER = 2


def mascaras(cajas_clases, forma, poligonos=None):
    """cajas_clases: lista de (clase_idx, poligono 4x2 en px del lienzo). Devuelve uint8 [clases, H/2, W/2]."""
    h, w = forma
    m = np.zeros((len(CLASES), h, w), np.uint8)
    for c, pol in cajas_clases:
        cv2.fillPoly(m[c], [np.round(pol / 2).astype(np.int32)], 1)
    return m


def encoger(caja, n):
    x0, y0, x1, y1 = caja
    if x1 - x0 > 2 * n + 2:
        x0, x1 = x0 + n, x1 - n
    if y1 - y0 > 2 * n + 2:
        y0, y1 = y0 + n, y1 - n
    return x0, y0, x1, y1


def poligono(c):
    x0, y0, x1, y1 = c
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


class Sintetico(Dataset):
    def __init__(self, carpetas, entrenar=True, n=None):
        self.ids = []
        for c in carpetas:
            self.ids += sorted(Path(c).glob('*.json'))
        if n:
            self.ids = self.ids[:n]
        self.entrenar = entrenar

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        rng = np.random.default_rng() if self.entrenar else np.random.default_rng(i)
        ruta = self.ids[i]
        meta = json.loads(ruta.read_text(encoding='utf-8'))
        imagen = cv2.imread(str(ruta.with_suffix('.png')), cv2.IMREAD_GRAYSCALE)
        return preparar(imagen, [(b['clase'], b['caja']) for b in meta['bloques']], rng, self.entrenar)


def preparar(imagen, bloques, rng, entrenar=True):
    """imagen gris + [(clase, caja en px de la imagen)] -> (lienzo uint8 LADO x LADO, objetivo uint8 [7, LADO/2, LADO/2])"""
    h, w = imagen.shape
    largo = LADO if (not entrenar or rng.random() < 0.7) else rng.uniform(0.8, 1.0) * LADO
    f = largo / max(h, w)
    imagen = cv2.resize(imagen, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    cajas = [(CLASES.index(c), np.array(caja, np.float32) * f) for c, caja in bloques]
    h, w = imagen.shape
    cuerpo = np.array([c[1] for c in cajas]) if cajas else np.zeros((0, 4), np.float32)
    pols = [poligono(encoger(c[1], ENCOGER)) for c in cajas]
    pols = np.stack(pols) if pols else np.zeros((0, 4, 2), np.float32)
    if entrenar and rng.random() < 0.25 and len(cuerpo):
        imagen = polaridad_mixta(imagen, cuerpo[:, :4], rng) if rng.random() < 0.3 else imagen
    papel = int(np.percentile(imagen, 70))
    relleno = papel if rng.random() < 0.7 else int(rng.integers(0, 90) if rng.random() < 0.6 else rng.integers(200, 256))
    if entrenar:
        ang = rng.normal(0, 1.2) if rng.random() < 0.7 else rng.uniform(-6, 6)
        if abs(ang) > 0.15 and len(pols):
            imagen, pols = girar(imagen, pols, ang, relleno)
            h, w = imagen.shape
    lienzo = np.full((LADO, LADO), relleno, np.uint8)
    ox = int(rng.integers(0, max(1, LADO - w + 1))) if entrenar else 0
    oy = int(rng.integers(0, max(1, LADO - h + 1))) if entrenar else 0
    if w > LADO or h > LADO:                                        # tras el giro puede pasarse unos píxeles
        imagen = imagen[:LADO, :LADO]
        h, w = imagen.shape
    lienzo[oy:oy + h, ox:ox + w] = imagen
    pols = pols + np.array([ox, oy], np.float32)
    if entrenar:
        lienzo = degradar_pagina(lienzo, rng)
    obj = mascaras([(c[0], p) for c, p in zip(cajas, pols)], (LADO // 2, LADO // 2))
    obj = obj[:, :LADO // 2, :LADO // 2]
    return torch.from_numpy(lienzo[None]), torch.from_numpy(obj)
