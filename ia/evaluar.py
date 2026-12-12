"""Mide Dispositor sobre el banco real (páginas anotadas a mano, nunca usadas para entrenar): F1 de bloques por clase con IoU >= 0,5 y misma clase."""
from rutas import DATOS
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from datos import LADO, ENCOGER, preparar
from modelo_dispositor import CLASES

BANCO = Path(str(DATOS / 'banco/paginas'))


def decodificar(prob, f, umbral=0.5, area_min=6):
    """prob [7,h,w] (mitad de resolución del lienzo) -> [(clase, caja en px de la página original, puntaje)]"""
    res = []
    for c in range(prob.shape[0]):
        m = (prob[c] > umbral).astype(np.uint8)
        n, et, est, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for k in range(1, n):
            x, y, w, h, area = est[k]
            if area < area_min:
                continue
            sc = float(prob[c][et == k].mean())
            caja = np.array([x - 1, y - 1, x + w + 1, y + h + 1], np.float32) * 2 / f      # +1 px de resolución de salida: se deshace el encogido
            res.append((CLASES[c], caja.tolist(), sc))
    return res


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def emparejar(pred, real, umbral=0.5):
    """(tp, fp, fn) por clase; emparejamiento voraz por IoU."""
    out = {c: [0, 0, 0] for c in CLASES}
    for c in CLASES:
        p = sorted([x for x in pred if x[0] == c], key=lambda x: -x[2])
        r = [x for x in real if x[0] == c]
        usados = set()
        for _, caja, _ in p:
            mejor, mi = 0, -1
            for j, (_, cr) in enumerate(r):
                if j in usados:
                    continue
                v = iou(caja, cr)
                if v > mejor:
                    mejor, mi = v, j
            if mejor >= umbral:
                usados.add(mi); out[c][0] += 1
            else:
                out[c][1] += 1
        out[c][2] += len(r) - len(usados)
    return out


@torch.no_grad()
def evaluar_real(modelo, dispositivo, ids=None, imprimir=False, banco=None):
    BANCO_ = Path(banco) if banco else BANCO
    modelo.eval()
    total = {c: [0, 0, 0] for c in CLASES}
    por_grupo = {}
    for ruta in sorted(BANCO_.glob('*.anotacion.json')):
        a = json.loads(ruta.read_text(encoding='utf-8'))
        if ids and a['id'] not in ids:
            continue
        imagen = cv2.imread(str(BANCO_ / f"{a['id']}.png"), cv2.IMREAD_GRAYSCALE)
        h, w = imagen.shape
        f = LADO / max(h, w)
        real = [(b['clase'], b['caja']) for b in a['bloques']]
        lienzo, _ = preparar(imagen, real, np.random.default_rng(0), entrenar=False)
        x = lienzo[None].to(dispositivo).float() / 255
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = torch.sigmoid(modelo(x).float())[0].cpu().numpy()
        pred = decodificar(p, f)
        r = emparejar(pred, real)
        g = por_grupo.setdefault(a['id'][0], {c: [0, 0, 0] for c in CLASES})
        for c in CLASES:
            for k in range(3):
                total[c][k] += r[c][k]; g[c][k] += r[c][k]
    modelo.train()
    f1 = lambda t: 2 * t[0] / max(1, 2 * t[0] + t[1] + t[2])
    suma = lambda d: [sum(d[c][k] for c in CLASES) for k in range(3)]
    res = {'global': f1(suma(total)), **{c: f1(total[c]) for c in CLASES}, **{f'grupo_{g}': f1(suma(v)) for g, v in por_grupo.items()}}
    return res


if __name__ == '__main__':
    from modelo_dispositor import Dispositor
    ck = torch.load(sys.argv[1], map_location='cuda', weights_only=False)
    m = Dispositor().cuda(); m.load_state_dict(ck['modelo'])
    for k, v in evaluar_real(m, 'cuda', banco=sys.argv[2] if len(sys.argv) > 2 else None).items():
        print(f'{k:16s} {v:.3f}')
