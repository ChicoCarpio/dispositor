"""Medición cercana al producto: con las líneas reales de cada página del banco (las del PDF o las de Versus, en borrador.json), ¿cuánto acierta
Dispositor al (1) agrupar las líneas en bloques, (2) darles clase y (3) ordenarlas para leer? El orden se mide con el mismo corte X-Y sobre las líneas
(línea base) y sobre los bloques del modelo, para que la comparación sea limpia.
Uso: py evaluar_lineas.py entrenamientos/zonas/ultimo.pt"""
import json, sys
from collections import Counter
from pathlib import Path
from statistics import median
import cv2, numpy as np, torch
from datos import LADO, preparar
from evaluar import decodificar, BANCO
from modelo_dispositor import Dispositor, CLASES


def xycut(items, hs=None):
    """items: [(id, caja)] -> ids en orden de lectura (corte recursivo; el hueco mayor, horizontal o vertical, parte el grupo)."""
    if len(items) <= 1:
        return [i for i, _ in items]
    hs = hs or median([c[3] - c[1] for _, c in items]) or 1
    def mejor(eje):
        a, b = (1, 3) if eje == 'y' else (0, 2)
        s = sorted(items, key=lambda it: it[1][a])
        fin, hueco, corte = s[0][1][b], 0, None
        for k in range(1, len(s)):
            g = s[k][1][a] - fin
            if g > hueco:
                hueco, corte = g, k
            fin = max(fin, s[k][1][b])
        return hueco, corte, s
    hy, cy, sy = mejor('y'); hx, cx, sx = mejor('x')
    if max(hy, hx) < 0.3 * hs:
        return [i for i, _ in sorted(items, key=lambda it: (round(it[1][1] / hs), it[1][0]))]
    if hy >= 0.3 * hs and (hy >= 3.0 * hx or hx < 0.3 * hs):      # un hueco vertical solo gana si es mucho mayor que el canal entre columnas
        return xycut(sy[:cy], hs) + xycut(sy[cy:], hs)
    return xycut(sx[:cx], hs) + xycut(sx[cx:], hs)


def centro(l):
    return (l[0] + l[2]) / 2, (l[1] + l[3]) / 2


def dentro(p, c):
    return c[0] <= p[0] <= c[2] and c[1] <= p[1] <= c[3]


def area(c):
    return (c[2] - c[0]) * (c[3] - c[1])


def concordancia(pos, verdad):
    """verdad: lista de ids en el orden correcto; pos: id -> posición predicha. Fracción de pares en el mismo orden."""
    n = len(verdad); bien = total = 0
    for a in range(n):
        for b in range(a + 1, n):
            total += 1; bien += pos[verdad[a]] < pos[verdad[b]]
    return bien, total


def pares(cont):
    return sum(v * (v - 1) // 2 for v in cont.values())


@torch.no_grad()
def evaluar(modelo, dev):
    modelo.eval()
    tp = pp = gp = 0
    ord_base = [0, 0]; ord_disp = [0, 0]; ord_oraculo = [0, 0]
    cls_ok = Counter(); cls_n = Counter()
    for ruta in sorted(BANCO.glob('*.anotacion.json')):
        a = json.loads(ruta.read_text(encoding='utf-8')); pid = a['id']
        borr = json.loads((BANCO / f'{pid}.borrador.json').read_text(encoding='utf-8'))
        lineas = borr.get('lineas_pagina') or []
        if len(lineas) < 3:
            continue
        real = [(b['clase'], b['caja']) for b in a['bloques']]
        im = cv2.imread(str(BANCO / f'{pid}.png'), cv2.IMREAD_GRAYSCALE)
        l, _ = preparar(im, real, np.random.default_rng(0), entrenar=False)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = torch.sigmoid(modelo(l[None].to(dev).float() / 255).float())[0].cpu().numpy()
        pred = [b for b in decodificar(p, LADO / max(im.shape)) if b[0] != 'encabezado_pie']
        cont_g = [b['caja'] for b in a['bloques'] if b['clase'] in ('imagen', 'tabla')]
        cuerpo = [b for b in a['bloques'] if b['orden'] > 0]
        gt = {}                                                  # línea -> bloque verdad (cuerpo, fuera de imágenes y tablas)
        for i, ln in enumerate(lineas):
            c = centro(ln)
            if any(dentro(c, cc) for cc in cont_g):
                continue
            cand = sorted([b for b in cuerpo if dentro(c, b['caja'])], key=lambda b: area(b['caja']))
            if cand:
                gt[i] = cand[0]
        if len(gt) < 3:
            continue
        # asignación predicha
        asig = {}
        for i in gt:
            c = centro(lineas[i])
            cand = sorted([k for k, b in enumerate(pred) if dentro(c, b[1])], key=lambda k: area(pred[k][1]))
            asig[i] = cand[0] if cand else -1 - i
        cont = Counter((asig[i], gt[i]['id']) for i in gt)
        tp += pares(cont); pp += pares(Counter(asig.values())); gp += pares(Counter(gt[i]['id'] for i in gt))
        for i in gt:
            cn = gt[i]['clase']; cls_n[cn] += 1
            k = asig[i]
            cls_ok[cn] += (k >= 0 and pred[k][0] == cn)
        # orden
        idx = sorted(gt, key=lambda i: (gt[i]['orden'], lineas[i][1], lineas[i][0]))
        base = xycut([(i, lineas[i]) for i in gt]); pos_b = {i: k for k, i in enumerate(base)}
        bb = concordancia(pos_b, idx); ord_base[0] += bb[0]; ord_base[1] += bb[1]
        # Dispositor: bloques predichos como unidades; las líneas sin bloque van solas
        unidades = {}
        for i in gt:
            unidades.setdefault(asig[i], []).append(i)
        cajas = []
        for u, ls in unidades.items():
            c = list(lineas[ls[0]])
            for i in ls[1:]:
                c = [min(c[0], lineas[i][0]), min(c[1], lineas[i][1]), max(c[2], lineas[i][2]), max(c[3], lineas[i][3])]
            cajas.append((u, c))
        pos_d = {}
        for k, u in enumerate(xycut(cajas)):
            for j, i in enumerate(sorted(unidades[u], key=lambda i: (lineas[i][1], lineas[i][0]))):
                pos_d[i] = (k, j)
        key = {i: pos_d[i][0] * 10000 + pos_d[i][1] for i in gt}
        bd = concordancia(key, idx); ord_disp[0] += bd[0]; ord_disp[1] += bd[1]
        # oráculo: los bloques verdad con el mismo corte X-Y
        u2 = {}
        for i in gt:
            u2.setdefault(gt[i]['id'], []).append(i)
        c2 = []
        for u, ls in u2.items():
            c = list(lineas[ls[0]])
            for i in ls[1:]:
                c = [min(c[0], lineas[i][0]), min(c[1], lineas[i][1]), max(c[2], lineas[i][2]), max(c[3], lineas[i][3])]
            c2.append((u, c))
        pos_o = {}
        for k, u in enumerate(xycut(c2)):
            for j, i in enumerate(sorted(u2[u], key=lambda i: (lineas[i][1], lineas[i][0]))):
                pos_o[i] = k * 10000 + j
        bo = concordancia(pos_o, idx); ord_oraculo[0] += bo[0]; ord_oraculo[1] += bo[1]
    modelo.train()
    prec, rec = tp / max(1, pp), tp / max(1, gp)
    return {'agrupar_F1': 2 * prec * rec / max(1e-9, prec + rec), 'agrupar_prec': prec, 'agrupar_rec': rec,
            'orden_base_lineas': ord_base[0] / ord_base[1], 'orden_dispositor': ord_disp[0] / ord_disp[1], 'orden_oraculo_bloques_reales': ord_oraculo[0] / ord_oraculo[1],
            'clase_por_linea': {c: round(cls_ok[c] / cls_n[c], 2) for c in cls_n}}


if __name__ == '__main__':
    ck = torch.load(sys.argv[1], map_location='cuda', weights_only=False)
    m = Dispositor().cuda(); m.load_state_dict(ck['modelo'])
    for k, v in evaluar(m, 'cuda').items():
        print(k, v if isinstance(v, dict) else round(v, 3))
