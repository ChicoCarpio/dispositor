"""Clasificador de la clase de cada bloque (título, párrafo, lista, pie de foto) a partir de rasgos del bloque (texto de sus líneas, geometría, la zona del modelo).
Complementa a las zonas de Dispositor: corrige lo que el modelo marca como párrafo siendo lista o pie de foto, y títulos sueltos."""
import re
import numpy as np
from separador import MARCA, PIE, FIN, NUM_FIN
CLS = ['parrafo', 'titulo', 'lista', 'pie_de_foto']
ZON = ['titulo', 'parrafo', 'lista', 'tabla', 'imagen', 'pie_de_foto', 'sin']


def vecindad_figura(x0, y0, x1, y1, figs, hm):
    """Un pie de foto está pegado a una figura o tabla: (debajo, encima, cercanía 0..1) respecto de la zona de imagen o tabla más cercana que comparte columna."""
    debajo = encima = 0.0; cerca = 0.0
    for fx0, fy0, fx1, fy1 in figs:
        if min(x1, fx1) - max(x0, fx0) < 0.3 * min(x1 - x0, fx1 - fx0): continue
        d_baj, d_enc = y0 - fy1, fy0 - y1
        for d, tipo in ((d_baj, 0), (d_enc, 1)):
            if -0.5 * hm <= d <= 4.0 * hm:
                c = 1.0 - max(d, 0.0) / (4.0 * hm)
                if c > cerca: cerca = c
                if tipo == 0: debajo = 1.0
                else: encima = 1.0
    return [debajo, encima, cerca]


def contexto_bloque(x0, y0, x1, y1, otras, hm, alto=1.0):
    """Espacio en blanco hasta el bloque más cercano que comparte columna, arriba y abajo (en alturas de línea, tope 6), y si hay alguno. Un título tiene más aire alrededor que un párrafo."""
    arriba = abajo = 6.0 * hm; hay_a = hay_b = 0.0; ra = rb = 1.0; na = nb = 0.0
    for ox0, oy0, ox1, oy1, oal, onl in otras:
        if min(x1, ox1) - max(x0, ox0) < 0.3 * min(x1 - x0, ox1 - ox0): continue
        if oy1 <= y0 + 0.2 * hm:
            d = max(y0 - oy1, 0.0); hay_a = 1.0
            if d < arriba: arriba = d; ra = min(alto / max(oal, 1e-6), 4.0) / 4.0; na = min(onl, 10) / 10.0
        elif oy0 >= y1 - 0.2 * hm:
            d = max(oy0 - y1, 0.0); hay_b = 1.0
            if d < abajo: abajo = d; rb = min(alto / max(oal, 1e-6), 4.0) / 4.0; nb = min(onl, 10) / 10.0
    return [min(arriba, 6.0 * hm) / (6.0 * hm), min(abajo, 6.0 * hm) / (6.0 * hm), hay_a, hay_b, ra, rb, na, nb]


def _tinta(tinta, ids):
    """Tinta del bloque relativa a la de la página: mediana y máximo de sus líneas entre la mediana de toda la página (negrita = más tinta)."""
    mp = float(np.median(tinta)) or 1e-6; b = [tinta[i] for i in ids]
    return [min(float(np.median(b)) / mp, 3.0), min(max(b) / mp, 3.0)]


def rasgos_bloque(cajas, textos, ids, clase_zona, hm, W, H, figs=None, otras=None, tinta=None):
    """ids: líneas del bloque (índices) en orden de lectura. cajas: de las líneas. textos: dict. Devuelve una lista de 30 rasgos."""
    ids = sorted(ids, key=lambda i: (cajas[i][1], cajas[i][0]))
    ts = [(textos.get(i) or '').strip() for i in ids]
    x0 = min(cajas[i][0] for i in ids); y0 = min(cajas[i][1] for i in ids); x1 = max(cajas[i][2] for i in ids); y1 = max(cajas[i][3] for i in ids)
    t0 = ts[0]; tl = ts[-1]; todo = ' '.join(ts)
    alto = float(np.mean([cajas[i][3] - cajas[i][1] for i in ids]))
    letras = [c for c in todo if c.isalpha()]
    zc = [1.0 if clase_zona == c else 0.0 for c in ZON]
    return [
        len(ids) / 10.0, min(len(todo), 400) / 400.0, (x1 - x0) / W, (y1 - y0) / H, x0 / W, y0 / H, (W - x1) / W, alto / hm,
        float(bool(MARCA.match(t0))), float(bool(PIE.match(t0))), float(t0[:1].isupper()), float(bool(FIN.search(tl))), float(bool(NUM_FIN.search(tl))),
        sum(1 for t in ts if NUM_FIN.search(t)) / len(ts), sum(1 for c in letras if c.isupper()) / max(len(letras), 1), sum(1 for c in todo if c.isdigit()) / max(len(todo), 1),
        float(abs(((x0 + x1) / 2) - W / 2) < 0.04 * W), float(len(ids) == 1), min(len(t0), 100) / 100.0, float(t0.endswith(':')),
        float(sum(1 for i in ids if cajas[i][0] - x0 > 0.8 * hm) / len(ids)), *zc, float(any(t.startswith('(') for t in ts[:1])), float(bool(re.match(r'^\s*\d+(\.\d+)*\.?\s+\S', t0))), *(vecindad_figura(x0, y0, x1, y1, figs, hm) if figs is not None else []), *(contexto_bloque(x0, y0, x1, y1, otras, hm, alto) if otras is not None else []), *(_tinta(tinta, ids) if tinta is not None else [])]
