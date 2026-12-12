"""Separador de párrafos aprendido: para cada par de líneas seguidas de una columna decide si la segunda abre un bloque nuevo. Rasgos de geometría (relativos a la altura
de línea y a la columna) y del texto que lee Librarius. Sustituye a las reglas a mano de hibrido.py cuando se demuestra mejor."""
import re
from statistics import median
import numpy as np
from hibrido import fundir
from evaluar_lineas import centro, dentro, area

MARCA = re.compile(r'^\s*(?:[•·▪‣○●■◦*–—-]\s|\(?\d{1,3}[.)]\s|\(?[a-zA-Z][.)]\s|\(?[ivxIVX]{1,5}[.)]\s)')
PIE = re.compile(r'^\s*(?:fig(?:ura|ure|\.)?|tabla|table(?:au|lle)?|tabela|tabelle|cuadro|quadro|gr[aá]fico|abb(?:ildung|\.)?|chart)\b[\s.:]*\d', re.I)
FIN = re.compile(r'[.!?:;»”"\')\]]\s*$')
NUM_FIN = re.compile(r'\d+(?:\s*[-–,]\s*\d+)*\s*$')
CLASES = ['titulo', 'parrafo', 'lista', 'tabla', 'imagen', 'pie_de_foto', 'sin']


def pilas(cajas, ids, hm):
    """Apila las líneas `ids` por columna (cada una se une con la de abajo más cercana). Devuelve listas de índices de arriba hacia abajo."""
    ids = sorted(ids, key=lambda i: (cajas[i][1], cajas[i][0]))
    padre = {i: i for i in ids}
    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]; i = padre[i]
        return i
    for a in ids:
        A = cajas[a]; ha = A[3] - A[1]; mejor = dmin = None
        for b in ids:
            B = cajas[b]
            if b == a or B[1] < A[3] - 0.5 * ha: continue
            hb = B[3] - B[1]; ov = min(A[2], B[2]) - max(A[0], B[0])
            if ov < 0.4 * min(A[2] - A[0], B[2] - B[0]) and abs(A[0] - B[0]) >= 2.5 * hm: continue
            if not 0.5 <= hb / max(ha, 1e-6) <= 2.0: continue
            d = B[1] - A[3]
            if d > 1.7 * ha: continue
            if dmin is None or d < dmin: mejor, dmin = b, d
        if mejor is not None: padre[raiz(mejor)] = raiz(a)
    out = {}
    for i in ids: out.setdefault(raiz(i), []).append(i)
    return [sorted(v, key=lambda i: cajas[i][1]) for v in out.values()]


def rasgos_pila(cajas, textos, ls, clase_zona, hm, etq=None):
    """Matriz de rasgos de los pares (ls[k-1], ls[k]) de una pila: una fila por par."""
    izq = min(cajas[i][0] for i in ls); der = max(cajas[i][2] for i in ls)
    ancho = max(der - izq, 1.0)
    just = sum(1 for i in ls if cajas[i][2] >= der - 1.2 * hm) / len(ls)
    huecos = [cajas[ls[k + 1]][1] - cajas[ls[k]][3] for k in range(len(ls) - 1)]
    tip = median(huecos) if huecos else 0.0
    zc = [1.0 if clase_zona == c else 0.0 for c in CLASES]
    E = etq or set(); frac_etq = sum(1 for i in ls if i in E) / len(ls)
    pie_en = [bool(PIE.match((textos.get(i) or '').strip())) for i in ls]
    filas = []
    for k in range(1, len(ls)):
        kp = next((q for q in range(k - 1, -1, -1) if pie_en[q]), None)
        p, l = cajas[ls[k - 1]], cajas[ls[k]]; tp, tl = (textos.get(ls[k - 1]) or '').strip(), (textos.get(ls[k]) or '').strip()
        hp, hl = max(p[3] - p[1], 1.0), max(l[3] - l[1], 1.0)
        filas.append([
            (l[0] - izq) / hm, (p[0] - izq) / hm, (der - p[2]) / hm, (der - l[2]) / hm,
            (l[1] - p[3]) / hl, ((l[1] - p[3]) - tip) / hl, hl / hp, just, (p[2] - p[0]) / ancho, (l[2] - l[0]) / ancho,
            float(bool(FIN.search(tp))), float(tp.endswith('-')), float(tl[:1].isupper()), float(tl[:1].isdigit()), float(bool(MARCA.match(tl))), float(bool(PIE.match(tl))),
            float(bool(NUM_FIN.search(tp))), min(len(tp), 120) / 120.0, min(len(tl), 120) / 120.0, k / len(ls), len(ls) / 40.0, *zc, float(ls[k] in E), frac_etq, 0.0 if kp is None else 1.0 / (k - kp)])
    return np.array(filas, np.float32)
