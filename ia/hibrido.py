"""Reglas de geometría para partir en párrafos un conjunto de líneas (solo cajas, sin texto) y mediciones comparadas:
(R) reglas sobre toda la página · (M) bloques del modelo · (H) bloques del modelo y, dentro de cada uno, las reglas."""
import json, sys, re
from collections import Counter
from statistics import median
import cv2, numpy as np, torch
from datos import LADO, preparar
from evaluar import decodificar, BANCO
from evaluar_lineas import centro, dentro, area, pares
from modelo_dispositor import Dispositor


CORTA, SANGR, HUECO = 2.0, 0.8, 0.45
COLGANTE = True        # sangría colgante (índices, referencias): la línea con sangría continúa la anterior, y cada línea al margen abre una entrada
LLENA = 1.5


def mate(t):
    """Texto con aspecto de fórmula: signos de operación, letras griegas, símbolos matemáticos (U+2200–22FF) o '=' '+' '±' '√'."""
    return any(c in '=+±√∑∫∂∇' or 'Ͱ' <= c <= 'Ͽ' or '∀' <= c <= '⋿' for c in (t or ''))


def pegar_formulas(cajas, textos, ids):
    """Grupos de líneas que son partes de una misma fórmula aunque el modelo de zonas las haya puesto en zonas distintas: numerador y denominador, «k =» junto a su fracción, subíndices.
    Devuelve una lista de listas de índices (solo grupos de 2 o más). Pares: casi pegados en la misma fila, o apilados, o con cajas muy solapadas, y con texto de fórmula o muy corto."""
    ids = list(ids); padre = {i: i for i in ids}
    def raiz(i):
        while padre[i] != i: padre[i] = padre[padre[i]]; i = padre[i]
        return i
    corto = lambda i: len((textos.get(i) or '').strip()) <= 3
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]; A, B = cajas[i], cajas[j]
            ha, hb = A[3] - A[1], B[3] - B[1]; hh = max(ha, hb)
            ti, tj = textos.get(i) or '', textos.get(j) or ''
            if not (corto(i) or corto(j) or mate(ti) or mate(tj)): continue
            if etiqueta(ti) or etiqueta(tj): continue
            yo = min(A[3], B[3]) - max(A[1], B[1])
            dx = max(B[0] - A[2], A[0] - B[2])
            ov = min(A[2], B[2]) - max(A[0], B[0]); gv = max(B[1] - A[3], A[1] - B[3])
            solape = max(0.0, ov) * max(0.0, yo)
            ok = (yo >= 0.3 * min(ha, hb) and -0.3 * hh <= dx < 0.6 * hh) or solape >= 0.5 * min((A[2] - A[0]) * ha, (B[2] - B[0]) * hb)
            if not ok and ov >= 0.5 * min(A[2] - A[0], B[2] - B[0]) and -0.3 * min(ha, hb) <= gv < 0.5 * hh and (A[2] - A[0] <= 12 * hh or B[2] - B[0] <= 12 * hh): ok = True
            if ok: padre[raiz(i)] = raiz(j)
    g = {}
    for i in ids: g.setdefault(raiz(i), []).append(i)
    return [v for v in g.values() if len(v) > 1]


NUM_ECUACION = None
def ecuaciones(cajas, textos, ids):
    """Ecuaciones numeradas: el número «(A.4)» a la derecha de una fila de fórmula, y todas las partes de esa fórmula (numerador, denominador, «k =») que cabalgan sobre su fila.
    Devuelve grupos de índices (la fórmula completa con su número) para que `fundir` los junte en un solo bloque. Igual que dispositor.js, ecuaciones."""
    import re
    global NUM_ECUACION
    if NUM_ECUACION is None: NUM_ECUACION = re.compile(r'^\(\s*[A-Za-z]{0,3}\.?\d+(?:[.\-]\d+)*\s*[a-z]?\s*\)$')
    ids = list(ids); grupos = []; usados = set()
    parte = lambda j, hh: (lambda t: (mate(t) or len(t.strip()) <= 3) and not etiqueta(t))(textos.get(j) or '')
    for a in ids:
        if not NUM_ECUACION.match((textos.get(a) or '').strip()): continue
        A = cajas[a]; ha = A[3] - A[1]
        sem = []
        for j in ids:
            if j == a or j in usados: continue
            B = cajas[j]; hb = B[3] - B[1]; hh = max(ha, hb)
            if B[2] > A[0] + 0.3 * ha or B[2] - B[0] > 30 * hh or A[0] - B[2] > 40 * hh: continue
            if min(A[3], B[3]) - max(A[1], B[1]) < 0.3 * min(ha, hb): continue
            if parte(j, hh): sem.append(j)
        if not any(mate(textos.get(j) or '') for j in sem): continue
        g = set(sem); caja = lambda: [min(cajas[j][0] for j in g), min(cajas[j][1] for j in g), max(cajas[j][2] for j in g), max(cajas[j][3] for j in g)]
        hm = sorted(cajas[j][3] - cajas[j][1] for j in sem)[len(sem) // 2]
        crecio = True
        while crecio:
            crecio = False; C = caja()
            for j in ids:
                if j in g or j == a or j in usados: continue
                B = cajas[j]; hb = B[3] - B[1]
                if B[2] - B[0] > 30 * max(hm, hb) or not parte(j, hm): continue
                hx = max(B[0] - C[2], C[0] - B[2]); gv = max(B[1] - C[3], C[1] - B[3])
                if hx < 2.5 * hm and gv < 0.8 * hm:
                    g.add(j); crecio = True
        if (caja()[3] - caja()[1]) > 8 * hm: continue
        g.add(a); usados |= g; grupos.append(sorted(g))
    return grupos



def tabla_falsa(caja, lineas):
    """Una zona «tabla» sin celdas: al menos 6 líneas dentro y menos del 20 % comparte fila con otra línea (bibliografías y listas de referencias que el modelo de zonas toma por tablas).
    Igual que dispositor.js, tablaFalsa."""
    dentro_ = [l for l in lineas if caja[0] <= (l[0] + l[2]) / 2 <= caja[2] and caja[1] <= (l[1] + l[3]) / 2 <= caja[3]]
    if len(dentro_) < 6: return False
    comparten = 0
    for a in range(len(dentro_)):
        A = dentro_[a]; ha = A[3] - A[1]
        for b in range(len(dentro_)):
            if a == b: continue
            B = dentro_[b]; hb = B[3] - B[1]
            if min(A[3], B[3]) - max(A[1], B[1]) >= 0.5 * min(ha, hb) and (B[0] >= A[2] or A[0] >= B[2]): comparten += 1; break
    return comparten < 0.2 * len(dentro_)


def unir_continuaciones(grupos, cajas, textos):
    """Un párrafo que el modelo de zonas (o el separador, con interlineado amplio) partió en varios bloques: el de arriba no termina en puntuación y el de abajo empieza en minúscula,
    en la misma columna y casi pegados. `grupos`: lista de (clase de la zona, ids); solo se unen los de zona «parrafo». Igual que dispositor.js, unirContinuaciones."""
    fin = re.compile(r"[.!?:;»”\"')\]]\s*$")
    grupos = [(cz, list(ids)) for cz, ids in grupos]
    cambio = True
    while cambio:
        cambio = False
        for a in range(len(grupos)):
            for b in range(len(grupos)):
                if a == b or grupos[a][0] != 'parrafo' or grupos[b][0] != 'parrafo': continue
                ia, ib = grupos[a][1][-1], grupos[b][1][0]
                ta, tb = (textos.get(ia) or '').strip(), (textos.get(ib) or '').strip()
                if not ta or not tb: continue
                A, B = cajas[ia], cajas[ib]; h = max(A[3] - A[1], B[3] - B[1])
                gv = B[1] - A[3]; ov = min(A[2], B[2]) - max(A[0], B[0])
                if not (-0.3 * h <= gv < 3.0 * h and ov >= 0.6 * min(A[2] - A[0], B[2] - B[0])): continue
                # sin puntuación al final y minúscula: la frase sigue; si no, solo si la última línea llega al margen derecho y la siguiente no tiene sangría (interlineado doble)
                izq = min(cajas[i][0] for i in grupos[a][1] + grupos[b][1]); der = max(cajas[i][2] for i in grupos[a][1] + grupos[b][1])
                if not ((not fin.search(ta) and tb[0].islower()) or (A[2] >= der - 1.0 * h and B[0] <= izq + 0.5 * h and gv < 2.2 * h)): continue
                if True:
                    grupos[a] = ('parrafo', grupos[a][1] + grupos[b][1]); del grupos[b]; cambio = True; break
            if cambio: break
    return grupos


def glosarios(cajas, textos, ids):
    """Glosarios y listas de definiciones: una columna de siglas (palabra corta con mayúscula, al menos 5 alineadas a la izquierda) y, en la misma fila de cada una, una definición
    cuyo borde izquierdo es siempre el mismo. Solo si TODAS las siglas de la columna tienen definición (así no se tocan tablas ni texto en dos columnas). Devuelve pares
    [sigla, definición] para que `fundir` los junte, aunque el modelo de zonas los haya puesto en zonas distintas. Igual que dispositor.js, glosarios."""
    sigla = re.compile(r"^[A-ZÁÉÍÓÚÑ][\w&./-]{1,9}$")
    ids = list(ids)
    S = [i for i in ids if sigla.match((textos.get(i) or '').strip()) and not etiqueta(textos.get(i))]
    if len(S) < 5: return []
    hm_ = median([cajas[i][3] - cajas[i][1] for i in ids])
    x0 = median([cajas[i][0] for i in S])
    col = [i for i in S if abs(cajas[i][0] - x0) <= 0.5 * hm_]
    if len(col) < 5: return []
    pares_ = []
    for i in col:
        A = cajas[i]; ha = A[3] - A[1]; mejor = None
        for j in ids:
            if j == i or j in col: continue
            B = cajas[j]; hb = B[3] - B[1]
            if min(A[3], B[3]) - max(A[1], B[1]) < 0.5 * min(ha, hb): continue
            g = B[0] - A[2]
            if g < 0 or g >= 8.0 * max(ha, hb): continue
            if mejor is None or g < mejor[0]: mejor = (g, j)
        pares_.append((i, mejor[1] if mejor else None))
    xs = [cajas[j][0] for _, j in pares_ if j is not None]
    if any(j is None for _, j in pares_) or max(xs) - min(xs) > 0.5 * hm_: return []
    return [[i, j] for i, j in pares_]


def etiqueta(t):
    """Texto corto que es un número o una etiqueta (548, 1., (A.16), [3], «Fig. 44», «Tableau 3»): hasta 12 caracteres, al menos un dígito, a lo sumo 8 letras y un espacio."""
    import unicodedata
    t = (t or '').strip()
    if not 1 <= len(t) <= 12 or t.count(' ') > 1: return False
    d = l = 0
    for c in t:
        if unicodedata.category(c) == 'Nd': d += 1
        elif c.isalpha(): l += 1
        elif c not in '.-()[]: ': return False
    return d >= 1 and l <= 8


def etiquetas_en_columna(cajas, textos, ids):
    """Etiquetas que forman una columna: otras dos o más etiquetas (de `ids`) se solapan con ella en horizontal (números de página a la derecha de un índice, por ejemplo)."""
    es = [i for i in ids if etiqueta(textos.get(i))]
    sale = set()
    for i in es:
        n = 0
        for j in es:
            if j == i: continue
            ov = min(cajas[i][2], cajas[j][2]) - max(cajas[i][0], cajas[j][0])
            if ov >= 0.5 * min(cajas[i][2] - cajas[i][0], cajas[j][2] - cajas[j][0]): n += 1
        if n >= 2: sale.add(i)
    return sale


def con_texto_vecino(cajas, textos, i, candidatos):
    """¿La etiqueta `i` tiene encima o debajo una línea de texto de su misma columna (casi pegada y solapada en horizontal)? Entonces es la continuación de otra línea y no una etiqueta de fila."""
    A = cajas[i]; ha = A[3] - A[1]
    for q in candidatos:
        if q == i or etiqueta(textos.get(q)): continue
        B = cajas[q]
        if min(A[2], B[2]) - max(A[0], B[0]) < 0.5 * (A[2] - A[0]): continue
        gv = max(B[1] - A[3], A[1] - B[3])
        if -0.2 * ha <= gv < 1.7 * ha: return True
    return False


def socio_de_etiqueta(cajas, textos, i, candidatos, tope=14.0):
    """La línea vecina de la misma fila a la que se pega la etiqueta `i` (la más cercana, hasta 14 alturas), o None. `candidatos`: índices entre los que buscar."""
    A = cajas[i]; ha = A[3] - A[1]; mejor = None
    if con_texto_vecino(cajas, textos, i, candidatos): return None
    for j in candidatos:
        if j == i or etiqueta(textos.get(j)): continue
        B = cajas[j]; hb = B[3] - B[1]
        if min(A[3], B[3]) - max(A[1], B[1]) < 0.2 * min(ha, hb): continue
        g = B[0] - A[2] if B[0] >= A[2] else A[0] - B[2]
        if g < -0.3 * ha or g >= tope * max(ha, hb): continue
        if mejor is None or g < mejor[0]: mejor = (g, j)
    return None if mejor is None else mejor[1]


def fundir(lineas, ids, fusion=2.0, textos=None, modo_formulas=True, uniones=None, en_col_pagina=None):
    """Junta trozos de una misma fila (fórmulas, exponentes, huecos chicos) en una sola línea. Devuelve (cajas fundidas, mapa índice original -> índice fundido)."""
    cajas = {i: list(lineas[i][:4]) for i in ids}
    miembros = {i: [i] for i in ids}
    for g in (uniones or []):                       # ecuaciones numeradas: se juntan de antemano, con su número
        g = [q for q in g if q in cajas]
        for q in g[1:]:
            cajas[g[0]] = [min(cajas[g[0]][0], cajas[q][0]), min(cajas[g[0]][1], cajas[q][1]), max(cajas[g[0]][2], cajas[q][2]), max(cajas[g[0]][3], cajas[q][3])]
            miembros[g[0]] += miembros.pop(q); del cajas[q]
    cambio = True
    while cambio:
        cambio = False
        for i in list(cajas):
            for j in list(cajas):
                if i == j or i not in cajas or j not in cajas:
                    continue
                A, B = cajas[i], cajas[j]
                ha, hb = A[3] - A[1], B[3] - B[1]
                yo = min(A[3], B[3]) - max(A[1], B[1]); dx = B[0] - A[2]
                solape = max(0.0, min(A[2], B[2]) - max(A[0], B[0])) * max(0.0, yo)
                if (yo >= 0.6 * min(ha, hb) and -0.3 * ha <= dx < fusion * max(ha, hb)) or (yo >= 0.3 * min(ha, hb) and -0.3 * ha <= dx < 0.6 * max(ha, hb) and textos is not None and (mate(''.join((textos.get(o) or '') for o in miembros[i])) or mate(''.join((textos.get(o) or '') for o in miembros[j])))) or solape >= 0.5 * min((A[2] - A[0]) * ha, (B[2] - B[0]) * hb):
                    cajas[i] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                    miembros[i] += miembros.pop(j); del cajas[j]; cambio = True
    # Fórmulas: numerador y denominador, subíndices y exponentes llegan como trozos cortos apilados (menos de 12 alturas de ancho, casi pegados y encima uno del otro): se juntan.
    texto_de = lambda i: ''.join((textos.get(o) or '').strip() for o in miembros[i]) if textos is not None else ''
    corto = lambda i: len(''.join((textos.get(o) or '').strip() for o in miembros[i])) <= 8
    if modo_formulas and textos is not None:
        seguir = True
        while seguir:
            seguir = False
            for i in list(cajas):
                for j in list(cajas):
                    if i == j or i not in cajas or j not in cajas: continue
                    A, B = cajas[i], cajas[j]; ha, hb = A[3] - A[1], B[3] - B[1]; hh = max(ha, hb)
                    if (A[2] - A[0]) > 12 * hh and (B[2] - B[0]) > 12 * hh: continue
                    ambas = corto(i) and corto(j)
                    if not ((corto(i) or corto(j)) and (ambas or mate(texto_de(i)) or mate(texto_de(j)))): continue
                    ov = min(A[2], B[2]) - max(A[0], B[0])
                    gv = B[1] - A[3]
                    if ov >= 0.5 * min(A[2] - A[0], B[2] - B[0]) and -0.3 * min(ha, hb) <= gv < (0.8 if ambas else 0.5) * hh:
                        cajas[i] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]; miembros[i] += miembros.pop(j); del cajas[j]; seguir = True
    # Texto justificado con huecos grandes entre palabras: Versus lo parte en trozos que no se juntan por la distancia. Un hueco entre trozos de una fila
    # que NO se repite alineado en otras filas es un espacio entre palabras, no el canal entre dos columnas: se juntan.
    filas_pares = []
    for i in cajas:
        for j in cajas:
            if i == j: continue
            A, B = cajas[i], cajas[j]
            ha, hb = A[3] - A[1], B[3] - B[1]
            yo = min(A[3], B[3]) - max(A[1], B[1]); dx = B[0] - A[2]
            if yo >= 0.6 * min(ha, hb) and 2.0 * max(ha, hb) <= dx < 8.0 * max(ha, hb):
                if not any(k not in (i, j) and cajas[k][0] >= A[2] - 1e-6 and cajas[k][2] <= B[0] + 1e-6 and min(A[3], B[3], cajas[k][3]) - max(A[1], B[1], cajas[k][1]) > 0 for k in cajas):
                    filas_pares.append((i, j, A[2], B[0], max(ha, hb)))
    huecos = [(a2, b0) for _, _, a2, b0, _ in filas_pares]
    unir = []
    for i, j, a2, b0, h in filas_pares:
        alineados = sum(1 for (x2, y0) in huecos if (x2, y0) != (a2, b0) and min(b0, y0) - max(a2, x2) >= 0.5 * min(b0 - a2, y0 - x2))
        if alineados < 2: unir.append((i, j))
    rep = {i: i for i in cajas}
    def raiz(i):
        while rep[i] != i: i = rep[i]
        return i
    for i, j in unir:
        ri, rj = raiz(i), raiz(j)
        if ri == rj: continue
        A, B = cajas[ri], cajas[rj]
        cajas[ri] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
        miembros[ri] += miembros.pop(rj); del cajas[rj]; rep[rj] = ri
    # Una columna de números o etiquetas pegada a un texto en la misma fila (índices con el número de página a la izquierda, ecuaciones con su «(A.16)» a la derecha)
    # no es otra columna de texto: se junta con el trozo vecino de su fila.
    etq = set()
    if textos is not None:
        en_col = etiquetas_en_columna({i: cajas[i] for i in cajas}, {i: (textos.get(miembros[i][0]) if len(miembros[i]) == 1 else None) for i in cajas}, list(cajas))
        for i in list(cajas):
            if i not in cajas or len(miembros[i]) != 1 or not etiqueta(textos.get(miembros[i][0])): continue
            A = cajas[i]; ha = A[3] - A[1]; mejor = None
            if con_texto_vecino(cajas, {k: (textos.get(miembros[k][0]) if len(miembros[k]) == 1 else 'x') for k in cajas}, i, list(cajas)): continue
            for j in cajas:
                if j == i: continue
                B = cajas[j]; hb = B[3] - B[1]
                if min(A[3], B[3]) - max(A[1], B[1]) < 0.2 * min(ha, hb): continue
                g = B[0] - A[2] if B[0] >= A[2] else A[0] - B[2]
                if g < -0.3 * ha or g >= (80.0 if (i in en_col or i in (en_col_pagina or ())) else 14.0) * max(ha, hb): continue
                if len(miembros[j]) == 1 and etiqueta(textos.get(miembros[j][0])): continue
                if mejor is None or g < mejor[0]: mejor = (g, j)
            if mejor is not None:
                j = mejor[1]; B = cajas[j]
                cajas[j] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])]
                miembros[j] += miembros.pop(i); del cajas[i]; etq.add(j)
    mapa = {o: i for i, ms in miembros.items() for o in ms}
    return cajas, mapa, etq


def partir_geom(lineas, ids, hm):
    """Como partir(), pero primero funde los trozos de una fila; devuelve grupos de índices ORIGINALES."""
    if not ids:
        return []
    cajas, mapa, _ = fundir(lineas, ids)
    idx = sorted(cajas)
    lista = [cajas[i] for i in idx]
    pos = {i: k for k, i in enumerate(idx)}
    grupos = partir(lista, list(range(len(lista))), hm)
    gi = {}
    for g, ls in enumerate(grupos):
        for k in ls:
            gi[idx[k]] = g
    salida = [[] for _ in grupos]
    for o in ids:
        salida[gi[mapa[o]]].append(o)
    return [g for g in salida if g]


def partir(lineas, ids, hm):
    """lineas: lista de cajas; ids: índices a agrupar -> lista de grupos (listas de índices) por reglas de sangría, renglón corto y espacio."""
    if not ids:
        return []
    ids = sorted(ids, key=lambda i: (lineas[i][1], lineas[i][0]))
    padre = {i: i for i in ids}
    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]; i = padre[i]
        return i
    for a in ids:
        A = lineas[a]; ha = A[3] - A[1]; mejor = dmin = None
        for b in ids:
            B = lineas[b]
            if b == a or B[1] < A[3] - 0.5 * ha:
                continue
            hb = B[3] - B[1]; ov = min(A[2], B[2]) - max(A[0], B[0])
            if ov < 0.4 * min(A[2] - A[0], B[2] - B[0]) and abs(A[0] - B[0]) >= 2.5 * hm:
                continue
            if not 0.5 <= hb / max(ha, 1e-6) <= 2.0:
                continue
            d = B[1] - A[3]
            if d > 1.7 * ha:
                continue
            if dmin is None or d < dmin:
                mejor, dmin = b, d
        if mejor is not None:
            padre[raiz(mejor)] = raiz(a)
    pilas = {}
    for i in ids:
        pilas.setdefault(raiz(i), []).append(i)
    salida = []
    for ls in pilas.values():
        ls.sort(key=lambda i: lineas[i][1])
        izq = min(lineas[i][0] for i in ls); der = max(lineas[i][2] for i in ls)
        justif = sum(1 for i in ls if lineas[i][2] >= der - 1.2 * hm) / len(ls) >= 0.5
        huecos = [lineas[ls[k + 1]][1] - lineas[ls[k]][3] for k in range(len(ls) - 1)]
        tip = median(huecos) if huecos else 0
        sangrados = [k for k in range(1, len(ls)) if lineas[ls[k]][0] - izq > SANGR * hm]
        colg = COLGANTE and len(sangrados) >= 3 and len(sangrados) >= 0.1 * len(ls) and sum(1 for k in sangrados if lineas[ls[k - 1]][2] >= der - LLENA * hm) / len(sangrados) >= 0.6
        actual = [ls[0]]
        for k in range(1, len(ls)):
            p, l = lineas[ls[k - 1]], lineas[ls[k]]
            corta = justif and p[2] < der - CORTA * hm
            sangr = l[0] - izq > SANGR * hm and p[0] - izq <= SANGR * hm
            hueco = l[1] - p[3] > tip + HUECO * (l[3] - l[1])
            if colg:
                if l[0] - izq <= SANGR * hm or hueco:
                    salida.append(actual); actual = [ls[k]]
                else:
                    actual.append(ls[k])
                continue
            if corta or sangr or hueco:
                salida.append(actual); actual = [ls[k]]
            else:
                actual.append(ls[k])
        salida.append(actual)
    return salida


@torch.no_grad()
def comparar(modelos):
    for m in modelos.values():
        m.eval()
    acc = {k: [0, 0, 0] for k in ['R', *[f'M-{n}' for n in modelos], *[f'H-{n}' for n in modelos]]}
    paginas = 0
    for ruta in sorted(BANCO.glob('*.anotacion.json')):
        a = json.loads(ruta.read_text(encoding='utf-8')); pid = a['id']
        lineas = (json.loads((BANCO / f'{pid}.borrador.json').read_text(encoding='utf-8')).get('lineas_pagina')) or []
        if len(lineas) < 3:
            continue
        cont_g = [b['caja'] for b in a['bloques'] if b['clase'] in ('imagen', 'tabla')]
        cuerpo = [b for b in a['bloques'] if b['orden'] > 0]
        gt = {}
        for i, ln in enumerate(lineas):
            c = centro(ln)
            if any(dentro(c, cc) for cc in cont_g):
                continue
            cand = sorted([b for b in cuerpo if dentro(c, b['caja'])], key=lambda b: area(b['caja']))
            if cand:
                gt[i] = cand[0]
        if len(gt) < 3:
            continue
        paginas += 1
        hm = median([lineas[i][3] - lineas[i][1] for i in gt])
        gp = pares(Counter(gt[i]['id'] for i in gt))
        def puntuar(k, asig):
            cont = Counter((asig[i], gt[i]['id']) for i in gt)
            acc[k][0] += pares(cont); acc[k][1] += pares(Counter(asig.values())); acc[k][2] += gp
        # R: reglas sobre toda la página
        asig = {}
        for g, ls in enumerate(partir_geom(lineas, list(gt), hm)):
            for i in ls: asig[i] = g
        puntuar('R', asig)
        real = [(b['clase'], b['caja']) for b in a['bloques']]
        im = cv2.imread(str(BANCO / f'{pid}.png'), cv2.IMREAD_GRAYSCALE)
        l, _ = preparar(im, real, np.random.default_rng(0), entrenar=False)
        for n, m in modelos.items():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = torch.sigmoid(m(l[None].cuda().float() / 255).float())[0].cpu().numpy()
            pred = [b for b in decodificar(p, LADO / max(im.shape)) if b[0] != 'encabezado_pie']
            asm = {}
            for i in gt:
                c = centro(lineas[i]); cand = sorted([j for j, b in enumerate(pred) if dentro(c, b[1])], key=lambda j: area(pred[j][1]))
                asm[i] = cand[0] if cand else -1
            puntuar(f'M-{n}', {i: (asm[i] if asm[i] >= 0 else -1 - i) for i in gt})
            asig = {}; g = 0
            grupos = {}
            for i in gt: grupos.setdefault(asm[i], []).append(i)
            for _, ids in grupos.items():
                for ls in partir_geom(lineas, ids, hm):
                    for i in ls: asig[i] = g
                    g += 1
            puntuar(f'H-{n}', asig)
    print('páginas', paginas)
    for k, (tp, pp, gp) in acc.items():
        pr, rc = tp / max(1, pp), tp / max(1, gp)
        print(f'{k:6s} agrupar F1 {2 * pr * rc / max(1e-9, pr + rc):.3f}  precisión {pr:.3f}  cobertura {rc:.3f}')


if __name__ == '__main__':
    mods = {}
    import itertools
    for n in sys.argv[1:] or ['zonas']:
        m = Dispositor().cuda(); m.load_state_dict(torch.load(f'entrenamientos/{n}/ultimo.pt', map_location='cuda', weights_only=False)['modelo']); mods[n] = m
    for CORTA, SANGR, HUECO in [(2.0, 0.8, 0.45), (2.0, 0.8, 0.8), (3.0, 0.8, 0.45), (2.0, 1.2, 0.45), (3.0, 1.2, 0.8), (4.0, 1.0, 1.0)]:
        print('CORTA, SANGR, HUECO =', CORTA, SANGR, HUECO)
        comparar(mods)
