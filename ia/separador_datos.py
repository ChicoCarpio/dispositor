"""Arma los pares de líneas seguidas (rasgos y etiqueta) del banco real para entrenar el separador de párrafos. Devuelve X, Y (1 = la segunda línea abre un bloque nuevo),
validos, página de cada par y la estructura (para volver a armar los grupos)."""
import re
from collections import Counter
import numpy as np
from evaluar_lineas import centro, dentro, area
from hibrido import fundir, ecuaciones, glosarios, etiqueta, socio_de_etiqueta, etiquetas_en_columna, pegar_formulas
from separador import pilas, rasgos_pila
SIN = {'titulo', 'imagen', 'tabla', 'pie_de_foto'}


def estructura_de(pg):
    lineas, textos, zonas, hm = pg['lineas'], pg['textos'], pg['zonas'], pg['hm']
    por, asig = {}, {}
    for i in range(len(lineas)):
        c = centro(lineas[i])
        # igual que el sitio: las líneas de las zonas de encabezado o pie y los números de página sueltos arriba o abajo quedan fuera del flujo
        if any(dentro(c, z[1]) for z in pg.get('enc', [])): continue
        if re.fullmatch(r'[\dIVXLCivxlc.\-–—\s]{1,8}', (textos.get(i) or '').strip()) and (c[1] < 0.08 * pg['alto'] or c[1] > 0.92 * pg['alto']): continue
        cand = sorted([j for j, b in enumerate(zonas) if dentro(c, b[1])], key=lambda j: area(zonas[j][1]))
        asig[i] = cand[0] if cand else -1
    # una etiqueta (número, «[27]», «(A.16)») que el modelo de zonas dejó en otra zona que su texto va con su texto: así `fundir` las junta
    clase_de = lambda k: zonas[k][0] if k >= 0 else 'parrafo'
    for grupo in pegar_formulas(lineas, textos, [q for q in asig if clase_de(asig[q]) not in ('imagen', 'tabla')]):
        mayor = max(grupo, key=lambda q: (lineas[q][2] - lineas[q][0]) * (lineas[q][3] - lineas[q][1]))
        for q in grupo: asig[q] = asig[mayor]
    en_col = etiquetas_en_columna(lineas, textos, [q for q in asig if clase_de(asig[q]) not in ('imagen', 'tabla')])
    for i in list(asig):
        if etiqueta(textos.get(i)):
            j = socio_de_etiqueta(lineas, textos, i, [q for q in asig if clase_de(asig[q]) not in ('imagen', 'tabla')], 80.0 if i in en_col else 14.0)
            if j is not None: asig[i] = asig[j]
    sin_fig = [q for q in asig if clase_de(asig[q]) not in ('imagen', 'tabla')]
    ecs = ecuaciones(lineas, textos, sin_fig) + glosarios(lineas, textos, sin_fig)
    for grupo in ecs:
        mayor = max(grupo, key=lambda q: (lineas[q][2] - lineas[q][0]) * (lineas[q][3] - lineas[q][1]))
        for q in grupo: asig[q] = asig[mayor]
    for i, k in asig.items(): por.setdefault(k, []).append(i)
    bloques, filas = [], []
    for k, ids in por.items():
        cz = zonas[k][0] if k >= 0 else 'parrafo'
        if cz in SIN: bloques.append((cz, [ids])); continue
        cajas, mapa, etq = fundir(lineas, ids, textos=textos, uniones=ecs, en_col_pagina=en_col)
        miem = {}
        for o, f in mapa.items(): miem.setdefault(f, []).append(o)
        tf = {f: ' '.join(textos[o] for o in sorted(ms, key=lambda o: lineas[o][0])) for f, ms in miem.items()}
        lista = []
        for pila in pilas(cajas, list(cajas), hm):
            if len(pila) > 1:
                F = rasgos_pila(cajas, tf, pila, cz, hm, etq)
                for t in range(1, len(pila)): filas.append((len(bloques), len(lista), t, F[t - 1]))
            lista.append([miem[f] for f in pila])
        bloques.append((cz, lista))
    return bloques, filas


def construir(paginas):
    X, Y, V, NP, META, EST = [], [], [], [], [], []
    for n, pg in enumerate(paginas):
        bloques, filas = estructura_de(pg); EST.append(bloques); gt = pg['gt']
        for b, s, t, f in filas:
            pila = bloques[b][1][s]
            ga = [gt[o]['id'] for o in pila[t - 1] if o in gt]; gb = [gt[o]['id'] for o in pila[t] if o in gt]
            X.append(f); NP.append(n); META.append((n, b, s, t))
            ok = bool(ga and gb); V.append(ok); Y.append(float(ok and Counter(ga).most_common(1)[0][0] != Counter(gb).most_common(1)[0][0]))
    return np.array(X, np.float32), np.array(Y, np.float32), np.array(V), np.array(NP), META, EST
