import os
"""Entrena el clasificador de clase de bloque (título, párrafo, lista, pie de foto) con los bloques que arma el separador (cortes de validación cruzada), lo mide con validación
cruzada por página y lo exporta a ONNX con los datos de autor. Se usa con un umbral de confianza (0,8): por debajo se queda la clase de la zona.
Uso: py entrenar_clases.py zonas  ->  entrenamientos/clases/clases.pt y modelo/dispositor-clases.onnx"""
from hibrido import unir_continuaciones
import json, sys
from collections import Counter
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from ajustar import cargar
from evaluar import BANCO
from separador_datos import construir
from entrenar_separador import entrenar as entrenar_sep
from clases_bloque import rasgos_bloque, CLS
AQUI = Path(__file__).resolve().parent
UMBRAL = 0.8


FILAS = []           # (n de página, líneas del grupo) de cada fila de F
GRUPOS = {}          # n de página -> lista de grupos de líneas (para medir agrupar de punta a punta)


def datos(paginas, corte, EST):
    F, L, P, G = [], [], [], []
    for n, pg in enumerate(paginas):
        cajas, textos, hm, gt = pg['lineas'], pg['textos'], pg['hm'], pg['gt']
        H, W = cv2.imread(str(pg.get('dir', BANCO) / f"{pg.get('pid0', pg['id'])}.png"), 0).shape
        todos = []
        for b, (cz, lista) in enumerate(EST[n]):
            if cz in ('titulo', 'imagen', 'tabla', 'pie_de_foto'): grupos = [lista[0]]
            else:
                grupos = []
                for s_, pila in enumerate(lista):
                    actual = []
                    for t, g in enumerate(pila):
                        if t > 0 and corte.get((n, b, s_, t), False): grupos.append(actual); actual = []
                        actual = actual + g
                    grupos.append(actual)
            todos.extend((ids, cz) for ids in grupos)
        todos = [(ids, cz) for cz, ids in unir_continuaciones([(cz, ids) for ids, cz in todos], cajas, textos)]
        GRUPOS[n] = [ids for ids, _ in todos]
        cajas_b = [[min(cajas[i][0] for i in ids), min(cajas[i][1] for i in ids), max(cajas[i][2] for i in ids), max(cajas[i][3] for i in ids), float(np.mean([cajas[i][3] - cajas[i][1] for i in ids])), len(ids)] for ids, _ in todos]
        for k, (ids, cz) in enumerate(todos):
            if True:
                cl = [gt[i]['clase'] for i in ids if i in gt]
                if not cl: continue
                top = Counter(cl).most_common(1)[0][0]
                if top not in CLS: continue
                FILAS.append((n, tuple(sorted(ids)))); F.append(rasgos_bloque(cajas, textos, ids, cz, hm, W, H, tinta=pg['tinta'], figs=[z[1] for z in pg['zonas'] if z[0] in ('imagen', 'tabla')], otras=(cajas_b[:k] + cajas_b[k + 1:]) if os.environ.get('DISPOSITOR_CTX') else None)); L.append(CLS.index(top)); P.append(CLS.index(cz) if cz in CLS else 0); G.append(n)
    return np.array(F, np.float32), np.array(L), np.array(P), np.array(G)


def entrenar(Fn, L, semilla, n_in):
    torch.manual_seed(semilla)
    h1, h2 = int(os.environ.get('DISPOSITOR_H1', 48)), int(os.environ.get('DISPOSITOR_H2', 24))
    red = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, len(CLS)))
    opt = torch.optim.AdamW(red.parameters(), float(os.environ.get('DISPOSITOR_LR', 3e-3)), weight_decay=float(os.environ.get('DISPOSITOR_WD', 1e-3)))
    w = torch.tensor(1.0 / (np.bincount(L, minlength=4) + 5.0) ** 0.5, dtype=torch.float32); w = w / w.mean()
    xt, yt = torch.from_numpy(Fn), torch.from_numpy(L)
    for _ in range(int(os.environ.get('DISPOSITOR_EP', 400))):
        opt.zero_grad(); nn.functional.cross_entropy(red(xt), yt, weight=w).backward(); opt.step()
    return red


if __name__ == '__main__':
    nombre = sys.argv[1] if len(sys.argv) > 1 else 'zonas'
    def sin_sa(pg):
        return 'by-sa' not in (json.loads((pg.get('dir', BANCO) / f"{pg.get('pid0', pg['id'])}.json").read_text(encoding='utf-8')).get('licencia') or '').lower()
    paginas = [pg for pg in cargar(nombre) if sin_sa(pg)]
    X, Y, V, NP, META, EST = construir(paginas)
    FOLDP = np.array([-1 if pg.get('sint') else n % 5 for n, pg in enumerate(paginas)])      # sintéticas: solo entrenan
    mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; Xn = (X - mu) / sd
    pred = np.zeros(len(X)); modelos_cv = []
    for fold in range(5):                     # la normalización de cada pliegue sale solo de sus páginas de entrenamiento
        te = FOLDP[NP] == fold; tr = (~te) & V
        mf, sf = X[tr].mean(0), X[tr].std(0) + 1e-6
        r = entrenar_sep((X[tr] - mf) / sf, Y[tr], fold); pred[te] = torch.sigmoid(r(torch.from_numpy((X[te] - mf) / sf))).squeeze(1).detach().numpy()
        modelos_cv.append((r, mf, sf))
    sin = FOLDP[NP] < 0
    if sin.any(): pred[sin] = np.mean([torch.sigmoid(r(torch.from_numpy((X[sin] - mf) / sf))).squeeze(1).detach().numpy() for r, mf, sf in modelos_cv], 0)
    corte = {m: pred[r] > float(os.environ.get('DISPOSITOR_UMBRAL_CORTE', 0.8)) for r, m in enumerate(META)}
    F, L, P, G = datos(paginas, corte, EST)
    from evaluar_lineas import pares
    tp = pp = gp = 0
    for n, pg in enumerate(paginas):
        if FOLDP[n] < 0: continue
        asig = {i: g for g, ids in enumerate(GRUPOS[n]) for i in ids}; gt = pg['gt']
        tp += pares(Counter((asig.get(i, -1 - i), gt[i]['id']) for i in gt)); pp += pares(Counter(asig.get(i, -1 - i) for i in gt)); gp += pares(Counter(gt[i]['id'] for i in gt))
    print('agrupar líneas de punta a punta (validación cruzada): F1 de pares %.3f (precisión %.3f, exhaustividad %.3f)' % (2 * tp / max(pp + gp, 1), tp / max(pp, 1), tp / max(gp, 1)))
    n_in = F.shape[1]; mu2, sd2 = F.mean(0), F.std(0) + 1e-6; Fn = (F - mu2) / sd2
    prob = np.zeros((len(L), 4))
    for fold in range(5):
        te = FOLDP[G] == fold
        mf, sf = F[~te].mean(0), F[~te].std(0) + 1e-6
        red = entrenar((F[~te] - mf) / sf, L[~te], fold, n_in); prob[te] = torch.softmax(red(torch.from_numpy(((F[te] - mf) / sf).astype(np.float32))), 1).detach().numpy()
    fin = np.where(prob.max(1) >= UMBRAL, prob.argmax(1), P)
    TIT = CLS.index('titulo')
    solo_lineas = [0]
    def bloques_exactos(pred):
        ok = npred = ngt = 0; solo_lineas[0] = 0
        for n, pg in enumerate(paginas):
            if FOLDP[n] < 0: continue
            gt = pg['gt']; reales = {}
            for i, b in gt.items(): reales.setdefault(b['id'], [b['clase'], set()])[1].add(i)
            ngt += len(reales); firmas = {(v[0], frozenset(v[1])) for v in reales.values()}
            for r, (nn_, ids) in enumerate(FILAS):
                if nn_ != n: continue
                npred += 1
                if (CLS[pred[r]], frozenset(i for i in ids if i in gt)) in firmas: ok += 1
                if frozenset(i for i in ids if i in gt) in {f for _, f in firmas}: solo_lineas[0] += 1
        return 2 * ok / max(npred + ngt, 1), ok, npred, ngt
    REAL = FOLDP[G] >= 0
    fin2 = np.where(((P == TIT) & (prob.max(1) < 0.95)) | (prob.max(1) < UMBRAL), P, prob.argmax(1))
    print('variante: el título de la zona solo cambia con confianza >= 0,95 -> exactitud %.3f' % float((fin2 == L)[REAL].mean()), {CLS[k]: round(float(((fin2 == k) & (L == k) & REAL).sum() / max(((L == k) & REAL).sum(), 1)), 2) for k in range(4)})
    if os.environ.get('DISPOSITOR_EXP_UMBRALES'):                # experimento: umbral propio por clase de destino (título/pie)
        pm = prob.argmax(1)
        for ut in (0.4, 0.5, 0.6, 0.7, 0.8):
            for up in (0.5, 0.65, 0.8):
                u = np.where(pm == TIT, ut, np.where(pm == CLS.index('pie_de_foto'), up, UMBRAL))
                f3 = np.where((prob.max(1) >= u), pm, P)
                print('EXP umbral título %.2f pie %.2f -> exactitud %.3f exactos %.4f' % (ut, up, float((f3 == L)[REAL].mean()), bloques_exactos(f3)[0]), {CLS[k]: round(float(((f3 == k) & (L == k) & REAL).sum() / max(((L == k) & REAL).sum(), 1)), 2) for k in range(4)})
    print('BLOQUES EXACTOS (mismas líneas y misma clase): F1 %.3f (aciertos %d, predichos %d, verdad %d)' % bloques_exactos(fin)); print('   con las mismas líneas (sin mirar la clase):', solo_lineas[0])
    if os.environ.get('DISPOSITOR_DIAG'):
        tipos = Counter(); porcl = Counter(); ejem = {}
        for r, (nn_, ids) in enumerate(FILAS):
            pg = paginas[nn_]
            if FOLDP[nn_] < 0: continue
            gt = pg['gt']; mias = frozenset(i for i in ids if i in gt)
            gbs = Counter(gt[i]['id'] for i in mias); mayor = gbs.most_common(1)[0][0]
            real = {i for i, b in gt.items() if b['id'] == mayor}
            if mias == real: t = 'exacto'
            elif len(gbs) > 1 and all(real <= mias or True for _ in [0]) and mias >= real: t = 'junta de más (incluye otro bloque)'
            elif mias < real: t = 'parte de menos (trozo de un bloque)'
            else: t = 'mezcla (cruza dos bloques)'
            clase_real = gt[next(iter(mias))]['clase'] if mias else '?'
            tipos[t] += 1; porcl[(clase_real, t)] += 1; ejem.setdefault(t, []).append((pg['id'], len(mias), len(real)))
        print('TIPOS DE ERROR de agrupar:', dict(tipos))
        for c in CLS: print('  ', c, {t: porcl[(c, t)] for t in tipos})
        for t, e in ejem.items(): print('  ej', t, e[:6])
        for t in ejem:
            if t != 'exacto': print('PÁGINAS', t, Counter(pid for pid, _, _ in ejem[t]).most_common(10))
        menos = Counter(pid for pid, _, _ in ejem.get('parte de menos (trozo de un bloque)', []))
        print('PÁGINAS con más «parte de menos»:', menos.most_common(14))
    if os.environ.get('DISPOSITOR_DIAG_PAG'):
        for r, (nn_, ids) in enumerate(FILAS):
            if paginas[nn_]['id'] == os.environ['DISPOSITOR_DIAG_PAG']:
                print('  BLOQUE', CLS[fin[r]], 'real', CLS[L[r]], '|', ' / '.join((paginas[nn_]['textos'].get(i) or '')[:18] for i in sorted(ids))[:200])
    if os.environ.get('DISPOSITOR_DIAG_CLASE'):
        from collections import defaultdict
        mat = defaultdict(Counter); err = defaultdict(list)
        for r in range(len(L)):
            nn_, ids = FILAS[r]
            if FOLDP[nn_] < 0: continue
            mat[CLS[L[r]]][CLS[fin[r]]] += 1
            if L[r] != fin[r] and CLS[L[r]] in ('titulo', 'pie_de_foto'):
                tx = ' '.join((paginas[nn_]['textos'].get(i) or '') for i in ids)[:60]
                err[CLS[L[r]]].append((paginas[nn_]['id'], CLS[fin[r]], CLS[P[r]], tx))
        for c in CLS: print('MATRIZ real', c, dict(mat[c]))
        for c in ('titulo', 'pie_de_foto'):
            for e in err[c][:80]: print('  fallo', c, e)
    print('bloques', len(L), 'rasgos', n_in)
    print('base (clase de la zona): exactitud', round(float((P == L)[REAL].mean()), 3), {CLS[k]: round(float(((P == k) & (L == k) & REAL).sum() / max(((L == k) & REAL).sum(), 1)), 2) for k in range(4)})
    print('clasificador + umbral %.1f (validación cruzada): exactitud %.3f' % (UMBRAL, float((fin == L)[REAL].mean())), {CLS[k]: round(float(((fin == k) & (L == k) & REAL).sum() / max(((L == k) & REAL).sum(), 1)), 2) for k in range(4)})
    import os
    if os.environ.get('DISPOSITOR_SOLO_CV'): sys.exit(0)
    finales = [entrenar(Fn, L, s, n_in) for s in range(3)]
    sal = AQUI / 'entrenamientos' / 'clases'; sal.mkdir(parents=True, exist_ok=True)
    torch.save({'modelos': [f.state_dict() for f in finales], 'mu': mu2, 'sd': sd2, 'umbral': UMBRAL}, sal / 'clases.pt')
    class Conjunto(nn.Module):
        def __init__(s):
            super().__init__(); s.rs = nn.ModuleList(finales); s.register_buffer('mu', torch.from_numpy(mu2)); s.register_buffer('sd', torch.from_numpy(sd2))
        def forward(s, x):
            x = (x - s.mu) / s.sd
            return sum(torch.softmax(r(x), 1) for r in s.rs) / len(s.rs)          # promedio de probabilidades
    c = Conjunto().eval(); ruta = AQUI / 'modelo' / 'dispositor-clases.onnx'
    torch.onnx.export(c, torch.zeros(5, n_in), str(ruta), input_names=['rasgos'], output_names=['clase'], dynamic_axes={'rasgos': {0: 'bloques'}, 'clase': {0: 'bloques'}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    a = c(torch.from_numpy(F[:40])).detach().numpy(); b = ort.InferenceSession(str(ruta), providers=['CPUExecutionProvider']).run(None, {'rasgos': F[:40]})[0]
    print('ONNX', ruta.stat().st_size, 'bytes; diferencia con PyTorch', float(np.abs(a - b).max()))
