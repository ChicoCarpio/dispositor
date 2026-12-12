"""Mide el híbrido con las líneas que de verdad dan Versus y Librarius en el sitio (probar-js/lineas-versus.json, ver volcar.mjs): agrupar en bloques y clase por línea.
Variantes: M zonas del modelo · H zonas + reglas de geometría · HT zonas + reglas con texto. Uso: py evaluar_producto.py zonas [-v]"""
import json, sys
from collections import Counter
from pathlib import Path
from statistics import median
import cv2, numpy as np, torch
from datos import LADO, preparar
from evaluar import decodificar, BANCO
from evaluar_lineas import centro, dentro, area, pares
from hibrido import partir_geom
from hibrido2 import reglas_texto, SIN
from modelo_dispositor import Dispositor

LINEAS = json.loads((Path(__file__).parent / 'probar-js' / 'lineas-versus.json').read_text(encoding='utf-8'))


def caja(l):
    ux, uy = abs(l['u'][0]), abs(l['u'][1])
    mx, my = (l['largo'] * ux + l['alto'] * uy) / 2, (l['largo'] * uy + l['alto'] * ux) / 2
    return [l['centro'][0] - mx, l['centro'][1] - my, l['centro'][0] + mx, l['centro'][1] + my]


def agrupar(lineas, textos, zonas, hm, variante):
    por = {}
    for i in range(len(lineas)):
        c = centro(lineas[i]); cand = sorted([j for j, b in enumerate(zonas) if dentro(c, b[1])], key=lambda j: area(zonas[j][1]))
        por.setdefault(cand[0] if cand else -1, []).append(i)
    asig, clp, g = {}, {}, 0
    for k, ids in por.items():
        cz = zonas[k][0] if k >= 0 else 'parrafo'
        if variante == 'M': partes = [(ids, cz)]
        else:
            grupos = [ids] if cz in SIN else partir_geom(lineas, ids, hm)
            partes = [(gr, cz) for gr in grupos] if variante == 'H' else (reglas_texto(lineas, textos, grupos, hm, cz) if cz not in SIN or cz == 'pie_de_foto' else [(gr, cz) for gr in grupos])
        for gr, cl in partes:
            for i in gr: asig[i] = g; clp[i] = cl
            g += 1
    return asig, clp


def main(nombre='zonas', detalle=False, modelo=None):
    m = modelo or Dispositor().cuda()
    if modelo is None:
        m.load_state_dict(torch.load(f'entrenamientos/{nombre}/ultimo.pt', map_location='cuda', weights_only=False)['modelo'])
    m.eval()
    acc = {v: [0, 0, 0] for v in ('M', 'H', 'HT')}; cls = {v: [Counter(), Counter()] for v in acc}; pag = []
    for ruta in sorted(BANCO.glob('*.anotacion.json')):
        a = json.loads(ruta.read_text(encoding='utf-8')); pid = a['id']
        L = LINEAS.get(pid)
        if not L or len(L['lineas']) < 3: continue
        ls = [x for x in L['lineas'] if (x['texto'] or '').strip()]
        if len(ls) < 3: continue
        lineas = [caja(x) for x in ls]; textos = {i: x['texto'] for i, x in enumerate(ls)}
        cont_g = [b['caja'] for b in a['bloques'] if b['clase'] in ('imagen', 'tabla')]
        cuerpo = [b for b in a['bloques'] if b['orden'] > 0]
        gt = {}
        for i, ln in enumerate(lineas):
            c = centro(ln)
            if any(dentro(c, cc) for cc in cont_g): continue
            cand = sorted([b for b in cuerpo if dentro(c, b['caja'])], key=lambda b: area(b['caja']))
            if cand: gt[i] = cand[0]
        if len(gt) < 3: continue
        real = [(b['clase'], b['caja']) for b in a['bloques']]
        im = cv2.imread(str(BANCO / f'{pid}.png'), 0)
        l, _ = preparar(im, real, np.random.default_rng(0), entrenar=False)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            p = torch.sigmoid(m(l[None].cuda().float() / 255).float())[0].cpu().numpy()
        zonas = [b for b in decodificar(p, LADO / max(im.shape)) if b[0] != 'encabezado_pie']
        hm = median([lineas[i][3] - lineas[i][1] for i in gt])
        gp = pares(Counter(gt[i]['id'] for i in gt))
        for v in acc:
            asig, clp = agrupar(lineas, textos, zonas, hm, v)
            tp = pares(Counter((asig[i], gt[i]['id']) for i in gt)); pp = pares(Counter(asig.values()))
            acc[v][0] += tp; acc[v][1] += pp; acc[v][2] += gp
            for i in gt: cls[v][1][gt[i]['clase']] += 1; cls[v][0][gt[i]['clase']] += clp[i] == gt[i]['clase']
            if v == 'HT':
                pr, rc = tp / max(1, pp), tp / max(1, gp); pag.append((round(2 * pr * rc / max(1e-9, pr + rc), 2), pid, round(pr, 2), round(rc, 2), len(gt), len({b['id'] for b in a['bloques']}), len(set(asig.values()))))
    res = {}
    for v, (tp, pp, gp) in acc.items():
        pr, rc = tp / max(1, pp), tp / max(1, gp); f = 2 * pr * rc / max(1e-9, pr + rc)
        res[v] = f
        print(f'{v:3s} agrupar F1 {f:.3f}  prec {pr:.3f}  cob {rc:.3f}  ', {c: round(cls[v][0][c] / cls[v][1][c], 2) for c in cls[v][1]})
    if detalle:
        print('mediana por página (HT):', round(median([x[0] for x in pag]), 3), 'páginas < 0,5:', sum(1 for x in pag if x[0] < .5), 'de', len(pag))
        for x in sorted(pag)[:14]: print('  ', x)
    return res


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else 'zonas', '-v' in sys.argv)
