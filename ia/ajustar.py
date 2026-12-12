"""Ajusta los umbrales de las reglas de párrafo con las líneas reales de Versus (probar-js/lineas-versus.json). Las páginas pares del banco ajustan y las impares miden
(para no ajustar contra todo el examen). Uso: py ajustar.py zonas"""
from rutas import DATOS
from hibrido import tabla_falsa
import itertools, json, sys
from pathlib import Path
from collections import Counter
from statistics import median
import cv2, numpy as np, torch
import hibrido
from datos import LADO, preparar
from evaluar import decodificar, BANCO
from evaluar_lineas import centro, dentro, area, pares
from evaluar_producto import LINEAS, caja, agrupar
from modelo_dispositor import Dispositor


def tinta_de_lineas(im, cajas):
    """Tinta por línea: media de (fondo - gris) / fondo dentro de su caja, con el fondo = percentil 90 de la caja. Una letra en negrita o de trazo grueso da más."""
    out = []
    for c in cajas:
        x0, y0, x1, y1 = [int(round(v)) for v in c[:4]]
        r = im[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
        if r.size == 0: out.append(0.0); continue
        bg = max(float(np.percentile(r, 90)), 1.0); out.append(float(np.mean(np.clip(bg - r.astype(np.float32), 0, None)) / bg))
    return out


def cargar(nombre):
    # DISPOSITOR_DISPOSITIVO=cpu: el modelo de zonas corre en la CPU (cuando la GPU entrena otra cosa); por defecto, cuda como siempre
    import os
    disp = os.environ.get('DISPOSITOR_DISPOSITIVO', 'cuda')
    m = Dispositor().to(disp); m.load_state_dict(torch.load(f'entrenamientos/{nombre}/ultimo.pt', map_location=disp, weights_only=False)['modelo']); m.eval()
    # DISPOSITOR_CROSSFIT=zonas: las zonas de cada página del banco principal salen del modelo afinado SIN esa página (zonas-f0..zonas-f4, ver crossfit_zonas.py); el resto, del modelo `nombre`
    import os
    cruzado = {}
    if os.environ.get('DISPOSITOR_CROSSFIT'):
        pref_ = os.environ['DISPOSITOR_CROSSFIT']
        ids_ft = sorted(q.stem for q in Path(os.environ.get('DISPOSITOR_REAL', str(DATOS / 'real-ft'))).glob('*.json'))   # la misma carpeta que usó crossfit_zonas.py
        mods = []
        for k in range(5):
            mk = Dispositor().to(disp); mk.load_state_dict(torch.load(f'entrenamientos/{pref_}f{k}/ultimo.pt', map_location=disp, weights_only=False)['modelo']); mk.eval(); mods.append(mk)
        cruzado = {pid: mods[i % 5] for i, pid in enumerate(ids_ft)}
    paginas = []
    # Fuentes de páginas: el banco principal y, si DISPOSITOR_EXAMEN=<carpeta de páginas>|<salida del pipeline (.json)>, también el banco de examen (ids con prefijo x_)
    fuentes = [(BANCO, LINEAS, '')]
    import os
    if os.environ.get('DISPOSITOR_EXAMEN'):
        d, j = os.environ['DISPOSITOR_EXAMEN'].split('|')
        fuentes.append((Path(d), json.loads(Path(j).read_text(encoding='utf-8')), 'x_'))
    sint = set()
    if os.environ.get('DISPOSITOR_SINTETICO'):          # carpeta|salida.json|máximo de páginas sintéticas (con etiquetas exactas del generador)
        d, j, mx = os.environ['DISPOSITOR_SINTETICO'].split('|')
        lin = json.loads(Path(j).read_text(encoding='utf-8')); fuentes.append((Path(d), lin, 's_')); sint = set(sorted(lin)[:int(mx)])
    def rutas(B, pref):
        if pref == 's_': return [B / f'{i}.json' for i in sorted(sint)]
        return sorted(B.glob('*.anotacion.json'))
    for extra in filter(None, os.environ.get('DISPOSITOR_EXTRA', '').split(';')):           # carpeta|salida.json|prefijo;...  (bancos anotados con predicho.py)
        d, j, pf = extra.split('|')
        fuentes.append((Path(d), json.loads(Path(j).read_text(encoding='utf-8')), pf))
    for BANCO_, LINEAS_, pref in fuentes:
      for ruta in rutas(BANCO_, pref):
        a = json.loads(ruta.read_text(encoding='utf-8')); a.setdefault('id', ruta.stem); pid = a['id']; [b.setdefault('id', k) for k, b in enumerate(a['bloques'])]; L = LINEAS_.get(pid)
        if not L: continue
        ls = [x for x in L['lineas'] if (x['texto'] or '').strip()]
        if len(ls) < 3: continue
        lineas = [caja(x) for x in ls]; textos = {i: x['texto'] for i, x in enumerate(ls)}
        cont_g = [b['caja'] for b in a['bloques'] if b['clase'] in ('imagen', 'tabla')]; cuerpo = [b for b in a['bloques'] if b['orden'] > 0]; gt = {}
        for i, ln in enumerate(lineas):
            c = centro(ln)
            if any(dentro(c, cc) for cc in cont_g): continue
            cand = sorted([b for b in cuerpo if dentro(c, b['caja'])], key=lambda b: area(b['caja']))
            if cand: gt[i] = cand[0]
        if len(gt) < 3: continue
        real = [(b['clase'], b['caja']) for b in a['bloques']]
        im = cv2.imread(str(BANCO_ / f'{pid}.png'), 0); l, _ = preparar(im, real, np.random.default_rng(0), entrenar=False)
        with torch.no_grad(), torch.autocast(disp, dtype=torch.bfloat16, enabled=disp == 'cuda'):
            p = torch.sigmoid((cruzado.get(pid, m) if pref == '' else m)(l[None].to(disp).float() / 255).float())[0].cpu().numpy()
        todas = decodificar(p, LADO / max(im.shape)); zonas = [b for b in todas if b[0] != 'encabezado_pie' and not (b[0] in ('imagen', 'tabla') and (b[1][2] - b[1][0]) * (b[1][3] - b[1][1]) < 0.0025 * im.shape[0] * im.shape[1])]; zonas = [b for b in zonas if not (b[0] == 'tabla' and tabla_falsa(b[1], lineas))]; enc = [b for b in todas if b[0] == 'encabezado_pie']
        # hm: la mediana de la altura de TODAS las líneas con texto, igual que en el sitio (que no tiene anotaciones)
        paginas.append({'sint': pref == 's_', 'id': pref + pid, 'dir': BANCO_, 'pid0': pid, 'lineas': lineas, 'textos': textos, 'zonas': zonas, 'enc': enc, 'gt': gt, 'hm': median([l[3] - l[1] for l in lineas]), 'alto': im.shape[0], 'tinta': tinta_de_lineas(im, lineas)})
    return paginas


def puntuar(paginas, variante='H', escala=1.0):
    tp = pp = gp = 0
    for pg in paginas:
        asig, _ = agrupar(pg['lineas'], pg['textos'], pg['zonas'], pg['hm'] * escala, variante)
        gt = pg['gt']
        tp += pares(Counter((asig[i], gt[i]['id']) for i in gt)); pp += pares(Counter(asig.values())); gp += pares(Counter(gt[i]['id'] for i in gt))
    pr, rc = tp / max(1, pp), tp / max(1, gp)
    return 2 * pr * rc / max(1e-9, pr + rc), pr, rc


if __name__ == '__main__':
    paginas = cargar(sys.argv[1] if len(sys.argv) > 1 else 'zonas')
    ajuste = [p for k, p in enumerate(paginas) if k % 2 == 0]; medida = [p for k, p in enumerate(paginas) if k % 2 == 1]
    print(len(paginas), 'páginas;', len(ajuste), 'para ajustar,', len(medida), 'para medir')
    print('modelo solo (M): ajuste %.3f  medida %.3f' % (puntuar(ajuste, 'M')[0], puntuar(medida, 'M')[0]))
    mejores = []
    for esc, corta, sangr, hueco, colg in itertools.product((1.0, 2.0), (2.0, 4.0, 9.0), (0.8, 1.5, 2.5), (0.45, 1.0, 2.0), (True, False)):
        hibrido.CORTA, hibrido.SANGR, hibrido.HUECO, hibrido.COLGANTE = corta, sangr, hueco, colg
        f = puntuar(ajuste, 'H', esc)
        mejores.append((f[0], esc, corta, sangr, hueco, colg, f[1], f[2]))
    mejores.sort(reverse=True)
    for r in mejores[:6]:
        hibrido.CORTA, hibrido.SANGR, hibrido.HUECO, hibrido.COLGANTE = r[2], r[3], r[4], r[5]
        print('ajuste F1 %.3f (prec %.3f cob %.3f) escala %s corta %s sangría %s espacio %s colgante %s  ->  medida F1 %.3f' % (r[0], r[6], r[7], r[1], r[2], r[3], r[4], r[5], puntuar(medida, 'H', r[1])[0]))
