"""Entrena el separador de párrafos (MLP 30-48-24-1) con todos los pares del banco real, lo exporta a ONNX con los datos de autor y mide con validación cruzada por página.
Uso: py entrenar_separador.py zonas   ->  entrenamientos/separador/separador.pt y modelo/dispositor-separador.onnx"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from ajustar import cargar
from separador_datos import construir
AQUI = Path(__file__).resolve().parent


def red(n_in=31):
    return nn.Sequential(nn.Linear(n_in, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))


def entrenar(X, Y, semilla):
    torch.manual_seed(semilla)
    r = red(X.shape[1]); opt = torch.optim.AdamW(r.parameters(), 3e-3, weight_decay=1e-3)
    xt, yt = torch.from_numpy(X), torch.from_numpy(Y)
    w = torch.tensor(float((1 - Y.mean()) / max(Y.mean(), 1e-3)) ** 0.5)
    for _ in range(300):
        opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(r(xt).squeeze(1), yt, pos_weight=w).backward(); opt.step()
    return r


if __name__ == '__main__':
    nombre = sys.argv[1] if len(sys.argv) > 1 else 'zonas'
    # Sin las páginas con licencia CC BY-SA (12 de las 147 del banco; 10 de las 140 que se usan): el separador solo aprende rasgos numéricos, pero así no hay duda sobre «compartir igual»
    import json
    from evaluar import BANCO
    def sin_sa(pg):
        m = json.loads((pg.get('dir', BANCO) / f"{pg.get('pid0', pg['id'])}.json").read_text(encoding='utf-8'))
        return 'by-sa' not in (m.get('licencia') or '').lower()
    paginas = [pg for pg in cargar(nombre) if sin_sa(pg)]
    print(len(paginas), 'páginas sin CC BY-SA')
    X, Y, V, NP, META, EST = construir(paginas)
    FOLDP = np.array([-1 if pg.get('sint') else n % 5 for n, pg in enumerate(paginas)])      # las páginas sintéticas solo entrenan, nunca se usan para medir
    mu, sd = X[V].mean(0), X[V].std(0) + 1e-6
    Xn = (X - mu) / sd
    # validación cruzada (por página) del corte; la normalización sale solo de las páginas de entrenamiento de cada pliegue (sin mirar las de prueba)
    pred = np.zeros(len(X))
    for fold in range(5):
        te = FOLDP[NP] == fold; tr = (~te) & V
        mf, sf = X[tr].mean(0), X[tr].std(0) + 1e-6
        r = entrenar((X[tr] - mf) / sf, Y[tr], fold); pred[te] = torch.sigmoid(r(torch.from_numpy((X[te] - mf) / sf))).squeeze(1).detach().numpy()
    REAL = FOLDP[NP] >= 0; p = (pred > 0.5) & V & REAL; tp = (p & (Y > 0)).sum(); fp = (p & (Y == 0)).sum(); fn = ((~p) & (Y > 0) & V & REAL).sum()
    print(f'validación cruzada: corte F1 {2 * tp / (2 * tp + fp + fn):.3f} (prec {tp / (tp + fp):.3f}, cob {tp / (tp + fn):.3f}); pares válidos {int((V & REAL).sum())}')
    import os
    if os.environ.get('DISPOSITOR_SOLO_CV'): sys.exit(0)
    # modelo final con todo
    finales = [entrenar(Xn[V], Y[V], s) for s in range(3)]
    sal = AQUI / 'entrenamientos' / 'separador'; sal.mkdir(parents=True, exist_ok=True)
    torch.save({'modelos': [f.state_dict() for f in finales], 'mu': mu, 'sd': sd, 'meta': {'experimento': 'separador'}}, sal / 'separador.pt')
    # ONNX: promedio de los 3 con la normalización dentro
    class Conjunto(nn.Module):
        def __init__(s):
            super().__init__(); s.rs = nn.ModuleList(finales); s.register_buffer('mu', torch.from_numpy(mu)); s.register_buffer('sd', torch.from_numpy(sd))
        def forward(s, x):
            x = (x - s.mu) / s.sd
            return sum(r(x) for r in s.rs) / len(s.rs)
    c = Conjunto().eval(); (AQUI / 'modelo').mkdir(exist_ok=True)
    ruta = AQUI / 'modelo' / 'dispositor-separador.onnx'
    torch.onnx.export(c, torch.zeros(5, 31), str(ruta), input_names=['rasgos'], output_names=['corte'], dynamic_axes={'rasgos': {0: 'pares'}, 'corte': {0: 'pares'}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    a = c(torch.from_numpy(X[:50])).detach().numpy(); b = ort.InferenceSession(str(ruta), providers=['CPUExecutionProvider']).run(None, {'rasgos': X[:50]})[0]
    print('ONNX', ruta.stat().st_size, 'bytes; diferencia con PyTorch', float(np.abs(a - b).max()))
