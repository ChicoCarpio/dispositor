"""Exporta Dispositor a ONNX para el navegador (fp32, con los datos de autor dentro) y comprueba que da lo mismo que PyTorch.
Entra «pagina» (1, 1, H, W), gris 0..1 (1 = papel), H y W múltiplos de 32; sale «mapa» (1, 7, H/2, W/2) con logits.
Uso: py exportar_onnx.py zonas    -> modelo/dispositor-zonas.onnx"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, __import__('os').environ.get('METADATOS_CODIGO', '.'))   # metadatos_modelo.py: datos de autor de los modelos
from modelo_dispositor import Dispositor  # noqa: E402
import metadatos_modelo as mm  # noqa: E402

nombre = sys.argv[1] if len(sys.argv) > 1 else 'zonas'


class Exportable(nn.Module):
    """Dispositor.forward sin el relleno ni el recorte (la entrada ya es múltiplo de 32)."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        m = self.m
        sube = lambda t: F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
        a0 = m.e1(m.entrada(x)); a1 = m.e2(F.max_pool2d(a0, 2)); a2 = m.e3(F.max_pool2d(a1, 2)); a3 = m.e4(F.max_pool2d(a2, 2)); a4 = m.e5(F.max_pool2d(a3, 2))
        d = m.d4(torch.cat([sube(a4), a3], 1)); d = m.d3(torch.cat([sube(d), a2], 1)); d = m.d2(torch.cat([sube(d), a1], 1)); d = m.d1(torch.cat([sube(d), a0], 1))
        return m.salida(d)


modelo = Dispositor()
modelo.load_state_dict(torch.load(AQUI / 'entrenamientos' / nombre / 'mejor.pt', map_location='cpu', weights_only=False)['modelo']); modelo.eval()
env = Exportable(modelo).eval()
SAL = AQUI / 'modelo'; SAL.mkdir(exist_ok=True)
ruta = SAL / f'dispositor-{nombre.lower()}.onnx'
torch.onnx.export(env, torch.zeros(1, 1, 256, 192), str(ruta), input_names=['pagina'], output_names=['mapa'],
                  dynamic_axes={'pagina': {2: 'alto', 3: 'ancho'}, 'mapa': {2: 'alto2', 3: 'ancho2'}}, opset_version=17, dynamo=False)
sha = mm.escribir_onnx(ruta, 'dispositor', nombre)
print(f'{ruta.name} {ruta.stat().st_size / 1e6:.2f} MB  SHA-256 {sha}')
import onnxruntime as ort  # noqa: E402
x = np.clip(np.random.default_rng(7).normal(0.85, 0.2, (1, 1, 768, 576)), 0, 1).astype(np.float32)
with torch.no_grad():
    a = modelo(torch.from_numpy(x)).numpy()
c = ort.InferenceSession(str(ruta), providers=['CPUExecutionProvider']).run(None, {'pagina': x})[0]
print('forma', a.shape, c.shape, ' máx. diferencia PyTorch vs ONNX: %.2e' % np.abs(a - c).max(), ' positivos', int((a > 0).sum()), int((c > 0).sum()))
import onnx
print({p.key: p.value[:50] for p in onnx.load(str(ruta)).metadata_props if p.key in ('nombre', 'experimento', 'clases', 'fecha')})
