"""Dibuja las cajas y el orden de las páginas sintéticas encima de la imagen, para revisarlas a ojo.
Uso: py ver_sintetico.py <carpeta> [id ...]   -> <carpeta>/<id>.control.jpg
"""
import importlib.util
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('borrador', AQUI.parent.parent / 'banco' / 'borrador.py')
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

carpeta = Path(sys.argv[1])
ids = sys.argv[2:] or sorted(p.stem for p in carpeta.glob('s*.json'))
for pid in ids:
    d = json.loads((carpeta / f'{pid}.json').read_text(encoding='utf-8'))
    B.dibujar(carpeta / f'{pid}.png', d['bloques'], carpeta / f'{pid}.control.jpg')
print(len(ids), 'imágenes de control')
