"""Prepara los textos del generador de páginas sintéticas de Dispositor.

Solo libros de Project Gutenberg con `dominio_publico_cr == 'si'` y de la partición de entrenamiento
(manifiesto.jsonl del corpus de Librarius), en es, en, fr, de, it y pt. De cada libro saca párrafos
(texto corrido), títulos (líneas cortas sueltas) y frases (para listas, pies de foto y celdas).

Salida: <DISPOSITOR_DATOS>/sintetico/textos.json  {idioma: {parrafos, titulos, frases, libros}}
Uso: py preparar_textos.py [--libros 120]
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

RAIZ = Path(os.environ.get('LIBROS', 'libros'))          # catálogo de libros descargados (manifiesto con licencia por libro)
DESTINO = Path(os.environ.get('DISPOSITOR_DATOS', 'datos')) / 'sintetico'
IDIOMAS = ['es', 'en', 'fr', 'de', 'it', 'pt']
MAYUS = 'A-ZÁÉÍÓÚÜÑÀÈÌÒÙÂÊÎÔÛÇÄËÏÖ'
FIN_FRASE = re.compile(rf'(?<=[.!?»”])\s+(?=[{MAYUS}¿¡«“"])')


def cuerpo(texto):
    """Quita el encabezado y el pie de licencia de Project Gutenberg."""
    a = re.search(r'\*\*\* ?START OF[^\n]*\n', texto)
    b = re.search(r'\*\*\* ?END OF', texto)
    return texto[a.end() if a else 0: b.start() if b else len(texto)]


def limpiar(p):
    p = re.sub(r'\s+', ' ', p.replace('_', '')).strip()
    return p


def extraer(texto):
    parrafos, titulos, frases = [], [], []
    for bruto in re.split(r'\n\s*\n', cuerpo(texto)):
        lineas = [l for l in bruto.split('\n') if l.strip()]
        if not lineas:
            continue
        if any(l.startswith('    ') for l in lineas):          # verso, citas con sangría, tablas de texto
            continue
        p = limpiar(' '.join(lineas))
        if re.search(r'[\[\]{}*<>|=]|http|www\.', p):
            continue
        letras = sum(c.isalpha() for c in p)
        if len(p) == 0 or letras / len(p) < 0.78:
            continue
        if (len(lineas) == 1 and 3 <= len(p) <= 60 and not p.endswith(('.', ',', ';', ':', '!', '?', '»', '”'))
                and not re.match(r'[-–—¿¡«“"\'(]', p) and not re.search(r'[!?]', p) and len(p.split()) <= 9):
            titulos.append(p)
            continue
        if 150 <= len(p) <= 1400 and not p.isupper():
            parrafos.append(p)
            for f in FIN_FRASE.split(p):
                if 28 <= len(f) <= 110 and f[0].isupper():
                    frases.append(f)
    return parrafos, titulos, frases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--libros', type=int, default=120)
    a = ap.parse_args()
    rng = random.Random(7)
    libros = {i: [] for i in IDIOMAS}
    for linea in open(RAIZ / 'manifiesto.jsonl', encoding='utf-8'):
        r = json.loads(linea)
        if (r.get('fuente') == 'Project Gutenberg' and r.get('estado') == 'ok' and r.get('dominio_publico_cr') == 'si'
                and r.get('particion') == 'entrenamiento' and r.get('idioma') in libros):
            libros[r['idioma']].append(r)
    salida = {}
    for idioma, lista in libros.items():
        rng.shuffle(lista)
        parrafos, titulos, frases, usados = [], [], [], []
        for r in lista[:a.libros]:
            ruta = RAIZ / r['ruta']
            if not ruta.exists():
                continue
            p, t, f = extraer(ruta.read_text(encoding='utf-8', errors='replace'))
            # Como mucho 600 párrafos por libro: así no manda un solo libro.
            rng.shuffle(p)
            parrafos += p[:600]
            titulos += t[:60]
            frases += f[:400]
            usados.append(r['id'])
        rng.shuffle(parrafos)
        salida[idioma] = {'parrafos': parrafos[:25000], 'titulos': list(dict.fromkeys(titulos))[:4000],
                          'frases': frases[:20000], 'libros': usados}
        print(idioma, len(lista), 'libros disponibles;', len(usados), 'usados;', len(salida[idioma]['parrafos']),
              'párrafos,', len(salida[idioma]['titulos']), 'títulos,', len(salida[idioma]['frases']), 'frases')
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / 'textos.json').write_text(json.dumps(salida, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
