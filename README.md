# Dispositor

**Dispositor** (latín: el que dispone, de *dispositio*, el orden de las partes) reconstruye la estructura de una página: marca sus bloques (título, párrafo, lista, tabla, imagen, pie de foto, encabezado o pie de página), los clasifica y da el orden de lectura. Con eso, el texto reconocido sale con párrafos, Markdown (tablas por celdas) y Word.

En [Mini Cookies](https://www.minicookies.net) actúa en el reconocimiento de texto (OCR), después de **Versus** (líneas) y **Librarius** (letras), solo cuando se elige **«Esfuerzo: Alto»**. Corre entero en el navegador: la página no sale de la computadora. Cómo funciona, con un diagrama: [guía de Dispositor](https://www.minicookies.net/guias/dispositor-estructura-de-pagina).

## Dispositor Phone V1 (publicado el 2026-12-09)
Son tres modelos que trabajan juntos, todos entrenados desde cero, sin pesos de terceros:

| Parte | Archivo | Qué hace | SHA-256 |
|---|---|---|---|
| Zonas | [`modelo/dispositor-phone-v1.onnx`](modelo/dispositor-phone-v1.onnx) (4,6 MB) | U-Net de 7 clases: marca las zonas de la página a 768 px | `94b1ab4b2911041b37596b6635335bdf115d3491dadc49642d1fa1fa18db06f9` |
| Separador | [`modelo/dispositor-phone-v1-separador.onnx`](modelo/dispositor-phone-v1-separador.onnx) (36 KB) | Red pequeña de 31 rasgos: decide si una línea abre un bloque nuevo | `df590d1740646244165876333dafa6689bbe18f9ea8a1755b46ec3cad9af8643` |
| Clases | [`modelo/dispositor-phone-v1-clases.onnx`](modelo/dispositor-phone-v1-clases.onnx) (44 KB) | Red pequeña de 43 rasgos: clase de cada bloque (párrafo, título, lista, pie de foto) | `207fcbac742473b8c6c8da8273e988443ce4aa4e305da9b991f62055ba5bc66a` |

## Cómo trabaja
La red de imagen sola agrupaba mal los bloques de páginas reales, así que Dispositor es un **híbrido**:
1. La red de zonas marca dónde hay títulos, párrafos, listas, tablas, imágenes, pies de foto y encabezados.
2. El código asigna a esas zonas las líneas que encontró Versus, junta fórmulas, ecuaciones numeradas y glosarios, y descarta tablas falsas (por ejemplo, bibliografías).
3. El separador decide dónde empieza cada bloque y el clasificador, de qué tipo es (con umbrales altos: ante la duda, deja el resultado de las reglas).
4. El orden de lectura sale de un corte X-Y por bloques, que es código clásico.

Si cualquier modelo falla, el texto queda en el orden de líneas de siempre. El orquestador del sitio es [`assets/js/dispositor.js`](https://github.com/ChicoCarpio/MiniCookies-Home/blob/main/assets/js/dispositor.js); su versión de referencia en Python está en `ia/hibrido.py`.

## Datos de entrenamiento
- **Zonas:** páginas sintéticas dibujadas por un generador propio (`generador/`): de 1 a 3 columnas, títulos, párrafos, listas, tablas, figuras, pies de foto, encabezados y pies de página. El texto viene de libros de dominio público de Project Gutenberg en 6 idiomas, con tipografías de Google Fonts (OFL y Apache) y defectos de escáner simulados. Después se afinó con páginas reales.
- **Separador y clases:** rasgos numéricos de 384 páginas reales de 166 documentos anotadas a mano por el autor: libros y tesis de dominio público o con licencia abierta **sin «compartir igual»** (HAL CC0, CC BY y Licence Ouverte 2.0 de Etalab, OpenStax, Firenze University Press, Ariadna Ediciones, Edizioni Ca’ Foscari y escaneos de dominio público). La lista completa de documentos está en los [créditos del sitio](https://www.minicookies.net/creditos).
- Las páginas, las imágenes y los PDF no se publican en este repositorio.

## Resultados
- **Validación cruzada por página** (386 páginas): agrupar líneas en bloques, F1 de pares 0,937; bloques exactos 0,762; clase 0,905 (párrafos 0,92, títulos 0,87, listas 0,91, pies de foto 0,82).
- **Páginas retenidas** (22 páginas que nunca entrenan): pares 0,999, clase 0,986, orden de lectura 1,000.
- **Documentos nuevos** (50 páginas de 41 documentos que ningún modelo vio, PDF con texto digital): títulos 0,84, listas 0,94, pies de foto 1,00, encabezados y pies fuera del texto 0,92.

## Qué hay aquí
- `modelo/`: los tres modelos publicados, con los datos de autor y la licencia dentro de cada archivo (`metadata_props`).
- `ia/modelo_dispositor.py`: la red de zonas. `ia/datos.py` y `ia/entrenar.py`: entrenamiento con páginas sintéticas. `ia/hibrido.py`, `ia/separador.py`, `ia/separador_datos.py`, `ia/clases_bloque.py`, `ia/entrenar_separador.py` y `ia/entrenar_clases.py`: el híbrido, sus rasgos y su entrenamiento. `ia/evaluar*.py` y `ia/ajustar.py`: mediciones. `ia/exportar_onnx.py`: la exportación a ONNX.
- `generador/`: el generador de páginas sintéticas (`generar_paginas.mjs`, con Playwright) y la preparación de sus textos.
- Las rutas de los datos se leen de variables de entorno (`DISPOSITOR_DATOS` y otras). Las degradaciones de escáner son las de Versus (`paginas.py`), que no está en este repositorio.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.2](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**: no se permite copiarlos para otro uso, redistribuirlos, modificarlos, reentrenarlos ni usarlos para entrenar otros modelos sin permiso escrito. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Dispositor** rebuilds the structure of a page (title, paragraph, list, table, image, caption, header or footer blocks, and reading order) so recognized text comes out with paragraphs, Markdown and Word. On Mini Cookies it runs in text recognition (OCR) with **"Effort: High"**, fully inside the browser.

- Three in-house models trained from scratch: a 7-class U-Net for zones, a small line separator (31 features) and a block classifier (43 features). A hybrid with classic code assigns lines to zones and computes the reading order (X-Y cut).
- Zones trained on synthetic pages (public-domain Project Gutenberg text, OFL/Apache fonts); separator and classifier on 384 real pages from 166 public-domain or openly licensed documents, without share-alike licenses.
- Cross-validation: line grouping F1 0.937, exact blocks 0.762, block class 0.905; held-out pages: reading order 1.000.
- License: [Mini Cookies Source Code and Models License 1.2](LICENSE.md) (source-available, not open source). The code may be read and studied; the models may only be used inside the tools of minicookies.net: without written permission you may not copy them for other uses, redistribute, modify or retrain them, or use them to train other models. The Spanish text of the license prevails.
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
