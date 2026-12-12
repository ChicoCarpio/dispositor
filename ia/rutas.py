import os as _os
from pathlib import Path as _Path
# Datos de entrenamiento y bancos de páginas (no forman parte del repositorio): carpeta de DISPOSITOR_DATOS
DATOS = _Path(_os.environ.get('DISPOSITOR_DATOS', 'datos'))
