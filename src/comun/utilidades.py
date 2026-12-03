"""Funciones comunes: configuración, rutas relativas a la raíz del proyecto y carpetas de resultados."""
import sys
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]      # src/comun/utilidades.py -> raíz del proyecto
SRC = RAIZ / "src"


def activar_codigo():
    """Permite importar los módulos de todas las carpetas de src/ (comun, 1_datos, 2_modelo_sencillo, ...)."""
    for carpeta in sorted(SRC.iterdir()):
        if carpeta.is_dir() and str(carpeta) not in sys.path:
            sys.path.insert(0, str(carpeta))


def cargar_config(nombre: str = "config.yaml") -> dict:
    with open(RAIZ / "configs" / nombre, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta(*partes: str) -> Path:
    """Devuelve una ruta absoluta construida desde la raíz del proyecto."""
    return RAIZ.joinpath(*partes)


def carpeta(clave: str) -> Path:
    """Carpeta de un tipo de resultado (ver `carpetas_resultados` en configs/config.yaml). La crea si no existe."""
    p = ruta(cargar_config()["carpetas_resultados"][clave])
    p.mkdir(parents=True, exist_ok=True)
    return p
