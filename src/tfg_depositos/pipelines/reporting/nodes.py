"""Utilidad personal de consolidación — no forma parte del análisis de datos.

Copia las figuras/tablas ya generadas por los demás pipelines a una carpeta
externa al repositorio (`../memoria/`) donde el autor ensambla el documento
de la memoria del TFG. La ruta de destino es local a esa máquina y no existe
en un clon del repositorio; por eso este pipeline se registra con nombre
propio pero se excluye de __default__ (ver pipeline_registry.py) y solo se
ejecuta invocándolo explícitamente con `kedro run --pipeline reporting`.

Dos nodos independientes (sin dependencias de datos entre sí):
  consolidate_figures_node  -> copia PNGs de reports/figures/ a ../memoria/figures/
  consolidate_tables_node   -> copia CSVs de reports/tables/ y data/08_reporting/ a ../memoria/tables/

Ambos nodos leen params:reporting y retornan un DataFrame de metadatos con
status='copied'|'missing'. Si un archivo origen no existe, no lanza
excepción — lo registra como 'missing'.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_REPORTS_FIGURES = Path("reports") / "figures"
_MEMORIA_FIGURES = Path("..") / "memoria" / "figures"
_MEMORIA_TABLES = Path("..") / "memoria" / "tables"


def consolidate_figures(reporting: dict) -> pd.DataFrame:
    """Kedro node: copia figuras seleccionadas de reports/figures/ a memoria/figures/.

    Lee la lista de nombres de archivo de reporting['figures_to_copy'].
    Registra status='copied' o 'missing' por cada archivo.
    """
    _MEMORIA_FIGURES.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for filename in reporting.get("figures_to_copy", []):
        src = _REPORTS_FIGURES / filename
        dst = _MEMORIA_FIGURES / filename
        if src.exists():
            shutil.copy2(src, dst)
            status = "copied"
        else:
            logger.warning("Figura no encontrada: %s", src)
            status = "missing"
        rows.append({
            "filename": filename,
            "source": str(src),
            "destination": str(dst),
            "status": status,
        })

    result = pd.DataFrame(rows)
    copied = int((result["status"] == "copied").sum()) if not result.empty else 0
    logger.info(
        "consolidate_figures: %d/%d figuras copiadas a memoria/figures/",
        copied, len(rows),
    )
    return result


def consolidate_tables(reporting: dict) -> pd.DataFrame:
    """Kedro node: copia tablas seleccionadas a memoria/tables/.

    Lee la lista de rutas relativas de reporting['tables_to_copy'].
    Las rutas pueden ser de reports/tables/ o data/08_reporting/.
    Registra status='copied' o 'missing' por cada archivo.
    """
    _MEMORIA_TABLES.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for src_path_str in reporting.get("tables_to_copy", []):
        src = Path(src_path_str)
        filename = src.name
        dst = _MEMORIA_TABLES / filename
        if src.exists():
            shutil.copy2(src, dst)
            status = "copied"
        else:
            logger.warning("Tabla no encontrada: %s", src)
            status = "missing"
        rows.append({
            "filename": filename,
            "source": str(src),
            "destination": str(dst),
            "status": status,
        })

    result = pd.DataFrame(rows)
    copied = int((result["status"] == "copied").sum()) if not result.empty else 0
    logger.info(
        "consolidate_tables: %d/%d tablas copiadas a memoria/tables/",
        copied, len(rows),
    )
    return result
