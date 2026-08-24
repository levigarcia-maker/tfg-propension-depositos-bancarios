from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Registra todos los pipelines del proyecto.

    'reporting' se registra como pipeline con nombre propio pero se excluye
    de __default__: es una utilidad personal del autor (ver
    pipelines/reporting/nodes.py), no parte del análisis de datos. Solo se
    ejecuta si se invoca explícitamente con `kedro run --pipeline reporting`.
    """
    pipelines = find_pipelines()
    default_pipelines = {name: p for name, p in pipelines.items() if name != "reporting"}
    pipelines["__default__"] = sum(default_pipelines.values())
    return pipelines
