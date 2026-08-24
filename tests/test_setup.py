"""Tests de verificación del setup del proyecto."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent


def test_dataset_principal_existe():
    """El dataset principal debe estar en data/01_raw/."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    assert filepath.exists(), f"Dataset no encontrado en {filepath}"


def test_dataset_tiene_forma_correcta():
    """El dataset debe tener 41188 filas y 21 columnas."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    df = pd.read_csv(filepath, sep=";")
    assert df.shape == (41188, 21), f"Forma esperada (41188, 21), obtenida {df.shape}"


def test_dataset_tiene_columnas_esperadas():
    """Todas las columnas del Bank Marketing Dataset deben estar presentes."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    df = pd.read_csv(filepath, sep=";")
    expected = [
        "age", "job", "marital", "education", "default", "housing", "loan",
        "contact", "month", "day_of_week", "duration", "campaign", "pdays",
        "previous", "poutcome", "emp.var.rate", "cons.price.idx",
        "cons.conf.idx", "euribor3m", "nr.employed", "y",
    ]
    missing = [c for c in expected if c not in df.columns]
    assert not missing, f"Columnas faltantes: {missing}"


def test_variable_objetivo_es_binaria():
    """La variable y solo debe tener valores 'yes' y 'no'."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    df = pd.read_csv(filepath, sep=";")
    valores = set(df["y"].unique())
    assert valores == {"yes", "no"}, f"Valores inesperados en y: {valores}"


def test_dataset_esta_desbalanceado():
    """El dataset debe estar desbalanceado (mayoría 'no')."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    df = pd.read_csv(filepath, sep=";")
    pct_yes = (df["y"] == "yes").mean()
    assert pct_yes < 0.20, f"Se esperaba <20% de 'yes', obtenido {pct_yes:.1%}"


def test_duration_column_existe():
    """La columna duration debe estar presente para gestionar los dos escenarios."""
    filepath = PROJECT_ROOT / "data" / "01_raw" / "bank-additional-full.csv"
    df = pd.read_csv(filepath, sep=";")
    assert "duration" in df.columns


def test_catalog_yml_existe():
    """El archivo de catálogo de Kedro debe existir."""
    catalog_path = PROJECT_ROOT / "conf" / "base" / "catalog.yml"
    assert catalog_path.exists(), f"catalog.yml no encontrado en {catalog_path}"


def test_parameters_yml_existe():
    """El archivo de parámetros de Kedro debe existir."""
    params_path = PROJECT_ROOT / "conf" / "base" / "parameters.yml"
    assert params_path.exists(), f"parameters.yml no encontrado en {params_path}"


def test_pipelines_importables():
    """Los pipelines implementados deben ser importables sin errores."""
    from tfg_depositos.pipelines.data_processing import create_pipeline as dp
    from tfg_depositos.pipelines.modeling import create_pipeline as mod

    for fn in [dp, mod]:
        pipeline = fn()
        assert hasattr(pipeline, "nodes"), f"{fn.__module__} no devuelve un Pipeline válido"
