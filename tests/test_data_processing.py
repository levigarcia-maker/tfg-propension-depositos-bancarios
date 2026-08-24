"""Tests unitarios del pipeline data_processing.

Todos los tests usan un DataFrame de muestra construido en memoria.
No requieren que el pipeline haya sido ejecutado previamente.
"""
import pytest
import pandas as pd


@pytest.fixture
def sample_df():
    """DataFrame mínimo con la estructura completa del dataset real."""
    return pd.DataFrame({
        "age":           [30, 45, 25, 60],
        "job":           ["admin.", "blue-collar", "technician", "retired"],
        "marital":       ["married", "single", "divorced", "married"],
        "education":     ["university.degree", "basic.4y", "high.school", "unknown"],
        "default":       ["no", "no", "unknown", "no"],
        "housing":       ["yes", "no", "yes", "no"],
        "loan":          ["no", "no", "no", "yes"],
        "contact":       ["telephone", "cellular", "cellular", "cellular"],
        "month":         ["may", "jun", "nov", "aug"],
        "day_of_week":   ["mon", "tue", "fri", "wed"],
        "duration":      [120, 45, 300, 60],
        "campaign":      [1, 2, 1, 3],
        "pdays":         [999, 999, 5, 999],
        "previous":      [0, 0, 1, 0],
        "poutcome":      ["nonexistent", "nonexistent", "success", "nonexistent"],
        "emp.var.rate":  [-1.8, 1.4, -3.4, 1.1],
        "cons.price.idx":[93.2, 94.1, 92.8, 93.9],
        "cons.conf.idx": [-46.2, -36.1, -50.8, -42.0],
        "euribor3m":     [1.3, 4.9, 0.7, 4.1],
        "nr.employed":   [5099.1, 5228.1, 4963.6, 5195.8],
        "y":             ["no", "no", "yes", "no"],
    })


def test_validate_and_enrich_crea_columna_target(sample_df):
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    result = validate_and_enrich(sample_df, "y", "yes")
    assert "target" in result.columns


def test_target_tiene_solo_0_y_1(sample_df):
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    result = validate_and_enrich(sample_df, "y", "yes")
    assert set(result["target"].unique()).issubset({0, 1})


def test_target_mapeo_correcto(sample_df):
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    result = validate_and_enrich(sample_df, "y", "yes")
    assert result.loc[result["y"] == "yes", "target"].eq(1).all()
    assert result.loc[result["y"] == "no",  "target"].eq(0).all()


def test_dataset_crudo_no_es_modificado(sample_df):
    """validate_and_enrich opera sobre una copia; no modifica el DataFrame de entrada."""
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    original_cols = list(sample_df.columns)
    validate_and_enrich(sample_df, "y", "yes")
    assert list(sample_df.columns) == original_cols
    assert "target" not in sample_df.columns


def test_no_hay_train_test_split_en_bank_processed(sample_df):
    """El output conserva todas las filas del input — no se hace split."""
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    result = validate_and_enrich(sample_df, "y", "yes")
    assert len(result) == len(sample_df)


def test_no_hay_columnas_de_encoding(sample_df):
    """No deben aparecer columnas de One-Hot Encoding en esta fase."""
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    result = validate_and_enrich(sample_df, "y", "yes")
    ohe_cols = [c for c in result.columns if "_yes" in c or "_no" in c or "__" in c]
    assert not ohe_cols, f"Columnas OHE inesperadas encontradas: {ohe_cols}"


def test_validate_and_enrich_falla_con_columna_faltante(sample_df):
    """Debe lanzar ValueError si falta una columna esperada del dataset."""
    from tfg_depositos.pipelines.data_processing.nodes import validate_and_enrich
    df_incompleto = sample_df.drop(columns=["age"])
    with pytest.raises(ValueError, match="Columnas faltantes"):
        validate_and_enrich(df_incompleto, "y", "yes")


def test_data_quality_summary_tiene_columnas_esperadas(sample_df):
    from tfg_depositos.pipelines.data_processing.nodes import compute_data_quality_summary
    result = compute_data_quality_summary(sample_df)
    for col in ["column", "dtype", "missing_count", "missing_pct", "n_unique"]:
        assert col in result.columns, f"Columna '{col}' ausente en el summary"


def test_unknown_summary_detecta_desconocidos(sample_df):
    """El sample_df tiene 'unknown' en columnas 'education' y 'default'."""
    from tfg_depositos.pipelines.data_processing.nodes import compute_unknown_summary
    result = compute_unknown_summary(sample_df)
    assert "column" in result.columns
    detected = set(result["column"].tolist())
    assert "education" in detected or "default" in detected


def test_pipeline_data_processing_no_esta_vacio():
    from tfg_depositos.pipelines.data_processing import create_pipeline
    pipeline = create_pipeline()
    assert len(pipeline.nodes) > 0, "El pipeline data_processing no debe estar vacío"
