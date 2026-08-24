"""Tests unitarios del pipeline modeling: split, pipelines sklearn y entrenamiento de los 5 modelos.

Todos los tests usan DataFrames construidos en memoria.
No requieren que el pipeline Kedro haya sido ejecutado previamente.
No requieren acceso a los ficheros CSV del dataset real.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from tfg_depositos.pipelines.modeling.nodes import (
    build_full_pipeline,
    build_preprocessor,
    combine_metrics,
    get_feature_columns,
    split_data,
    train_all_models,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

_MODELING_PARAMS = {
    "test_size": 0.2,
    "random_state": 42,
    "positive_label": 1,
    "models_to_train": ["dummy", "lr", "dt", "rf", "hgb"],
}

_SCENARIO_PRE = {
    "name": "pre_campaign",
    "exclude_columns": ["y", "target", "duration"],
    "uses_duration": False,
}

_SCENARIO_POST = {
    "name": "post_contact",
    "exclude_columns": ["y", "target"],
    "uses_duration": True,
}


def _make_processed_df(n_rows: int = 100, positive_rate: float = 0.12) -> pd.DataFrame:
    """Construye un DataFrame en formato bank_processed con todas las columnas."""
    rng = np.random.default_rng(42)
    n_pos = max(2, int(n_rows * positive_rate))
    n_neg = n_rows - n_pos

    target = np.array([1] * n_pos + [0] * n_neg)
    rng.shuffle(target)

    return pd.DataFrame({
        "age":            rng.integers(18, 95, size=n_rows).astype(float),
        "job":            rng.choice(["admin.", "technician", "blue-collar", "retired"], size=n_rows),
        "marital":        rng.choice(["married", "single", "divorced"], size=n_rows),
        "education":      rng.choice(["university.degree", "high.school", "unknown"], size=n_rows),
        "default":        rng.choice(["no", "unknown"], size=n_rows),
        "housing":        rng.choice(["yes", "no"], size=n_rows),
        "loan":           rng.choice(["yes", "no"], size=n_rows),
        "contact":        rng.choice(["cellular", "telephone"], size=n_rows),
        "month":          rng.choice(["may", "jun", "aug", "nov"], size=n_rows),
        "day_of_week":    rng.choice(["mon", "tue", "wed", "thu", "fri"], size=n_rows),
        "duration":       rng.integers(5, 600, size=n_rows).astype(float),
        "campaign":       rng.integers(1, 10, size=n_rows).astype(float),
        "pdays":          rng.choice([999, 3, 6, 12], size=n_rows).astype(float),
        "previous":       rng.integers(0, 5, size=n_rows).astype(float),
        "poutcome":       rng.choice(["nonexistent", "success", "failure"], size=n_rows),
        "emp.var.rate":   rng.uniform(-3.5, 1.5, size=n_rows),
        "cons.price.idx": rng.uniform(92.0, 94.8, size=n_rows),
        "cons.conf.idx":  rng.uniform(-50.0, -26.0, size=n_rows),
        "euribor3m":      rng.uniform(0.6, 5.1, size=n_rows),
        "nr.employed":    rng.uniform(4963.0, 5228.0, size=n_rows),
        "y":              rng.choice(["yes", "no"], size=n_rows,
                                     p=[positive_rate, 1 - positive_rate]),
        "target":         target.astype(int),
    })


@pytest.fixture
def processed_df() -> pd.DataFrame:
    return _make_processed_df(n_rows=100)


@pytest.fixture
def train_test_dfs(processed_df):
    train, test = split_data(processed_df, _MODELING_PARAMS)
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: split preserva la proporción de clase positiva
# ─────────────────────────────────────────────────────────────────────────────

def test_split_preserves_target_ratio(processed_df):
    train, test = split_data(processed_df, _MODELING_PARAMS)
    full_rate = processed_df["target"].mean()
    train_rate = train["target"].mean()
    test_rate = test["target"].mean()
    assert abs(train_rate - full_rate) < 0.05, (
        f"Tasa positiva train ({train_rate:.3f}) se aleja demasiado del total ({full_rate:.3f})"
    )
    assert abs(test_rate - full_rate) < 0.05, (
        f"Tasa positiva test ({test_rate:.3f}) se aleja demasiado del total ({full_rate:.3f})"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: train_data y test_data contienen la columna target
# ─────────────────────────────────────────────────────────────────────────────

def test_split_outputs_contain_target(train_test_dfs):
    train, test = train_test_dfs
    assert "target" in train.columns, "train_data no contiene 'target'"
    assert "target" in test.columns, "test_data no contiene 'target'"


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: y y target nunca llegan a features — escenario pre_campaign
# ─────────────────────────────────────────────────────────────────────────────

def test_y_and_target_never_in_features_pre(train_test_dfs):
    train, _ = train_test_dfs
    numerical, categorical = get_feature_columns(train, _SCENARIO_PRE["exclude_columns"])
    all_features = set(numerical) | set(categorical)
    assert "y" not in all_features, "'y' llegó a columnas de features en pre_campaign"
    assert "target" not in all_features, "'target' llegó a columnas de features en pre_campaign"


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: y y target nunca llegan a features — escenario post_contact
# ─────────────────────────────────────────────────────────────────────────────

def test_y_and_target_never_in_features_post(train_test_dfs):
    train, _ = train_test_dfs
    numerical, categorical = get_feature_columns(train, _SCENARIO_POST["exclude_columns"])
    all_features = set(numerical) | set(categorical)
    assert "y" not in all_features, "'y' llegó a columnas de features en post_contact"
    assert "target" not in all_features, "'target' llegó a columnas de features en post_contact"


# ─────────────────────────────────────────────────────────────────────────────
# Test 5: duration está excluida en pre_campaign
# ─────────────────────────────────────────────────────────────────────────────

def test_duration_excluded_in_pre_campaign(train_test_dfs):
    train, _ = train_test_dfs
    numerical, categorical = get_feature_columns(train, _SCENARIO_PRE["exclude_columns"])
    all_features = set(numerical) | set(categorical)
    assert "duration" not in all_features, (
        "'duration' no debe estar en features de pre_campaign (leakage temporal)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 6: duration está incluida en post_contact
# ─────────────────────────────────────────────────────────────────────────────

def test_duration_included_in_post_contact(train_test_dfs):
    train, _ = train_test_dfs
    numerical, categorical = get_feature_columns(train, _SCENARIO_POST["exclude_columns"])
    all_features = set(numerical) | set(categorical)
    assert "duration" in all_features, (
        "'duration' debe estar en features de post_contact"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 7: build_preprocessor devuelve un ColumnTransformer
# ─────────────────────────────────────────────────────────────────────────────

def test_build_preprocessor_returns_column_transformer():
    preprocessor = build_preprocessor(
        numerical_cols=["age", "duration"],
        categorical_cols=["job", "marital"],
    )
    assert isinstance(preprocessor, ColumnTransformer)
    transformer_names = [t[0] for t in preprocessor.transformers]
    assert "numerical" in transformer_names
    assert "categorical" in transformer_names


# ─────────────────────────────────────────────────────────────────────────────
# Test 8: build_full_pipeline devuelve un sklearn Pipeline con 2 pasos
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model_name", ["dummy", "lr", "dt", "rf", "hgb"])
def test_build_full_pipeline_returns_sklearn_pipeline(model_name):
    pipeline = build_full_pipeline(
        model_name=model_name,
        numerical_cols=["age", "campaign"],
        categorical_cols=["job"],
        random_state=42,
    )
    assert isinstance(pipeline, Pipeline)
    step_names = [s[0] for s in pipeline.steps]
    assert step_names == ["preprocessor", "classifier"], (
        f"Pipeline steps incorrectos para '{model_name}': {step_names}"
    )
    assert isinstance(pipeline.named_steps["preprocessor"], ColumnTransformer)


# ─────────────────────────────────────────────────────────────────────────────
# Test 9: todos los modelos entrenados son sklearn Pipelines ajustados
# ─────────────────────────────────────────────────────────────────────────────

def test_all_trained_models_are_full_pipelines(train_test_dfs):
    train, test = train_test_dfs
    _, model_dict = train_all_models(train, test, _SCENARIO_PRE, _MODELING_PARAMS)
    expected_keys = {"dummy", "lr", "dt", "rf", "hgb"}
    assert set(model_dict.keys()) == expected_keys, (
        f"Claves del model_dict incorrectas: {set(model_dict.keys())}"
    )
    # Reconstruir X_test con las mismas features que se usaron en el entrenamiento
    numerical, categorical = get_feature_columns(train, _SCENARIO_PRE["exclude_columns"])
    X_test = test[numerical + categorical]
    for name, pipeline in model_dict.items():
        assert isinstance(pipeline, Pipeline), f"'{name}' no es un sklearn Pipeline"
        step_names = [s[0] for s in pipeline.steps]
        assert step_names == ["preprocessor", "classifier"], (
            f"Pasos incorrectos en pipeline '{name}': {step_names}"
        )
        preds = pipeline.predict(X_test)
        assert preds.shape[0] == len(test), (
            f"Pipeline '{name}' no produce predicciones del tamaño correcto"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test 10: metrics_summary tiene las columnas requeridas
# ─────────────────────────────────────────────────────────────────────────────

def test_metrics_summary_has_required_columns(train_test_dfs):
    train, test = train_test_dfs
    metrics_pre, _ = train_all_models(train, test, _SCENARIO_PRE, _MODELING_PARAMS)
    metrics_post, _ = train_all_models(train, test, _SCENARIO_POST, _MODELING_PARAMS)
    summary = combine_metrics(metrics_pre, metrics_post)

    required_cols = {
        "scenario", "model_name",
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "n_train", "n_test",
        "positive_rate_train", "positive_rate_test",
        "uses_duration", "class_weight_used",
    }
    missing = required_cols - set(summary.columns)
    assert not missing, f"Columnas requeridas ausentes en metrics_summary: {missing}"

    assert len(summary) == 10, (
        f"metrics_summary debe tener 10 filas (5 modelos × 2 escenarios), "
        f"tiene {len(summary)}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 11: valores de métricas dentro del rango [0, 1]
# ─────────────────────────────────────────────────────────────────────────────

def test_metric_values_in_valid_range(train_test_dfs):
    train, test = train_test_dfs
    metrics_pre, _ = train_all_models(train, test, _SCENARIO_PRE, _MODELING_PARAMS)
    metrics_post, _ = train_all_models(train, test, _SCENARIO_POST, _MODELING_PARAMS)
    summary = combine_metrics(metrics_pre, metrics_post)

    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        col = summary[metric]
        assert col.between(0.0, 1.0).all(), (
            f"Valores fuera de [0,1] en métrica '{metric}': "
            f"min={col.min():.4f}, max={col.max():.4f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test 12: pipeline completo de extremo a extremo sin errores
# ─────────────────────────────────────────────────────────────────────────────

def test_pipeline_runs_end_to_end():
    df = _make_processed_df(n_rows=200, positive_rate=0.15)
    train, test = split_data(df, _MODELING_PARAMS)

    metrics_pre, models_pre = train_all_models(train, test, _SCENARIO_PRE, _MODELING_PARAMS)
    metrics_post, models_post = train_all_models(train, test, _SCENARIO_POST, _MODELING_PARAMS)
    summary = combine_metrics(metrics_pre, metrics_post)

    assert isinstance(summary, pd.DataFrame)
    assert len(summary) == 10
    assert set(models_pre.keys()) == {"dummy", "lr", "dt", "rf", "hgb"}
    assert set(models_post.keys()) == {"dummy", "lr", "dt", "rf", "hgb"}

    pre_scenarios = summary[summary["uses_duration"] == False]
    post_scenarios = summary[summary["uses_duration"] == True]
    assert len(pre_scenarios) == 5
    assert len(post_scenarios) == 5


# ─────────────────────────────────────────────────────────────────────────────
# Test 13: los datos originales no se modifican durante el entrenamiento
# ─────────────────────────────────────────────────────────────────────────────

def test_raw_data_not_modified(processed_df):
    original_shape = processed_df.shape
    original_checksum = processed_df["target"].sum()

    train, test = split_data(processed_df, _MODELING_PARAMS)
    train_all_models(train, test, _SCENARIO_PRE, _MODELING_PARAMS)

    assert processed_df.shape == original_shape, (
        "split_data o train_all_models modificó el DataFrame original"
    )
    assert processed_df["target"].sum() == original_checksum, (
        "La columna 'target' del DataFrame original fue alterada"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test adicional: leakage guard lanza ValueError si target llega a features
# ─────────────────────────────────────────────────────────────────────────────

def test_leakage_guard_raises_on_target_in_features(processed_df):
    # exclude_columns sin 'target' → debe detectar leakage
    bad_exclude = ["y", "duration"]
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        get_feature_columns(processed_df, bad_exclude)
