"""Tests unitarios del pipeline interpretation: importancia de variables y análisis de propensión.

Todos los tests usan DataFrames y modelos construidos en memoria.
No requieren pipeline Kedro ejecutado ni acceso a ficheros CSV del dataset real.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from tfg_depositos.pipelines.modeling.nodes import build_full_pipeline, get_feature_columns

# ─────────────────────────────────────────────────────────────────────────────
# Constantes de escenario
# ─────────────────────────────────────────────────────────────────────────────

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
_INTERPRETATION_PARAMS = {
    "n_deciles": 5,
    "permutation_importance_n_repeats": 2,
    "random_state": 42,
    "top_n_features": 10,
}

# ─────────────────────────────────────────────────────────────────────────────
# Fixture: DataFrame sintético en formato bank_processed
# ─────────────────────────────────────────────────────────────────────────────

def _make_processed_df(n_rows: int = 200, positive_rate: float = 0.15) -> pd.DataFrame:
    """Construye un DataFrame sintético con todas las columnas de bank_processed.

    euribor3m tiene señal fuerte (positivos: rango alto, negativos: rango bajo)
    para garantizar que los modelos discriminen bien en tests de propensión.
    """
    rng = np.random.default_rng(42)
    n_pos = max(4, int(n_rows * positive_rate))
    n_neg = n_rows - n_pos
    target = np.array([1] * n_pos + [0] * n_neg)
    # euribor3m: señal fuerte — positivos en rango alto, negativos en rango bajo
    euribor = np.concatenate([
        rng.uniform(3.8, 5.1, size=n_pos),   # positivos: euribor alto
        rng.uniform(0.6, 2.0, size=n_neg),   # negativos: euribor bajo
    ])
    rng.shuffle(target)
    # Reordenar euribor para que coincida con el shuffle de target
    idx = np.argsort(np.argsort(target))  # permutación inversa no disponible; usar correlación directa
    # Construir euribor alineado: positivos tienen euribor alto
    euribor_aligned = np.where(target == 1,
                               rng.uniform(3.8, 5.1, size=n_rows),
                               rng.uniform(0.6, 2.0, size=n_rows))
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
        "euribor3m":      euribor_aligned,
        "nr.employed":    rng.uniform(4963.0, 5228.0, size=n_rows),
        "y":              ["yes" if t == 1 else "no" for t in target],
        "target":         target.astype(int),
    })


def _fit_models(df_train: pd.DataFrame, scenario: dict) -> dict:
    """Entrena los 5 modelos para un escenario dado sobre df_train."""
    exclude_cols = scenario["exclude_columns"]
    numerical, categorical = get_feature_columns(df_train, exclude_cols)
    X_train = df_train[numerical + categorical]
    y_train = df_train["target"]
    models = {}
    for name in ["dummy", "lr", "dt", "rf", "hgb"]:
        p = build_full_pipeline(name, numerical, categorical, random_state=42)
        p.fit(X_train, y_train)
        models[name] = p
    return models


@pytest.fixture(scope="module")
def train_df():
    df = _make_processed_df(n_rows=200)
    train, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])
    return train.reset_index(drop=True)


@pytest.fixture(scope="module")
def test_df():
    df = _make_processed_df(n_rows=200)
    _, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["target"])
    return test.reset_index(drop=True)


@pytest.fixture(scope="module")
def models_pre(train_df):
    return _fit_models(train_df, _SCENARIO_PRE)


@pytest.fixture(scope="module")
def models_post(train_df):
    return _fit_models(train_df, _SCENARIO_POST)


@pytest.fixture(scope="module")
def metrics_summary_df():
    return pd.DataFrame([
        {"scenario": "pre_campaign", "model_name": "dummy", "roc_auc": 0.51, "pr_auc": 0.15},
        {"scenario": "pre_campaign", "model_name": "lr",    "roc_auc": 0.80, "pr_auc": 0.46},
        {"scenario": "pre_campaign", "model_name": "dt",    "roc_auc": 0.63, "pr_auc": 0.19},
        {"scenario": "pre_campaign", "model_name": "rf",    "roc_auc": 0.78, "pr_auc": 0.39},
        {"scenario": "pre_campaign", "model_name": "hgb",   "roc_auc": 0.82, "pr_auc": 0.50},
        {"scenario": "post_contact", "model_name": "dummy", "roc_auc": 0.51, "pr_auc": 0.15},
        {"scenario": "post_contact", "model_name": "lr",    "roc_auc": 0.94, "pr_auc": 0.62},
        {"scenario": "post_contact", "model_name": "dt",    "roc_auc": 0.74, "pr_auc": 0.34},
        {"scenario": "post_contact", "model_name": "rf",    "roc_auc": 0.95, "pr_auc": 0.67},
        {"scenario": "post_contact", "model_name": "hgb",   "roc_auc": 0.96, "pr_auc": 0.70},
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_feature_importance
# ─────────────────────────────────────────────────────────────────────────────

from tfg_depositos.pipelines.interpretation.nodes import compute_feature_importance


def test_compute_feature_importance_returns_two_dataframes(models_pre, models_post, test_df):
    fi, pi = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    assert isinstance(fi, pd.DataFrame), "feature_importances_summary debe ser DataFrame"
    assert isinstance(pi, pd.DataFrame), "permutation_importance_summary debe ser DataFrame"


def test_feature_importances_has_expected_columns(models_pre, models_post, test_df):
    fi, _ = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    expected = {"scenario", "model_name", "feature", "importance", "importance_type"}
    assert expected.issubset(fi.columns.tolist()), (
        f"Columnas faltantes en feature_importances_summary: {expected - set(fi.columns)}"
    )


def test_feature_importances_excludes_dummy(models_pre, models_post, test_df):
    fi, _ = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    assert "dummy" not in fi["model_name"].unique(), (
        "dummy no debe aparecer en feature_importances_summary"
    )


def test_feature_importances_has_both_scenarios(models_pre, models_post, test_df):
    fi, _ = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    scenarios = set(fi["scenario"].unique())
    assert "pre_campaign" in scenarios, "pre_campaign debe estar en feature_importances_summary"
    assert "post_contact" in scenarios, "post_contact debe estar en feature_importances_summary"


def test_permutation_importance_has_expected_columns(models_pre, models_post, test_df):
    _, pi = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    expected = {"scenario", "model_name", "feature", "importance_mean", "importance_std"}
    assert expected.issubset(pi.columns.tolist()), (
        f"Columnas faltantes en permutation_importance_summary: {expected - set(pi.columns)}"
    )


def test_permutation_importance_includes_all_models(models_pre, models_post, test_df):
    _, pi = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    pre_models = set(pi[pi["scenario"] == "pre_campaign"]["model_name"].unique())
    expected_models = {"dummy", "lr", "dt", "rf", "hgb"}
    assert expected_models == pre_models, (
        f"Todos los modelos deben aparecer en permutation_importance. Faltantes: {expected_models - pre_models}"
    )


def test_permutation_importance_uses_original_feature_names(models_pre, models_post, test_df):
    _, pi = compute_feature_importance(models_pre, models_post, test_df, _INTERPRETATION_PARAMS)
    pre_features = set(pi[pi["scenario"] == "pre_campaign"]["feature"].unique())
    assert "numerical__age" not in pre_features, (
        "permutation_importance_summary debe usar nombres originales (no OHE expandidos)"
    )
    assert "age" in pre_features or "campaign" in pre_features, (
        "permutation_importance_summary debe contener nombres de columna originales como 'age'"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_propensity
# ─────────────────────────────────────────────────────────────────────────────

from tfg_depositos.pipelines.interpretation.nodes import compute_propensity


def test_compute_propensity_returns_two_dataframes(models_pre, metrics_summary_df, test_df):
    dec, gains = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    assert isinstance(dec, pd.DataFrame), "propensity_deciles debe ser DataFrame"
    assert isinstance(gains, pd.DataFrame), "gains_table debe ser DataFrame"


def test_propensity_deciles_has_expected_columns(models_pre, metrics_summary_df, test_df):
    dec, _ = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    expected = {"decile", "n_total", "n_positive", "conversion_rate", "lift", "best_model"}
    assert expected.issubset(dec.columns), (
        f"Columnas faltantes en propensity_deciles: {expected - set(dec.columns)}"
    )


def test_propensity_deciles_has_n_deciles_rows(models_pre, metrics_summary_df, test_df):
    dec, _ = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    n_deciles = _INTERPRETATION_PARAMS["n_deciles"]
    assert len(dec) == n_deciles, (
        f"propensity_deciles debe tener {n_deciles} filas, tiene {len(dec)}"
    )


def test_propensity_decile_1_has_highest_conversion(models_pre, metrics_summary_df, test_df):
    dec, _ = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    cr_d1 = dec.loc[dec["decile"] == 1, "conversion_rate"].values[0]
    cr_last = dec.loc[dec["decile"] == dec["decile"].max(), "conversion_rate"].values[0]
    assert cr_d1 >= cr_last, (
        f"El decil 1 debe tener mayor conversion_rate que el último. "
        f"Decil 1: {cr_d1:.3f}, último: {cr_last:.3f}"
    )


def test_gains_table_has_expected_columns(models_pre, metrics_summary_df, test_df):
    _, gains = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    expected = {"pct_customers_contacted", "pct_positives_captured", "lift_at_pct", "best_model"}
    assert expected.issubset(gains.columns), (
        f"Columnas faltantes en gains_table: {expected - set(gains.columns)}"
    )


def test_gains_table_starts_at_zero(models_pre, metrics_summary_df, test_df):
    _, gains = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    first_row = gains.iloc[0]
    assert first_row["pct_customers_contacted"] == 0.0
    assert first_row["pct_positives_captured"] == 0.0


def test_best_model_selected_by_roc_auc(models_pre, metrics_summary_df, test_df):
    dec, _ = compute_propensity(models_pre, metrics_summary_df, test_df, _INTERPRETATION_PARAMS)
    best_model_used = dec["best_model"].iloc[0]
    # En metrics_summary_df, el mejor modelo pre_campaign por roc_auc es 'hgb' (0.82)
    assert best_model_used == "hgb", (
        f"El mejor modelo debe ser 'hgb' (roc_auc=0.82 en fixture), se usó '{best_model_used}'"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: generate_interpretation_figures
# ─────────────────────────────────────────────────────────────────────────────

import tfg_depositos.pipelines.interpretation.nodes as _interp_nodes
from tfg_depositos.pipelines.interpretation.nodes import generate_interpretation_figures


@pytest.fixture
def small_fi_df():
    return pd.DataFrame([
        {"scenario": "pre_campaign", "model_name": "lr",  "feature": "numerical__age",     "importance": 0.5, "importance_type": "log_odds_abs"},
        {"scenario": "pre_campaign", "model_name": "lr",  "feature": "numerical__campaign", "importance": 0.3, "importance_type": "log_odds_abs"},
        {"scenario": "pre_campaign", "model_name": "rf",  "feature": "numerical__age",     "importance": 0.4, "importance_type": "tree_importance"},
        {"scenario": "pre_campaign", "model_name": "hgb", "feature": "numerical__age",     "importance": 0.6, "importance_type": "tree_importance"},
        {"scenario": "pre_campaign", "model_name": "dt",  "feature": "numerical__age",     "importance": 0.2, "importance_type": "tree_importance"},
    ])


@pytest.fixture
def small_pi_df():
    return pd.DataFrame([
        {"scenario": "pre_campaign", "model_name": "hgb", "feature": "age",     "importance_mean": 0.05, "importance_std": 0.01},
        {"scenario": "pre_campaign", "model_name": "hgb", "feature": "campaign", "importance_mean": 0.02, "importance_std": 0.005},
    ])


@pytest.fixture
def small_deciles_df():
    n_dec = 5
    return pd.DataFrame({
        "decile":          list(range(1, n_dec + 1)),
        "n_total":         [8] * n_dec,
        "n_positive":      [3, 2, 1, 1, 0],
        "conversion_rate": [0.375, 0.25, 0.125, 0.125, 0.0],
        "lift":            [3.0, 2.0, 1.0, 1.0, 0.0],
        "best_model":      ["hgb"] * n_dec,
    })


@pytest.fixture
def small_gains_df():
    return pd.DataFrame({
        "pct_customers_contacted": [0.0, 20.0, 40.0, 60.0, 80.0, 100.0],
        "pct_positives_captured":  [0.0, 42.9, 71.4, 85.7, 100.0, 100.0],
        "lift_at_pct":             [float("nan"), 2.14, 1.78, 1.43, 1.25, 1.0],
        "best_model":              ["hgb"] * 6,
    })


def test_generate_figures_returns_dataframe(
    small_fi_df, small_pi_df, small_deciles_df, small_gains_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_interp_nodes, "_REPORTS_FIGURES", tmp_path / "figures")
    (tmp_path / "figures").mkdir()
    result = generate_interpretation_figures(small_fi_df, small_pi_df, small_deciles_df, small_gains_df)
    assert isinstance(result, pd.DataFrame)


def test_generate_figures_meta_has_expected_columns(
    small_fi_df, small_pi_df, small_deciles_df, small_gains_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_interp_nodes, "_REPORTS_FIGURES", tmp_path / "figures")
    (tmp_path / "figures").mkdir()
    result = generate_interpretation_figures(small_fi_df, small_pi_df, small_deciles_df, small_gains_df)
    expected = {"figure_name", "figure_path", "description"}
    assert expected.issubset(result.columns), f"Columnas faltantes: {expected - set(result.columns)}"


def test_generate_figures_creates_png_files(
    small_fi_df, small_pi_df, small_deciles_df, small_gains_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_interp_nodes, "_REPORTS_FIGURES", tmp_path / "figures")
    (tmp_path / "figures").mkdir()
    result = generate_interpretation_figures(small_fi_df, small_pi_df, small_deciles_df, small_gains_df)
    assert len(result) > 0, "Se esperaba al menos 1 figura"
    for _, row in result.iterrows():
        assert Path(row["figure_path"]).exists(), f"Fichero no creado: {row['figure_path']}"


def test_generate_figures_produces_at_least_5_figures(
    small_fi_df, small_pi_df, small_deciles_df, small_gains_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_interp_nodes, "_REPORTS_FIGURES", tmp_path / "figures")
    (tmp_path / "figures").mkdir()
    result = generate_interpretation_figures(small_fi_df, small_pi_df, small_deciles_df, small_gains_df)
    assert len(result) >= 5, f"Se esperaban >=5 figuras, se generaron {len(result)}"
