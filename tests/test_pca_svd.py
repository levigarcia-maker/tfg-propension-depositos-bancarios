"""Tests unitarios del pipeline pca_svd: varianza explicada y comparación de rendimiento con/sin PCA.

Todos los tests usan DataFrames construidos en memoria.
No requieren pipeline Kedro ejecutado ni acceso al dataset real.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

_PCA_PARAMS = {
    "pca_variance_thresholds": [0.80, 0.90, 0.95, 0.99],
    "pca_primary_threshold": 0.95,
    "random_state": 42,
}


def _make_processed_df(n_rows: int = 200, positive_rate: float = 0.15) -> pd.DataFrame:
    """DataFrame sintético con señal fuerte en euribor3m para discriminación correcta."""
    rng = np.random.default_rng(42)
    n_pos = max(4, int(n_rows * positive_rate))
    n_neg = n_rows - n_pos
    target = np.array([1] * n_pos + [0] * n_neg)
    rng.shuffle(target)
    euribor_aligned = np.where(
        target == 1,
        rng.uniform(3.8, 5.1, size=n_rows),
        rng.uniform(0.6, 2.0, size=n_rows),
    )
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


@pytest.fixture
def small_variance_df():
    n_pc = 10
    evr = np.array([0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02, 0.02])
    return pd.DataFrame({
        "component": range(1, n_pc + 1),
        "explained_variance_ratio": evr,
        "cumulative_variance": np.cumsum(evr),
    })


@pytest.fixture
def small_comparison_df():
    return pd.DataFrame([
        {"threshold": "baseline", "n_components": 10, "roc_auc": 0.75, "pr_auc": 0.40, "f1": 0.50},
        {"threshold": 0.80,       "n_components": 3,  "roc_auc": 0.70, "pr_auc": 0.38, "f1": 0.48},
        {"threshold": 0.90,       "n_components": 5,  "roc_auc": 0.73, "pr_auc": 0.39, "f1": 0.49},
        {"threshold": 0.95,       "n_components": 7,  "roc_auc": 0.74, "pr_auc": 0.39, "f1": 0.50},
        {"threshold": 0.99,       "n_components": 9,  "roc_auc": 0.75, "pr_auc": 0.40, "f1": 0.50},
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Tests: compute_pca_analysis
# ─────────────────────────────────────────────────────────────────────────────

from tfg_depositos.pipelines.pca_svd.nodes import compute_pca_analysis


def test_compute_pca_analysis_returns_two_dataframes(train_df, test_df):
    vt, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    assert isinstance(vt, pd.DataFrame), "pca_variance_table debe ser DataFrame"
    assert isinstance(cm, pd.DataFrame), "pca_comparison_metrics debe ser DataFrame"


def test_pca_variance_table_has_expected_columns(train_df, test_df):
    vt, _ = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    expected = {"component", "explained_variance_ratio", "cumulative_variance"}
    assert expected.issubset(vt.columns), (
        f"Columnas faltantes en pca_variance_table: {expected - set(vt.columns)}"
    )


def test_pca_variance_table_cumulative_ends_near_one(train_df, test_df):
    vt, _ = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    last_cumulative = vt["cumulative_variance"].iloc[-1]
    assert abs(last_cumulative - 1.0) < 0.01, (
        f"La varianza acumulada en el último PC debe ser ≈1.0, es {last_cumulative:.4f}"
    )


def test_pca_variance_table_ratios_are_positive(train_df, test_df):
    vt, _ = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    assert (vt["explained_variance_ratio"] >= 0).all(), (
        "Todos los explained_variance_ratio deben ser >= 0"
    )


def test_pca_comparison_has_expected_columns(train_df, test_df):
    _, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    expected = {"threshold", "n_components", "roc_auc", "pr_auc", "f1"}
    assert expected.issubset(cm.columns), (
        f"Columnas faltantes en pca_comparison_metrics: {expected - set(cm.columns)}"
    )


def test_pca_comparison_has_baseline_plus_thresholds(train_df, test_df):
    _, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    n_thresholds = len(_PCA_PARAMS["pca_variance_thresholds"])
    expected_rows = 1 + n_thresholds
    assert len(cm) == expected_rows, (
        f"pca_comparison_metrics debe tener {expected_rows} filas, tiene {len(cm)}"
    )


def test_pca_comparison_baseline_row_exists(train_df, test_df):
    _, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    assert "baseline" in cm["threshold"].values, (
        "Debe existir una fila con threshold=='baseline'"
    )


def test_pca_components_increase_with_threshold(train_df, test_df):
    _, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    n80 = cm.loc[cm["threshold"] == 0.80, "n_components"].values[0]
    n99 = cm.loc[cm["threshold"] == 0.99, "n_components"].values[0]
    assert n99 >= n80, (
        f"PCA(0.99) debe requerir >= componentes que PCA(0.80). "
        f"PCA(0.80)={n80}, PCA(0.99)={n99}"
    )


def test_pca_roc_auc_values_in_valid_range(train_df, test_df):
    _, cm = compute_pca_analysis(train_df, test_df, _PCA_PARAMS)
    assert (cm["roc_auc"] >= 0).all() and (cm["roc_auc"] <= 1).all(), (
        "Todos los roc_auc deben estar en [0, 1]"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: generate_pca_figures
# ─────────────────────────────────────────────────────────────────────────────

import tfg_depositos.pipelines.pca_svd.nodes as _pca_nodes

from tfg_depositos.pipelines.pca_svd.nodes import generate_pca_figures


def test_generate_pca_figures_returns_dataframe(
    small_variance_df, small_comparison_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_pca_nodes, "_REPORTS_FIGURES", tmp_path)
    result = generate_pca_figures(small_variance_df, small_comparison_df)
    assert isinstance(result, pd.DataFrame), "generate_pca_figures debe retornar DataFrame"


def test_generate_pca_figures_meta_has_expected_columns(
    small_variance_df, small_comparison_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_pca_nodes, "_REPORTS_FIGURES", tmp_path)
    result = generate_pca_figures(small_variance_df, small_comparison_df)
    expected = {"figure_name", "figure_path", "description"}
    assert expected.issubset(result.columns), (
        f"Columnas faltantes en metadata: {expected - set(result.columns)}"
    )


def test_generate_pca_figures_creates_png_files(
    small_variance_df, small_comparison_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_pca_nodes, "_REPORTS_FIGURES", tmp_path)
    generate_pca_figures(small_variance_df, small_comparison_df)
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) >= 2, f"Debe crear >=2 PNGs, creó {len(pngs)}"


def test_generate_pca_figures_produces_at_least_2_figures(
    small_variance_df, small_comparison_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_pca_nodes, "_REPORTS_FIGURES", tmp_path)
    result = generate_pca_figures(small_variance_df, small_comparison_df)
    assert len(result) >= 2, f"Debe retornar metadata de >=2 figuras, retornó {len(result)}"


def test_generate_pca_figures_includes_scree_plot(
    small_variance_df, small_comparison_df, tmp_path, monkeypatch
):
    monkeypatch.setattr(_pca_nodes, "_REPORTS_FIGURES", tmp_path)
    result = generate_pca_figures(small_variance_df, small_comparison_df)
    figure_names = result["figure_name"].tolist()
    assert any("scree" in name for name in figure_names), (
        f"Debe existir una figura con 'scree' en el nombre. Figuras: {figure_names}"
    )
