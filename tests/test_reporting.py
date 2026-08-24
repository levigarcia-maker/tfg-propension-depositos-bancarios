"""Tests unitarios del pipeline reporting (utilidad personal, excluida de __default__).

Usan tmp_path y monkeypatch — no dependen de archivos del proyecto real.
"""
from __future__ import annotations

import pandas as pd
import pytest

import tfg_depositos.pipelines.reporting.nodes as _nodes
from tfg_depositos.pipelines.reporting.nodes import consolidate_figures, consolidate_tables


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_figures_src(tmp_path):
    """Directorio fuente con 2 PNGs falsos."""
    src = tmp_path / "reports" / "figures"
    src.mkdir(parents=True)
    (src / "pca_scree_plot.png").write_bytes(b"\x89PNG fake")
    (src / "interp_propensity_gains.png").write_bytes(b"\x89PNG fake2")
    return src


@pytest.fixture
def fake_tables_src(tmp_path):
    """Archivos CSV falsos en dos directorios distintos."""
    tables_dir = tmp_path / "reports" / "tables"
    tables_dir.mkdir(parents=True)
    (tables_dir / "eda_overview_summary.csv").write_text("col1,col2\n1,2")

    data_dir = tmp_path / "data" / "08_reporting"
    data_dir.mkdir(parents=True)
    (data_dir / "metrics_summary.csv").write_text("model,roc_auc\nlr,0.80")

    return {"tables_dir": tables_dir, "data_dir": data_dir}


# ─────────────────────────────────────────────────────────────────────────────
# Tests: consolidate_figures
# ─────────────────────────────────────────────────────────────────────────────


def test_consolidate_figures_returns_dataframe(fake_figures_src, tmp_path, monkeypatch):
    monkeypatch.setattr(_nodes, "_REPORTS_FIGURES", fake_figures_src)
    monkeypatch.setattr(_nodes, "_MEMORIA_FIGURES", tmp_path / "dst_figures")
    params = {"figures_to_copy": ["pca_scree_plot.png"], "tables_to_copy": []}
    result = consolidate_figures(params)
    assert isinstance(result, pd.DataFrame), "consolidate_figures debe retornar DataFrame"


def test_consolidate_figures_has_expected_columns(fake_figures_src, tmp_path, monkeypatch):
    monkeypatch.setattr(_nodes, "_REPORTS_FIGURES", fake_figures_src)
    monkeypatch.setattr(_nodes, "_MEMORIA_FIGURES", tmp_path / "dst_figures")
    params = {"figures_to_copy": ["pca_scree_plot.png"], "tables_to_copy": []}
    result = consolidate_figures(params)
    expected = {"filename", "source", "destination", "status"}
    assert expected.issubset(result.columns), (
        f"Columnas faltantes: {expected - set(result.columns)}"
    )


def test_consolidate_figures_copies_existing_files(fake_figures_src, tmp_path, monkeypatch):
    dst = tmp_path / "dst_figures"
    monkeypatch.setattr(_nodes, "_REPORTS_FIGURES", fake_figures_src)
    monkeypatch.setattr(_nodes, "_MEMORIA_FIGURES", dst)
    params = {"figures_to_copy": ["pca_scree_plot.png"], "tables_to_copy": []}
    result = consolidate_figures(params)
    assert (dst / "pca_scree_plot.png").exists(), "El archivo debe copiarse al destino"
    assert result.iloc[0]["status"] == "copied"


def test_consolidate_figures_marks_missing_files(fake_figures_src, tmp_path, monkeypatch):
    dst = tmp_path / "dst_figures"
    monkeypatch.setattr(_nodes, "_REPORTS_FIGURES", fake_figures_src)
    monkeypatch.setattr(_nodes, "_MEMORIA_FIGURES", dst)
    params = {"figures_to_copy": ["nonexistent_figure.png"], "tables_to_copy": []}
    result = consolidate_figures(params)  # no debe lanzar excepción
    assert result.iloc[0]["status"] == "missing"


def test_consolidate_figures_row_count_matches_list(fake_figures_src, tmp_path, monkeypatch):
    dst = tmp_path / "dst_figures"
    monkeypatch.setattr(_nodes, "_REPORTS_FIGURES", fake_figures_src)
    monkeypatch.setattr(_nodes, "_MEMORIA_FIGURES", dst)
    figures = ["pca_scree_plot.png", "interp_propensity_gains.png"]
    params = {"figures_to_copy": figures, "tables_to_copy": []}
    result = consolidate_figures(params)
    assert len(result) == len(figures), (
        f"Debe haber {len(figures)} filas, hay {len(result)}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests: consolidate_tables
# ─────────────────────────────────────────────────────────────────────────────


def test_consolidate_tables_returns_dataframe(fake_tables_src, tmp_path, monkeypatch):
    monkeypatch.setattr(_nodes, "_MEMORIA_TABLES", tmp_path / "dst_tables")
    src_path = str(fake_tables_src["tables_dir"] / "eda_overview_summary.csv")
    params = {"figures_to_copy": [], "tables_to_copy": [src_path]}
    result = consolidate_tables(params)
    assert isinstance(result, pd.DataFrame), "consolidate_tables debe retornar DataFrame"


def test_consolidate_tables_has_expected_columns(fake_tables_src, tmp_path, monkeypatch):
    monkeypatch.setattr(_nodes, "_MEMORIA_TABLES", tmp_path / "dst_tables")
    src_path = str(fake_tables_src["tables_dir"] / "eda_overview_summary.csv")
    params = {"figures_to_copy": [], "tables_to_copy": [src_path]}
    result = consolidate_tables(params)
    expected = {"filename", "source", "destination", "status"}
    assert expected.issubset(result.columns), (
        f"Columnas faltantes: {expected - set(result.columns)}"
    )


def test_consolidate_tables_copies_existing_files(fake_tables_src, tmp_path, monkeypatch):
    dst = tmp_path / "dst_tables"
    monkeypatch.setattr(_nodes, "_MEMORIA_TABLES", dst)
    src_path = str(fake_tables_src["tables_dir"] / "eda_overview_summary.csv")
    params = {"figures_to_copy": [], "tables_to_copy": [src_path]}
    result = consolidate_tables(params)
    assert (dst / "eda_overview_summary.csv").exists(), "El CSV debe copiarse al destino"
    assert result.iloc[0]["status"] == "copied"


def test_consolidate_tables_marks_missing_files(tmp_path, monkeypatch):
    dst = tmp_path / "dst_tables"
    monkeypatch.setattr(_nodes, "_MEMORIA_TABLES", dst)
    params = {
        "figures_to_copy": [],
        "tables_to_copy": [str(tmp_path / "nonexistent.csv")],
    }
    result = consolidate_tables(params)  # no debe lanzar excepción
    assert result.iloc[0]["status"] == "missing"


def test_consolidate_tables_row_count_matches_list(fake_tables_src, tmp_path, monkeypatch):
    dst = tmp_path / "dst_tables"
    monkeypatch.setattr(_nodes, "_MEMORIA_TABLES", dst)
    tables = [
        str(fake_tables_src["tables_dir"] / "eda_overview_summary.csv"),
        str(fake_tables_src["data_dir"] / "metrics_summary.csv"),
    ]
    params = {"figures_to_copy": [], "tables_to_copy": tables}
    result = consolidate_tables(params)
    assert len(result) == len(tables), (
        f"Debe haber {len(tables)} filas, hay {len(result)}"
    )
