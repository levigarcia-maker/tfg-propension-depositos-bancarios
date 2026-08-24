"""Tests for EDA notebook structure and outputs.

Structure tests run always (verify .ipynb JSON is valid).
Output tests are skipped unless the corresponding notebook has been executed.
Run notebooks manually with: jupyter lab → Kernel → Restart & Run All
Then re-run pytest to activate the output tests.
"""
import json
from pathlib import Path
import pytest

_ROOT = Path(__file__).parent.parent
NOTEBOOKS_DIR = _ROOT / "notebooks"
FIGURES_DIR = _ROOT / "reports" / "figures"
TABLES_DIR = _ROOT / "reports" / "tables"


def _nb(name: str) -> dict:
    path = NOTEBOOKS_DIR / name
    assert path.exists(), f"Notebook not found: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


# ── Structure tests — always run ─────────────────────────────────────────────

def test_overview_is_valid_nbformat4():
    nb = _nb("01_eda_overview.ipynb")
    assert nb["nbformat"] == 4
    assert "cells" in nb and len(nb["cells"]) >= 8


def test_overview_has_code_and_markdown_cells():
    nb = _nb("01_eda_overview.ipynb")
    types = {c["cell_type"] for c in nb["cells"]}
    assert "code" in types and "markdown" in types


def test_univariate_is_valid_nbformat4():
    nb = _nb("02_eda_univariate.ipynb")
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_univariate_has_code_and_markdown_cells():
    nb = _nb("02_eda_univariate.ipynb")
    types = {c["cell_type"] for c in nb["cells"]}
    assert "code" in types and "markdown" in types


def test_bivariate_is_valid_nbformat4():
    nb = _nb("03_eda_bivariate.ipynb")
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_bivariate_has_code_and_markdown_cells():
    nb = _nb("03_eda_bivariate.ipynb")
    types = {c["cell_type"] for c in nb["cells"]}
    assert "code" in types and "markdown" in types


def test_unknowns_is_valid_nbformat4():
    nb = _nb("04_eda_unknowns.ipynb")
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8


def test_unknowns_has_code_and_markdown_cells():
    nb = _nb("04_eda_unknowns.ipynb")
    types = {c["cell_type"] for c in nb["cells"]}
    assert "code" in types and "markdown" in types


# ── Output tests — skipped until notebooks are executed ──────────────────────

@pytest.mark.skipif(
    not (FIGURES_DIR / "eda_overview_class_distribution.png").exists(),
    reason="Notebook 01 not yet executed"
)
def test_overview_outputs_exist():
    assert (FIGURES_DIR / "eda_overview_class_distribution.png").exists()
    assert (FIGURES_DIR / "eda_overview_dtype_summary.png").exists()
    assert (TABLES_DIR / "eda_overview_summary.csv").exists()


@pytest.mark.skipif(
    not (FIGURES_DIR / "eda_univariate_numerical_hist.png").exists(),
    reason="Notebook 02 not yet executed"
)
def test_univariate_outputs_exist():
    assert (FIGURES_DIR / "eda_univariate_numerical_hist.png").exists()
    assert (FIGURES_DIR / "eda_univariate_numerical_boxplot.png").exists()
    assert (FIGURES_DIR / "eda_univariate_categorical_freq.png").exists()
    assert (TABLES_DIR / "eda_univariate_numerical_stats.csv").exists()
    assert (TABLES_DIR / "eda_univariate_categorical_freq.csv").exists()


@pytest.mark.skipif(
    not (FIGURES_DIR / "eda_bivariate_correlation_matrix.png").exists(),
    reason="Notebook 03 not yet executed"
)
def test_bivariate_outputs_exist():
    assert (FIGURES_DIR / "eda_bivariate_target_rates_by_cat.png").exists()
    assert (FIGURES_DIR / "eda_bivariate_numerical_by_target.png").exists()
    assert (FIGURES_DIR / "eda_bivariate_correlation_matrix.png").exists()
    assert (TABLES_DIR / "eda_bivariate_target_rates.csv").exists()
    assert (TABLES_DIR / "eda_bivariate_correlation_matrix.csv").exists()


@pytest.mark.skipif(
    not (FIGURES_DIR / "eda_unknowns_count_by_column.png").exists(),
    reason="Notebook 04 not yet executed"
)
def test_unknowns_outputs_exist():
    assert (FIGURES_DIR / "eda_unknowns_count_by_column.png").exists()
    assert (FIGURES_DIR / "eda_unknowns_target_rate_comparison.png").exists()
    assert (TABLES_DIR / "eda_unknowns_summary.csv").exists()
