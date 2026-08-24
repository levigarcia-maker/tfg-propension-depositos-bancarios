"""Shared helpers for EDA notebooks.

Import in notebooks with:
    sys.path.insert(0, str(Path("notebooks").resolve()))
    import utils as u
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Resolve project root from __file__ — works regardless of working directory
_HERE = Path(__file__).resolve().parent        # .../notebooks/
PROJECT_ROOT = _HERE.parent                     # raíz del repositorio

# Column definitions — single source of truth for all notebooks
NUMERICAL_COLS: list[str] = [
    "age", "duration", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
CATEGORICAL_COLS: list[str] = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
TARGET_COL = "target"
ORIGINAL_TARGET = "y"

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
TABLES_DIR: Path = PROJECT_ROOT / "reports" / "tables"


def load_bank_processed(csv_path: Path | None = None) -> pd.DataFrame:
    """Load bank_processed via Kedro catalog (CSV fallback).

    Args:
        csv_path: Direct path to a CSV file. Used in tests to bypass Kedro.
    """
    if csv_path is not None:
        return pd.read_csv(csv_path)

    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from kedro.framework.startup import bootstrap_project
        from kedro.framework.session import KedroSession
        bootstrap_project(PROJECT_ROOT)
        with KedroSession.create() as session:
            df = session.load_context().catalog.load("bank_processed")
        print(f"Cargado via Kedro catalog: {df.shape}")
        return df
    except Exception as exc:
        fallback = PROJECT_ROOT / "data" / "03_primary" / "bank_processed.csv"
        print(f"Kedro no disponible ({exc}), usando CSV directo")
        df = pd.read_csv(fallback)
        print(f"Cargado desde CSV: {df.shape}")
        return df


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save figure to reports/figures/<name>.png at 150 dpi."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / f"{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    try:
        print(f"Figura: {out.relative_to(PROJECT_ROOT)}")
    except ValueError:
        print(f"Figura: {out}")


def save_table(df: pd.DataFrame, name: str) -> None:
    """Save DataFrame to reports/tables/<name>.csv (no index)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLES_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    try:
        print(f"Tabla:  {out.relative_to(PROJECT_ROOT)}")
    except ValueError:
        print(f"Tabla:  {out}")
