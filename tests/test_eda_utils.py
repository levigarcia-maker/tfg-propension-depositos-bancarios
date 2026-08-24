"""Unit tests for notebooks/utils.py shared EDA helpers."""
import sys
from pathlib import Path
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add notebooks/ to sys.path so we can import utils.py
sys.path.insert(0, str(Path(__file__).parent.parent / "notebooks"))
import utils as eda_utils


def test_numerical_cols_is_list_of_10():
    assert isinstance(eda_utils.NUMERICAL_COLS, list)
    assert len(eda_utils.NUMERICAL_COLS) == 10


def test_categorical_cols_is_list_of_10():
    assert isinstance(eda_utils.CATEGORICAL_COLS, list)
    assert len(eda_utils.CATEGORICAL_COLS) == 10


def test_columns_no_overlap():
    overlap = set(eda_utils.NUMERICAL_COLS) & set(eda_utils.CATEGORICAL_COLS)
    assert overlap == set()


def test_numerical_cols_contain_expected():
    for col in ["age", "duration", "emp.var.rate", "cons.price.idx",
                "cons.conf.idx", "euribor3m", "nr.employed"]:
        assert col in eda_utils.NUMERICAL_COLS


def test_categorical_cols_contain_expected():
    for col in ["job", "marital", "education", "default", "poutcome"]:
        assert col in eda_utils.CATEGORICAL_COLS


def test_target_col_constants():
    assert eda_utils.TARGET_COL == "target"
    assert eda_utils.ORIGINAL_TARGET == "y"


def test_dirs_are_path_objects():
    assert isinstance(eda_utils.FIGURES_DIR, Path)
    assert isinstance(eda_utils.TABLES_DIR, Path)


def test_load_bank_processed_with_csv_override(tmp_path):
    cols = (
        "age,job,marital,education,default,housing,loan,contact,month,"
        "day_of_week,duration,campaign,pdays,previous,poutcome,"
        "emp.var.rate,cons.price.idx,cons.conf.idx,euribor3m,nr.employed,y,target"
    )
    row = ("35,admin.,married,university.degree,no,yes,no,telephone,may,mon,"
           "123,1,999,0,nonexistent,-1.8,92.893,-46.2,1.313,5099.1,no,0")
    csv_file = tmp_path / "bank_processed.csv"
    csv_file.write_text(cols + "\n" + row + "\n", encoding="utf-8")

    df = eda_utils.load_bank_processed(csv_path=csv_file)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (1, 22)
    assert "target" in df.columns


def test_save_figure_creates_png(tmp_path, monkeypatch):
    monkeypatch.setattr(eda_utils, "FIGURES_DIR", tmp_path)
    fig, ax = plt.subplots()
    ax.plot([1, 2], [1, 2])
    eda_utils.save_figure(fig, "test_fig")
    plt.close(fig)
    assert (tmp_path / "test_fig.png").exists()


def test_save_table_creates_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(eda_utils, "TABLES_DIR", tmp_path)
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    eda_utils.save_table(df, "test_tbl")
    assert (tmp_path / "test_tbl.csv").exists()
    saved = pd.read_csv(tmp_path / "test_tbl.csv")
    assert list(saved.columns) == ["a", "b"]
    assert len(saved) == 2
