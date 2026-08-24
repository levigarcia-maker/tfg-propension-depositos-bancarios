"""Nodos del pipeline data_processing."""
import logging

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "duration", "campaign", "pdays",
    "previous", "poutcome", "emp.var.rate", "cons.price.idx",
    "cons.conf.idx", "euribor3m", "nr.employed", "y",
]


def validate_and_enrich(
    df: pd.DataFrame,
    target_column: str,
    target_positive_class: str,
) -> pd.DataFrame:
    """Validates raw dataset structure and appends a binary 'target' column.

    Raises ValueError if required columns are missing or target values are unexpected.
    Returns a new DataFrame; the input is never modified.
    """
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Columnas faltantes en el dataset: {missing_cols}")

    if df.shape != (41188, 21):
        logger.warning("Dimensiones inesperadas: %s (esperada (41188, 21))", df.shape)

    unexpected_target_values = set(df[target_column].unique()) - {"yes", "no"}
    if unexpected_target_values:
        raise ValueError(
            f"Valores inesperados en '{target_column}': {unexpected_target_values}"
        )

    df_out = df.copy()
    df_out["target"] = (df_out[target_column] == target_positive_class).astype(int)

    n_pos = int(df_out["target"].sum())
    n_total = len(df_out)
    logger.info(
        "Columna 'target' creada: %d positivos (%.2f%%) de %d filas totales",
        n_pos,
        100.0 * n_pos / n_total,
        n_total,
    )
    return df_out


def compute_data_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Produces a per-column data quality report plus global dataset metrics."""
    col_rows = []
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if pd.api.types.is_string_dtype(df[col]):
            col_type = "categorical"
        elif pd.api.types.is_numeric_dtype(df[col]):
            col_type = "numerical"
        else:
            col_type = "other"

        col_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "col_type": col_type,
            "missing_count": n_missing,
            "missing_pct": round(100.0 * n_missing / len(df), 4),
            "n_unique": int(df[col].nunique()),
        })

    n_duplicates = int(df.duplicated().sum())
    pct_yes = round(100.0 * (df["y"] == "yes").mean(), 4)
    n_yes = int((df["y"] == "yes").sum())
    n_no = int((df["y"] == "no").sum())

    logger.info("Filas duplicadas: %d", n_duplicates)
    logger.info("Distribución objetivo — yes: %d (%.2f%%), no: %d (%.2f%%)",
                n_yes, pct_yes, n_no, 100.0 - pct_yes)

    meta_rows = [
        {"column": "__total_rows__",      "dtype": "", "col_type": "metadata",
         "missing_count": len(df),         "missing_pct": 0.0, "n_unique": 0},
        {"column": "__total_columns__",   "dtype": "", "col_type": "metadata",
         "missing_count": len(df.columns), "missing_pct": 0.0, "n_unique": 0},
        {"column": "__duplicate_rows__",  "dtype": "", "col_type": "metadata",
         "missing_count": n_duplicates,
         "missing_pct": round(100.0 * n_duplicates / len(df), 4), "n_unique": 0},
        {"column": "__target_yes__",      "dtype": "", "col_type": "metadata",
         "missing_count": n_yes,           "missing_pct": pct_yes, "n_unique": 2},
        {"column": "__target_no__",       "dtype": "", "col_type": "metadata",
         "missing_count": n_no,            "missing_pct": round(100.0 - pct_yes, 4), "n_unique": 2},
    ]

    return pd.concat(
        [pd.DataFrame(col_rows), pd.DataFrame(meta_rows)],
        ignore_index=True,
    )


def compute_unknown_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Counts occurrences of the string 'unknown' in each categorical column."""
    rows = []
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):
            n_unknown = int((df[col] == "unknown").sum())
            if n_unknown > 0:
                rows.append({
                    "column": col,
                    "unknown_count": n_unknown,
                    "unknown_pct": round(100.0 * n_unknown / len(df), 4),
                    "total_rows": len(df),
                })

    if not rows:
        logger.info("No se encontraron valores 'unknown' en el dataset")
        return pd.DataFrame(
            [{"column": "none", "unknown_count": 0, "unknown_pct": 0.0, "total_rows": len(df)}]
        )

    total_unknown = sum(r["unknown_count"] for r in rows)
    logger.info(
        "Valores 'unknown' encontrados: %d en %d columna(s)",
        total_unknown,
        len(rows),
    )
    return pd.DataFrame(rows)
