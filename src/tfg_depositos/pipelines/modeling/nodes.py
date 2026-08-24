"""Nodos del pipeline modeling: entrenamiento y evaluación de los modelos de clasificación.

Cuatro nodos Kedro:
  split_data_node           -> split estratificado 80/20
  train_pre_campaign_node   -> entrena 5 modelos sin duration
  train_post_contact_node   -> entrena 5 modelos con duration
  combine_metrics_node      -> consolida métricas en DataFrame

Todos los helpers son públicos para facilitar los tests unitarios.
"""
from __future__ import annotations

import inspect
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)

_TARGET_COL = "target"
_FORBIDDEN_IN_FEATURES = frozenset({"target", "y"})


# ─────────────────────────────────────────────────────────────────────────────
# Helpers públicos (testables de forma aislada)
# ─────────────────────────────────────────────────────────────────────────────


def get_feature_columns(
    df: pd.DataFrame,
    exclude_cols: list[str],
) -> tuple[list[str], list[str]]:
    """Return (numerical_cols, categorical_cols) detected from df after exclusion.

    IMPORTANTE: df debe ser X_train, nunca el dataset completo.
    Guarda duro contra leakage: lanza ValueError si 'y' o 'target' llegan a features.
    """
    cols_to_drop = [c for c in exclude_cols if c in df.columns]
    feature_df = df.drop(columns=cols_to_drop)

    numerical = feature_df.select_dtypes(include="number").columns.tolist()
    categorical = feature_df.select_dtypes(exclude="number").columns.tolist()

    leaked = _FORBIDDEN_IN_FEATURES & (set(numerical) | set(categorical))
    if leaked:
        raise ValueError(
            f"LEAKAGE DETECTED: {sorted(leaked)} encontrados en columnas de features. "
            f"Revisa exclude_columns en parameters.yml."
        )
    return numerical, categorical


def build_preprocessor(
    numerical_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """ColumnTransformer: StandardScaler para numéricas, OHE para categóricas."""
    transformers: list[tuple] = []
    if numerical_cols:
        transformers.append(("numerical", StandardScaler(), numerical_cols))
    if categorical_cols:
        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model(model_name: str, random_state: int) -> Any:
    """Instancia el estimador sklearn correspondiente a model_name."""
    if model_name == "dummy":
        return DummyClassifier(strategy="stratified", random_state=random_state)
    if model_name == "lr":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
    if model_name == "dt":
        return DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "rf":
        return RandomForestClassifier(
            class_weight="balanced",
            n_estimators=100,
            random_state=random_state,
        )
    if model_name == "hgb":
        if _hgb_supports_class_weight():
            return HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=random_state,
            )
        logger.warning(
            "HistGradientBoostingClassifier en esta versión de sklearn no admite "
            "class_weight; entrenando sin ponderación de clases."
        )
        return HistGradientBoostingClassifier(random_state=random_state)
    raise ValueError(
        f"model_name='{model_name}' no reconocido. "
        "Opciones válidas: dummy, lr, dt, rf, hgb."
    )


def build_full_pipeline(
    model_name: str,
    numerical_cols: list[str],
    categorical_cols: list[str],
    random_state: int,
) -> Pipeline:
    """Pipeline completo sklearn: ColumnTransformer -> Classifier.

    El preprocesado se ajusta únicamente cuando se llama a pipeline.fit(X_train, y_train).
    """
    return Pipeline([
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", build_model(model_name, random_state)),
    ])


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Calcula las 6 métricas requeridas (accuracy, precision, recall, f1, roc_auc, pr_auc)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def train_and_evaluate(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    scenario_name: str,
    uses_duration: bool,
    class_weight_used: str,
) -> dict:
    """Ajusta pipeline en train y calcula métricas en test. No toca datos de test durante fit."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_proba)
    return {
        "scenario": scenario_name,
        "model_name": model_name,
        **metrics,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
        "uses_duration": uses_duration,
        "class_weight_used": class_weight_used,
    }


def train_all_models(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    scenario: dict,
    modeling: dict,
) -> tuple[list[dict], dict[str, Pipeline]]:
    """Entrena todos los modelos para un escenario dado.

    Returns:
        (metrics_list, model_dict) — orden coincide con outputs del nodo Kedro.
    """
    exclude_cols: list[str] = scenario["exclude_columns"]
    scenario_name: str = scenario["name"]
    uses_duration: bool = scenario.get("uses_duration", False)
    random_state: int = modeling["random_state"]
    models_to_train: list[str] = modeling["models_to_train"]

    # Detección de tipos SOLO desde train_data (antes de extraer X_train)
    numerical_cols, categorical_cols = get_feature_columns(train_data, exclude_cols)
    all_feature_cols = numerical_cols + categorical_cols

    logger.info(
        "Escenario '%s': %d numéricas + %d categóricas = %d features",
        scenario_name, len(numerical_cols), len(categorical_cols), len(all_feature_cols),
    )

    X_train = train_data[all_feature_cols]
    y_train = train_data[_TARGET_COL]
    X_test = test_data[all_feature_cols]
    y_test = test_data[_TARGET_COL]

    _class_weight_map = _build_class_weight_map()

    metrics_list: list[dict] = []
    model_dict: dict[str, Pipeline] = {}

    for model_name in models_to_train:
        logger.info("  Entrenando %s/%s …", scenario_name, model_name)
        pipeline = build_full_pipeline(
            model_name, numerical_cols, categorical_cols, random_state
        )
        row = train_and_evaluate(
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            scenario_name=scenario_name,
            uses_duration=uses_duration,
            class_weight_used=_class_weight_map.get(model_name, "unknown"),
        )
        model_dict[model_name] = pipeline
        metrics_list.append(row)
        logger.info(
            "    -> roc_auc=%.4f  pr_auc=%.4f  recall=%.4f",
            row["roc_auc"], row["pr_auc"], row["recall"],
        )

    return metrics_list, model_dict


def combine_metrics(
    metrics_pre_campaign: list[dict],
    metrics_post_contact: list[dict],
) -> pd.DataFrame:
    """Concatena métricas de ambos escenarios y redondea columnas float a 4 decimales."""
    df = pd.DataFrame(metrics_pre_campaign + metrics_post_contact)
    float_cols = [
        "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "positive_rate_train", "positive_rate_test",
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].round(4)
    logger.info("metrics_summary: %d filas × %d columnas", len(df), len(df.columns))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Wrappers Kedro (thin: ≤ 5 líneas de lógica real)
# ─────────────────────────────────────────────────────────────────────────────


def split_data(
    bank_processed: pd.DataFrame,
    modeling: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kedro node: split estratificado 80/20 por 'target'."""
    train, test = train_test_split(
        bank_processed,
        test_size=modeling["test_size"],
        random_state=modeling["random_state"],
        stratify=bank_processed[_TARGET_COL],
    )
    logger.info(
        "Split -> train=%d (pos=%.2f%%)  test=%d (pos=%.2f%%)",
        len(train), 100 * train[_TARGET_COL].mean(),
        len(test), 100 * test[_TARGET_COL].mean(),
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_pre_campaign(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    modeling: dict,
    scenario_pre_campaign: dict,
) -> tuple[list[dict], dict[str, Pipeline]]:
    """Kedro node: entrena todos los modelos para el escenario pre-campaign."""
    return train_all_models(train_data, test_data, scenario_pre_campaign, modeling)


def train_post_contact(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    modeling: dict,
    scenario_post_contact: dict,
) -> tuple[list[dict], dict[str, Pipeline]]:
    """Kedro node: entrena todos los modelos para el escenario post-contact."""
    return train_all_models(train_data, test_data, scenario_post_contact, modeling)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers internos
# ─────────────────────────────────────────────────────────────────────────────


def _hgb_supports_class_weight() -> bool:
    """True si la versión instalada de sklearn acepta class_weight en HistGBM."""
    return "class_weight" in inspect.signature(
        HistGradientBoostingClassifier.__init__
    ).parameters


def _build_class_weight_map() -> dict[str, str]:
    """Devuelve el mapa model_name -> class_weight_used para metadata de métricas."""
    hgb_cw = "balanced" if _hgb_supports_class_weight() else "none"
    return {
        "dummy": "none",
        "lr": "balanced",
        "dt": "balanced",
        "rf": "balanced",
        "hgb": hgb_cw,
    }
