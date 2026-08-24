"""Nodos del pipeline interpretation: interpretabilidad de modelos y análisis de propensión.

Tres nodos Kedro:
  compute_feature_importance_node      -> importancias intrínsecas y por permutación
  compute_propensity_node              -> deciles, gains curve, lift
  generate_interpretation_figures_node -> figuras PNG en reports/figures/
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance as sklearn_perm_importance

logger = logging.getLogger(__name__)

_REPORTS_FIGURES = Path("reports") / "figures"
_SKIP_INTRINSIC = frozenset({"dummy"})


# ─────────────────────────────────────────────────────────────────────────────
# Helpers públicos (testables de forma aislada)
# ─────────────────────────────────────────────────────────────────────────────


def get_feature_cols_from_pipeline(pipeline) -> list[str]:
    """Devuelve las columnas de entrada (pre-OHE) que el pipeline espera.

    Lee los nombres de columna directamente de los transformers ajustados del
    ColumnTransformer, preservando el orden numérico -> categórico.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    cols: list[str] = []
    for _, _, col_list in preprocessor.transformers_:
        cols.extend(list(col_list))
    return cols


def get_expanded_feature_names(pipeline) -> list[str]:
    """Devuelve los nombres de features post-OHE del ColumnTransformer ajustado.

    Ejemplo: ['numerical__age', 'numerical__campaign', ...,
              'categorical__job_admin.', 'categorical__job_blue-collar', ...]
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def extract_intrinsic_importance(models: dict, scenario_name: str) -> pd.DataFrame:
    """Extrae importancias intrínsecas de cada modelo (excepto dummy).

    Para LR: valor absoluto de los coeficientes (log-odds).
    Para DT, RF, HGB: feature_importances_ nativo.
    Features en formato OHE expandido.
    """
    rows: list[dict] = []
    for model_name, pipeline in models.items():
        if model_name in _SKIP_INTRINSIC:
            continue
        classifier = pipeline.named_steps["classifier"]
        feature_names = get_expanded_feature_names(pipeline)

        if hasattr(classifier, "coef_"):
            importances = np.abs(classifier.coef_[0])
            imp_type = "log_odds_abs"
        elif hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            imp_type = "tree_importance"
        else:
            logger.warning("Modelo '%s' no tiene coef_ ni feature_importances_ — omitido.", model_name)
            continue

        for feature, importance in zip(feature_names, importances):
            rows.append({
                "scenario": scenario_name,
                "model_name": model_name,
                "feature": feature,
                "importance": float(importance),
                "importance_type": imp_type,
            })

    return pd.DataFrame(rows)


def extract_permutation_importance(
    models: dict,
    test_data: pd.DataFrame,
    scenario_name: str,
    n_repeats: int,
    random_state: int,
) -> pd.DataFrame:
    """Calcula permutation importance (model-agnostic) sobre X_test.

    La métrica es el drop en ROC-AUC al permutar cada variable original.
    Features en formato pre-OHE (nombres de columna originales).
    """
    rows: list[dict] = []
    y_test = test_data["target"]

    for model_name, pipeline in models.items():
        feature_cols = get_feature_cols_from_pipeline(pipeline)
        X_test = test_data[feature_cols]

        result = sklearn_perm_importance(
            pipeline,
            X_test,
            y_test,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring="roc_auc",
        )
        for i, feature in enumerate(feature_cols):
            rows.append({
                "scenario": scenario_name,
                "model_name": model_name,
                "feature": feature,
                "importance_mean": float(result.importances_mean[i]),
                "importance_std": float(result.importances_std[i]),
            })
        logger.info("  Permutation importance %s/%s OK", scenario_name, model_name)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Nodo 1: compute_feature_importance
# ─────────────────────────────────────────────────────────────────────────────


def compute_feature_importance(
    models_pre_campaign: dict,
    models_post_contact: dict,
    test_data: pd.DataFrame,
    interpretation: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kedro node: importancias intrínsecas y por permutación para ambos escenarios."""
    n_repeats = int(interpretation.get("permutation_importance_n_repeats", 5))
    random_state = int(interpretation.get("random_state", 42))

    fi_pre = extract_intrinsic_importance(models_pre_campaign, "pre_campaign")
    fi_post = extract_intrinsic_importance(models_post_contact, "post_contact")
    feature_importances_summary = pd.concat([fi_pre, fi_post], ignore_index=True)
    logger.info(
        "feature_importances_summary: %d filas (pre=%d, post=%d)",
        len(feature_importances_summary), len(fi_pre), len(fi_post),
    )

    logger.info("Calculando permutation importance (n_repeats=%d) ...", n_repeats)
    pi_pre = extract_permutation_importance(
        models_pre_campaign, test_data, "pre_campaign", n_repeats, random_state
    )
    pi_post = extract_permutation_importance(
        models_post_contact, test_data, "post_contact", n_repeats, random_state
    )
    permutation_importance_summary = pd.concat([pi_pre, pi_post], ignore_index=True)
    logger.info(
        "permutation_importance_summary: %d filas (pre=%d, post=%d)",
        len(permutation_importance_summary), len(pi_pre), len(pi_post),
    )

    return feature_importances_summary, permutation_importance_summary


# ─────────────────────────────────────────────────────────────────────────────
# Nodo 2: compute_propensity
# ─────────────────────────────────────────────────────────────────────────────


def compute_propensity(
    models_pre_campaign: dict,
    metrics_summary: pd.DataFrame,
    test_data: pd.DataFrame,
    interpretation: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kedro node: análisis de propensión con el mejor modelo pre_campaign.

    Selecciona el modelo con mayor roc_auc en pre_campaign, genera predicciones
    de probabilidad sobre test_data, calcula deciles, gains curve y lift.
    """
    n_deciles = int(interpretation.get("n_deciles", 10))

    pre_metrics = metrics_summary[metrics_summary["scenario"] == "pre_campaign"]
    best_row = pre_metrics.loc[pre_metrics["roc_auc"].idxmax()]
    best_model_name = str(best_row["model_name"])
    best_pipeline = models_pre_campaign[best_model_name]
    logger.info(
        "Propensity: mejor modelo pre_campaign = '%s' (roc_auc=%.4f)",
        best_model_name, float(best_row["roc_auc"]),
    )

    feature_cols = get_feature_cols_from_pipeline(best_pipeline)
    X_test = test_data[feature_cols]
    y_test = test_data["target"].values
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    # Ordenar por probabilidad descendente y asignar deciles de igual tamaño
    order = np.argsort(y_proba)[::-1]
    y_proba_sorted = y_proba[order]  # noqa: F841
    y_true_sorted = y_test[order]

    n = len(y_true_sorted)
    # decil 1 = mayor propensión, decil n_deciles = menor
    decile_labels = (np.arange(n) * n_deciles // n) + 1

    overall_rate = float(y_test.mean())
    total_positives = int(y_test.sum())
    total_customers = n

    decile_rows: list[dict] = []
    for d in range(1, n_deciles + 1):
        mask = decile_labels == d
        n_total = int(mask.sum())
        n_positive = int(y_true_sorted[mask].sum())
        conv_rate = n_positive / n_total if n_total > 0 else 0.0
        lift = conv_rate / overall_rate if overall_rate > 0 else 0.0
        decile_rows.append({
            "decile": d,
            "n_total": n_total,
            "n_positive": n_positive,
            "conversion_rate": round(conv_rate, 4),
            "lift": round(lift, 4),
            "best_model": best_model_name,
        })
    propensity_deciles = pd.DataFrame(decile_rows)

    # gains_table: acumulativa, incluyendo punto de origen (0, 0)
    gains_rows: list[dict] = [
        {
            "pct_customers_contacted": 0.0,
            "pct_positives_captured": 0.0,
            "lift_at_pct": float("nan"),
            "best_model": best_model_name,
        }
    ]
    cum_customers = 0
    cum_positives = 0
    for _, row in propensity_deciles.iterrows():
        cum_customers += int(row["n_total"])
        cum_positives += int(row["n_positive"])
        pct_customers = round(100.0 * cum_customers / total_customers, 2)
        pct_positives = (
            round(100.0 * cum_positives / total_positives, 2)
            if total_positives > 0 else 0.0
        )
        lift_at = (
            round(pct_positives / pct_customers, 4)
            if pct_customers > 0 else float("nan")
        )
        gains_rows.append({
            "pct_customers_contacted": pct_customers,
            "pct_positives_captured": pct_positives,
            "lift_at_pct": lift_at,
            "best_model": best_model_name,
        })
    gains_table = pd.DataFrame(gains_rows)

    logger.info(
        "Propensión: %d deciles, gains_table=%d filas. "
        "Decil 1: conversion=%.1f%% (lift=%.2fx)",
        n_deciles, len(gains_table),
        propensity_deciles.iloc[0]["conversion_rate"] * 100,
        propensity_deciles.iloc[0]["lift"],
    )
    return propensity_deciles, gains_table


# ─────────────────────────────────────────────────────────────────────────────
# Nodo 3: generate_interpretation_figures
# ─────────────────────────────────────────────────────────────────────────────


def generate_interpretation_figures(
    feature_importances_summary: pd.DataFrame,
    permutation_importance_summary: pd.DataFrame,
    propensity_deciles: pd.DataFrame,
    gains_table: pd.DataFrame,
) -> pd.DataFrame:
    """Kedro node: genera figuras PNG en reports/figures/ y retorna metadata.

    Side effect controlado: escribe directamente en _REPORTS_FIGURES
    (monkeypateable en tests). No retorna objetos Figure para mantener
    compatibilidad con el catálogo de Kedro.
    """
    _REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)
    figures_meta: list[dict] = []
    top_n = 15

    def _save(fig_name: str, description: str) -> None:
        path = _REPORTS_FIGURES / fig_name
        plt.savefig(path, bbox_inches="tight", dpi=150)
        plt.close()
        figures_meta.append({
            "figure_name": fig_name,
            "figure_path": str(path),
            "description": description,
        })
        logger.info("Figura guardada: %s", path)

    # ── 1. Feature importance intrínseca por modelo (pre_campaign) ────────────
    for model_name in ["lr", "rf", "hgb", "dt"]:
        subset = feature_importances_summary[
            (feature_importances_summary["model_name"] == model_name) &
            (feature_importances_summary["scenario"] == "pre_campaign")
        ]
        if subset.empty:
            continue
        top = subset.nlargest(top_n, "importance").copy()
        # Limpiar prefijos OHE para etiquetas legibles
        top["label"] = top["feature"].str.replace(
            r"^(numerical__|categorical__)", "", regex=True
        )
        fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.4)))
        ax.barh(top["label"], top["importance"], color="steelblue")
        ax.set_xlabel("Importancia")
        ax.set_title(f"Top {len(top)} features — {model_name.upper()} (pre-campaign)")
        ax.invert_yaxis()
        fig.tight_layout()
        _save(
            f"interp_feature_importance_{model_name}_pre.png",
            f"Top {len(top)} importancias intrínsecas — {model_name.upper()} pre-campaign",
        )

    # ── 2. Permutation importance — mejor modelo pre_campaign ─────────────────
    if not permutation_importance_summary.empty and not propensity_deciles.empty:
        best_model = str(propensity_deciles["best_model"].iloc[0])
        subset = permutation_importance_summary[
            (permutation_importance_summary["scenario"] == "pre_campaign") &
            (permutation_importance_summary["model_name"] == best_model)
        ]
        if not subset.empty:
            top = subset.nlargest(top_n, "importance_mean")
            fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.4)))
            ax.barh(
                top["feature"], top["importance_mean"],
                xerr=top["importance_std"], color="darkorange", capsize=3,
            )
            ax.set_xlabel("Drop en ROC-AUC (permutation importance)")
            ax.set_title(
                f"Top {len(top)} features — Permutation Importance\n"
                f"{best_model.upper()} (pre-campaign)"
            )
            ax.invert_yaxis()
            fig.tight_layout()
            _save(
                "interp_permutation_importance_pre.png",
                f"Permutation importance {best_model.upper()} pre-campaign",
            )

    # ── 3. Gains curve (curva de ganancias) ───────────────────────────────────
    if not gains_table.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(
            gains_table["pct_customers_contacted"],
            gains_table["pct_positives_captured"],
            marker="o", color="steelblue", label="Modelo",
        )
        ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Aleatorio")
        ax.set_xlabel("% Clientes contactados")
        ax.set_ylabel("% Positivos capturados")
        ax.set_title("Curva de Ganancias (Gains Curve) — pre-campaign")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 105)
        fig.tight_layout()
        _save("interp_propensity_gains.png", "Gains curve — mejor modelo pre-campaign")

    # ── 4. Lift chart por decil ───────────────────────────────────────────────
    if not propensity_deciles.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(propensity_deciles["decile"], propensity_deciles["lift"], color="steelblue")
        ax.axhline(1.0, linestyle="--", color="gray", label="Baseline (lift=1)")
        ax.set_xlabel("Decil (1 = mayor propensión)")
        ax.set_ylabel("Lift")
        ax.set_title("Lift por Decil — pre-campaign")
        ax.set_xticks(propensity_deciles["decile"])
        ax.legend()
        fig.tight_layout()
        _save("interp_propensity_lift.png", "Lift chart por decil — pre-campaign")

    # ── 5. Conversion rate por decil ─────────────────────────────────────────
    if not propensity_deciles.empty:
        overall_rate = (
            propensity_deciles["n_positive"].sum() /
            propensity_deciles["n_total"].sum() * 100
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(
            propensity_deciles["decile"],
            propensity_deciles["conversion_rate"] * 100,
            color="steelblue",
        )
        ax.axhline(
            overall_rate, linestyle="--", color="red",
            label=f"Tasa global ({overall_rate:.1f}%)",
        )
        ax.set_xlabel("Decil (1 = mayor propensión)")
        ax.set_ylabel("Tasa de conversión (%)")
        ax.set_title("Tasa de Conversión por Decil — pre-campaign")
        ax.set_xticks(propensity_deciles["decile"])
        ax.legend()
        fig.tight_layout()
        _save(
            "interp_propensity_deciles_conversion.png",
            "Conversion rate por decil — pre-campaign",
        )

    logger.info("generate_interpretation_figures: %d figuras generadas.", len(figures_meta))
    return pd.DataFrame(figures_meta)
