"""Nodos del pipeline pca_svd: reducción dimensional y comparación de rendimiento con/sin PCA.

Dos nodos Kedro:
  compute_pca_analysis_node  -> varianza explicada + comparación LR sin/con PCA
  generate_pca_figures_node  -> scree plot + gráfico de métricas
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tfg_depositos.pipelines.modeling.nodes import (
    build_preprocessor,
    compute_metrics,
    get_feature_columns,
)

logger = logging.getLogger(__name__)

_REPORTS_FIGURES = Path("reports") / "figures"
_PRE_CAMPAIGN_EXCLUDE = ["y", "target", "duration"]


def compute_pca_analysis(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    pca_svd: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kedro node: PCA sobre features pre-campaign + comparación LR sin/con PCA.

    Ajusta PCA dentro de sklearn Pipeline para garantizar que los componentes
    se aprenden solo sobre X_train. Evalúa LR+PCA a 4 umbrales de varianza
    y compara con LR baseline (sin PCA).
    """
    thresholds = list(pca_svd["pca_variance_thresholds"])
    random_state = int(pca_svd.get("random_state", 42))

    # ── Features pre-campaign (excluye duration) ─────────────────────────────
    numerical_cols, categorical_cols = get_feature_columns(
        train_data, _PRE_CAMPAIGN_EXCLUDE
    )
    all_feature_cols = numerical_cols + categorical_cols
    X_train = train_data[all_feature_cols]
    y_train = train_data["target"]
    X_test = test_data[all_feature_cols]
    y_test = test_data["target"]

    # ── 1. PCA completa para tabla de varianza (sin umbral) ──────────────────
    full_pca_pipe = Pipeline([
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("pca", PCA(n_components=None, svd_solver="full")),
    ])
    full_pca_pipe.fit(X_train)
    pca_fitted = full_pca_pipe.named_steps["pca"]
    ev = pca_fitted.explained_variance_ratio_
    total_pcs = int(pca_fitted.n_components_)
    pca_variance_table = pd.DataFrame({
        "component": range(1, total_pcs + 1),
        "explained_variance_ratio": ev.tolist(),
        "cumulative_variance": np.cumsum(ev).tolist(),
    })
    logger.info(
        "PCA completa: %d componentes, varianza top-3 acumulada = %.3f",
        total_pcs, float(np.cumsum(ev)[min(2, total_pcs - 1)]),
    )

    # ── Helper: instanciar LR ─────────────────────────────────────────────────
    def _lr() -> LogisticRegression:
        return LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=random_state
        )

    # ── 2. Baseline: LR sin PCA ───────────────────────────────────────────────
    baseline_pipe = Pipeline([
        ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
        ("classifier", _lr()),
    ])
    baseline_pipe.fit(X_train, y_train)
    y_pred_base = baseline_pipe.predict(X_test)
    y_proba_base = baseline_pipe.predict_proba(X_test)[:, 1]
    base_m = compute_metrics(y_test, y_pred_base, y_proba_base)
    rows = [{
        "threshold": "baseline",
        "n_components": total_pcs,
        "roc_auc": round(base_m["roc_auc"], 4),
        "pr_auc": round(base_m["pr_auc"], 4),
        "f1": round(base_m["f1"], 4),
    }]
    logger.info(
        "Baseline LR: roc_auc=%.4f, pr_auc=%.4f, f1=%.4f",
        base_m["roc_auc"], base_m["pr_auc"], base_m["f1"],
    )

    # ── 3. LR + PCA a cada umbral de varianza ────────────────────────────────
    for threshold in thresholds:
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(numerical_cols, categorical_cols)),
            ("pca", PCA(n_components=float(threshold), svd_solver="full")),
            ("classifier", _lr()),
        ])
        pipe.fit(X_train, y_train)
        n_comp = int(pipe.named_steps["pca"].n_components_)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, y_pred, y_proba)
        rows.append({
            "threshold": threshold,
            "n_components": n_comp,
            "roc_auc": round(m["roc_auc"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "f1": round(m["f1"], 4),
        })
        logger.info(
            "PCA(%.2f): n_components=%d, roc_auc=%.4f", threshold, n_comp, m["roc_auc"]
        )

    pca_comparison_metrics = pd.DataFrame(rows)
    return pca_variance_table, pca_comparison_metrics


def generate_pca_figures(
    pca_variance_table: pd.DataFrame,
    pca_comparison_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Kedro node: genera figuras PNG en reports/figures/ y retorna metadata.

    Side effect controlado: escribe en _REPORTS_FIGURES (monkeypateable en tests).
    """
    _REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)
    figures_meta: list[dict] = []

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

    # ── 1. Scree plot: barras (varianza individual) + línea (varianza acumulada)
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.bar(
        pca_variance_table["component"],
        pca_variance_table["explained_variance_ratio"],
        alpha=0.7, color="steelblue", label="Varianza explicada por PC",
    )
    ax2 = ax1.twinx()
    ax2.plot(
        pca_variance_table["component"],
        pca_variance_table["cumulative_variance"],
        marker="o", markersize=3, color="darkorange", label="Varianza acumulada",
    )
    for thresh, color in [(0.80, "red"), (0.90, "green"), (0.95, "purple"), (0.99, "gray")]:
        ax2.axhline(thresh, linestyle="--", alpha=0.4, color=color,
                    label=f"{int(thresh * 100)}%")
    ax1.set_xlabel("Componente principal")
    ax1.set_ylabel("Varianza explicada (individual)")
    ax2.set_ylabel("Varianza acumulada")
    ax2.set_ylim(0, 1.05)
    ax1.set_title("Scree Plot — PCA pre-campaign (todos los componentes)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    fig.tight_layout()
    _save("pca_scree_plot.png", "Scree plot: varianza explicada por componente y acumulada")

    # ── 2. Comparación de métricas: LR baseline vs LR+PCA a cada umbral ──────
    labels = [str(row["threshold"]) for _, row in pca_comparison_metrics.iterrows()]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, pca_comparison_metrics["roc_auc"], width,
           label="ROC-AUC", color="steelblue", alpha=0.85)
    ax.bar(x,          pca_comparison_metrics["pr_auc"],  width,
           label="PR-AUC",  color="darkorange", alpha=0.85)
    ax.bar(x + width,  pca_comparison_metrics["f1"],      width,
           label="F1",      color="green",      alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_xlabel("Configuración (baseline = sin PCA)")
    ax.set_ylabel("Métrica")
    ax.set_title("LR pre-campaign: Baseline vs PCA a distintos umbrales de varianza")
    ax.legend()
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    _save(
        "pca_metrics_comparison.png",
        "Métricas LR pre-campaign: sin PCA vs PCA (0.80 / 0.90 / 0.95 / 0.99)",
    )

    logger.info("generate_pca_figures: %d figuras generadas.", len(figures_meta))
    return pd.DataFrame(figures_meta)
