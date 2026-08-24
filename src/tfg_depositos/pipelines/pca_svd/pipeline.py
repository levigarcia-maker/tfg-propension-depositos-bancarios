from kedro.pipeline import Pipeline, node

from .nodes import compute_pca_analysis, generate_pca_figures


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=compute_pca_analysis,
            inputs=["train_data", "test_data", "params:pca_svd"],
            outputs=["pca_variance_table", "pca_comparison_metrics"],
            name="compute_pca_analysis_node",
        ),
        node(
            func=generate_pca_figures,
            inputs=["pca_variance_table", "pca_comparison_metrics"],
            outputs="pca_figures_meta",
            name="generate_pca_figures_node",
        ),
    ])
