from kedro.pipeline import Pipeline, node

from .nodes import (
    compute_feature_importance,
    compute_propensity,
    generate_interpretation_figures,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=compute_feature_importance,
            inputs=[
                "models_pre_campaign",
                "models_post_contact",
                "test_data",
                "params:interpretation",
            ],
            outputs=["feature_importances_summary", "permutation_importance_summary"],
            name="compute_feature_importance_node",
        ),
        node(
            func=compute_propensity,
            inputs=[
                "models_pre_campaign",
                "metrics_summary",
                "test_data",
                "params:interpretation",
            ],
            outputs=["propensity_deciles", "gains_table"],
            name="compute_propensity_node",
        ),
        node(
            func=generate_interpretation_figures,
            inputs=[
                "feature_importances_summary",
                "permutation_importance_summary",
                "propensity_deciles",
                "gains_table",
            ],
            outputs="interpretation_figures_meta",
            name="generate_interpretation_figures_node",
        ),
    ])
