from kedro.pipeline import Pipeline, node

from .nodes import (
    combine_metrics,
    split_data,
    train_post_contact,
    train_pre_campaign,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=split_data,
            inputs=["bank_processed", "params:modeling"],
            outputs=["train_data", "test_data"],
            name="split_data_node",
        ),
        node(
            func=train_pre_campaign,
            inputs=[
                "train_data",
                "test_data",
                "params:modeling",
                "params:scenario_pre_campaign",
            ],
            outputs=["metrics_pre_campaign", "models_pre_campaign"],
            name="train_pre_campaign_node",
        ),
        node(
            func=train_post_contact,
            inputs=[
                "train_data",
                "test_data",
                "params:modeling",
                "params:scenario_post_contact",
            ],
            outputs=["metrics_post_contact", "models_post_contact"],
            name="train_post_contact_node",
        ),
        node(
            func=combine_metrics,
            inputs=["metrics_pre_campaign", "metrics_post_contact"],
            outputs="metrics_summary",
            name="combine_metrics_node",
        ),
    ])
