from kedro.pipeline import Pipeline, node

from .nodes import (
    compute_data_quality_summary,
    compute_unknown_summary,
    validate_and_enrich,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=validate_and_enrich,
            inputs=["bank_raw", "params:target_column", "params:target_positive_class"],
            outputs="bank_processed",
            name="validate_and_enrich_node",
        ),
        node(
            func=compute_data_quality_summary,
            inputs="bank_raw",
            outputs="data_processing_summary",
            name="compute_data_quality_summary_node",
        ),
        node(
            func=compute_unknown_summary,
            inputs="bank_raw",
            outputs="unknown_values_summary",
            name="compute_unknown_summary_node",
        ),
    ])
