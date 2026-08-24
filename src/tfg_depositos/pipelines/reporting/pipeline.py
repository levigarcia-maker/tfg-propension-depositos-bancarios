from kedro.pipeline import Pipeline, node

from .nodes import consolidate_figures, consolidate_tables


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=consolidate_figures,
            inputs=["params:reporting"],
            outputs="reporting_figures_meta",
            name="consolidate_figures_node",
        ),
        node(
            func=consolidate_tables,
            inputs=["params:reporting"],
            outputs="reporting_tables_meta",
            name="consolidate_tables_node",
        ),
    ])
