"""
PURPOSE:
    Loads the trained sklearn pipeline from ZenML's Model Control Plane
    for use in the inference pipeline.

    NOTE: The old MLFlowModelDeployer.get_active_model_deployer() and
    find_model_server() pattern is deprecated since ZenML 0.90.0.
    This step loads the artifact directly from MCP — no deployer needed.
"""

from __future__ import annotations

import logging
from sklearn.pipeline import Pipeline
from zenml import step, Model

logger = logging.getLogger(__name__)


@step(enable_cache=False)
def prediction_service_loader(
    model_name: str = "price_predictor",
    version: str = "latest",
) -> Pipeline:
    logger.info(
        f"Loading 'sklearn_pipeline' from MCP "
        f"(model='{model_name}', version='{version}')"
    )

    try:
        mcp_model = Model(name=model_name, version=version)
        sklearn_pipeline: Pipeline = mcp_model.load_artifact("sklearn_pipeline")
    except Exception as e:
        raise RuntimeError(
            f"Could not load 'sklearn_pipeline' from ZenML MCP "
            f"(model='{model_name}', version='{version}'). "
            f"Make sure the training pipeline has been run at least once. "
            f"Original error: {e}"
        ) from e

    logger.info("Model loaded successfully from Model Control Plane")
    return sklearn_pipeline
