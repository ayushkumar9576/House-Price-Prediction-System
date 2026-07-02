"""
PURPOSE:
    Takes a JSON string of input data and runs it through the trained model
    loaded directly from ZenML's Model Control Plane (ZenML 0.96.0+ compatible).

    NOTE: The old MLFlowDeploymentService + service.start() + service.predict()
    pattern is deprecated since ZenML 0.90.0. This step loads the model directly
    from MCP — no external daemon or deployer needed.
"""

from __future__ import annotations

import json
import logging
import numpy as np
import pandas as pd
from zenml import step, Model

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = [
    "Order", "PID", "MS SubClass", "Lot Frontage", "Lot Area",
    "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
    "Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF",
    "Total Bsmt SF", "1st Flr SF", "2nd Flr SF", "Low Qual Fin SF",
    "Gr Liv Area", "Bsmt Full Bath", "Bsmt Half Bath", "Full Bath",
    "Half Bath", "Bedroom AbvGr", "Kitchen AbvGr", "TotRms AbvGrd",
    "Fireplaces", "Garage Yr Blt", "Garage Cars", "Garage Area",
    "Wood Deck SF", "Open Porch SF", "Enclosed Porch", "3Ssn Porch",
    "Screen Porch", "Pool Area", "Misc Val", "Mo Sold", "Yr Sold",
]


@step(enable_cache=False)
def predictor(input_data: str) -> np.ndarray:
    
    logger.info("Loading trained sklearn pipeline from ZenML Model Control Plane")

    mcp_model = Model(name="price_predictor", version="latest")
    sklearn_pipeline = mcp_model.load_artifact("sklearn_pipeline")

    logger.info("Parsing input JSON data")
    data = json.loads(input_data)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object (dict), got {type(data).__name__}")

    rows = data.get("data", None)
    if rows is None:
        raise ValueError(
            "Input JSON must use orient='split' format with a 'data' key. "
            "Use: df.to_json(orient='split')"
        )

    df = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    logger.info(f"Running predictions on {len(df)} row(s)")

    predictions = sklearn_pipeline.predict(df)
    logger.info(f"Predictions: {predictions}")
    return np.array(predictions)
