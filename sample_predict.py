"""
sample_predict.py
-----------------
Run a single-record prediction against the House Price Prediction model.

TWO MODES
=========
1. ZenML MCP (default / recommended)
   Loads the trained sklearn pipeline directly from ZenML's Model Control
   Plane — no HTTP server required.

       python sample_predict.py
       python sample_predict.py --mode zenml
       python sample_predict.py --mode zenml --model-version latest

2. MLflow HTTP server
   POSTs to a running `mlflow models serve` process.

       # First start the server in another terminal:
       tracking_uri = python -c "from zenml.client import Client; print(Client().active_stack.experiment_tracker.get_tracking_uri())"
       $env:MLFLOW_TRACKING_URI = "{tracking_uri}"
       mlflow models serve -m "models:/price_predictor/latest" -p 5001 --env-manager=local

       # Then
       python sample_predict.py --mode http
       python sample_predict.py --mode http --url http://127.0.0.1:5001/invocations
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


SAMPLE_RECORD: dict = {
    "Order":            1,
    "PID":              526301100,
    "MS SubClass":      60,
    "Lot Frontage":     65.0,
    "Lot Area":         1450,
    "Overall Qual":     7,
    "Overall Cond":     5,
    "Year Built":       2003,
    "Year Remod/Add":   2003,
    "Mas Vnr Area":     196.0,
    "BsmtFin SF 1":     706.0,
    "BsmtFin SF 2":     0.0,
    "Bsmt Unf SF":      150.0,
    "Total Bsmt SF":    856.0,
    "1st Flr SF":       856,
    "2nd Flr SF":       854,
    "Low Qual Fin SF":  0,
    "Gr Liv Area":      np.log(1710.0), 
    "Bsmt Full Bath":   1,
    "Bsmt Half Bath":   0,
    "Full Bath":        2,
    "Half Bath":        1,
    "Bedroom AbvGr":    3,
    "Kitchen AbvGr":    1,
    "TotRms AbvGrd":    8,
    "Fireplaces":       0,
    "Garage Yr Blt":    2003.0,
    "Garage Cars":      2,
    "Garage Area":      548.0,
    "Wood Deck SF":     0.0,
    "Open Porch SF":    61,
    "Enclosed Porch":   0,
    "3Ssn Porch":       0,
    "Screen Porch":     0,
    "Pool Area":        0,
    "Misc Val":         0,
    "Mo Sold":          2,
    "Yr Sold":          2008,
    "MS Zoning":        "RL",
    "Street":           "Pave",
    "Alley":            "NA",
    "Lot Shape":        "Reg",
    "Land Contour":     "Lvl",
    "Utilities":        "AllPub",
    "Lot Config":       "Inside",
    "Land Slope":       "Gtl",
    "Neighborhood":     "CollgCr",
    "Condition 1":      "Norm",
    "Condition 2":      "Norm",
    "Bldg Type":        "1Fam",
    "House Style":      "2Story",
    "Roof Style":       "Gable",
    "Roof Matl":        "CompShg",
    "Exterior 1st":     "VinylSd",
    "Exterior 2nd":     "VinylSd",
    "Mas Vnr Type":     "BrkFace",
    "Exter Qual":       "Gd",
    "Exter Cond":       "TA",
    "Foundation":       "PConc",
    "Bsmt Qual":        "Gd",
    "Bsmt Cond":        "TA",
    "Bsmt Exposure":    "No",
    "BsmtFin Type 1":   "GLQ",
    "BsmtFin Type 2":   "Unf",
    "Heating":          "GasA",
    "Heating QC":       "Ex",
    "Central Air":      "Y",
    "Electrical":       "SBrkr",
    "Kitchen Qual":     "Gd",
    "Functional":       "Typ",
    "Fireplace Qu":     "NA",
    "Garage Type":      "Attchd",
    "Garage Finish":    "RFn",
    "Garage Qual":      "TA",
    "Garage Cond":      "TA",
    "Paved Drive":      "Y",
    "Pool QC":          "NA",
    "Fence":            "NA",
    "Misc Feature":     "NA",
    "Sale Type":        "WD",
    "Sale Condition":   "Normal",
}


def predict_zenml(model_version: str = "latest") -> None:
    try:
        from zenml import Model
    except ImportError:
        logger.error(
            "ZenML is not installed. Install it with:  pip install 'zenml[server]'"
        )
        sys.exit(1)

    logger.info(
        "Loading 'price_predictor' (version=%s) from ZenML Model Control Plane...",
        model_version,
    )

    try:
        mcp_model = Model(name="price_predictor", version=model_version)
        sklearn_pipeline = mcp_model.load_artifact("sklearn_pipeline")
    except Exception as exc:
        logger.error(
            "Failed to load model from ZenML MCP: %s\n"
            "Make sure you have run the training pipeline first:\n"
            "    python run_deployment.py",
            exc,
        )
        sys.exit(1)

    df = pd.DataFrame([SAMPLE_RECORD])
    logger.info("Running prediction on 1 record via ZenML MCP...")

    try:
        log_prediction = sklearn_pipeline.predict(df)
    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        sys.exit(1)

    prediction = np.exp(log_prediction)
    _print_result(prediction)


def predict_http(url: str) -> None:
    try:
        import requests
    except ImportError:
        logger.error(
            "The 'requests' library is not installed. Install it with:  pip install requests"
        )
        sys.exit(1)

    df = pd.DataFrame([SAMPLE_RECORD])

    payload = {
        "dataframe_split": {
            "columns": df.columns.tolist(),
            "data":    df.values.tolist(),
        }
    }

    logger.info("Sending prediction request to: %s", url)
    headers = {"Content-Type": "application/json"}

    try:
        response = requests.post(
            url, headers=headers, data=json.dumps(payload), timeout=15
        )
    except requests.exceptions.ConnectionError:
        logger.error(
            "Could not connect to %s.\n"
            "Is the MLflow prediction server running?\n"
            "Start it with:\n"
            "    mlflow models serve -m models:/price_predictor/latest -p 5001",
            url,
        )
        sys.exit(1)
    except requests.exceptions.Timeout:
        logger.error("Request timed out after 15 seconds.")
        sys.exit(1)
    except requests.exceptions.RequestException as exc:
        logger.error("Unexpected request error: %s", exc)
        sys.exit(1)

    if response.status_code == 200:
        result = response.json()
        log_predictions = result.get("predictions", result)
        predictions = np.exp(np.array(log_predictions))
        _print_result(predictions)
    else:
        logger.error(
            "Server returned HTTP %d:\n%s", response.status_code, response.text
        )
        sys.exit(1)

def _print_result(predictions: np.ndarray) -> None:
    price = float(predictions[0])
    logger.info("Prediction successful.")
    print()
    print("=" * 45)
    print("  PREDICTED HOUSE SALE PRICE")
    print("=" * 45)
    print(f"  ${price:,.2f}")
    print("=" * 45)
    print()

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sample prediction for the House Price Prediction model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode",
        choices=["zenml", "http"],
        default="zenml",
        help=(
            "'zenml' (default): load model directly from ZenML MCP — no server needed. "
            "'http': POST to a running 'mlflow models serve' process."
        ),
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5001/invocations",
        help=(
            "MLflow server endpoint (only used with --mode http). "
            "Default: http://127.0.0.1:5001/invocations"
        ),
    )
    parser.add_argument(
        "--model-version",
        default="latest",
        help=(
            "ZenML model version to load (only used with --mode zenml). "
            "Default: latest"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.mode == "zenml":
        predict_zenml(model_version=args.model_version)
    else:
        predict_http(url=args.url)
