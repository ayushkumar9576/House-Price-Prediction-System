"""
PURPOSE:
    Defines two pipelines:

    1. continuous_deployment_pipeline:
       - Runs the full training pipeline (ml_pipeline).
       - Model is automatically registered in ZenML Model Control Plane.
       - To serve it as HTTP: mlflow models serve -m models:/price_predictor/latest -p 5001
    2. inference_pipeline:
       - Imports sample batch data.
       - Loads the registered model from MCP and runs predictions directly.
       - No external daemon or deployer required.
"""

from pipelines.training_pipeline import ml_pipeline
from steps.dynamic_importer import dynamic_importer
from steps.predictor import predictor
from zenml import pipeline, Model

@pipeline(model=Model(name="price_predictor"),enable_cache=False,)
def continuous_deployment_pipeline():
    ml_pipeline()

@pipeline(enable_cache=False)
def inference_pipeline():
    batch_data = dynamic_importer()
    predictor(input_data=batch_data)