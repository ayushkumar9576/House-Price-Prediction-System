"""
PURPOSE:
    Command-line entry point for model deployment. Two modes:

    Default (no flags):
        1. Runs the continuous_deployment_pipeline (trains + deploys)
        2. Runs the inference_pipeline (batch prediction test)
        3. Prints the MLflow server URL and tracking URI

    With --stop-service:
        Stops the running MLflow prediction server daemon.

    HOW TO RUN:
    python run_deployment.py                  (or: make deploy)
    python run_deployment.py --stop-service   (or: make stop-deploy)
"""

import click
from pipelines.deployment_pipeline import continuous_deployment_pipeline, inference_pipeline
from rich import print
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import MLFlowModelDeployer

@click.command()
@click.option(
    "--stop-service",
    is_flag=True,
    default=False,
    help="Stop the prediction service when done",
)
def run_main(stop_service: bool):
    model_name = "price_predictor"

    if stop_service:
        model_deployer = MLFlowModelDeployer.get_active_model_deployer()

        existing_services = model_deployer.find_model_server(
            pipeline_name="continuous_deployment_pipeline",
            pipeline_step_name="mlflow_model_deployer_step",
            model_name=model_name,
            running=True,
        )

        if existing_services:
            existing_services[0].stop(timeout=10)
        return
    
    continuous_deployment_pipeline()

    model_deployer = MLFlowModelDeployer.get_active_model_deployer()

    print("Going to run inference pipeline")
    inference_pipeline()
    print("completed inference pipeline")
    print(
        "Now run \n "
        f"    mlflow ui --backend-store-uri {get_tracking_uri()}\n"
        "To inspect your experiment runs within the mlflow UI.\n"
        "You can find your runs tracked within the `continuous_deployment_pipeline`"
        " experiment. Here you'll also be able to compare runs."
    )

    service = model_deployer.find_model_server(
        pipeline_name="continuous_deployment_pipeline",
        pipeline_step_name="mlflow_model_deployer_step",
    )

    if service[0]:
        print(
            f"The MLflow prediction server is running locally as a daemon "
            f"process and accepts inference requests at:\n"
            f"    {service[0].prediction_url}\n"
            f"To stop the service, re-run the same command and supply the "
            f"`--stop-service` argument."
        )

if __name__ == "__main__":
    run_main()