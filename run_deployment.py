"""
PURPOSE:
    Command-line entry point for model deployment

    Default (no flags):
        Runs continuous_deployment_pipeline (trains + registers model in MCP).
        Prints MLflow UI command and model serving instructions.
    With --run-inference:
        Also runs the inference_pipeline to validate predictions.

    HOW TO RUN:
    python run_deployment.py
    python run_deployment.py --run-inference
"""

import click
from pipelines.deployment_pipeline import continuous_deployment_pipeline, inference_pipeline
from rich import print
from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri

@click.command()
@click.option(
    "--run-inference",
    is_flag=True,
    default=False,
    help="Also run the inference pipeline after training.",
)
def run_main(run_inference: bool)-> None:
    print("[bold green]Running continuous deployment pipeline (train + register)...[/bold green]")
    
    continuous_deployment_pipeline()

    tracking_uri = get_tracking_uri()

    print(
        "\n[bold]Training complete![/bold] The model is registered in ZenML MCP and MLflow registry.\n\n"
        "[bold]── Inspect runs in MLflow UI ──[/bold]\n"
        f"    [cyan]mlflow ui --backend-store-uri '{tracking_uri}'[/cyan]\n\n"
        "[bold]── Serve via MLflow HTTP (copy-paste this block) ──[/bold]\n"
        f"    [cyan]$env:MLFLOW_TRACKING_URI = \"{tracking_uri}\"[/cyan]\n"
        "    [cyan]mlflow models serve -m models:/price_predictor/latest -p 5001 --env-manager=local[/cyan]\n\n"
        "[bold]── Then predict ──[/bold]\n"
        "    [cyan]python sample_predict.py --mode http[/cyan]\n\n"
        "[bold]── Or predict directly (no server needed) ──[/bold]\n"
        "    [cyan]python sample_predict.py[/cyan]\n"
    )

    if run_inference:
        print("[bold green]Running inference pipeline...[/bold green]")
        inference_pipeline()
        print("[bold green]Inference complete.[/bold green]")


if __name__ == "__main__":
    run_main()