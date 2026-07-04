# Prices Predictor System

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)](https://python.org)
[![ZenML](https://img.shields.io/badge/ZenML-0.96.1+-blueviolet?logo=zenml)](https://zenml.io)
[![MLflow](https://img.shields.io/badge/MLflow-3.14.0+-orange?logo=mlflow)](https://mlflow.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0+-red?logo=streamlit)](https://streamlit.io)

A **production-ready, end-to-end MLOps pipeline** for predicting House price trained on the [Ames Housing dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset). This project demonstrate a clean software engineering principles applied to machine learning: Strategy + Factory design patterns, ZenML pipeline orchestration, MLflow experiment tracking, and a Streamlit prediction UI — all operating together without a single hardcoded path or undeclared dependency.

---

## Project Structure

```
House Price Prediction model/
│
├── data/
│   ├── archive.zip                   ← Raw dataset (Ames Housing CSV)
│   └── extracted_data/               ← Unpacked CSV files
│
├── src/                              ← Core business logic (strategy pattern)
│   ├── ingest_data.py                ← ZIP extractor + CSV reader
│   ├── handle_missing_value.py       ← MeanImputer / MedianImputer / ModeImputer
│   ├── feature_engineering.py        ← LogTransformation / StandardScaling /
│   │                                    MinMaxScaling / OneHotEncoding
│   ├── outlier_detection.py          ← Z-score & IQR-based outlier removal
│   ├── data_splitter.py              ← Train/test split logic
│   ├── model_training.py             ← LinearRegressionStrategy (extensible)
│   └── model_evaluator.py            ← R² & MSE computation
│
├── steps/                            ← ZenML pipeline steps (thin wrappers)
│   ├── data_ingestion_step.py
│   ├── handle_missing_value_step.py
│   ├── feature_engineering_step.py
│   ├── outlier_detection_step.py
│   ├── data_splitter_step.py
│   ├── model_building_step.py        ← Trains sklearn Pipeline + logs to MLflow
│   ├── model_evaluation_step.py
│   ├── dynamic_importer.py           ← Generates sample batch data (JSON)
│   ├── predictor.py                  ← Loads model from ZenML MCP → predicts
│   ├── model_loader.py
│   └── prediction_service_loader.py
│
├── pipelines/
│   ├── training_pipeline.py          ← ml_pipeline() — full training DAG
│   └── deployment_pipeline.py        ← continuous_deployment + inference pipelines
│
├── run_pipeline.py                   ← Entry point: run training pipeline
├── run_deployment.py                 ← Entry point: train + register + serve
├── config.yaml                       ← ZenML model metadata & docker settings
├── Makefile                          ← Convenience targets (train, deploy, ui)
├── pyproject.toml ← Project metadata, build configuration, and tool settings
└── Requirements.txt                  ← All Python dependencies
```

## Architecture Overview
```
                    ╔══════════════════════════════════╗ 
                    ║   data/archive.zip               ║ 
                    ║   Ames Housing Dataset           ║ 
                    ║   ~2930 rows · 82 features       ║ 
                    ╚══════════════════════════════════╝
                                    │
                                    │  file_path
                                    ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║            ZenML Training Pipeline   (pipelines/training_pipeline.py)        ║
║                                                                              ║
║   ┌─────────────────┐     ┌──────────────────────┐     ┌─────────────────┐   ║
║   │1. data_ingestion│────►│2. handle_missing_vals│────►│3. feature_eng.  │   ║
║   │   Extract ZIP   │     │   Mean / Mode impute │     │   log1p(skewed) │   ║
║   └─────────────────┘     └──────────────────────┘     └────────┬────────┘   ║
║                                                                 │            ║
║                                                                 ▼            ║
║   ┌─────────────────────┐    ┌─────────────────┐      ┌─────────────────┐    ║
║   │6. model_building    │◄───│5. data_splitter │◄─────│4. outlier_detect│    ║
║   │   ColumnTransformer │    │   80 / 20 split │      │   Z-score filter│    ║
║   │  + LinearRegression │    └─────────────────┘      └─────────────────┘    ║
║   └──────────┬──────────┘                                                    ║
║              │                                                               ║
║              ▼                                                               ║
║      ┌─────────────────┐                                                     ║
║      │7. model_eval.   │                                                     ║
║      │   R²  &  MSE    │                                                     ║
║      └─────────────────┘                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
                                        │  autolog()
                                        │                                     
                    ┌──────────────────┬┘
                    │                  │
                    ▼                  ▼
         ╔══════════════╗    ╔══════════════════════╗
         ║   --MLflow   ║    ║    --ZenML MCP       ║
         ║  Experiment  ║    ║  Model Control Plane ║
         ║  Tracker     ║    ║  price_predictor     ║
         ║  (params,    ║    ║  (sklearn_pipeline   ║
         ║   metrics,   ║    ║   artifact)          ║
         ║   artifacts) ║    ╚══════════╦═══════════╝
         ╚══════════════╝               │
                                        │  run_deployment.py
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║          -- ZenML Deployment Pipeline  (pipelines/deployment_pipeline.py)    ║
║                                                                              ║
║  ┌────────────────────────────────────────────────────────┐                  ║
║  │  continuous_deployment_pipeline                        │                  ║
║  │                                                        │                  ║
║  │   ml_pipeline() ──────────────► Model registered      │                   ║
║  │   (full 7-step training)         in ZenML MCP          │                  ║
║  └────────────────────────────────────────────────────────┘                  ║
║                                                                              ║
║  ┌────────────────────────────────────────────────────────┐                  ║
║  │  inference_pipeline              [--run-inference flag]│                  ║
║  │                                                        │                  ║
║  │   dynamic_importer ──► predictor ──► np.ndarray        │                  ║
║  │   (sample JSON batch)   (MCP load)   (predictions)     │                  ║
║  └────────────────────────────────────────────────────────┘                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        │  streamlit run app.py
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║              --  Streamlit App   (app.py)                                    ║
║                                                                              ║
║  ┌──────────────────────┐          ┌────────────────────────────────────┐    ║
║  │   -- Property Form   │          │   -- Model Load (from ZenML MCP)   │    ║
║  │                      │          │                                    │    ║
║  │  · Location & Zoning │  submit  │  Model("price_predictor",          │    ║
║  │  · Overall Quality   ├─────────►│   version="latest")                │    ║
║  │  · Living Area / SF  │          │  .load_artifact("sklearn_pipeline")│    ║
║  │  · Bedrooms / Baths  │          │                                    │    ║
║  │  · Garage, Fireplace │          │  pipeline.predict(input_df)        │    ║
║  │  · Year Built / Sold │          │  np.expm1(y_pred)  ← reverse log   │    ║
║  └──────────────────────┘          └────────────────┬───────────────────┘    ║
║                                                     │                        ║
║                                                     ▼                        ║
║                              ┌──────────────────────────────────┐            ║
║                              │     -- Results Dashboard         │            ║
║                              │  · Predicted Sale Price  ($USD)  │            ║
║                              │  · Price range estimate          │            ║
║                              │  · Input feature summary table   │            ║
║                              └──────────────────────────────────┘            ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## How to Run
(all the command is for powershell)

### 1. Clone & Virtual Env & Install

```bash
git clone https://github.com/ayushkumar9576/House-Price-Prediction-System-MLOps.git
cd House-Price-Prediction-System-MLOps

python -m venv Virtual
# Windows:
    Virtual\Scripts\activate
# Linux:
    source Virtual/bin/activate

pip install -r Requirements.txt
pip install -e .
```

Also downlaod using Makefile(For linux)
```bash
make install
```

### 2. Initialise ZenML

```bash
zenml init
zenml integration install mlflow -y
zenml experiment-tracker register mlflow_tracker --flavor=mlflow
zenml stack register mlflow_stack -a default -o default -e mlflow_tracker
zenml stack set mlflow_stack

# Or(for Linux)

make initialize
```

### 3. Train the model

```bash
python -m run_pipeline

# or (for Linux)

make train
```
This runs the full training pipeline: ingestion → cleaning → feature engineering → outlier removal → train/test split → model fit → evaluation. Metrics (MSE, R²) are logged to MLflow automatically

### 4. Inspect Experiments in MLflow

```bash
mlflow ui --backend-store-uri '<tracking_uri printed after make train>'

# After training, the terminal prints the exact command. Run it directly:
```
Then open http://127.0.0.1:5000 to browse runs, params, and metrics.

### 5. Deploy the Model

```bash
python run_deployment.py

# or(for Linux)

make deploy
```
Runs the continuous_deployment_pipeline — trains the model and registers it in the ZenML Model Control Plane (price_predictor). The terminal prints the MLflow serving command:


### 6. Run Batch Inference

```bash
python run_deployment.py --run-inference

# or(for Linux)

make inference

# Runs the inference_pipeline — generates a sample batch via dynamic_importer, loads the latest registered model directly from the ZenML MCP, and prints predictions to the terminal. No external server required.
```

### 7. Start Server and Send a Sample Prediction (CLI)

```bash
python -c "from zenml.client import Client; print(Client().active_stack.experiment_tracker.get_tracking_uri())"
# Get tracking Url

$env:MLFLOW_TRACKING_URI = "tracking_url"
# Run this with the tracking url printed above

mlflow models serve -m "models:/price_predictor/latest" -p 5001 --env-manager=local
# Start the server
```

For Sample prediction

```bash
# Mode 1 — ZenML MCP (default, no server needed):
python sample_predict.py
python sample_predict.py --mode zenml

# Mode 2 — MLflow HTTP server (server must be running first):
python sample_predict.py --mode http
python sample_predict.py --mode http --url http://127.0.0.1:5001/invocations
```


### 8. Launch the Streamlit App

```bash

streamlit run streamlit_app.py

```
Then open http://localhost:8501 to use the interactive property price predictor.

### 9. Fix Mlflow

```bash
python fix_mlflow.py --deleted --model --experiment
```
Run this if there is any error with experinment or models

### 10. Clean Up

```bash
python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
python -c "import shutil; [shutil.rmtree(d, ignore_errors=True) for d in ['.zen', 'mlruns', 'mlartifacts', 'extracted_data']]"

# or(for Linux)

make clean
```
Removes __pycache__, .zen, mlruns, mlartifacts, and extracted_data directories.


---

## Pipeline Steps Reference

### Training Pipeline

| # | Step | Input(s) | Output(s) | Key Behaviour |
|---|------|----------|-----------|---------------|
| 1 | `data_ingestor_step` | `file_path: str` | `pd.DataFrame` | Detects file extension → `DataIngestorFactory` → `ZipDataIngestor.ingest()` → extracts ZIP, reads single CSV |
| 2 | `handle_missing_value_step` | `df: pd.DataFrame` | `pd.DataFrame` | `FillMissingValueStrategy(method="mean")` — fills numeric NaNs with column mean; categorical NaNs with mode |
| 3 | `feature_engineering_step` | `df: pd.DataFrame`, `strategy: str = "log"`, `features: list[str]` | `pd.DataFrame` | `LogTransformation` → `np.log1p()` on `["Gr Liv Area", "SalePrice"]` to reduce right-skew |
| 4 | `outlier_detection_step` | `df: pd.DataFrame` | `pd.DataFrame` | `ZScoreOutlierDetection(threshold=3.0)` → drops any row where a numeric feature's Z-score exceeds 3 |
| 5 | `data_splitter_step` | `df: pd.DataFrame`, `target_columns: str = "SalePrice"` | `X_train, X_test, y_train, y_test` | `SimpleTrainTestSplit(test_size=0.2, random_state=42)` — reproducible 80/20 split |
| 6 | `model_building_step` | `X_train: pd.DataFrame`, `y_train: pd.Series` | `sklearn.pipeline.Pipeline` | `ColumnTransformer` (mean imputer for numerics, most-frequent + OHE for categoricals) → `LinearRegression`; `mlflow.sklearn.autolog()` logs all params & metrics |
| 7 | `model_evaluator_step` | `trained_model: Pipeline`, `X_test: pd.DataFrame`, `y_test: pd.Series` | `r2: float`, `mse: float` | `RegressionModelEvaluationStrategy` — computes `r2_score` + `mean_squared_error`, returns both as ZenML artifacts |

---

### Deployment Pipeline

| Pipeline | Step | Input(s) | Output(s) | Key Behaviour |
|----------|------|----------|-----------|---------------|
| `continuous_deployment_pipeline` | `ml_pipeline` | — | Registered model in ZenML MCP | Runs all 7 training steps; model auto-registered under name `price_predictor` |
| `inference_pipeline` | `dynamic_importer` | — | `str` (JSON) | Constructs a 2-row sample `DataFrame` with realistic Ames Housing features → serialises with `df.to_json(orient="split")` |
| `inference_pipeline` | `predictor` | `input_data: str` | `np.ndarray` | `Model(name="price_predictor", version="latest").load_artifact("sklearn_pipeline")` → parses JSON → `pipeline.predict(df)` → returns predictions |

---

### Model Artifact

| Property | Value |
|----------|-------|
| **Model name** | `price_predictor` |
| **Artifact name** | `sklearn_pipeline` |
| **Artifact type** | `ArtifactType.MODEL` |
| **Tracked by** | `mlflow_tracker` |
| **Cache** | Disabled (`enable_cache=False`) |
| **License** | Apache 2.0 |
| **Tags** | `regression`, `housing`, `price_prediction` |
