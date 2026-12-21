[![Automated ML project](https://github.com/altamirano146080/mlops-final/actions/workflows/ci.yml/badge.svg)](https://github.com/altamirano146080/mlops-final/actions/workflows/ci.yml)

# Automated ML project

This repository implements an end-to-end imbalanced binary classification project using the USGS Earthquake Catalog (`data/earthquakes.csv`, 4,710 complete events). Earthquakes with magnitude `>= 5.0` are treated as the positive `significant` class (about 7.5% of examples). Seven numeric seismic/geographic features are used (`latitude`, `longitude`, `depth`, `nst`, `gap`, `dmin`, `rms`), with an interactive map in the Streamlit GUI to select coordinates.

## Validation and model selection

The data is split with stratification into 80% training and 20% final test data. The training portion is stratified again to reserve validation data for selecting the production decision threshold. Optuna maximizes mean average precision across three stratified folds on the fitting portion; average precision is threshold-independent and suitable for imbalanced classes. The threshold is chosen by validation F1, then held fixed while evaluating F1 and average precision on the untouched test set.

Training logs one MLflow parent run for the Optuna study and one nested run per trial. It logs the search configuration and test metrics, a permutation-importance plot, and the serialized XGBoost model. The registered model is assigned the `champion` alias, with the selected threshold stored as a model-version tag and in the local model metadata used by inference.

## Train, test, run

Install [uv](https://docs.astral.sh/uv/) and Docker, then run:

```bash
uv sync --group train --group test
uv run pytest
uv run python -m mlops_final.train
```

By default, local MLflow tracking uses `sqlite:///mlflow.db`. To share runs and registered models through Databricks, set `MLFLOW_TRACKING_URI=databricks`, `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, and `MLFLOW_EXPERIMENT_NAME` (e.g., `/Users/<your-email>/mlops-final`) in the environment before training. `MODEL_DIR` and `OPTUNA_TRIALS` are optional environment settings. The training script defaults to 20 Optuna trials; use a larger count for a final experiment.

Training creates `models/model.json`, `models/model_metadata.json`, and `models/permutation_importance.png`. The model uses XGBoost's JSON serialization; inference reads the chosen threshold from the metadata sidecar. Training dependencies (MLflow, Optuna, scikit-learn, and Matplotlib) are isolated in the `train` dependency group and aren't installed in the serving image.

## API, GUI, and monitoring

After training, build and launch all services:

```bash
docker compose up --build
```

- Streamlit GUI: <http://localhost:8501>
- FastAPI docs and health check: <http://localhost:8000/docs> and <http://localhost:8000/health>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (initial credentials: `admin` / `admin`)

The API loads model and threshold once during application startup. `GET /metrics` exposes Prometheus counters for requests, errors, and predictions by class; a running mean predicted probability gauge; and a request-latency histogram. Prometheus scrapes the API every 15 seconds. Grafana is provisioned with the Prometheus data source and an initial model-monitoring dashboard. Metrics are process-local and reset when the API container restarts.

## CI/CD

The GitHub Actions workflow installs dependencies, runs tests, trains and serializes the model (logging to Databricks via repository secrets), builds the Docker image, and publishes it to GitHub Container Registry on pushes to `main`. Training and image build happen in the same job so the generated model is included in the image. The Compose stack is the deployment configuration for a Docker host; publishing the image does not provision an external host.
