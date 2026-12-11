"""FastAPI inference service and Prometheus instrumentation."""

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from xgboost import Booster, DMatrix

from mlops_final.schema import PredictionRequest, PredictionResponse

REQUESTS = Counter("api_requests_total", "Prediction API requests")
ERRORS = Counter("api_prediction_errors_total", "Prediction failures")
PREDICTIONS = Counter(
    "predictions_total", "Predictions by class", ["class_name"]
)
LATENCY = Histogram("api_request_latency_seconds", "Prediction request latency")
MEAN_PROBABILITY = Gauge(
    "mean_predicted_probability", "Running mean probability of significant earthquake"
)
_probability_sum = 0.0
_probability_count = 0
_probability_lock = Lock()


def load_artifacts(model_path):
    model_path = Path(model_path)
    metadata_path = model_path.with_name("model_metadata.json")
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Model artifacts are missing; expected {model_path} and {metadata_path}"
        )
    model = Booster()
    model.load_model(str(model_path))
    metadata = json.loads(metadata_path.read_text())
    return model, float(metadata["threshold"])


def create_app(model_path=None, artifact_loader=load_artifacts):
    model_path = Path(model_path or os.environ.get("MODEL_PATH", "models/model.json"))

    @asynccontextmanager
    async def lifespan(app):
        app.state.model, app.state.threshold = artifact_loader(model_path)
        yield

    app = FastAPI(title="Earthquake Significance API", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest):
        global _probability_count, _probability_sum
        started = time.perf_counter()
        REQUESTS.inc()
        try:
            probability = float(
                app.state.model.predict(DMatrix(request.as_model_row()))[0]
            )
            threshold = app.state.threshold
            prediction = int(probability >= threshold)
            label = "significant" if prediction else "minor"
            PREDICTIONS.labels(class_name=label).inc()
            with _probability_lock:
                _probability_sum += probability
                _probability_count += 1
                MEAN_PROBABILITY.set(_probability_sum / _probability_count)
            return PredictionResponse(
                prediction=prediction,
                label=label,
                probability_significant=probability,
                threshold=threshold,
            )
        except Exception as exc:
            ERRORS.inc()
            raise HTTPException(status_code=500, detail="Prediction failed") from exc
        finally:
            LATENCY.observe(time.perf_counter() - started)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
