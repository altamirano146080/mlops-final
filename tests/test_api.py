import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mlops_final.api import create_app
from mlops_final.features import INPUT_FIELDS, load_dataset
from mlops_final.schema import PredictionRequest
from mlops_final.train import _choose_threshold, _configure_tracking


class FakeModel:
    def predict(self, rows):
        assert rows.num_col() == len(INPUT_FIELDS)
        return [0.9]


def test_dataset_has_selected_features_and_imbalanced_target():
    features, targets = load_dataset()

    assert features.shape == (4710, len(INPUT_FIELDS))
    assert set(targets) == {0, 1}
    assert targets.mean() < 0.5


def test_threshold_selection_uses_f1():
    threshold = _choose_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])

    assert 0.4 <= threshold <= 0.6


def test_databricks_tracking_uses_legacy_model_registry(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "mlops_final.train.mlflow.set_tracking_uri",
        lambda uri: calls.append(("tracking", uri)),
    )
    monkeypatch.setattr(
        "mlops_final.train.mlflow.set_registry_uri",
        lambda uri: calls.append(("registry", uri)),
    )

    _configure_tracking("databricks")

    assert calls == [("tracking", "databricks"), ("registry", "databricks")]


def test_api_predicts_and_exposes_prometheus_metrics():
    app = create_app(artifact_loader=lambda _: (FakeModel(), 0.5))
    request_data = {field: 1.0 for field in INPUT_FIELDS}

    with TestClient(app) as client:
        response = client.post("/predict", json=request_data)
        metrics = client.get("/metrics")

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1,
        "label": "significant",
        "probability_significant": 0.9,
        "threshold": 0.5,
    }
    assert metrics.status_code == 200
    assert "predictions_total{class_name=\"significant\"} 1.0" in metrics.text
    assert "mean_predicted_probability 0.9" in metrics.text
    assert "api_request_latency_seconds_count 1.0" in metrics.text


def test_api_rejects_negative_measurements():
    app = create_app(artifact_loader=lambda _: (FakeModel(), 0.5))
    request_data = {field: 1.0 for field in INPUT_FIELDS}
    request_data["depth"] = -1

    with TestClient(app) as client:
        response = client.post("/predict", json=request_data)

    assert response.status_code == 422


def test_schema_rejects_non_finite_measurements():
    request_data = {field: 1.0 for field in INPUT_FIELDS}
    request_data["depth"] = float("nan")

    with pytest.raises(ValidationError):
        PredictionRequest(**request_data)
