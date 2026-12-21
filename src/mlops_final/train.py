"""Tune, evaluate, track, and serialize the earthquake classifier."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.xgboost
import optuna
from mlflow.tracking import MlflowClient
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

from mlops_final.features import FEATURE_COLUMNS, load_dataset

MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "earthquake-xgboost")
RANDOM_STATE = 42


def _build_model(params):
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        **params,
    )


def _choose_threshold(targets, probabilities):
    precision, recall, thresholds = precision_recall_curve(targets, probabilities)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(f1_scores.argmax())])


def _configure_tracking(tracking_uri):
    mlflow.set_tracking_uri(tracking_uri)
    if tracking_uri == "databricks":
        mlflow.set_registry_uri("databricks")


def _plot_importance(model, features, targets, output_path):
    importance = permutation_importance(
        model,
        features,
        targets,
        scoring="average_precision",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    order = importance.importances_mean.argsort()
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.barh(
        [FEATURE_COLUMNS[index] for index in order],
        importance.importances_mean[order],
        xerr=importance.importances_std[order],
    )
    axis.set_xlabel("Decrease in average precision")
    axis.set_title("Permutation feature importance")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def train():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    _configure_tracking(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "earthquake-classification"))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    features, targets = load_dataset()
    train_features, test_features, train_targets, test_targets = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=targets,
    )
    fit_features, validation_features, fit_targets, validation_targets = (
        train_test_split(
            train_features,
            train_targets,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=train_targets,
        )
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 240),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            scores = cross_val_score(
                _build_model(params),
                fit_features,
                fit_targets,
                scoring="average_precision",
                cv=folds,
                n_jobs=1,
            )
            score = float(scores.mean())
            mlflow.log_metric("cv_average_precision", score)
            return score

    trial_count = int(os.environ.get("OPTUNA_TRIALS", "20"))
    if trial_count < 1:
        raise ValueError("OPTUNA_TRIALS must be at least 1")

    output_dir = Path(os.environ.get("MODEL_DIR", "models"))
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.json"
    metadata_path = output_dir / "model_metadata.json"
    importance_path = output_dir / "permutation_importance.png"

    with mlflow.start_run(run_name="optuna-study"):
        mlflow.log_params(
            {
                "dataset": "USGS Earthquake Catalog (mag >= 5.0)",
                "positive_class": "significant",
                "validation": "stratified 3-fold CV; stratified holdout threshold/test",
                "optimization_metric": "average_precision",
                "threshold_metric": "f1",
                "trials": trial_count,
            }
        )
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=trial_count)

        threshold_model = _build_model(study.best_params).fit(
            fit_features, fit_targets
        )
        validation_probabilities = threshold_model.predict_proba(validation_features)[
            :, 1
        ]
        threshold = _choose_threshold(validation_targets, validation_probabilities)

        model = _build_model(study.best_params).fit(train_features, train_targets)
        test_probabilities = model.predict_proba(test_features)[:, 1]
        test_predictions = (test_probabilities >= threshold).astype(int)
        test_average_precision = float(
            average_precision_score(test_targets, test_probabilities)
        )
        test_f1 = float(f1_score(test_targets, test_predictions))
        mlflow.log_params(study.best_params)
        mlflow.log_metric("test_average_precision", test_average_precision)
        mlflow.log_metric("test_f1", test_f1)
        mlflow.log_metric("production_threshold", threshold)

        model.save_model(str(model_path))
        metadata = {
            "threshold": threshold,
            "positive_class": "significant",
            "features": list(FEATURE_COLUMNS),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        _plot_importance(model, test_features, test_targets, importance_path)

        mlflow.log_artifact(str(metadata_path))
        mlflow.log_artifact(str(importance_path))
        model_info = mlflow.xgboost.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            input_example=test_features[:5],
            await_registration_for=300,
        )
        client = MlflowClient()
        registered_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        if not registered_versions:
            raise RuntimeError("MLflow did not register the trained model")
        version = max(registered_versions, key=lambda item: int(item.version)).version
        client.set_model_version_tag(MODEL_NAME, version, "threshold", str(threshold))
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        mlflow.set_tag("registered_model_version", version)
        mlflow.set_tag("model_uri", model_info.model_uri)

    print(
        json.dumps(
            {
                "model_path": str(model_path),
                "threshold": threshold,
                "test_average_precision": test_average_precision,
                "test_f1": test_f1,
                "registered_model": MODEL_NAME,
                "registered_version": version,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    train()
