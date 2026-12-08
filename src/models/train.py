"""Train a 'big production' classifier and track it with MLflow.

Usage:
    python -m src.models.train                      # uses params.yaml
    python -m src.models.train --features data/processed/title_features.csv
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs

Label: see src/models/labels.py -- it is a PROXY (major studio/streamer
attached), not real budget data.

Outputs:
    models/model.pkl                  fitted scikit-learn pipeline (joblib)
    reports/metrics.json              metrics (tracked by DVC as metrics)
    reports/feature_importance.csv    which features the model leaned on
    data/processed/predictions.csv    P(big production) for every title
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.labels import is_major

EXPERIMENT = "upcoming-titles-big-production"


def load_params(path: str = "params.yaml") -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)["train"]


def add_label(feats: pd.DataFrame) -> pd.DataFrame:
    feats = feats.copy()
    feats["big_production"] = [
        is_major(s, n) for s, n in zip(feats["studios"].fillna(""), feats["networks"].fillna(""))
    ]
    # Titles from exports that never collected studios can't be labelled.
    feats["labelled"] = feats["studios_known"].astype(str).str.lower() == "true"
    return feats


def make_model(params: dict) -> Pipeline:
    if params["model"] == "logistic_regression":
        clf = LogisticRegression(class_weight="balanced", max_iter=1000)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if params["model"] == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            class_weight="balanced",
            random_state=params["random_state"],
            n_jobs=-1,
        )
        return Pipeline([("clf", clf)])
    # TODO(Paul): add a third option, e.g. sklearn's HistGradientBoostingClassifier,
    # set `model:` in params.yaml, run `dvc repro`, and compare runs in the MLflow UI.
    raise ValueError(f"Unknown model type: {params['model']}")


def score(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
    }


def train(features_path: str, params: dict, out_dir: str = ".") -> dict:
    out = Path(out_dir)
    feats = add_label(pd.read_csv(features_path, keep_default_na=False))
    data = feats[feats["labelled"]].reset_index(drop=True)
    cols = params["features"]
    X, y = data[cols].astype(float), data["big_production"].astype(int)
    if y.nunique() < 2 or y.sum() < params["cv_folds"]:
        raise ValueError(f"Need at least {params['cv_folds']} positive titles; got {int(y.sum())}.")

    seed = params["random_state"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=params["test_size"], stratify=y, random_state=seed)

    model = make_model(params).fit(X_tr, y_tr)
    holdout = score(y_te, model.predict_proba(X_te)[:, 1])

    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    cv = StratifiedKFold(n_splits=params["cv_folds"], shuffle=True, random_state=seed)
    cv_auc = cross_val_score(make_model(params), X, y, cv=cv, scoring="roc_auc")

    metrics = {
        "n_titles_total": int(len(feats)),
        "n_titles_labelled": int(len(data)),
        "positive_rate": float(y.mean()),
        **{f"test_{k}": float(v) for k, v in holdout.items()},
        "baseline_test_accuracy": float(baseline.score(X_te, y_te)),
        "baseline_test_pr_auc": float(y_te.mean()),  # PR-AUC of a random guess
        "cv_roc_auc_mean": float(cv_auc.mean()),
        "cv_roc_auc_std": float(cv_auc.std()),
    }

    # Final model on all labelled data; out-of-fold probabilities for labelled
    # titles (honest), final-model probabilities for unlabelled ones.
    final = make_model(params).fit(X, y)
    oof = cross_val_predict(make_model(params), X, y, cv=cv, method="predict_proba")[:, 1]
    feats["p_big_production"] = final.predict_proba(feats[cols].astype(float))[:, 1]
    feats.loc[feats["labelled"], "p_big_production"] = oof
    preds = feats[["media_type", "tmdb_id", "title", "labelled", "big_production",
                   "p_big_production"]].copy()
    preds.loc[~preds["labelled"], "big_production"] = np.nan

    importance = _importance(final, cols)

    for sub in ("models", "reports", "data/processed"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    joblib.dump(final, out / "models/model.pkl")
    (out / "reports/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    importance.to_csv(out / "reports/feature_importance.csv", index=False)
    preds.sort_values("p_big_production", ascending=False).to_csv(
        out / "data/processed/predictions.csv", index=False, float_format="%.4f")

    _log_to_mlflow(params, metrics, final, X_tr, out)
    return metrics


def _importance(model: Pipeline, cols: list[str]) -> pd.DataFrame:
    clf = model.named_steps["clf"]
    values = getattr(clf, "feature_importances_", None)
    if values is None:
        values = np.abs(clf.coef_[0])
    return (pd.DataFrame({"feature": cols, "importance": values})
            .sort_values("importance", ascending=False))


def _log_to_mlflow(params, metrics, model, X_example, out: Path) -> None:
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        print("mlflow not installed -- skipping experiment tracking.")
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=params["model"]):
        mlflow.log_params({k: v for k, v in params.items() if k != "features"})
        mlflow.log_param("features", ",".join(params["features"]))
        mlflow.log_param("label", "proxy: major studio/streamer attached (src/models/labels.py)")
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out / "reports/feature_importance.csv"))
        kwargs = {"name": "model", "input_example": X_example.head(5)}
        # Newer MLflow saves sklearn models with skops and asks you to list the
        # types you trust. We trained this model ourselves, so the tree
        # structure used by RandomForest is safe to trust.
        if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
            kwargs["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]
        mlflow.sklearn.log_model(model, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/title_features.csv")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args(argv)

    metrics = train(args.features, load_params(args.params))
    width = max(map(len, metrics))
    for key, value in metrics.items():
        print(f"{key:<{width}}  {value:.3f}" if isinstance(value, float) else f"{key:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
