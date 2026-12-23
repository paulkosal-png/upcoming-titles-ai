import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.monitoring.drift import bin_edges, build_reference, check_drift, main

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {
    "train": {"features": ["n_credits", "n_people", "has_dop"]},
    "monitoring": {"psi_warn": 0.1, "psi_alert": 0.2, "prediction_psi_alert": 0.2,
                   "max_drifted_features": 2, "min_pr_auc": 0.55, "n_bins": 5},
}


@pytest.fixture
def features():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "title": [f"Secret Title {i}" for i in range(400)],
        "tmdb_id": range(900000, 900400),
        "n_credits": rng.poisson(8, 400),
        "n_people": rng.poisson(6, 400),
        "has_dop": rng.integers(0, 2, 400),
    })


@pytest.fixture
def predictions():
    return pd.DataFrame({"p_big_production": np.random.default_rng(1).beta(2, 8, 400)})


@pytest.fixture
def reference(features, predictions):
    return build_reference(features, PARAMS, "sample", predictions)


def test_identical_data_has_no_drift(features, predictions, reference):
    report = check_drift(features, reference, PARAMS, predictions, {"test_pr_auc": 0.6})
    assert report["retrain_recommended"] is False
    assert report["reasons"] == []
    assert all(v == pytest.approx(0) for v in report["per_feature_psi"].values())
    assert report["prediction_psi"] == pytest.approx(0)
    assert report["performance_below_threshold"] is False


def test_optional_checks_are_null_when_not_run(features, reference):
    report = check_drift(features, reference, PARAMS)
    assert report["prediction_psi"] is None
    assert report["performance_below_threshold"] is None


def test_shifted_features_recommend_retrain(features, reference):
    shifted = features.assign(n_credits=features.n_credits + 10, n_people=features.n_people + 10)
    report = check_drift(shifted, reference, PARAMS)
    assert report["drifted_features"] == ["n_credits", "n_people"]
    assert report["retrain_recommended"] is True
    assert "2 features drifted" in report["reasons"][0]


def test_one_drifted_feature_is_not_enough(features, reference):
    report = check_drift(features.assign(n_credits=features.n_credits + 10), reference, PARAMS)
    assert report["drifted_features"] == ["n_credits"]
    assert report["retrain_recommended"] is False


def test_shifted_predictions_recommend_retrain(features, predictions, reference):
    report = check_drift(features, reference, PARAMS, predictions + 0.4)
    assert report["drifted_features"] == []
    assert report["retrain_recommended"] is True
    assert "Predictions drifted" in report["reasons"][0]


def test_low_pr_auc_recommends_retrain(features, reference):
    report = check_drift(features, reference, PARAMS, metrics={"test_pr_auc": 0.4})
    assert report["performance_below_threshold"] is True
    assert report["retrain_recommended"] is True
    assert "PR-AUC 0.400" in report["reasons"][0]


@pytest.mark.parametrize("before, after", [
    ([1] * 90 + [0] * 10, [1] * 40 + [0] * 60),              # mostly-on flag
    ([0] * 90 + [1] * 10, [0] * 40 + [1] * 60),              # mostly-off flag
    ([1] * 100, [1] * 50 + [0] * 50),                        # constant in the reference
    ([9] * 90 + list(range(8)), [9] * 40 + [3] * 60),        # quantiles all equal the maximum
])
def test_drift_is_seen_in_flags_and_lopsided_counts(before, after):
    params = {**PARAMS, "train": {"features": ["x"]}}
    reference = build_reference(pd.DataFrame({"x": before}), params, "sample")
    report = check_drift(pd.DataFrame({"x": after}), reference, params)
    assert report["drifted_features"] == ["x"]


def test_bin_edges_are_strictly_increasing():
    edges = bin_edges(np.array([0] * 70 + list(range(1, 31))), 5)
    assert edges == sorted(set(edges))


def test_missing_values_and_stale_reference_are_errors(features, reference):
    with pytest.raises(ValueError, match="missing or non-numeric"):
        check_drift(features.assign(n_credits=np.nan), reference, PARAMS)
    with pytest.raises(ValueError, match="Rebuild the reference"):
        check_drift(features, reference, {**PARAMS, "train": {"features": ["n_credits"]}})


def test_cli_round_trip_and_fail_on_drift(tmp_path, features):
    paths = {name: str(tmp_path / name) for name in ("f.csv", "ref.json", "out.json", "params.yaml")}
    Path(paths["params.yaml"]).write_text(yaml.safe_dump(PARAMS), encoding="utf-8")
    common = ["--features", paths["f.csv"], "--reference", paths["ref.json"],
              "--params", paths["params.yaml"]]
    features.to_csv(paths["f.csv"], index=False)
    assert main([*common, "--build-reference", "--source", "sample"]) == 0

    check = [*common, "--output", paths["out.json"], "--fail-on-drift"]
    assert main(check) == 0
    features.assign(n_credits=99, n_people=99).to_csv(paths["f.csv"], index=False)
    assert main(check) == 1
    assert json.loads(Path(paths["out.json"]).read_text())["retrain_recommended"] is True


def _strings(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def test_built_reference_holds_no_titles_or_ids(reference):
    text = json.dumps(reference)
    assert "Secret Title" not in text
    assert "tmdb_id" not in text


def test_committed_reference_is_aggregate_only():
    reference = json.loads((ROOT / "reports/reference_stats.json").read_text(encoding="utf-8"))
    features = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["train"]["features"]
    allowed = {"source", "full", "sample", "n_rows", "features", "prediction",
               "mean", "std", "bin_edges", "bin_shares", *features}
    assert set(reference["features"]) == set(features)
    assert set(_strings(reference)) <= allowed
