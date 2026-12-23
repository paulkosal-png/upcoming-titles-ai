"""Check whether new data or predictions have drifted from a saved reference.

Usage:
    # Save aggregate stats for the data the model was trained on:
    python -m src.monitoring.drift --build-reference --source full \
        --features data/processed/title_features.csv \
        --predictions data/processed/predictions.csv
    # Compare new data with that reference (the default mode):
    python -m src.monitoring.drift --features data/processed/title_features.csv

Drift is measured with the Population Stability Index (PSI): split the reference
into bins, then compare the share of rows per bin then and now.
    PSI = sum((current - reference) * ln(current / reference))
0 means identical. Common rules of thumb: under 0.1 stable, over 0.2 a real shift.
Thresholds live under `monitoring:` in params.yaml.

Prediction PSI only means "the data moved" if the same model scored both sets. Scores
from a retrained model shift because the model changed, so don't pass those.

Outputs (aggregate numbers only: no titles, IDs, people or studios):
    reports/reference_stats.json   bin edges, bin shares, mean, std, row counts
    reports/drift_report.json      PSI per feature and whether to retrain
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PREDICTION_COLUMN = "p_big_production"
EPSILON = 1e-4  # stands in for an empty bin's share, so PSI never takes log(0)


def _values(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        raise ValueError(f"Column '{column}' is missing.")
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError(f"Column '{column}' has no rows.")
    if not np.isfinite(values).all():
        raise ValueError(f"Column '{column}' has missing or non-numeric values.")
    return values


def bin_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Inner bin edges. Each bin includes its upper edge; the outer bins are open-ended.

    Most features here are flags or small counts, where plain quantiles collapse
    into one bin and hide drift, so those cases are handled separately.
    """
    unique = np.unique(values)
    if unique.size == 1:  # constant: below / equal / above
        return [float(unique[0]) - 1e-9, float(unique[0])]
    if unique.size <= n_bins:  # one bin per value
        return unique[:-1].tolist()
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    edges = edges[edges < unique[-1]]  # an edge at the maximum would leave an empty top bin
    return edges.tolist() if edges.size else [float(unique[-2])]


def bin_shares(values: np.ndarray, edges: list[float]) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
    return counts / counts.sum()


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    ref = np.clip(reference, EPSILON, None)
    cur = np.clip(current, EPSILON, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _summarise(values: np.ndarray, n_bins: int) -> dict:
    edges = bin_edges(values, n_bins)
    return {
        "n_rows": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "bin_edges": edges,
        "bin_shares": bin_shares(values, edges).tolist(),
    }


def build_reference(features: pd.DataFrame, params: dict, source: str,
                    predictions: pd.DataFrame | None = None) -> dict:
    n_bins = params["monitoring"]["n_bins"]
    reference = {
        "source": source,
        "n_rows": int(len(features)),
        "features": {c: _summarise(_values(features, c), n_bins) for c in params["train"]["features"]},
        "prediction": None,
    }
    if predictions is not None:
        reference["prediction"] = _summarise(_values(predictions, PREDICTION_COLUMN), n_bins)
    return reference


def _psi_against(stats: dict, values: np.ndarray) -> float:
    return psi(np.array(stats["bin_shares"]), bin_shares(values, stats["bin_edges"]))


def check_drift(features: pd.DataFrame, reference: dict, params: dict,
                predictions: pd.DataFrame | None = None, metrics: dict | None = None) -> dict:
    limits = params["monitoring"]
    if set(reference["features"]) != set(params["train"]["features"]):
        raise ValueError("The reference and params.yaml list different features. Rebuild the reference.")

    per_feature = {c: _psi_against(s, _values(features, c)) for c, s in reference["features"].items()}
    drifted = [c for c, v in per_feature.items() if v >= limits["psi_alert"]]
    warned = [c for c, v in per_feature.items() if limits["psi_warn"] <= v < limits["psi_alert"]]

    reasons = []
    if len(drifted) >= limits["max_drifted_features"]:
        reasons.append(
            f"{len(drifted)} features drifted (PSI >= {limits['psi_alert']}): {', '.join(drifted)}")

    prediction_psi = None  # None = not checked
    if predictions is not None:
        if not reference["prediction"]:
            raise ValueError("The reference has no prediction stats. Rebuild it with --predictions.")
        prediction_psi = _psi_against(reference["prediction"], _values(predictions, PREDICTION_COLUMN))
        if prediction_psi >= limits["prediction_psi_alert"]:
            reasons.append(
                f"Predictions drifted (PSI {prediction_psi:.3f} >= {limits['prediction_psi_alert']})")

    below = None  # None = not checked
    if metrics is not None:
        below = bool(metrics["test_pr_auc"] < limits["min_pr_auc"])
        if below:
            reasons.append(f"PR-AUC {metrics['test_pr_auc']:.3f} is below {limits['min_pr_auc']}")

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_source": reference["source"],
        "n_reference_rows": reference["n_rows"],
        "n_current_rows": int(len(features)),
        "per_feature_psi": {c: round(v, 4) for c, v in per_feature.items()},
        "drifted_features": drifted,
        "warned_features": warned,
        "prediction_psi": None if prediction_psi is None else round(prediction_psi, 4),
        "performance_below_threshold": below,
        "retrain_recommended": bool(reasons),
        "reasons": reasons,
    }


def _write_json(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with the reference (default)")
    mode.add_argument("--build-reference", action="store_true", help="write --reference from --features")
    parser.add_argument("--features", default="data/processed/title_features.csv")
    parser.add_argument("--predictions", help="optional predictions.csv")
    parser.add_argument("--reference", default="reports/reference_stats.json")
    parser.add_argument("--metrics", help="optional metrics JSON to check against min_pr_auc")
    parser.add_argument("--output", default="reports/drift_report.json")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--source", choices=["full", "sample"],
                        help="what the reference was built from (required with --build-reference)")
    parser.add_argument("--fail-on-drift", action="store_true", help="exit 1 if a retrain is recommended")
    args = parser.parse_args(argv)
    if args.build_reference and not args.source:
        parser.error("--build-reference needs --source full or --source sample")

    params = yaml.safe_load(Path(args.params).read_text(encoding="utf-8"))
    features = pd.read_csv(args.features)
    predictions = pd.read_csv(args.predictions) if args.predictions else None

    if args.build_reference:
        _write_json(args.reference, build_reference(features, params, args.source, predictions))
        print(f"Wrote {args.reference} from {len(features):,} titles (source: {args.source})")
        return 0

    metrics = _read_json(args.metrics) if args.metrics else None
    report = check_drift(features, _read_json(args.reference), params, predictions, metrics)
    _write_json(args.output, report)
    for column, value in sorted(report["per_feature_psi"].items(), key=lambda kv: -kv[1]):
        print(f"{column:<22}{value:.3f}")
    if report["prediction_psi"] is not None:
        print(f"{PREDICTION_COLUMN:<22}{report['prediction_psi']:.3f}")
    print(f"Retrain recommended: {report['retrain_recommended']}")
    for reason in report["reasons"]:
        print(f"  - {reason}")
    return 1 if args.fail_on_drift and report["retrain_recommended"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
