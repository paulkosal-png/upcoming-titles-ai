"""Build dashboard/index.html from dashboard/template.html + CSV exports.

    python scripts/build_dashboard.py                       # committed sample data
    python scripts/build_dashboard.py --input-dir data/raw  # full exports -> index_full.html

If data/processed/predictions.csv exists (written by src/models/train.py) the
model's predictions are embedded too, under the `predictions` key.

The page is a single static file: open it from disk or deploy it to Netlify /
GitHub Pages. Only publish the sample build (index.html); the full build
index_full.html is git-ignored -- see the TMDB note in README.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.build_features import CREDIT_COLUMNS, dedupe_credits, load_exports  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default="data/sample")
    parser.add_argument("--predictions", default="data/processed/predictions.csv")
    parser.add_argument("--template", default=str(ROOT / "dashboard/template.html"))
    parser.add_argument("--output", default=None,
                        help="Default: dashboard/index.html for the sample, "
                             "dashboard/index_full.html (git-ignored) for anything else.")
    args = parser.parse_args()
    if args.output is None:
        is_sample = Path(args.input_dir).resolve() == (ROOT / "data/sample").resolve()
        args.output = str(ROOT / ("dashboard/index.html" if is_sample else "dashboard/index_full.html"))

    credits = dedupe_credits(load_exports(args.input_dir))[CREDIT_COLUMNS]
    payload = {"upcoming_releases": credits.to_dict("records")}

    titles = set(zip(credits["media_type"], credits["tmdb_id"].astype(str)))
    pred_path = Path(args.predictions)
    if pred_path.exists():
        preds = pd.read_csv(pred_path, dtype={"tmdb_id": str}, keep_default_na=False)
        preds = preds[[k in titles for k in zip(preds["media_type"], preds["tmdb_id"])]]
        payload["predictions"] = preds.to_dict("records")

    # "</" inside a <script> block would end it early, so escape it.
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (Path(args.template).read_text(encoding="utf-8")
            .replace("__UC_DATA__", data_json)
            .replace("__BUILD_DATE__", date.today().strftime("%B %-d, %Y") if sys.platform != "win32"
                     else date.today().strftime("%B %d, %Y"))
            .replace("__N_TITLES__", f"{len(titles):,}"))
    Path(args.output).write_text(html, encoding="utf-8")
    print(f"Wrote {args.output}: {len(titles):,} titles, {len(credits):,} credits, "
          f"{len(payload.get('predictions', [])):,} predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
