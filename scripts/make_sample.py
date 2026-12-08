"""Write a small, committed sample of the TMDB exports (default 100 titles).

The full exports stay local (data/raw/ is git-ignored). The sample keeps ~25%
"big production" titles so the model in CI has both classes to learn from.

    python scripts/make_sample.py --input-dir data/raw --n-titles 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.build_features import CREDIT_COLUMNS, TITLE_KEY, dedupe_credits, load_exports  # noqa: E402
from src.models.labels import is_major  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--output", default="data/sample/credits_sample.csv")
    parser.add_argument("--n-titles", type=int, default=100)
    parser.add_argument("--positive-share", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    credits = dedupe_credits(load_exports(args.input_dir))
    credits = credits[credits["studios_known"]]
    titles = credits.drop_duplicates(TITLE_KEY)[TITLE_KEY + ["studios", "networks"]].copy()
    titles["y"] = [is_major(s, n) for s, n in zip(titles["studios"], titles["networks"])]

    n_pos = round(args.n_titles * args.positive_share)
    picked = (
        titles[titles["y"] == 1].sample(n_pos, random_state=args.seed),
        titles[titles["y"] == 0].sample(args.n_titles - n_pos, random_state=args.seed),
    )
    keys = set().union(*(set(map(tuple, p[TITLE_KEY].values)) for p in picked))
    sample = credits[[k in keys for k in map(tuple, credits[TITLE_KEY].values)]]
    sample = sample.sort_values(TITLE_KEY + ["role", "person_name"])[CREDIT_COLUMNS]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.output, index=False)
    print(f"Wrote {len(keys)} titles / {len(sample)} credit rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
