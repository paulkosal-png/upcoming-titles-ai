"""Turn raw TMDB credit exports (one row per person-role) into one row per title.

Usage:
    python -m src.features.build_features --input-dir data/raw \
        --output data/processed/title_features.csv
    # CI / quick test on the committed sample:
    python -m src.features.build_features --input-dir data/sample \
        --output data/processed/title_features.csv

Steps:
    1. load_exports()   read every CSV in a folder and normalise the 3 historic
                        column layouts into one schema
    2. dedupe_credits() drop duplicate person-role rows that appear in more than
                        one export, keeping studios/networks/release date from
                        whichever file had them
    3. build_title_features()  aggregate to one row per (media_type, tmdb_id)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Final schema every export is normalised to (same as the scraper's output).
CREDIT_COLUMNS = [
    "media_type", "tmdb_id", "title", "release_date", "studios", "networks",
    "person_name", "role", "department",
]
TITLE_KEY = ["media_type", "tmdb_id"]

PRODUCER_ROLES = {"Producer", "Co-Producer", "Line Producer", "Associate Producer"}


def _split_names(value: str) -> list[str]:
    """'A; B; ' -> ['A', 'B'] (the scraper joins company names with '; ')."""
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def normalise_export(df: pd.DataFrame, source: str = "") -> pd.DataFrame:
    """Map any historic export layout onto CREDIT_COLUMNS.

    Layouts seen so far:
      * oldest:  movie_id,title,release_date,person_name,role,department (films only)
      * middle:  media_type,tmdb_id,title,release_date,person_name,role,department
      * current: media_type,tmdb_id,title,release_date,studios,networks,person_name,role,department

    `studios_known` is False for files that had no studios column at all, so a
    blank studio means "not collected" rather than "no studio".
    """
    df = df.copy()
    if "movie_id" in df.columns and "tmdb_id" not in df.columns:
        df = df.rename(columns={"movie_id": "tmdb_id"})
        df["media_type"] = "movie"
    studios_known = "studios" in df.columns
    for col in CREDIT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    out = df[CREDIT_COLUMNS].fillna("").astype(str)
    out["studios_known"] = studios_known
    out["source_file"] = source
    return out


def load_exports(input_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(input_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")
    frames = []
    for path in files:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        if raw.empty:
            continue  # e.g. q1_2028.csv is header-only
        frames.append(normalise_export(raw, source=path.name))
    return pd.concat(frames, ignore_index=True)


def dedupe_credits(credits: pd.DataFrame) -> pd.DataFrame:
    """One row per (media_type, tmdb_id, person_name, role).

    Title-level fields (title, release_date, studios, networks) are filled from
    whichever export had a non-empty value, so a later export with studios
    "wins" over an older one without the column.
    """
    credits = credits.copy()
    # Title-level attributes: take the longest non-empty value per title.
    title_attrs = (
        credits.groupby(TITLE_KEY)
        .agg(
            title=("title", lambda s: max(s, key=len)),
            release_date=("release_date", "max"),  # '' sorts before any date
            studios=("studios", lambda s: max(s, key=len)),
            networks=("networks", lambda s: max(s, key=len)),
            studios_known=("studios_known", "max"),
        )
        .reset_index()
    )
    people = credits.drop_duplicates(TITLE_KEY + ["person_name", "role"])[
        TITLE_KEY + ["person_name", "role", "department"]
    ]
    people = people[people["person_name"].str.strip() != ""]
    return people.merge(title_attrs, on=TITLE_KEY, how="left")[
        CREDIT_COLUMNS + ["studios_known"]
    ]


def build_title_features(credits: pd.DataFrame) -> pd.DataFrame:
    """Aggregate de-duplicated credits to one feature row per title."""
    credits = credits.copy()

    # How many distinct titles each person is credited on across the dataset.
    titles_per_person = (
        credits.drop_duplicates(TITLE_KEY + ["person_name"])
        .groupby("person_name")
        .size()
    )
    credits["person_title_count"] = credits["person_name"].map(titles_per_person)
    credits["is_repeat_person"] = credits["person_title_count"] >= 2
    credits["is_known_director"] = (credits["role"] == "Director") & credits["is_repeat_person"]

    grouped = credits.groupby(TITLE_KEY)
    feats = grouped.agg(
        title=("title", "first"),
        release_date=("release_date", "first"),
        studios=("studios", "first"),
        networks=("networks", "first"),
        studios_known=("studios_known", "first"),
        n_credits=("person_name", "size"),
        n_people=("person_name", "nunique"),
        n_roles=("role", "nunique"),
        n_directors=("role", lambda r: int((r == "Director").sum())),
        n_exec_producers=("role", lambda r: int((r == "Executive Producer").sum())),
        n_producers=("role", lambda r: int(r.isin(PRODUCER_ROLES).sum())),
        has_dop=("role", lambda r: int((r == "Director of Photography").any())),
        has_editor=("role", lambda r: int((r == "Editor").any())),
        has_creator=("role", lambda r: int((r == "Creator").any())),
        has_known_director=("is_known_director", lambda s: int(s.any())),
    ).reset_index()

    # Count each person once per title (someone can be Director AND Editor).
    repeat_people = (
        credits[credits["is_repeat_person"]]
        .drop_duplicates(TITLE_KEY + ["person_name"])
        .groupby(TITLE_KEY)
        .size()
        .rename("repeat_person_count")
        .reset_index()
    )
    feats = feats.merge(repeat_people, on=TITLE_KEY, how="left")
    feats["repeat_person_count"] = feats["repeat_person_count"].fillna(0).astype(int)

    feats["n_studios"] = feats["studios"].map(lambda v: len(_split_names(v)))
    feats["n_networks"] = feats["networks"].map(lambda v: len(_split_names(v)))
    feats["is_tv"] = (feats["media_type"] == "tv").astype(int)

    dates = pd.to_datetime(feats["release_date"], errors="coerce")
    feats["has_release_date"] = dates.notna().astype(int)
    feats["release_month"] = dates.dt.month.fillna(0).astype(int)  # 0 = unknown
    feats["release_quarter"] = dates.dt.quarter.fillna(0).astype(int)

    # TODO(Paul): add a feature of your own and see if it helps the model, e.g.
    #   feats["title_has_number"] = feats["title"].str.contains(r"\d").astype(int)  # sequels?
    #   feats["title_word_count"] = feats["title"].str.split().str.len()
    # Then add the column name to train.features in params.yaml and re-run.

    feats["studios_known"] = feats["studios_known"].astype(bool)
    return feats.sort_values(TITLE_KEY).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--output", default="data/processed/title_features.csv")
    args = parser.parse_args(argv)

    raw = load_exports(args.input_dir)
    credits = dedupe_credits(raw)
    feats = build_title_features(credits)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(args.output, index=False)
    print(f"Read {len(raw):,} credit rows -> {len(credits):,} unique credits -> "
          f"{len(feats):,} titles ({(feats.media_type == 'movie').sum()} films, "
          f"{(feats.media_type == 'tv').sum()} series). Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
