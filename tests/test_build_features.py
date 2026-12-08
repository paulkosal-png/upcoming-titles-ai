import pandas as pd
import pytest

from src.features.build_features import (
    build_title_features,
    dedupe_credits,
    load_exports,
    normalise_export,
)

CURRENT_HEADER = "media_type,tmdb_id,title,release_date,studios,networks,person_name,role,department\n"


@pytest.fixture
def exports(tmp_path):
    """Three tiny exports in the three historic layouts, with overlapping titles."""
    (tmp_path / "old.csv").write_text(
        "movie_id,title,release_date,person_name,role,department\n"
        "1,Big Film,2027-03-05,Ann Director,Director,Directing\n"
        "1,Big Film,2027-03-05,Bob Producer,Producer,Production\n",
        encoding="utf-8",
    )
    (tmp_path / "current.csv").write_text(
        CURRENT_HEADER
        + "movie,1,Big Film,,Universal Pictures; Blumhouse,,Ann Director,Director,Directing\n"
        + "movie,1,Big Film,,Universal Pictures; Blumhouse,,Ann Director,Editor,Editing\n"
        + "movie,1,Big Film,,Universal Pictures; Blumhouse,,Cat Exec,Executive Producer,Production\n"
        + "tv,9,Small Show,2027-11-20,,Netflix,Ann Director,Director,Directing\n"
        + "tv,9,Small Show,2027-11-20,,Netflix,Dan Creator,Creator,Writing\n",
        encoding="utf-8",
    )
    (tmp_path / "empty.csv").write_text(CURRENT_HEADER, encoding="utf-8")  # header only
    return tmp_path


def _row(feats, media_type, tmdb_id):
    return feats[(feats.media_type == media_type) & (feats.tmdb_id == tmdb_id)].iloc[0]


def test_normalise_old_layout_marks_movies_and_unknown_studios():
    old = pd.DataFrame([{"movie_id": "5", "title": "X", "release_date": "", "person_name": "P",
                         "role": "Director", "department": "Directing"}])
    out = normalise_export(old)
    assert out.loc[0, "media_type"] == "movie"
    assert out.loc[0, "tmdb_id"] == "5"
    assert not out.loc[0, "studios_known"]


def test_dedupe_merges_exports_and_keeps_best_title_fields(exports):
    credits = dedupe_credits(load_exports(exports))
    big = credits[credits.tmdb_id == "1"]
    # Ann Director (Director) appears in two files -> counted once; Ann as Editor is separate.
    assert len(big) == 4
    assert set(big.studios) == {"Universal Pictures; Blumhouse"}  # filled from the newer export
    assert set(big.release_date) == {"2027-03-05"}  # filled from the older export
    assert big.studios_known.all()


def test_title_features(exports):
    feats = build_title_features(dedupe_credits(load_exports(exports)))
    assert len(feats) == 2

    big = _row(feats, "movie", "1")
    assert big.n_credits == 4
    assert big.n_people == 3
    assert big.n_studios == 2
    assert big.n_exec_producers == 1
    assert big.has_editor == 1
    assert big.release_month == 3
    # Ann Director is credited on both titles -> a repeat person and a "known" director.
    assert big.repeat_person_count == 1
    assert big.has_known_director == 1

    show = _row(feats, "tv", "9")
    assert show.is_tv == 1
    assert show.n_networks == 1
    assert show.has_creator == 1
    assert show.release_quarter == 4


def test_missing_release_date_is_zero_month(tmp_path):
    (tmp_path / "a.csv").write_text(CURRENT_HEADER + "movie,7,No Date,,,,P,Director,Directing\n",
                                    encoding="utf-8")
    feats = build_title_features(dedupe_credits(load_exports(tmp_path)))
    assert feats.loc[0, "has_release_date"] == 0
    assert feats.loc[0, "release_month"] == 0
