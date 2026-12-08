import pandas as pd

from src.llm import classify_titles as ct
from src.models.labels import is_major


def test_major_label_proxy():
    assert is_major("Universal Pictures; Tiny Co", "") == 1
    assert is_major("", "Netflix") == 1
    assert is_major("", "FOX") == 1
    assert is_major("Fox in the Snow Films", "") == 0  # exact-name rule, not substring
    assert is_major("Neonorma", "") == 0  # whole-word match only


FEATS = pd.DataFrame([
    {"media_type": "tv", "tmdb_id": 1, "title": "Space Toons", "studios": "X Animation",
     "networks": "", "n_credits": 3},
    {"media_type": "movie", "tmdb_id": 2, "title": "Quiet Drama", "studios": "", "networks": "",
     "n_credits": 2},
])


def test_runs_without_llm_key(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    tags = ct.classify(FEATS, tmp_path / "cache.jsonl")
    assert list(tags.source.unique()) == ["heuristic"]
    assert tags.loc[0, "category"] == "animation"
    assert not (tmp_path / "cache.jsonl").exists()  # heuristics are not cached


def test_llm_answers_are_parsed_and_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    calls = []

    def fake_post(url, payload, api_key, timeout=60):
        calls.append(url)
        content = 'Sure! {"category": "VFX_HEAVY", "confidence": 1.7, "reason": "space"}'
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(ct, "_post_json", fake_post)
    cache = tmp_path / "cache.jsonl"
    first = ct.classify(FEATS, cache)
    assert first.loc[0, "category"] == "vfx_heavy"  # normalised to lower case
    assert first.loc[0, "confidence"] == 1.0  # clamped to [0, 1]
    assert len(calls) == 2

    second = ct.classify(FEATS, cache)  # served from cache, no new calls
    assert len(calls) == 2
    assert second.category.tolist() == first.category.tolist()


def test_unknown_category_becomes_other():
    assert ct.parse_reply('{"category": "western", "confidence": 0.9}')["category"] == "other"
