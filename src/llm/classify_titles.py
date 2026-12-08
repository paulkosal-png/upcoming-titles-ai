"""Tag each title with a production category using an LLM (optional step).

Works with any OpenAI-compatible chat-completions endpoint:
  * OpenAI:            LLM_API_KEY=sk-...  (LLM_BASE_URL defaults to OpenAI)
  * Ollama (local):    LLM_BASE_URL=http://localhost:11434/v1  LLM_MODEL=llama3.1
  * Groq / Together / OpenRouter / LM Studio: set LLM_BASE_URL + LLM_API_KEY

If neither LLM_API_KEY nor LLM_BASE_URL is set, it does NOT fail: it falls
back to a simple keyword heuristic and marks those rows source=heuristic, so
the pipeline and CI still run without any secrets.

Usage:
    python -m src.llm.classify_titles --limit 25            # tag 25 titles
    python -m src.llm.classify_titles --dry-run --limit 3   # print prompts only

Results are cached in data/cache/llm_tags.jsonl (keyed by model + prompt
version + title), so re-runs only pay for titles that are new.

Note: TMDB exports carry no plot or genre, so the model only sees the title,
studios, networks and crew roles. Expect guesses on obscure titles -- that's
why each tag has a confidence score. TODO(Paul): add TMDB `genres` and
`overview` to the scraper output and include them in build_prompt().
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

CATEGORIES = [
    "animation", "vfx_heavy", "live_action_drama", "comedy", "horror_thriller",
    "documentary", "reality_unscripted", "music_concert", "kids_family", "other",
]
PROMPT_VERSION = "v1"  # bump when you change the prompt so the cache refreshes
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You label upcoming film and TV productions for a motion-design studio. "
    f"Choose exactly one category from: {', '.join(CATEGORIES)}. "
    "vfx_heavy means large-scale visual effects (superhero, sci-fi, fantasy, "
    "creature, disaster). If you are unsure, use 'other' with low confidence. "
    'Reply with JSON only: {"category": "...", "confidence": 0.0-1.0, "reason": "<15 words"}'
)

# Keyword fallback used when no LLM is configured (and for tests).
HEURISTIC_RULES = [
    ("animation", r"\banimat|\bpixar\b|\billumination\b|\btoon|\banime\b"),
    ("documentary", r"\bdocumentar|\bthe story of\b|\bthe one about\b"),
    ("music_concert", r"\blive at\b|\bconcert\b|\btour\b|\bmusical\b"),
    ("horror_thriller", r"\bblumhouse\b|\bhorror\b|\bconjuring\b|\bblood\b|\bdead\b|\bkill"),
    ("vfx_heavy", r"\bmarvel\b|\blucasfilm\b|\bdc studios\b|\blegendary\b|\bavatar\b"),
    ("kids_family", r"\bnickelodeon\b|\bdisney junior\b|\bcartoon network\b|\bkids\b"),
]


def heuristic_tag(text: str) -> dict:
    lowered = text.lower()
    for category, pattern in HEURISTIC_RULES:
        if re.search(pattern, lowered):
            return {"category": category, "confidence": 0.3, "reason": f"keyword match: {pattern}"}
    return {"category": "other", "confidence": 0.1, "reason": "no keyword matched"}


def build_prompt(row: dict) -> str:
    return (
        f"Title: {row['title']}\n"
        f"Type: {'TV series' if row['media_type'] == 'tv' else 'Film'}\n"
        f"Studios: {row.get('studios') or 'unknown'}\n"
        f"Networks: {row.get('networks') or 'n/a'}\n"
        f"Key crew credits listed: {row.get('n_credits', '?')}"
    )


def llm_config() -> dict | None:
    key = os.getenv("LLM_API_KEY", "").strip()
    base = os.getenv("LLM_BASE_URL", "").strip()
    if not key and not base:
        return None
    return {
        "api_key": key,
        "base_url": (base or DEFAULT_BASE_URL).rstrip("/"),
        "model": os.getenv("LLM_MODEL", DEFAULT_MODEL),
    }


def _post_json(url: str, payload: dict, api_key: str, timeout: int = 60) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def parse_reply(content: str) -> dict:
    """Pull the JSON object out of the model's reply and validate it."""
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    data = json.loads(match.group(0)) if match else {}
    category = str(data.get("category", "other")).strip().lower()
    if category not in CATEGORIES:
        category = "other"
    try:
        confidence = min(max(float(data.get("confidence", 0)), 0.0), 1.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return {"category": category, "confidence": confidence, "reason": str(data.get("reason", ""))[:200]}


def llm_tag(prompt: str, config: dict) -> dict:
    payload = {
        "model": config["model"],
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    reply = _post_json(f"{config['base_url']}/chat/completions", payload, config["api_key"])
    return parse_reply(reply["choices"][0]["message"]["content"])


def cache_key(model: str, row: dict) -> str:
    raw = f"{model}|{PROMPT_VERSION}|{row['media_type']}|{row['tmdb_id']}|{row['title']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {rec["key"]: rec for rec in map(json.loads, filter(str.strip, handle))}


def classify(feats: pd.DataFrame, cache_path: Path, limit: int | None = None,
             dry_run: bool = False) -> pd.DataFrame:
    config = llm_config()
    if config is None:
        print("No LLM_API_KEY / LLM_BASE_URL set -- using keyword heuristic instead.",
              file=sys.stderr)
    model = config["model"] if config else "heuristic"
    cache = load_cache(cache_path)
    rows = feats.to_dict("records")[: limit or None]
    results, new_records = [], []

    for row in rows:
        prompt = build_prompt(row)
        if dry_run:
            print(f"--- {row['title']}\n{prompt}\n")
            continue
        key = cache_key(model, row)
        if key in cache:
            tag, source = cache[key], cache[key]["source"]
        elif config is None:
            tag, source = heuristic_tag(prompt), "heuristic"
        else:
            try:
                tag, source = llm_tag(prompt, config), f"llm:{model}"
            except (HTTPError, URLError, KeyError, ValueError, TimeoutError) as exc:
                print(f"WARNING: LLM call failed for {row['title']!r} ({exc}); "
                      "using heuristic.", file=sys.stderr)
                tag, source = heuristic_tag(prompt), "heuristic"
            if source.startswith("llm:"):
                new_records.append({"key": key, "source": source, **tag})
        results.append({"media_type": row["media_type"], "tmdb_id": row["tmdb_id"],
                        "title": row["title"], "category": tag["category"],
                        "confidence": tag["confidence"], "reason": tag["reason"],
                        "source": source})

    if new_records:  # only real LLM answers are cached; heuristics are free
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as handle:
            for record in new_records:
                handle.write(json.dumps(record) + "\n")
    return pd.DataFrame(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/processed/title_features.csv")
    parser.add_argument("--output", default="data/processed/title_tags.csv")
    parser.add_argument("--cache", default="data/cache/llm_tags.jsonl")
    parser.add_argument("--limit", type=int, default=25,
                        help="Max titles to tag (keeps API costs small). 0 = all.")
    parser.add_argument("--predictions", default="data/processed/predictions.csv",
                        help="If this file exists, tag the titles the model thinks are "
                             "biggest first.")
    parser.add_argument("--dry-run", action="store_true", help="Print prompts, call nothing.")
    args = parser.parse_args(argv)

    feats = pd.read_csv(args.features, keep_default_na=False)
    if Path(args.predictions).exists():
        preds = pd.read_csv(args.predictions, keep_default_na=False)[
            ["media_type", "tmdb_id", "p_big_production"]]
        feats = (feats.merge(preds, on=["media_type", "tmdb_id"], how="left")
                 .sort_values("p_big_production", ascending=False))
    tags = classify(feats, Path(args.cache), limit=args.limit, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tags.to_csv(args.output, index=False)
    print(f"Tagged {len(tags)} titles -> {args.output}")
    print(tags["category"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
