"""The 'big production' label.

TMDB has no reliable budget field (films only, mostly empty), so we use a
PROXY label instead:

    big_production = 1  if any production company or TV network attached to
                         the title matches the MAJOR_COMPANIES list below
                     0  otherwise

This is a stand-in, not ground truth. It is US/Hollywood-centric (a huge
Korean, Indian or French production by a local major counts as 0 unless you add
that company), and a small indie with one Netflix credit counts as 1.

Only titles whose export actually collected studios (`studios_known`) get a
label; older exports without a studios column are excluded from training.

TODO(Paul): review this list. Add majors you know from your industry (e.g.
Studio Dragon, T-Series, StudioCanal, Pathé, Constantin) and re-run
`dvc repro` -- note how the positive rate and metrics change in MLflow.
"""
from __future__ import annotations

import re

MAJOR_COMPANIES = [
    # Film studios / mini-majors
    "Warner Bros", "New Line", "Universal Pictures", "Focus Features", "Illumination",
    "DreamWorks", "Paramount", "Columbia Pictures", "Sony Pictures", "TriStar",
    "Walt Disney", "Disney", "Pixar", "Marvel Studios", "Lucasfilm", "20th Century",
    "Searchlight", "Lionsgate", "Amazon MGM", "Amazon Studios", "Metro-Goldwyn-Mayer",
    "A24", "Legendary", "Blumhouse", "Neon", "Skydance", "Apple Studios",
    # Streamers / networks (TV titles mostly only have networks)
    "Netflix", "Prime Video", "HBO", "Apple TV", "Hulu", "Disney+", "Peacock",
    "Paramount+", "AMC", "FX", "ABC", "NBC", "CBS", "Showtime", "Starz",
    "BBC One", "BBC Two", "20th Century Fox", "Fox Broadcasting",
]

# Short names that are only "major" when they are the WHOLE company name
# (substring matching on "FOX" would also hit "Fox in the Snow Films").
EXACT_NAMES = {"fox"}

_PATTERN = re.compile(
    r"(?<![\w])(" + "|".join(re.escape(name) for name in MAJOR_COMPANIES) + r")(?![\w])",
    flags=re.IGNORECASE,
)


def is_major(studios: str, networks: str) -> int:
    """1 if any studio/network name contains a major company as a whole word."""
    names = [n.strip() for n in f"{studios or ''};{networks or ''}".split(";") if n.strip()]
    return int(any(n.lower() in EXACT_NAMES or _PATTERN.search(n) for n in names))
