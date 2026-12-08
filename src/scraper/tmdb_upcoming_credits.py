"""Pull movies and TV shows from TMDB within a date range, with production credits.

Standalone script (stdlib only, no third-party deps) for cross-referencing
people listed on upcoming productions against people a creative studio has
worked with before.

Setup:
  1. Create a free account at https://www.themoviedb.org/signup
  2. Go to Settings -> API -> request an API key (choose "Developer").
  3. On that same API settings page, copy the "API Read Access Token (v4 auth)"
     -- a long string, NOT the short v3 "API Key". That token is sent as an
     HTTP header: "Authorization: Bearer <token>".
  4. Set it as an environment variable before running. You can also copy
     .env.example to .env and load it (Git Bash: set -a; source .env; set +a).
     .env is git-ignored -- never commit the real token.
       Git Bash:    export TMDB_API_KEY="eyJhbGciOi..."
       PowerShell:  $env:TMDB_API_KEY="eyJhbGciOi..."
  5. Test connectivity only:
       python -m src.scraper.tmdb_upcoming_credits --check
  6. Pull movies and shows releasing in a date range (defaults to Nov 10, 2026
     through Jun 30, 2027):
       python -m src.scraper.tmdb_upcoming_credits --output data/raw/upcoming_releases.csv

Output columns include "studios" (production companies, both movies and TV)
and "networks" (TV only -- the broadcaster/streamer, TMDB's closest real field
to a "distributor"; TMDB does not expose a distributor field for movies).
"""
import argparse
import csv
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

API_BASE = "https://api.themoviedb.org/3"

# Crew jobs worth tracking for "have we worked with this person before" lookups.
PRODUCTION_JOBS = {
    "Director",
    "Producer",
    "Executive Producer",
    "Co-Producer",
    "Line Producer",
    "Associate Producer",
    "Director of Photography",
    "Production Designer",
    "Editor",
}

RATE_LIMIT_SECONDS = 0.3  # stay comfortably under TMDB's ~40 req/10s limit

# TMDB uses a different date field and credits endpoint per media type.
MEDIA_CONFIG = {
    "movie": {"date_field": "primary_release_date", "title_field": "title"},
    "tv": {"date_field": "first_air_date", "title_field": "name"},
}


def _request(path, token, params=None):
    query = "&".join(f"{key}={value}" for key, value in (params or {}).items())
    url = f"{API_BASE}{path}" + (f"?{query}" if query else "")
    request = Request(url, headers={
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
    })
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"TMDB HTTP {exc.code} for {url}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(f"TMDB request failed for {url}: {exc.reason}") from exc


def check_connectivity(token):
    """Minimal read that proves the token/header combination is valid."""
    payload = _request("/authentication", token)
    if not payload.get("success"):
        raise RuntimeError(f"TMDB authentication check failed: {payload}")
    return payload


def iter_discover(token, media_type, start_date, end_date, max_pages):
    """Walk /discover/{media_type}, filtered to a release-date range."""
    date_field = MEDIA_CONFIG[media_type]["date_field"]
    page = 1
    total_pages = 1
    while page <= total_pages and page <= max_pages:
        params = {
            f"{date_field}.gte": start_date,
            f"{date_field}.lte": end_date,
            "sort_by": f"{date_field}.asc",
            "include_adult": "false",
            "page": page,
        }
        payload = _request(f"/discover/{media_type}", token, params)
        total_pages = payload.get("total_pages", 1)
        for item in payload.get("results", []):
            yield item
        page += 1
        time.sleep(RATE_LIMIT_SECONDS)


def _company_names(companies):
    names = {company.get("name") for company in companies if company.get("name")}
    return "; ".join(sorted(names))


def get_movie_details(token, movie_id):
    """One call for details (incl. studios) plus credits via append_to_response."""
    payload = _request(f"/movie/{movie_id}", token, {"append_to_response": "credits"})
    studios = _company_names(payload.get("production_companies") or [])
    crew = []
    for member in (payload.get("credits") or {}).get("crew", []):
        if member.get("job") in PRODUCTION_JOBS:
            crew.append((member.get("name"), member.get("job"), member.get("department")))
    return studios, "", crew


def get_tv_details(token, series_id):
    """One call for details (incl. studios/networks) plus aggregate_credits."""
    # aggregate_credits rolls up every episode/season, so a producer who only
    # worked some episodes still shows up; each crew member can have several jobs.
    payload = _request(f"/tv/{series_id}", token, {"append_to_response": "aggregate_credits"})
    studios = _company_names(payload.get("production_companies") or [])
    # TMDB has no "distributor" field; for TV the broadcaster/streamer in
    # "networks" is the closest real equivalent (who actually releases it).
    networks = _company_names(payload.get("networks") or [])
    crew = []
    for member in (payload.get("aggregate_credits") or {}).get("crew", []):
        for job_entry in member.get("jobs", []):
            if job_entry.get("job") in PRODUCTION_JOBS:
                crew.append((member.get("name"), job_entry.get("job"), member.get("department")))
    for creator in payload.get("created_by") or []:
        crew.append((creator.get("name"), "Creator", "Writing"))
    return studios, networks, crew


def collect_rows(token, media_types, start_date, end_date, max_pages):
    rows = []
    for media_type in media_types:
        title_field = MEDIA_CONFIG[media_type]["title_field"]
        date_field = MEDIA_CONFIG[media_type]["date_field"]
        for item in iter_discover(token, media_type, start_date, end_date, max_pages):
            item_id = item["id"]
            title = item.get(title_field)
            release_date = item.get(date_field, "")
            try:
                get_details = get_movie_details if media_type == "movie" else get_tv_details
                studios, networks, crew = get_details(token, item_id)
                for person_name, role, department in crew:
                    rows.append({
                        "media_type": media_type,
                        "tmdb_id": item_id,
                        "title": title,
                        "release_date": release_date,
                        "studios": studios,
                        "networks": networks,
                        "person_name": person_name,
                        "role": role,
                        "department": department,
                    })
            except RuntimeError as exc:
                print(f"WARNING: skipping credits for {title} ({item_id}): {exc}", file=sys.stderr)
            time.sleep(RATE_LIMIT_SECONDS)
    return rows


def write_csv(rows, output_path):
    fieldnames = ["media_type", "tmdb_id", "title", "release_date", "studios", "networks",
                  "person_name", "role", "department"]
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify API connectivity, then exit.")
    parser.add_argument("--media-type", choices=["movie", "tv", "both"], default="both",
                         help="Pull movies, TV shows, or both (default: both).")
    parser.add_argument("--start-date", default="2026-11-10", help="Earliest release date, YYYY-MM-DD.")
    parser.add_argument("--end-date", default="2027-06-30", help="Latest release date, YYYY-MM-DD.")
    parser.add_argument("--max-pages", type=int, default=10,
                         help="Max pages per media type to read from /discover (20 results/page). "
                              "A wide date range can span hundreds of pages; raise this to pull more.")
    parser.add_argument("--output", default="upcoming_credits.csv", help="CSV output path.")
    args = parser.parse_args()

    token = os.getenv("TMDB_API_KEY", "").strip()
    if not token:
        print("TMDB_API_KEY is not set. See the module docstring for setup steps.", file=sys.stderr)
        return 1

    media_types = ["movie", "tv"] if args.media_type == "both" else [args.media_type]

    try:
        if args.check:
            check_connectivity(token)
            print("TMDB connectivity OK: token and Authorization header are valid.")
            return 0

        rows = collect_rows(token, media_types, args.start_date, args.end_date, args.max_pages)
        write_csv(rows, args.output)
        print(f"Wrote {len(rows)} credit rows ({', '.join(media_types)}, "
              f"{args.start_date} to {args.end_date}) to {args.output}")
        return 0
    except RuntimeError as exc:
        print(f"TMDB request failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
