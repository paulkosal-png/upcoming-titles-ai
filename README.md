# Upcoming Titles AI

**Spot the big film and TV productions before they're announced as big.**

A small end-to-end ML project: a Python scraper pulls upcoming films and series plus their key crew from the TMDB API. A feature pipeline turns ~7,000 credit rows into one row per title. A scikit-learn model, tracked in MLflow and reproducible with DVC, predicts which titles are likely **big productions**. An optional LLM step tags each title by category (animation, VFX-heavy, documentary, ...), and an interactive D3 dashboard shows the results.

I first built it to help a creative studio find upcoming productions early and see who's working on them. This repo is the portfolio version: generic, with a small data sample and an MLOps workflow around it.

**Author:** Paul Kosal · **License:** MIT (code only; see [Data and TMDB terms](#data-and-tmdb-terms))
**Built with:** Python, pandas, scikit-learn, MLflow, DVC, Docker, GitHub Actions, D3.js. Developed with help from Claude (Anthropic) as an AI pair programmer.

---

## Architecture

```mermaid
flowchart LR
    TMDB[(TMDB API)] -->|"scraper<br/>(weekly GitHub Action)"| RAW[data/raw/*.csv<br/>credit rows]
    RAW --> FEAT[build_features.py<br/>merge, dedupe,<br/>per-title features]
    FEAT --> TF[title_features.csv]
    TF --> TRAIN[train.py<br/>scikit-learn]
    TRAIN -->|params, metrics, model| MLF[(MLflow)]
    TRAIN --> PRED[predictions.csv]
    TF --> LLM[classify_titles.py<br/>OpenAI-compatible LLM<br/>or keyword fallback]
    LLM --> TAGS[title_tags.csv]
    RAW --> DASH[build_dashboard.py]
    PRED --> DASH
    DASH --> HTML[dashboard/index.html<br/>D3, static]

    subgraph DVC["DVC pipeline (dvc repro)"]
        FEAT
        TRAIN
    end
```

| Layer | Tools |
|---|---|
| Ingestion | Python (stdlib `urllib`), TMDB REST API, rate limiting, token from env var / GitHub secret |
| Features | pandas |
| Model | scikit-learn (RandomForest, LogisticRegression), stratified CV |
| Experiment tracking | MLflow (params, metrics, feature importance, model artifact) |
| Reproducibility | DVC pipeline (`dvc.yaml`, `params.yaml`) |
| LLM | Any OpenAI-compatible chat API (OpenAI, Ollama, Groq, ...), with a JSONL cache and a no-key fallback |
| Packaging and CI/CD | Docker, GitHub Actions (lint, tests, pipeline on sample data, Docker image build and run, weekly scheduled scrape) |
| Front end | HTML/CSS/JS + D3.js v7, single static file (Netlify / GitHub Pages) |

## Repository layout

```
src/scraper/tmdb_upcoming_credits.py   TMDB -> CSV (one row per person-role)
src/features/build_features.py         CSVs -> one feature row per title
src/models/labels.py                   the "big production" proxy label
src/models/train.py                    train + evaluate + log to MLflow
src/monitoring/drift.py                compares new data with reports/reference_stats.json (PSI)
src/llm/classify_titles.py             optional LLM category tagging
scripts/make_sample.py                 builds data/sample/ from your full exports
scripts/build_dashboard.py             injects data into dashboard/template.html
dashboard/                             template.html + generated index.html (sample data)
data/sample/credits_sample.csv         100 titles, committed
data/raw/                              your full exports (git-ignored)
params.yaml, dvc.yaml                  pipeline config
tests/                                 pytest unit tests
.github/workflows/                     ci.yml, weekly-scrape.yml
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements-dev.txt

# 1. Run the pipeline on the committed sample (no API keys needed)
./run_pipeline.sh data/sample

# 2. Look at the experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000

# 3. Open the dashboard
open dashboard/index.html          # or double-click it

# Tests and lint
pytest -q && ruff check .
```

### Pull fresh data from TMDB

```bash
cp .env.example .env               # paste your TMDB "API Read Access Token (v4 auth)"
set -a; source .env; set +a
python -m src.scraper.tmdb_upcoming_credits --check
python -m src.scraper.tmdb_upcoming_credits --start-date 2026-11-01 --end-date 2027-06-30 \
    --max-pages 20 --output data/raw/upcoming_2026-11_2027-06.csv
dvc init                           # first time only
dvc repro                          # features -> train, only re-runs what changed
```

### Drift check

```bash
python -m src.monitoring.drift     # compares title_features.csv with reports/reference_stats.json
```

This writes `reports/drift_report.json` with a Population Stability Index (PSI) per feature and a retrain recommendation. Thresholds are under `monitoring:` in `params.yaml`. The committed reference holds only aggregate numbers and was built from the 100-title sample (`"source": "sample"`). Pass `--predictions` to a check only when the same model scored both sets, because a retrained model shifts the scores by itself. To rebuild the reference from your full exports, run this after `dvc repro`:

```bash
python -m src.monitoring.drift --build-reference --source full --predictions data/processed/predictions.csv
```

### Docker

```bash
docker build -t upcoming-titles-ai .
docker run --rm upcoming-titles-ai                                                # sample data
docker run --rm -v "$PWD/data:/app/data" -e INPUT_DIR=data/raw upcoming-titles-ai  # your exports
```

### LLM tagging (optional)

```bash
# Hosted model:
LLM_API_KEY=sk-... python -m src.llm.classify_titles --limit 25
# Free and local with Ollama:
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1 python -m src.llm.classify_titles --limit 25
# No key at all: falls back to a keyword heuristic, so CI never needs a secret.
```

Answers are cached in `data/cache/llm_tags.jsonl`, so re-runs only pay for new titles. When predictions exist, the titles the model rates most likely to be big are tagged first.

## The ML problem

**Question:** From the crew TMDB lists for an upcoming title, can we tell whether it's a big production?

**Label, a proxy and not ground truth.** TMDB's `budget` field covers films only and is usually empty. So `big_production = 1` when a major studio or streamer is attached (Warner Bros., Universal, Disney, Netflix, Prime Video, HBO, ...; the full list is in [`src/models/labels.py`](src/models/labels.py)). The list is US-centric: a large Korean or Indian production by a local major counts as 0. Titles from older exports that never collected studios are left out of training.

**Features (per title):** number of credits and distinct people, distinct roles, directors / producers / executive producers, whether a DP, editor or creator is listed, a "known director" (credited on 2+ titles in the dataset), a repeat-people count, film vs. series, and release month / whether a date is set. Studio and network counts are **deliberately excluded** because the label is derived from them. Adding them back raises CV ROC-AUC from about 0.87 to 0.90, which is leakage, not skill.

### Results (first run, Oct 23, 2026, full local exports)

1,586 titles (1,247 films, 339 series) from 11 TMDB exports. 1,241 had studio data and were labelled, and 11% of those are positive. RandomForest (300 trees, depth 6, balanced class weights), 25% stratified hold-out:

| Metric | Model | Baseline |
|---|---|---|
| ROC-AUC (hold-out) | **0.88** | 0.50 (random) |
| ROC-AUC (5-fold CV) | **0.87 ± 0.05** | |
| PR-AUC (hold-out) | **0.62** | 0.11 (positive rate) |
| Recall / precision @ 0.5 | 0.79 / 0.42 | |
| Accuracy | 0.86 | 0.89 (always predict "not big") |

LogisticRegression on the same features got 0.85 ROC-AUC and 0.53 PR-AUC.

**What it means:** the model ranks titles well. Big productions are 5–6× more concentrated at the top of its list than at random, but at a 0.5 threshold, more than half of its "big" calls are false alarms. Accuracy is below the always-"no" baseline because the classes are imbalanced and the model is tuned to catch positives. That's why PR-AUC is the headline number.

The most useful features were the number of people credited, the number of executive producers, release month (big titles tend to have dates announced early), and credit count.

**Sanity check:** among the 345 titles the model never saw labels for, its top picks include *Clayface*, *Scary Movie*, *Resident Evil* and *The Social Reckoning*, all real major-studio releases.

**Caveats:** small data (137 positives), a proxy label, and crew completeness on TMDB tracks popularity, so "lots of credits" partly means "well-documented." The "known director" and repeat-people features are computed across the whole dataset, so they include a little information from the test set.

## What I learned

- **Leakage is easy to miss.** The label comes from studio and network names, so studio counts would hand the model part of the answer. Leaving them out keeps the score honest, even though adding them back raises CV ROC-AUC from about 0.87 to 0.90.
- **Pick the metric that fits the data.** Only about 11% of labelled titles are big productions, so a model that always says "not big" gets 0.89 accuracy. PR-AUC (0.62 against a 0.11 baseline) shows the ranking skill that accuracy hides.
- **Keep licensed data out of Git.** TMDB's terms rule out publishing the full exports, so the repo carries a 100-title sample and the full exports never leave my machine or the CI runner.
- **Work in branches and pull requests.** Every change after the first commit went through a branch, a pull request, and a green CI run before merging into main.
- **CI can prove more than tests.** GitHub's Linux runners build the Docker image and run the pipeline inside it on every pull request and every push to main, so the container is checked even without Docker on my own PC.

## Dashboard

`dashboard/index.html` is a single static page (D3 from a CDN, data embedded) built from the 100-title sample. It shows releases by week, month, quarter or year; a crew-size histogram; ranked studios and networks; people credited on several titles; and a searchable, cross-filtered table with a full credit list for each title. `scripts/build_dashboard.py --input-dir data/raw` builds a full-data version, `index_full.html`, which is git-ignored and for local use only.

## Roadmap

- [ ] Prediction card on the dashboard ("likely big productions")
- [ ] Add TMDB `genres`, `overview` and `popularity` to the scraper, then use them in the LLM prompt and as model features
- [ ] Better label: TMDB budgets where available, plus a reviewed list of international majors
- [ ] Time-based split (train on older exports, test on newer) to mimic real use
- [ ] Register the model in the MLflow Model Registry, then serve it with FastAPI on Cloud Run / GKE via Terraform
- [ ] Monitoring: Prometheus metrics for the weekly job (rows scraped, positive rate, drift) and a Grafana dashboard
- [ ] Trakt "anticipated" rank as an extra signal (Trakt's API policy allows focused lists, not bulk mirroring)

## Data and TMDB terms

This product uses the TMDB API but is not endorsed or certified by TMDB. Only a small 100-title sample is committed. The full exports stay local. The weekly workflow uploads only metrics and feature importance, and its scraped data is discarded when the run ends. Check [TMDB's API terms](https://www.themoviedb.org/api-terms-of-use) before publishing or reusing data, especially for commercial use.
