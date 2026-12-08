# Weekend plan: Sat Oct 24 – Sun Oct 25, 2026

The goal by Sunday night: a **public GitHub repo** that runs an ML pipeline end to end, shows MLflow results, uses an LLM, and has green CI. It should be pinned to your profile and on your resume.

The code already runs. Your job is to **run it, understand it, finish the `TODO(Paul)` items, and make it yours.** Find them with:

```bash
grep -rn "TODO(Paul)" src dashboard
```

Rule for the weekend: when you change something, run `pytest -q && ruff check .` before you commit.

---

## Saturday: get it running and on GitHub (~5 hrs)

### 1. Set up locally (45 min)
- [ ] Unzip `upcoming-titles-ai.zip` somewhere outside OneDrive (e.g. `C:\dev\upcoming-titles-ai`) and open it in PyCharm.
- [ ] Create a venv and install: `python -m venv .venv`, `source .venv/Scripts/activate`, `pip install -r requirements-dev.txt`
- [ ] Copy your original full exports (the `Output/*.csv` files) into `data/raw/`. They're git-ignored and won't be pushed.
- [ ] Run `pytest -q` (8 tests should pass) and `ruff check .`

### 2. Create the GitHub repo and push (45 min)
- [ ] On GitHub: **New repository** → `upcoming-titles-ai`, **Public**, with no README, license or .gitignore (the repo already has them).
- [ ] Before the first commit, check that nothing private is going up:
  ```bash
  git init && git add . && git status            # data/raw, .env, mlruns, mlflow.db must NOT be listed
  git grep --cached -n -i -E "<your employer's name>|eyJ[A-Za-z0-9_-]{20,}"   # expect no hits
  ```
- [ ] `git commit -m "Initial commit: TMDB scraper, features, model, dashboard"`
- [ ] `git branch -M main`, `git remote add origin https://github.com/<you>/upcoming-titles-ai.git`, `git push -u origin main`
- [ ] Open the **Actions** tab and watch **CI** go green. If it fails, read the log; that's real MLOps practice.

### 3. Run the pipeline and explore MLflow (1.5 hrs)
- [ ] `dvc init`, then `dvc repro` (it uses your full exports in `data/raw/`). Note: `reports/metrics.json` always holds the *last* run, so if you ran on `data/sample`, re-run on the full data before you commit results.
- [ ] Commit the `dvc.lock` and `.dvc/` files it creates.
- [ ] `mlflow ui --backend-store-uri sqlite:///mlflow.db` and open http://127.0.0.1:5000. Find the run, its params, metrics, `feature_importance.csv`, and the logged model.
- [ ] Experiment 1: in `params.yaml` set `model: logistic_regression`, run `dvc repro`, then compare the two runs side by side in MLflow and run `dvc metrics diff`.
- [ ] Experiment 2 (the leakage lesson): add `n_studios` and `n_networks` to `features`, re-run, and see the score go up. Write one sentence in the README on why that's cheating. Then remove them again.

### 4. Finish the code TODOs (1.5 hrs)
- [ ] `src/features/build_features.py`: add one feature of your own (e.g. `title_has_number` for sequels), add it to `params.yaml`, and add a test for it in `tests/test_build_features.py`.
- [ ] `src/models/labels.py`: review `MAJOR_COMPANIES`. Add international majors you know (Studio Dragon, T-Series, StudioCanal, Pathé, ...). Re-run and note how the positive rate changes.
- [ ] `src/models/train.py`: add `HistGradientBoostingClassifier` as a third `model:` option and compare it in MLflow.
- [ ] Commit and push after each one, with small, clear commit messages.

---

## Sunday: AI features, dashboard, and the story (~5 hrs)

### 5. Try the LLM tagging (1 hr)
- [ ] First run it with no key (`python -m src.llm.classify_titles --limit 10`) and see the keyword fallback.
- [ ] Then with a real model. Pick one:
  - **Free/local:** install [Ollama](https://ollama.com), `ollama pull llama3.1`, then `LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1 python -m src.llm.classify_titles --limit 25`
  - **Hosted:** put `LLM_API_KEY` in `.env` (never commit it) and keep `--limit` small. 25 titles costs well under $0.01 on a mini model.
- [ ] Open `data/processed/title_tags.csv`. Are the tags sensible? Compare *Blade Runner 2099*: the heuristic says "other," and a good LLM will likely say vfx_heavy. Run it a second time and confirm the cache means no new API calls.
- [ ] Stretch: in the scraper, also save TMDB's `genres` (the details payload already has it), add it to `build_prompt()`, bump `PROMPT_VERSION`, and see if the tags improve.

### 6. Add a predictions chart to the dashboard (1.5 hrs)
- [ ] Follow the `TODO(Paul)` steps in `dashboard/template.html`. The data is already embedded as `dash.data('predictions')`.
- [ ] Rebuild with `python scripts/build_dashboard.py`, open `dashboard/index.html`, and check that it works in light and dark mode.
- [ ] Optional: turn on GitHub Pages (Settings → Pages → deploy from `main` / root) and link the live dashboard (`/dashboard/`) in the README.

### 7. Turn on the weekly scrape (30 min)
- [ ] Repo **Settings → Secrets and variables → Actions → New repository secret**: name `TMDB_API_KEY`, value = your v4 Read Access Token.
- [ ] **Actions → Weekly TMDB scrape + retrain → Run workflow** and confirm it passes and produces a downloadable artifact.

### 8. README, pin, resume (1.5 hrs)
- [ ] Update the **Results** section with your own numbers after your changes, and keep it honest (proxy label, small data).
- [ ] Add a dashboard screenshot and an MLflow screenshot to `docs/` and embed them in the README.
- [ ] Profile → **Customize your pins** → pin `upcoming-titles-ai`. Add topics: `mlops`, `mlflow`, `dvc`, `scikit-learn`, `llm`, `github-actions`, `d3js`.
- [ ] Add it to your resume under **Projects**:

> **Upcoming Titles AI**: End-to-end ML pipeline on film/TV production data (Python, scikit-learn, MLflow, DVC, Docker, GitHub Actions). Scrapes ~1,600 upcoming titles from the TMDB API weekly, engineers per-title crew features, and predicts major-studio "big productions" (0.87 ROC-AUC, PR-AUC 5× baseline), with experiments tracked in MLflow and a reproducible DVC pipeline.
>
> Added an LLM tagging step (OpenAI-compatible API, works with local Ollama) with response caching and a no-key fallback. CI runs lint, unit tests and the full pipeline on sample data, and results feed an interactive D3 dashboard.

(Update the numbers if yours change.)

---

## If you have extra time
- Time-based evaluation: train on the 2026 exports, test on the 2027 quarterly ones.
- Push DVC data to a **private** DagsHub remote (not public; see the TMDB terms note in the README).
- Serve `models/model.pkl` with a tiny FastAPI `/predict` endpoint in Docker. That's the bridge to the Terraform/Kubernetes project.
