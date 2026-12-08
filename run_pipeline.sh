#!/usr/bin/env bash
# One command for the whole local pipeline. Usage: ./run_pipeline.sh [data/raw|data/sample]
set -euo pipefail
INPUT_DIR="${1:-data/raw}"
python -m src.features.build_features --input-dir "$INPUT_DIR"
python -m src.models.train
python -m src.llm.classify_titles --limit 25
python scripts/build_dashboard.py --input-dir "$INPUT_DIR"  # data/raw -> dashboard/index_full.html (git-ignored)
echo "Done. Open the dashboard file named above, or run: mlflow ui --backend-store-uri sqlite:///mlflow.db"
