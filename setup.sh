#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" || { echo "Python 3.11 or newer is required."; exit 1; }
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
for package in xgboost lightgbm shap; do
    .venv/bin/python -m pip install --only-binary=:all: "$package" || echo "Optional package $package was not installed."
done
[ -f .env ] || cp .env.example .env
.venv/bin/python -m scripts.init_database
echo "Setup complete. Next: ./train.sh, then ./run.sh"
