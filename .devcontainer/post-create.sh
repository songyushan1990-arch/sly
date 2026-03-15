#!/usr/bin/env bash

set -euo pipefail

python -m pip install --upgrade pip

if [[ -f requirements.txt ]]; then
  python -m pip install -r requirements.txt
elif [[ -f requirements-dev.txt ]]; then
  python -m pip install -r requirements-dev.txt
elif [[ -f pyproject.toml ]]; then
  python -m pip install -e ".[dev]" || python -m pip install -e .
elif [[ -f environment.yml ]] && command -v conda >/dev/null 2>&1; then
  conda env update --file environment.yml --prune
else
  echo "No dependency manifest found. Skipping automatic install."
fi