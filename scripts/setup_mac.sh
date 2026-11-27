#!/usr/bin/env bash
# Sets up a Python 3.12 environment on a Mac and downloads the hand model.
# Usage:  bash scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="$(command -v python3.12 || true)"
if [ -z "$PY" ] && [ -x /opt/homebrew/bin/python3.12 ]; then PY=/opt/homebrew/bin/python3.12; fi
if [ -z "$PY" ]; then
  echo "python3.12 was not found. Install it with:  brew install python@3.12"
  exit 1
fi

echo "Using $($PY --version) at $PY"
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
bash scripts/download_model.sh
echo
echo "Done. Activate the environment with:  source .venv/bin/activate"
echo "Then try:  python -m client.live_demo --mode local"
