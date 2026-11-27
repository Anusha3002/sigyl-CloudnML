#!/usr/bin/env bash
# Sets up a Python environment on Linux (Raspberry Pi OS, Ubuntu) and downloads the hand model.
# Usage:  bash scripts/setup_linux.sh
# If a package fails to install on the Pi, note the error: whether mediapipe installs on your Pi's
# Python version is something to check early.
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip curl libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-client.txt
bash scripts/download_model.sh
echo
echo "Done. Activate the environment with:  source .venv/bin/activate"
