#!/usr/bin/env bash
# Create a local virtual environment and install RoboTutor's Python dependencies.
# This script does not download models, change swap, or modify system services.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama was not found on PATH. Install it separately and pull models yourself." >&2
else
  echo "ollama: $(ollama --version)"
fi
if ! command -v tesseract >/dev/null 2>&1; then
  echo "tesseract was not found. OCR fallback will be unavailable until it is installed." >&2
else
  tesseract --version | head -n 1
fi
echo "Setup finished. No model was downloaded."
