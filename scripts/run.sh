#!/usr/bin/env bash
# Bind Streamlit to loopback and disable usage telemetry.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/streamlit ]]; then
  echo "Missing .venv. Run scripts/setup_linux.sh first." >&2
  exit 1
fi
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_ADDRESS=127.0.0.1
exec .venv/bin/streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port "${ROBOTUTOR_PORT:-8501}" \
  --browser.gatherUsageStats=false
