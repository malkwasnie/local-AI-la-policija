#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$project_dir"
export STREAMLIT_CONFIG_DIR="$project_dir/.streamlit"
mkdir -p "$STREAMLIT_CONFIG_DIR"

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi

if ! .venv/bin/python -c 'import cv2, openvino, streamlit' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  printf 'Brakuje FFmpeg. Zainstaluj poleceniem: sudo apt install ffmpeg\n' >&2
  exit 1
fi

# APP_ADDRESS=0.0.0.0 udostępnia aplikację w sieci lokalnej (bez logowania); APP_PORT zmienia port (domyślnie 8501).
exec .venv/bin/streamlit run app.py --server.address "${APP_ADDRESS:-127.0.0.1}" ${APP_PORT:+--server.port "$APP_PORT"}
