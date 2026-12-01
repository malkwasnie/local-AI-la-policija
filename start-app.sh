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

exec .venv/bin/streamlit run app.py --server.address 127.0.0.1
