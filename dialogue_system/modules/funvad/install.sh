#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install fastapi uvicorn websocket-client numpy pyyaml torch torchaudio funasr
