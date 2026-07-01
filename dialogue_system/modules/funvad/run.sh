#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8001}
RELOAD=${RELOAD:-0}

cd "$ROOT_DIR"

if [ "$RELOAD" = "1" ]; then
  exec uvicorn main:app --host "$HOST" --port "$PORT" --reload
fi

exec uvicorn main:app --host "$HOST" --port "$PORT"
