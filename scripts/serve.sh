#!/usr/bin/env bash
# Local dev server with crash-restart loop (no systemd needed).
# Production/deployed form is the container (Dockerfile) or the systemd
# user unit in deploy/pramaan.service.
set -u
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"
while true; do
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
  echo "uvicorn exited ($?), restarting in 3s (Ctrl-C to stop)..." >&2
  sleep 3
done
