#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if ! command -v ollama >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/ollama" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "ERROR: ollama not found. Install it first (or place it in ~/.local/bin)." >&2
    exit 1
  fi
fi

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -r requirements.txt

OLLAMA_HOST_URL="${OLLAMA_HOST_URL:-http://127.0.0.1:11434}"
OLLAMA_MODEL_NAME="${OLLAMA_MODEL:-llama3.2}"
OLLAMA_MODEL_TAG="$OLLAMA_MODEL_NAME"
if [[ "$OLLAMA_MODEL_NAME" != *:* ]]; then
  OLLAMA_MODEL_TAG="${OLLAMA_MODEL_NAME}:latest"
fi

if ! curl -fsS "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1; then
  echo "Starting Ollama server..."
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  for _ in {1..30}; do
    if curl -fsS "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
fi

if ! curl -fsS "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1; then
  echo "ERROR: Ollama failed to start. Check /tmp/ollama.log" >&2
  exit 1
fi

if ! ollama list | awk 'NR>1 {print $1}' | grep -Fxq "$OLLAMA_MODEL_TAG"; then
  echo "Pulling model ${OLLAMA_MODEL_NAME}..."
  ollama pull "$OLLAMA_MODEL_NAME"
fi

echo "Starting Deep Recall at http://127.0.0.1:8000"
exec uvicorn main:app --host 127.0.0.1 --port 8000 --reload
