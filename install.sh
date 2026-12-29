#!/usr/bin/env bash
# One-command install for the IT & Data Law Library.
# Tested on Ubuntu/Linux Mint and macOS. Safe to re-run.
set -Eeuo pipefail

cd "$(dirname "$0")"

fail() {
  printf '\nerror: %s\n' "$*" >&2
  exit 1
}

trap 'printf "\nerror: install failed at line %s. Fix the message above and re-run bash install.sh\n" "$LINENO" >&2' ERR

PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || fail "Python 3 is required. Install Python 3.11+ and re-run."

"$PYTHON" - <<'PY' || fail "Python 3.11 or newer is required."
import sys
if sys.version_info < (3, 11):
    raise SystemExit(1)
PY

# Free disk space check: the virtual environment and model cache need room.
NEED_GB=4
AVAIL_GB="$(df -Pk . | awk 'NR==2 {print int($4/1024/1024)}')"
if [ "${AVAIL_GB:-0}" -lt "$NEED_GB" ]; then
  fail "At least ${NEED_GB} GB of free disk space is needed here, but only ${AVAIL_GB} GB is free. Free some space and re-run."
fi

if [ -d .venv ] && [ ! -x .venv/bin/python ]; then
  echo "Removing an incomplete .venv ..."
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating .venv ..."
  if "$PYTHON" -m venv .venv 2>/dev/null; then
    :
  elif "$PYTHON" -m venv --without-pip .venv 2>/dev/null; then
    echo "ensurepip not available; installing pip via get-pip.py ..."
    curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python || fail "Could not install pip."
  else
    fail "Could not create .venv. On Ubuntu/Mint install python3-venv, then re-run."
  fi
fi

echo "Installing Python dependencies (this can take a few minutes) ..."
.venv/bin/python -m pip install --quiet --upgrade pip || fail "pip upgrade failed."
if [ "$(uname -s)" = "Linux" ]; then
  echo "Installing the CPU-only build of PyTorch (smaller download) ..."
  .venv/bin/python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu || echo "warning: CPU-only PyTorch install failed; continuing with the default build." >&2
fi
.venv/bin/python -m pip install --no-cache-dir --requirement requirements.txt || fail "Python dependency install failed. Check your internet connection and re-run."

HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"
TORCH_CACHE="$HOME/.cache/torch/sentence_transformers"
echo
echo "Embedding model: BAAI/bge-small-en-v1.5 (about 130 MB)."
echo "The first ingest needs internet and downloads it once."
echo "It is cached in: $HF_CACHE (sentence-transformers may also use $TORCH_CACHE)."
echo
echo "Building the corpus from corpus/raw ..."
.venv/bin/python -m app.ingest || fail "Corpus ingest failed. Check the PDFs and the message above."

BASE_URL="$(.venv/bin/python - <<'PY'
from app.settings import load_settings
print(load_settings().llm.base_url)
PY
)" || fail "Could not read settings.yaml. Fix the settings error above."

OLLAMA_OK=0
case "$BASE_URL" in
  *127.0.0.1*|*localhost*)
    OLLAMA_OK="$(.venv/bin/python - "$BASE_URL" <<'PY'
import sys
import urllib.request
url = sys.argv[1].rstrip("/")
try:
    with urllib.request.urlopen(url + "/models", timeout=3) as response:
        print(1 if response.status < 500 else 0)
except Exception:
    print(0)
PY
)"
    ;;
  *)
    # A hosted endpoint is configured; reachability is checked on first use.
    OLLAMA_OK=1
    ;;
esac

echo
if [ "$OLLAMA_OK" = "1" ]; then
  echo "Language model endpoint: $BASE_URL (reachable or hosted)."
else
  cat >&2 <<'TXT'
Language model: Ollama is not reachable at the configured local endpoint.
Install Ollama and pull the model, then re-run this check:
  https://ollama.com/download
  ollama serve
  ollama pull qwen2.5:3b
Or point settings.yaml at a hosted OpenAI-compatible endpoint
(llm.base_url, llm.model, llm.api_key: ${YOUR_ENV_VAR}) and export that key.
TXT
fi

cat <<'TXT'

Install finished.
Next steps:
  1. Create the first user (password is prompted twice):
       .venv/bin/python -m app.users create alice
  2. Start the app:
       make run
  3. Open http://127.0.0.1:8000/login and sign in.

Optional:
  .venv/bin/python -m app.users list
  .venv/bin/python -m app.users reset-password alice
  make test
TXT
