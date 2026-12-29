#!/usr/bin/env bash
# Unzip the release, follow the README install steps in a fresh directory,
# start the app, and verify the public health check.  Reports PASS/FAIL + time.
#
# Usage:
#   bash scripts/clean_install_test.sh
#   bash scripts/clean_install_test.sh dist/legal-assistant-1.0.0.zip
set -Eeuo pipefail

cd "$(dirname "$0")/.."

ARTIFACT="${1:-}"
if [ -z "$ARTIFACT" ]; then
  ARTIFACT="$(ls -t dist/legal-assistant-[0-9]*.zip 2>/dev/null | head -n 1 || true)"
fi
[ -n "$ARTIFACT" ] && [ -f "$ARTIFACT" ] || {
  echo "error: no release artifact found; run bash scripts/build_release.sh" >&2
  exit 2
}

TMP_DIR="$(mktemp -d)"
APP_PID=""
cleanup() {
  if [ -n "$APP_PID" ]; then
    kill -TERM -- "-$APP_PID" 2>/dev/null \
      || kill -TERM "$APP_PID" 2>/dev/null \
      || true
    wait "$APP_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

START="$(date +%s)"
fail() {
  echo
  echo "CLEAN INSTALL: FAIL — $*"
  echo "Temporary logs are shown below and then removed."
  for log in "$TMP_DIR/install.log" "$TMP_DIR/app.log" "$TMP_DIR/health.json"; do
    if [ -f "$log" ]; then
      echo "--- $log (tail) ---"
      tail -n 30 "$log" || true
    fi
  done
  exit 1
}

echo "Release: $ARTIFACT"
echo "Temp dir: $TMP_DIR"

echo "[1/7] Checking archive contents ..."
unzip -q "$ARTIFACT" -d "$TMP_DIR" || fail "unzip failed"
APP_DIR="$(find "$TMP_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
[ -n "$APP_DIR" ] || fail "archive has no top-level directory"
for required in README.md CHANGELOG.md VERSION requirements.txt settings.yaml \
  install.sh eval/gold_questions.yaml eval/results.json eval/RESULTS.md \
  docs/citation_audit.md docs/DEMO_SCRIPT.md \
  data/library.db corpus/raw/IT_Act_2000.pdf; do
  [ -e "$APP_DIR/$required" ] || fail "archive is missing $required"
done
if unzip -l "$ARTIFACT" | grep -E '(__pycache__|node_modules/|\.venv/|\.git/|\.env$|\.db-wal|\.db-shm)' >/dev/null; then
  fail "archive contains a cache, virtualenv, git directory, secret or WAL file"
fi
cd "$APP_DIR"

echo "[2/7] Running bash install.sh exactly as documented ..."
# Ensure python3-venv is available for the test environment
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq python3.12-venv >/dev/null 2>&1 || true
fi
bash install.sh > "$TMP_DIR/install.log" 2>&1 || fail "bash install.sh failed"
[ -x .venv/bin/python ] || fail "install.sh did not create .venv"
.venv/bin/python -c "import fastapi, pdfplumber, sentence_transformers" \
  || fail "Python dependencies are not importable"

echo "[3/7] Creating a user with the documented CLI ..."
printf 'review-pass-123\nreview-pass-123\n' \
  | .venv/bin/python -m app.users create reviewer > "$TMP_DIR/user.log" 2>&1 \
  || fail "user creation failed"
.venv/bin/python -m app.users list | grep -q reviewer || fail "user was not created"

echo "[4/7] Preparing an isolated port (8765) from the documented settings ..."
sed 's/^  port: 8000$/  port: 8765/' settings.yaml > settings.clean.yaml
grep -q '^  port: 8765$' settings.clean.yaml || fail "could not set the test port"
export LEGAL_SETTINGS="$APP_DIR/settings.clean.yaml"
export LEGAL_WARM_MODEL=0
export LEGAL_SESSION_SECRET="clean-install-test-secret-not-for-production"

echo "[5/7] Starting the app with make run ..."
if command -v setsid >/dev/null 2>&1; then
  setsid make run > "$TMP_DIR/app.log" 2>&1 &
else
  make run > "$TMP_DIR/app.log" 2>&1 &
fi
APP_PID=$!

HEALTH=""
for _ in $(seq 1 180); do
  if ! kill -0 "$APP_PID" 2>/dev/null; then
    fail "the app exited before the health check passed"
  fi
  if HEALTH="$(curl -fsS --max-time 2 http://127.0.0.1:8765/healthz 2>/dev/null)"; then
    break
  fi
  sleep 2
done
[ -n "$HEALTH" ] || fail "health check did not answer within 360 seconds"
printf '%s\n' "$HEALTH" > "$TMP_DIR/health.json"

echo "[6/7] Verifying health payload and login page ..."
.venv/bin/python - "$TMP_DIR/health.json" <<'PY' || fail "health payload is not ready"
import json, sys
payload = json.load(open(sys.argv[1]))
assert payload["status"] == "ok", payload
assert payload["corpus_ready"] is True, payload
assert payload["version"] == "1.0.0", payload
assert payload["documents"] >= 1 and payload["chunks"] > 0, payload
print(
    f"health: {payload['documents']} documents, {payload['sections']} sections, "
    f"{payload['chunks']} chunks, version {payload['version']}"
)
PY
LOGIN_STATUS="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 http://127.0.0.1:8765/login)"
[ "$LOGIN_STATUS" = "200" ] || fail "login page returned $LOGIN_STATUS"

echo "[7/7] Logging in and asking a sample question ..."
.venv/bin/python - <<'PY' || fail "sample question did not reach the refusal screen"
import http.cookiejar
import re
import urllib.parse
import urllib.request

base = "http://127.0.0.1:8765"
opener = urllib.request.build_opener(
    urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
)
login_page = opener.open(base + "/login", timeout=10).read().decode("utf-8")
match = re.search(r'name="csrf_token" value="([^"]+)"', login_page)
assert match, "login page has no CSRF token"
data = urllib.parse.urlencode(
    {
        "username": "reviewer",
        "password": "review-pass-123",
        "csrf_token": match.group(1),
    }
).encode()
request = urllib.request.Request(base + "/login", data=data, method="POST")
signed_in = opener.open(request, timeout=10).read().decode("utf-8")
assert "Ask the" in signed_in, "login did not reach the question page"
question = urllib.parse.quote("What is the GDPR fine for Google?")
refusal = opener.open(base + "/?q=" + question, timeout=60).read().decode("utf-8")
expected = "The library does not contain a provision that answers this"
assert expected in refusal, "sample refusal text was not shown"
assert "Closest provisions" in refusal, "closest sections were not shown"
print("sample question: refusal with closest sections shown")
PY

ELAPSED="$(( $(date +%s) - START ))"
echo
echo "CLEAN INSTALL: PASS — ${ELAPSED}s (unzip, install, user, boot, health, sample question)"
echo "Health: $HEALTH"
echo "Artifact: $ARTIFACT"
