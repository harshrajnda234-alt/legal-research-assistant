#!/usr/bin/env bash
# Build the versioned release artifact from a clean staging tree.
# Usage: bash scripts/build_release.sh [app-name]
set -Eeuo pipefail

cd "$(dirname "$0")/.."

APP_NAME="${1:-legal-assistant}"
VERSION="$(tr -d '[:space:]' < VERSION)"
STAGE="build/${APP_NAME}-${VERSION}"
ARTIFACT="dist/${APP_NAME}-${VERSION}.zip"

fail() {
  printf '\nerror: %s\n' "$*" >&2
  exit 1
}

[ -n "$VERSION" ] || fail "VERSION is empty"
[ -f README.md ] || fail "README.md is missing"
[ -f CHANGELOG.md ] || fail "CHANGELOG.md is missing"
[ -f eval/gold_questions.yaml ] || fail "eval/gold_questions.yaml is missing"
[ -f eval/results.json ] || fail "eval/results.json is missing; run the full evaluation and export it first"
[ -f eval/RESULTS.md ] || fail "eval/RESULTS.md is missing; export the evaluation results first"

rm -rf "$STAGE"
mkdir -p "$STAGE" dist

rsync -a \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude 'build/' \
  --exclude 'dist/' \
  --exclude 'data/' \
  --exclude 'node_modules/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache/' \
  --exclude '.mypy_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '.cache/' \
  --exclude '*.egg-info/' \
  --exclude '.coverage' \
  --exclude '.env' \
  --exclude '*.db' \
  --exclude '*.db-wal' \
  --exclude '*.db-shm' \
  --exclude '*.log' \
  --exclude '*.zip' \
  --exclude '*.bak' \
  --exclude 'README.md.bak' \
  --exclude 'DAY3_REPORT.md' \
  --exclude 'DAY4_REPORT.md' \
  --exclude 'Volume/' \
  --exclude '*.deb' \
  ./ "$STAGE"/

# Ship a corpus database with no user accounts, answers, threads or usage data.
.venv/bin/python scripts/prepare_release_db.py \
  --source data/library.db \
  --output "$STAGE/data/library.db" \
  || fail "could not prepare the clean preloaded database"

mkdir -p "$STAGE/docs"
if [ -f docs/citation_audit.md ]; then
  cp docs/citation_audit.md "$STAGE/docs/citation_audit.md"
else
  fail "docs/citation_audit.md is missing; run scripts/audit_citations.py first"
fi
if grep -q 'Result: \*\*FAIL\*\*' docs/citation_audit.md; then
  fail "docs/citation_audit.md contains flagged rows; fix them and re-run the audit"
fi
if [ -f docs/DEMO_SCRIPT.md ]; then
  cp docs/DEMO_SCRIPT.md "$STAGE/docs/DEMO_SCRIPT.md"
fi

# The release must carry a real evaluation run that met the citation target.
.venv/bin/python - <<'PY' || fail "eval/results.json is missing a passing citation-accuracy target"
import json
from pathlib import Path
payload = json.loads(Path("eval/results.json").read_text(encoding="utf-8"))
target = payload.get("target", {})
assert target.get("passed") is True, target
metrics = payload.get("metrics", {})
assert metrics.get("citation_accuracy_any") is not None, metrics
print(
    "evaluation target: citation accuracy "
    f"{metrics['citation_accuracy_any'] * 100:.2f}% "
    f"over {len(payload.get('questions', []))} questions"
)
PY

# Refuse to ship obvious secrets or editor backup files.
if find "$STAGE" -name '.env' -o -name '*.pem' -o -name '*.key' | grep -q .; then
  fail "secret-like file found in the staging tree"
fi
if grep -RIlE 'sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH) PRIVATE KEY' "$STAGE" >/dev/null 2>&1; then
  fail "possible API key or private key found in the staging tree"
fi

rm -f "$ARTIFACT"
(
  cd build
  zip -qr "../${ARTIFACT}" "${APP_NAME}-${VERSION}"
) || fail "zip failed"
sha256sum "$ARTIFACT" | tee "${ARTIFACT}.sha256"

printf '\nRelease artifact: %s\n' "$ARTIFACT"
printf 'Size: %s\n' "$(du -h "$ARTIFACT" | cut -f1)"
printf 'Version: %s\n' "$VERSION"
