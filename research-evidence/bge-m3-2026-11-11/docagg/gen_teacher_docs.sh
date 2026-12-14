#!/usr/bin/env bash
# Generate full-8192 GPU teacher dense vectors for a doc sample, one at a time.
# Dense vectors stay; hidden dumps are deleted after each successful sample.
set -u

ROOT=/Users/TrustedInstaller/Documents/CoreAI
SAMPLE_DIR=${1:?sample dir}
OUT=${2:?teacher output dir}
VENV="$ROOT/deployment/qwen3-0.6b/venv/bin/python"
RUNNER="$ROOT/research-evidence/bge-m3-2026-11-11/parity/run_final_roles_sample.py"
LOG="$OUT/gen_teacher.log"

mkdir -p "$OUT"
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
"$ROOT/deployment/qwen3-0.6b/venv/bin/python" - "$SAMPLE_DIR/docs.jsonl" <<'PY' |
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    print(json.loads(line)["id"])
PY
while IFS= read -r sid; do
  dense="$OUT/$sid/dense_$sid.f16"
  if [ -s "$dense" ]; then
    echo "skip $sid (exists)" | tee -a "$LOG"
    continue
  fi
  echo "run $sid $(date -u +%H:%M:%SZ)" | tee -a "$LOG"
  if "$VENV" "$RUNNER" \
      --ref "$SAMPLE_DIR/ref.json" \
      --sample "$sid" \
      --compute gpu \
      --out "$OUT/$sid" \
      --mask-mode role >>"$LOG" 2>&1; then
    rm -f "$OUT/$sid/hidden_$sid.f16"
    echo "ok $sid" | tee -a "$LOG"
  else
    echo "FAIL $sid" | tee -a "$LOG"
  fi
done
echo "done $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "$LOG"
