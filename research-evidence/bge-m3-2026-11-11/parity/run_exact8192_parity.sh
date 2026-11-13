#!/bin/zsh
# exact 8192 valid-token parity: asset -> host heads -> judges.
# Prerequisite: ref_exact8192.py has finished and wrote ref_exact8192.json.
set -u
ROOT=/Users/TrustedInstaller/Documents/CoreAI
EVID=$ROOT/research-evidence/bge-m3-2026-11-11
PY=$ROOT/deployment/qwen3-0.6b/venv/bin/python
REF=$EVID/parity/results/exact8192_gate/ref_exact8192.json
OUT=$EVID/parity/results/exact8192_gate/asset
mkdir -p "$OUT"

echo "== asset run (4-role, zh_exact8192) =="
$PY "$EVID/parity/run_final_roles_sample.py" \
  --sample zh_exact8192 --ref "$REF" --out "$OUT" || exit 4

echo "== host heads =="
$PY "$EVID/parity/host_heads_candidate.py" \
  --ref "$REF" --manifest "$OUT/manifest.json" \
  --out "$OUT/candidate.json" || exit 5

echo "== judge: same-pad (strict legacy thresholds; expected diagnostic) =="
$PY "$EVID/parity/judge.py" --ref "$REF" --candidate "$OUT/candidate.json" \
  --mode same-pad --out "$OUT/judge_samepad.json" || true

echo "== judge: fp16-stats (acceptance convention) =="
$PY "$EVID/parity/judge.py" --ref "$REF" --candidate "$OUT/candidate.json" \
  --mode fp16-stats --out "$OUT/judge_fp16stats.json" || true

echo "== hidden judge =="
$PY "$EVID/parity/judge_hidden.py" --manifest "$OUT/manifest.json" \
  --hf-dir "$EVID/parity/results/exact8192_gate" \
  --out "$OUT/judge_hidden.json" || true

echo "== done =="
ls -lh "$OUT" | tail -10
