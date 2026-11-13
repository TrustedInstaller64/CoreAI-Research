#!/bin/bash
# BGE-M3 parity run for a bare Terminal (NO agent session). #25/#26.
#
# One session, strictly sequential, single model load at a time:
#   0. preflight                     (no model)
#   P. perf #27 block                (paste perf's command at the marker; runs first)
#   1. static re-validation          (no model)
#   2. ANE dump via Swift test       (ONE asset load, 7 samples + optional 8192 boundary)
#   3. host-side official FP16 heads (CPU, no asset load)
#   4. judge                         (cross-padding tolerance; exact=UNVERIFIED)
#   5. optional same-pad 8192 ref    (HEAVY: 4-8 GB, tens of minutes; opt-in)
#   6. optional CLI smoke            (one more asset load; interface only)
#
# Do not run this from an agent session. Do not run perf and parity concurrently.
set -euo pipefail

PARITY="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$PARITY/../../.." && pwd)"
EVIDENCE="$ROOT/research-evidence/bge-m3-2026-11-11"
# Keep parity and perf on the same asset. If both are set they must match;
# otherwise fall back to perf's BGE_BUNDLE, then to the F asset.
if [[ -n "${PARITY_BUNDLE:-}" && -n "${BGE_BUNDLE:-}" \
      && "$PARITY_BUNDLE" != "$BGE_BUNDLE" ]]; then
  echo "refusing: PARITY_BUNDLE ($PARITY_BUNDLE) != BGE_BUNDLE ($BGE_BUNDLE)" >&2
  exit 5
fi
BUNDLE="${PARITY_BUNDLE:-${BGE_BUNDLE:-$EVIDENCE/asset-build/full_build_hf_fp16}}"
TOKENIZER="${PARITY_TOKENIZER:-$BUNDLE/tokenizer}"  # Q-B bundle may omit tokenizer/
REF="$EVIDENCE/ref-impl/results/bge_m3_reference_fp16.json"
TAG="${PARITY_TAG:-}"                    # e.g. f / qb; keeps F and Q-B outputs separate
SUFFIX=""
[[ -n "$TAG" ]] && SUFFIX="_$TAG"
OUT="$PARITY/results/ane_dump$SUFFIX"
CAND="$PARITY/results/candidate$SUFFIX.json"
JUDGE="$PARITY/results/judge_cross_pad$SUFFIX.json"
LOGS="$PARITY/results/logs"
PY="$ROOT/deployment/qwen3-0.6b/venv/bin/python"
SWIFTCLI="$ROOT/deployment/qwen3-0.6b/swift-cli"
CLI="$SWIFTCLI/.build/out/release/coreai"
COMPUTE="${PARITY_COMPUTE:-ane}"          # ane | cpu (diagnostic)
BOUNDARY="${PARITY_BOUNDARY8192:-1}"      # 1 = add 8192-valid-token runtime boundary
RUN_HEAVY_8192="${RUN_HEAVY_8192:-0}"     # 1 = also generate same-pad HF reference (HEAVY)
RUN_CLI_SMOKE="${RUN_CLI_SMOKE:-0}"       # 1 = CLI interface smoke (extra asset load)

mkdir -p "$LOGS" "$OUT"
echo "== BGE-M3 parity =="
echo "root:     $ROOT"
echo "bundle:   $BUNDLE"
echo "tag:      ${TAG:-<none>}"
echo "tokenizer:$TOKENIZER"
echo "ref:      $REF"
echo "compute:  $COMPUTE"
echo "logs:     $LOGS"

# ---------------------------------------------------------------- 0. preflight
echo "== 0. preflight =="
{
  date
  sw_vers
  sysctl -n hw.memsize
  sysctl vm.swapusage
  df -k "$ROOT" | tail -1
  pgrep -fl "coreai|llm-server|coreai_build" || true
} 2>&1 | tee "$LOGS/preflight.log"

if pgrep -f "[c]oreai_build\.py|[l]lm-server|[.]build/.*/coreai (embed|run|chat)" >/dev/null; then
  echo "refusing to run: another model process is active (see preflight.log)" >&2
  exit 3
fi
echo "-- swap line above: abort if used > 3 GiB and the machine is under pressure"

# ------------------------------------- 0b. compile parity test BEFORE any load
# Perf alignment: the Swift test build must finish before the first model load
# so compilation does not overlap load/specialization or perf sampling.
echo "== 0b. build parity test target (compile only, no model load) =="
cp "$PARITY/BgeParityDumpTests.swift" "$SWIFTCLI/Tests/coreaiTests/BgeParityDumpTests.swift"
swift build --package-path "$SWIFTCLI" --scratch-path "$SWIFTCLI/.build/out" \
  --build-tests 2>&1 | tee "$LOGS/parity_test_build.log"

# ------------------------------------------------------- P. perf #27 block
# >>> PASTE PERF #27 COMMANDS HERE (runs BEFORE parity, same cold session) >>>
# Exact #27 line (from perf README §1/§8):
#   cd "$ROOT/research-evidence/bge-m3-2026-11-11/perf" && bash measure_bge_perf.sh
# Then verify perf's run-<ts>/post_state.txt: swap/vm_stat/coreai/powermetrics.
# perf owns its log path; it must finish and exit before the parity dump starts.
echo "== P. perf #27 block: fill in from perf/team-lead; press Ctrl-C to abort =="
# <<< END PERF BLOCK <<<

# ------------------------------------------------- 1. static re-validation
echo "== 1. static validation (no model) =="
"$PY" "$PARITY/validate_reference.py" \
  --asset-dir "$BUNDLE" --tokenizer-dir "$TOKENIZER" \
  2>&1 | tee "$LOGS/static_validation$SUFFIX.log"

# ------------------------------------------------- 2. ANE dump (one load)
echo "== 2. ANE dump: one asset load, S=8192 (test target already built) =="
COREAI_BGE_PARITY_DUMP=1 \
COREAI_BGE_PARITY_BUNDLE="$BUNDLE" \
COREAI_BGE_PARITY_TOKENIZER="$TOKENIZER" \
COREAI_BGE_PARITY_REF="$REF" \
COREAI_BGE_PARITY_OUT="$OUT" \
COREAI_BGE_PARITY_COMPUTE="$COMPUTE" \
COREAI_BGE_PARITY_BOUNDARY8192="$BOUNDARY" \
swift test --package-path "$SWIFTCLI" --scratch-path "$SWIFTCLI/.build/out" \
  --skip-build --filter BgeParityDumpTests 2>&1 | tee "$LOGS/parity_dump$SUFFIX.log"

echo "-- dump manifest tokenizer check:"
"$PY" - <<PY
import json
m = json.load(open("$OUT/manifest.json"))
print("compute:", m["compute"], "samples:", len(m["samples"]),
      "tokenizer_all_match:", m["tokenizer_all_match"])
for s in m["samples"]:
    print(" ", s["id"], "tokens=", s["token_count"], "trunc=", s["truncated"],
          "posMax=", s["position_max"], "norm=", round(s["dense_norm"], 6),
          "infer=", round(s["infer_seconds"], 2), "s")
PY

# --------------------------------- 3. host-side official FP16 heads (no asset)
echo "== 3. host-side sparse/ColBERT (CPU, official FP16 heads) =="
"$PY" "$PARITY/host_heads_candidate.py" \
  --ref "$REF" --manifest "$OUT/manifest.json" \
  --out "$CAND" 2>&1 | tee "$LOGS/host_heads$SUFFIX.log"

# ------------------------------------------------- 4. judge (cross-padding)
echo "== 4. judge: cross-padding tolerance; exact parity stays UNVERIFIED =="
set +e
"$PY" "$PARITY/judge.py" --ref "$REF" \
  --candidate "$CAND" --mode cross-pad \
  --out "$JUDGE" 2>&1 | tee "$LOGS/judge_cross_pad$SUFFIX.log"
JUDGE_RC=${PIPESTATUS[0]}
set -e
echo "-- judge exit=$JUDGE_RC (0=PASS/no FAIL, 1=FAIL, UNVERIFIED does not fail)"

# ------------------------------------------- 5. optional same-pad 8192 reference
if [[ "$RUN_HEAVY_8192" == "1" ]]; then
  echo "== 5. HEAVY same-pad 8192 reference (opt-in) =="
  "$PY" "$PARITY/generate_ref_8192.py" \
    --model-dir "$ROOT/downloads/bge-m3/model" \
    --source-ref "$REF" --ids en_short,mixed --acknowledge-heavy \
    --out "$PARITY/results/bge_m3_reference_fp16_pad8192.json" \
    2>&1 | tee "$LOGS/generate_ref_8192.log"
  set +e
  "$PY" "$PARITY/judge.py" \
    --ref "$PARITY/results/bge_m3_reference_fp16_pad8192.json" \
    --candidate "$CAND" --mode same-pad \
    --out "$PARITY/results/judge_same_pad.json" 2>&1 | tee "$LOGS/judge_same_pad.log"
  SAME_RC=${PIPESTATUS[0]}
  set -e
  echo "-- same-pad judge exit=$SAME_RC"
  if [[ "$SAME_RC" != "0" ]]; then
    echo "-- same-pad FAIL is a real parity failure (not a padding artifact)" >&2
    exit "$SAME_RC"
  fi
else
  echo "-- same-pad 8192 reference skipped (set RUN_HEAVY_8192=1 to enable; heavy)"
fi

# ------------------------------------------------- 6. optional CLI smoke
if [[ "$RUN_CLI_SMOKE" == "1" ]]; then
  echo "== 6. CLI interface smoke (extra asset load) =="
  ROOTDIR="$PARITY/results/cli_root"
  mkdir -p "$ROOTDIR/models"
  ln -sfn "$BUNDLE" "$ROOTDIR/models/bge-m3-ctx8192"
  set +e
  COREAI_ROOT="$ROOTDIR" "$CLI" embed bge-m3-ctx8192 \
    --table "$BUNDLE/word_embeddings_fp16.bin" --tokenizer "$TOKENIZER" \
    -- "Hello world" 2>&1 | tee "$LOGS/cli_smoke.log"
  CLI_RC=${PIPESTATUS[0]}
  set -e
  echo "-- CLI smoke exit=$CLI_RC (empty string is rejected by the CLI; see RUNBOOK §7)"
else
  echo "-- CLI smoke skipped (set RUN_CLI_SMOKE=1 to enable)"
fi

# ---------------------------------------------------------------- summary
echo "== done =="
echo "parity results: $PARITY/results"
echo "logs:           $LOGS"
echo "NOTE: no ANE-first claim. Asset has dense only; sparse/ColBERT used host heads."
