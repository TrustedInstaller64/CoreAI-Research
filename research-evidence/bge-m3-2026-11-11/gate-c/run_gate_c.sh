#!/bin/zsh
# Gate C P0 evidence run (task #43).
#
# MUST be run by the user from a bare Terminal.app window with CCHaha and other
# memory-heavy apps closed. Do NOT run this from the Claude Code session: the
# assistant app must not be resident during the 24L AIModel load.
#
# It runs, single process at a time:
#   1) coreai embed --bundle <freeze bundle> "<text>"  cold: first CLI process after GO
#   2) coreai embed --bundle <freeze bundle> --check   (load + descriptors, no inference)
#   3) coreai embed --bundle <freeze bundle> "<text>"  warm: second embed process after check
#   4) swift test (expects 39/39), with the Release binary identity recorded
#
# No files are moved or deleted. Evidence is written under gate-c/evidence-<UTC>.
set -u

ROOT="/Users/TrustedInstaller/Documents/CoreAI"
BUNDLE="$ROOT/research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16"
BIN="$ROOT/deployment/qwen3-0.6b/swift-cli/.build/out/out/Products/Release/coreai"
SWIFT_DIR="$ROOT/deployment/qwen3-0.6b/swift-cli"
SWIFT_SCRATCH="$SWIFT_DIR/.build/out"
EXPECTED_BIN_SHA="fd4f6ebd6f3e2c58d2f532acb2fab669cfe45769a34eb0b74e85a39c74191bec"
EXPECTED_META_SHA="8fb081fbda5d7b6e170c611fcfa9df612faedf6bd2b25449fa4dfed60501b0c1"
EXPECTED_MANIFEST_SHA="c951970e965b61e33d562b9657f1d7433e9cacb7f4dc6da687ea647b80d8855a"
TEXT="Core AI 本地推理 with ANE 加速。"
EXPECTED_TESTS=39

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/research-evidence/bge-m3-2026-11-11/gate-c/evidence-$TS"

echo "Gate C evidence run — $TS"
echo "This script loads the 24L AIModel. Run it only in a bare Terminal,"
echo "with CCHaha and other memory-heavy apps closed."
echo
echo "Free memory / swap:"
vm_stat | head -12
sysctl vm.swapusage
df -h "$ROOT" | tail -1
echo

# Any resident Claude Code Haha component (app sidecar / shell lifetime helper)
# makes the 24L AIModel load unsafe. Match explicitly: the real command lines
# contain "Claude Code Haha" (with spaces) and "cc-haha-…" (hyphenated), so a
# contiguous "cchaha" pattern would miss them.
for pat in "Claude Code Haha" "claude-sidecar" "cc-haha-shell-lifetime"; do
  if pgrep -if "$pat" >/dev/null 2>&1; then
    echo "ABORT: resident process matches '$pat':" >&2
    pgrep -ifl "$pat" >&2 || true
    echo "Close Claude Code Haha and rerun in a bare Terminal." >&2
    exit 2
  fi
done

if [[ -t 0 ]]; then
  read "?Type GO to confirm bare Terminal + memory apps closed: "
  [[ "${REPLY:-}" == "GO" ]] || { echo "Aborted." >&2; exit 2; }
else
  echo "ABORT: not an interactive bare Terminal (stdin is not a TTY)." >&2
  exit 2
fi

mkdir "$OUT" || exit 2

{
  echo "date_utc=$TS"
  sw_vers
  uname -m
  sysctl -n hw.memsize
  sysctl vm.swapusage
  df -h "$ROOT" | tail -1
  shasum -a 256 "$BIN"
  stat -f "release_mtime=%Sm release_bytes=%z" "$BIN"
  shasum -a 256 "$BUNDLE/metadata.json" "$BUNDLE/bundle_manifest.json"
} > "$OUT/environment.txt" 2>&1

BIN_SHA="$(shasum -a 256 "$BIN" | awk '{print $1}')"
META_SHA="$(shasum -a 256 "$BUNDLE/metadata.json" | awk '{print $1}')"
MANIFEST_SHA="$(shasum -a 256 "$BUNDLE/bundle_manifest.json" | awk '{print $1}')"

if [[ "$BIN_SHA" != "$EXPECTED_BIN_SHA" ]]; then
  echo "ABORT: Release binary SHA $BIN_SHA != $EXPECTED_BIN_SHA" >&2
  exit 3
fi
if [[ "$META_SHA" != "$EXPECTED_META_SHA" ]]; then
  echo "ABORT: bundle metadata SHA $META_SHA != $EXPECTED_META_SHA" >&2
  exit 3
fi
if [[ "$MANIFEST_SHA" != "$EXPECTED_MANIFEST_SHA" ]]; then
  echo "ABORT: bundle manifest SHA $MANIFEST_SHA != $EXPECTED_MANIFEST_SHA" >&2
  exit 3
fi

run_timed() {
  local name="$1"; shift
  echo "== $name =="
  local start end rc
  start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  /usr/bin/time -l "$@" > "$OUT/$name.stdout" 2> "$OUT/$name.stderr"
  rc=$?
  end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "status=$rc start=$start end=$end" > "$OUT/$name.status.txt"
  echo "$name exit=$rc ($start -> $end)"
  return $rc
}

# 1) real inference cold: first CLI process after GO (no prior --check/load)
run_timed embed_cold "$BIN" embed --bundle "$BUNDLE" "$TEXT"
COLD_STATUS=$?

# 2) --check (load + descriptors only; CLI itself performs no inference).
#    Runs between cold and warm so cold stays a true first load.
run_timed check "$BIN" embed --bundle "$BUNDLE" --check
CHECK_STATUS=$?

# 3) real inference warm: second embed process, after check
run_timed embed_warm "$BIN" embed --bundle "$BUNDLE" "$TEXT"
WARM_STATUS=$?

# Parse stdout vectors: dim / L2 norm / finite; record alongside stderr stats.
python3 - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
out = Path(sys.argv[1])
result = {}
for name in ("embed_cold", "embed_warm"):
    text = (out / f"{name}.stdout").read_text().strip()
    if text.startswith("[") and text.endswith("]"):
        values = [float(x) for x in text[1:-1].split(",") if x.strip()]
        norm = math.sqrt(sum(v * v for v in values))
        result[name] = {
            "dim": len(values),
            "l2_norm": norm,
            "all_finite": all(math.isfinite(v) for v in values),
        }
    else:
        result[name] = {"error": "stdout is not a bracketed vector"}
(out / "embed_metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
PY

# 3) swift test 39/39, with Release identity recorded before/after.
{
  echo "release_sha_before=$(shasum -a 256 "$BIN" | awk '{print $1}')"
  date -u +%Y-%m-%dT%H:%M:%SZ
} > "$OUT/release-identity.txt" 2>&1
xcrun swift test \
  --package-path "$SWIFT_DIR" \
  --scratch-path "$SWIFT_SCRATCH" \
  --disable-sandbox --disable-prefetching -j 2 \
  > "$OUT/swift-test.log" 2>&1
TEST_STATUS=$?
TEST_COUNT="$(sed -n 's/.*Test run with \([0-9][0-9]*\) tests.*/\1/p' \
  "$OUT/swift-test.log" 2>/dev/null | tail -1)"
if [[ "${TEST_COUNT:-}" == "$EXPECTED_TESTS" ]]; then
  TEST_COUNT_MATCH="yes"
else
  TEST_COUNT_MATCH="no"
fi
{
  echo "test_status=$TEST_STATUS"
  echo "test_count=${TEST_COUNT:-unknown}"
  echo "test_count_expected=$EXPECTED_TESTS"
  echo "test_count_match_expected=$TEST_COUNT_MATCH"
  echo "release_sha_after=$(shasum -a 256 "$BIN" | awk '{print $1}')"
  grep -E "Test run with|Suite .* (passed|failed)|error:" "$OUT/swift-test.log" | tail -20
} >> "$OUT/release-identity.txt" 2>&1

# Summary
{
  echo "timestamp_utc=$TS"
  echo "release_sha=$BIN_SHA"
  echo "release_bytes=$(stat -f %z "$BIN")"
  echo "metadata_sha=$META_SHA"
  echo "manifest_sha=$MANIFEST_SHA"
  echo "check_status=$CHECK_STATUS"
  echo "embed_cold_status=$COLD_STATUS"
  echo "embed_warm_status=$WARM_STATUS"
  echo "swift_test_status=$TEST_STATUS"
  echo "swift_test_count=${TEST_COUNT:-unknown}"
  echo "swift_test_count_expected=$EXPECTED_TESTS"
  echo "swift_test_count_match=$TEST_COUNT_MATCH"
  echo "cold_warm_definition=cold: first CLI process after GO (no prior check/load); warm: second embed process after check (page cache warm; no cross-process model cache assumed)"
  echo
  echo "== check stderr tail =="
  tail -12 "$OUT/check.stderr" 2>/dev/null
  echo
  echo "== check stdout (describe: roles/functions/descriptors) =="
  head -40 "$OUT/check.stdout" 2>/dev/null
  echo
  echo "== embed_cold stderr tail =="
  tail -10 "$OUT/embed_cold.stderr" 2>/dev/null
  echo
  echo "== embed_warm stderr tail =="
  tail -10 "$OUT/embed_warm.stderr" 2>/dev/null
  echo
  echo "== max RSS (bytes) =="
  grep -h "maximum resident set size" "$OUT"/*.stderr 2>/dev/null
  echo
  echo "== embed metrics =="
  cat "$OUT/embed_metrics.json" 2>/dev/null
  echo
  echo "== swift test summary =="
  grep -E "Test run with|Suite .* (passed|failed)" "$OUT/swift-test.log" 2>/dev/null | tail -10
} > "$OUT/summary.txt" 2>&1

echo
echo "Evidence written to: $OUT"
echo "Summary: $OUT/summary.txt"
if [[ $CHECK_STATUS -ne 0 || $COLD_STATUS -ne 0 || $WARM_STATUS -ne 0 \
      || $TEST_STATUS -ne 0 || "$TEST_COUNT_MATCH" != "yes" ]]; then
  echo "One or more steps failed or swift test count != $EXPECTED_TESTS" \
       "(count=${TEST_COUNT:-unknown}); do not sign Gate C until reviewed." >&2
  exit 4
fi
echo "All steps completed. Review summary.txt and raw logs before signing Gate C."
