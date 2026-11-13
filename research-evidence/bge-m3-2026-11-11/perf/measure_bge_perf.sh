#!/bin/bash
# BGE-M3 FP16 8192 perf measurement kit (#27)
#
# RUN THIS ONLY IN A BARE TERMINAL WITH "Claude Code Haha" QUIT.
# The 2026-11-10 freeze incident was caused by starting a heavy load from the
# assistant session. This script refuses to run while the app is alive.
#
# One model-bearing process at a time; no downloads, no cache deletes.
# Phases (see README.md in this directory for the full runbook):
#   A0  layer_00 load-only via #19 check_full_asset.py --functions layer_00
#   A   CLI AIModel init + descriptor check (`coreai embed --check`)
#       NOTE: --check does not call loadFunction; whether AIModel init
#       specializes the whole asset is framework-dependent. The first real
#       inference (B-1) is where the CLI loads embed/cls/layer_00..23.
#   B   short text x3; B-1 may include the CLI's first-time 26-function load
#   C   q256 app-level chunk: single + multi (infer_avg)
#   D   full 8192 text x3            (first run warm inference)
#   powermetrics windows: A, B-1 (cold loader + first inference), D-1
#   cache/delegate scans: before A0, after A, after B-1, after D
#
# Outputs go to research-evidence/bge-m3-2026-11-11/perf/run-<ts>/.
# The script only kills its own coreai child (memory watchdog), never shared
# services. It never clears the Core AI cache.
#
# Usage:
#   bash measure_bge_perf.sh                     # full run
#   bash measure_bge_perf.sh --preflight-only    # no model load
#   bash measure_bge_perf.sh --no-powermetrics   # skip sudo/ANE power sampling
#   bash measure_bge_perf.sh --skip-a0           # if #32 already ran layer_00
#   bash measure_bge_perf.sh --force             # bypass app/memory guards (not advised)

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=/Users/TrustedInstaller/Documents/CoreAI
DEPLOY="$ROOT/deployment/qwen3-0.6b"
# F production fallback baseline (attention-design 2026-11-11 correction):
# int32 full_build_hf_fp16 (26 entrypoints, mask_input_dtype=int32, eeb08e9e…).
# additive eba6ed1c… is the #33 cold-compile probe variant (27 entrypoints).
# BGE_BUNDLE also lets the same kit measure a future Q-B (Bidi tiled, ANE)
# asset without mixing run directories.
ASSET="${BGE_BUNDLE:-$ROOT/research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16}"
TOKENIZER="$ROOT/downloads/bge-m3/model"
TABLE="${BGE_TABLE:-$ASSET/word_embeddings_fp16.bin}"
CHECK_PY="$ROOT/research-evidence/bge-m3-2026-11-11/asset-build/check_full_asset.py"
VENV_PY="$DEPLOY/venv/bin/python"
EXT_CACHE="$HOME/Library/Caches/coreai-cache"
EXT_TMP=/Volumes/ExternalCoreLibrary/CoreAI/tmp

RUN_ID=$(date +%Y%m%d-%H%M%S)
OUT="$SCRIPT_DIR/run-$RUN_ID"
RUNLOG="$OUT/run.log"

DO_PM=1
FORCE=0
PREFLIGHT_ONLY=0
SKIP_A0=0
for arg in "$@"; do
  case "$arg" in
    --no-powermetrics) DO_PM=0 ;;
    --force) FORCE=1 ;;
    --preflight-only) PREFLIGHT_ONLY=1 ;;
    --skip-a0) SKIP_A0=1 ;;
    -h|--help)
      sed -n '2,31p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $arg" >&2
      exit 64
      ;;
  esac
done

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$RUNLOG"; }
die() { log "ABORT: $*"; log "logs preserved in $OUT"; exit 2; }

page_size() { sysctl -n hw.pagesize 2>/dev/null || echo 16384; }
vm_pages() { vm_stat | awk -v key="$1" -v col="$2" 'index($0,key){v=$col; gsub(/\./,"",v); print v; exit}'; }
swap_free_mb() { sysctl -n vm.swapusage | sed -E 's/.*free = ([0-9.]+)M.*/\1/'; }
free_mb() {
  local psize free inactive
  psize=$(page_size)
  free=$(vm_pages 'Pages free' 3)
  inactive=$(vm_pages 'Pages inactive' 3)
  echo $(( ( ${free:-0} + ${inactive:-0} ) * psize / 1048576 ))
}

# ---------------------------------------------------------------- preflight
mkdir -p "$OUT/texts" "$OUT/logs" "$OUT/a0_layer00"
: > "$RUNLOG"
log "BGE-M3 perf kit #27; output $OUT"
log "expected: 10-30 min total (cold CLI loader and inference dominate), peak RSS ~2-3 GB per model process"
log "sudo is requested once for powermetrics; password is not stored by this script"

if pgrep -f "Claude Code Haha.app" >/dev/null 2>&1; then
  if [ "$FORCE" -eq 0 ]; then
    echo "Claude Code Haha is still running. Quit it completely and rerun in a bare Terminal." | tee -a "$RUNLOG"
    echo "(Use --force only if you intentionally accept the freeze risk.)" | tee -a "$RUNLOG"
    exit 3
  fi
  log "WARNING: Claude Code Haha is running; --force given"
fi

if pgrep -f "coreai embed" >/dev/null 2>&1; then
  die "another 'coreai embed' process is already running; stop it first"
fi

[ -f "$ASSET/metadata.json" ] || die "bundle metadata missing: $ASSET/metadata.json"
[ -f "$TABLE" ] || die "word table missing: $TABLE"
[ -f "$TOKENIZER/tokenizer.json" ] && [ -f "$TOKENIZER/tokenizer_config.json" ] \
  || die "tokenizer files missing under $TOKENIZER"
[ -f "$CHECK_PY" ] || die "check_full_asset.py missing: $CHECK_PY"
[ -x "$VENV_PY" ] || die "deployment venv python missing: $VENV_PY"

BINARY=""
for candidate in \
  "$DEPLOY/swift-cli/.build/out/out/Products/Release/coreai" \
  "$DEPLOY/swift-cli/.build/out/Products/Release/coreai" \
  "$DEPLOY/swift-cli/.build/release/coreai"
do
  if [ -x "$candidate" ]; then BINARY="$candidate"; break; fi
done
[ -n "$BINARY" ] || die "no coreai Release binary found"
"$BINARY" --help 2>&1 | grep -q -- "--bundle" \
  || die "Release binary lacks --bundle; rebuild the coreai product"
strings "$BINARY" | grep -q "retrieval-chunks" \
  || die "Release binary predates BGE embed code (no 'retrieval-chunks' literal)"
strings "$BINARY" | grep -q "query_tile" \
  || die "Release binary lacks Q-B query_tile support (need runtime-cli 2026-11-12 00:25:44+ Release)"
strings "$BINARY" | grep -q "external mask asset" \
  || die "Release binary lacks mask-role support (need runtime-cli 2026-11-12 00:25:44+ Release)"
BIN_MTIME=$(stat -f %m "$BINARY")
GATE_MTIME=$(date -j -f "%Y-%m-%d %H:%M:%S" "2026-11-12 00:25:44" +%s 2>/dev/null || echo 0)
if [ "${BIN_MTIME:-0}" -lt "${GATE_MTIME:-0}" ]; then
  die "Release binary is older than 2026-11-12 00:25:44; rebuild with mask-role support"
fi

/usr/bin/python3 - "$ASSET" "$TABLE" <<'PY' || die "bundle/tokenizer contract preflight failed"
import json, os, sys
asset, table = sys.argv[1], sys.argv[2]
m = json.load(open(os.path.join(asset, "metadata.json")))
assert m.get("kind") == "embedding", "kind != embedding"
c = m["contract"]
mode = c["attention_query_mode"]
assert mode in ("full_8192", "query_tile"), mode  # final ruling A: Q-B contract uses query_tile
assert c["execution_contract"] == "single_call_full_context"
assert int(c["context_length"]) == 8192 and int(c["runtime_query_len"]) == 8192
if mode == "query_tile":
    assert int(c.get("query_tile_size", 0)) == 256, c.get("query_tile_size")
    assert c.get("query_tile_scope") == "in_graph", c.get("query_tile_scope")
    if "query_tiling" in c:
        assert int(c["query_tiling"]) == 32, c["query_tiling"]
assets = m["assets"]
roles = assets.get("roles")
if roles is not None:
    # Split bundle: must contain embed/layers/cls; mask is optional (#42 4-role).
    required = {"embed", "layers", "cls"}
    assert required <= set(roles.keys()), roles
    assert set(roles.keys()) <= required | {"mask"}, set(roles.keys()) - (required | {"mask"})
    for key in sorted(roles.keys()):
        target = roles[key]
        assert target != "host", "roles.%s='host' is not supported; use an .aimodel path" % key
        path = os.path.join(asset, target)
        assert os.path.exists(path), path
    layout = "split:" + ",".join("%s=%s" % (k, roles[k]) for k in sorted(roles.keys()))
else:
    main = os.path.join(asset, assets["main"])
    assert os.path.isdir(main), main
    layout = "single:" + os.path.basename(main)
w = m["weights"]["embedding_table"]
expected_bytes = int(c["vocab_size"]) * int(c["hidden_size"]) * 2
assert w["dtype"] == "float16" and int(w["bytes"]) == expected_bytes
assert int(w["bytes"]) == 512004096
if "shape" in w:
    assert [int(v) for v in w["shape"]] == [int(c["vocab_size"]), 1, int(c["hidden_size"])], w["shape"]
assert os.path.getsize(table) == expected_bytes
candidates = []
if w.get("file"):
    candidates.append(os.path.join(asset, w["file"]))
if assets.get("embedding_table"):
    candidates.append(os.path.join(asset, assets["embedding_table"]))
for name in ("word_embeddings_fp16.bin", "embedding_table.f16", "word_embedding.f16", "embedding_table.bin"):
    candidates.append(os.path.join(asset, name))
effective_table = next((p for p in candidates if os.path.isfile(p)), None)
assert effective_table is not None, "no embedding table candidate exists"
assert os.path.getsize(effective_table) == expected_bytes, effective_table
assert m["weights"].get("usable_asset") is True
print("bundle preflight OK: name=%s S=%d layers=%d layout=%s table=%s" % (
      m.get("name"), c["context_length"], c["layers"], layout, os.path.basename(effective_table)))
PY

CACHE_REAL=$(cd "$EXT_CACHE" 2>/dev/null && pwd -P)
IS_SPLIT=$(/usr/bin/python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(1 if "roles" in m["assets"] else 0)' "$ASSET/metadata.json") \
  || die "cannot determine split/single bundle layout"
ASSET_SHAS=$(/usr/bin/python3 - "$ASSET" <<'PY'
import glob, hashlib, json, os, sys
asset = sys.argv[1]
shas = []
mp = os.path.join(asset, "bundle_manifest.json")
if os.path.isfile(mp):
    m = json.load(open(mp))
    shas = [f["sha256"] for f in m.get("files", []) if f.get("path", "").endswith("main.mlirb")]
if not shas:
    for path in sorted(glob.glob(os.path.join(asset, "**", "main.mlirb"), recursive=True)):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        shas.append(digest.hexdigest())
print(" ".join(dict.fromkeys(shas)))
PY
) || die "cannot determine main.mlirb SHA(s)"
[ -n "$ASSET_SHAS" ] || die "no main.mlirb SHA found for bundle"
BUNDLE_META=$(/usr/bin/python3 - "$ASSET" <<'PY'
import json, os, sys
asset = sys.argv[1]
m = json.load(open(os.path.join(asset, "metadata.json")))
c = m["contract"]
impl_name = c.get("attention_impl") \
    or ("blocked_mpsgraph" if c.get("attention_query_mode") == "full_8192" else "unknown")
roles = m["assets"].get("roles")
roles_txt = "single" if roles is None else \
    "{" + ",".join("%s=%s" % (k, roles[k]) for k in sorted(roles.keys())) + "}"
role_assets = m.get("role_assets")
role_assets_txt = "-"
if isinstance(role_assets, dict):
    role_assets_txt = ",".join(
        "%s:%s" % (k, v.get("function_count", "?")) if isinstance(v, dict) else k
        for k, v in role_assets.items()
    )
print("attention_impl=%s attention_query_mode=%s query_tile_size=%s "
      "query_tile_scope=%s query_tiling=%s mask_layout=%s mask_input_dtype=%s roles=%s "
      "role_assets=%s" % (
          impl_name, c.get("attention_query_mode"), c.get("query_tile_size", "-"),
          c.get("query_tile_scope", "-"), c.get("query_tiling", "-"),
          c.get("mask_layout", "-"), c.get("mask_input_dtype", "-"), roles_txt,
          role_assets_txt))
PY
) || die "cannot read contract summary from bundle metadata"

INTERNAL_AVAIL_GB=$(df -g "$ROOT" | awk 'NR==2{print $4}')
EXT_AVAIL_GB=$(df -g "$EXT_CACHE" | awk 'NR==2{print $4}')
FREE_MB=$(free_mb)
SWAP_FREE_MB=$(swap_free_mb)

{
  echo "date: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "host: $(uname -a)"
  echo "os: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "xcode: $(xcodebuild -version 2>/dev/null | tr '\n' ' ')"
  echo "hw.memsize: $(sysctl -n hw.memsize)"
  echo "binary: $BINARY"
  echo "binary_mtime: $(stat -f '%Sm' -t '%Y-%m-%d %H:%M:%S' "$BINARY")"
  echo "binary_bytes: $(stat -f '%z' "$BINARY")"
  echo "binary_sha256: $(shasum -a 256 "$BINARY" | awk '{print $1}')"
  echo "binary_query_tile_strings: $(strings "$BINARY" | grep -c 'query_tile' || true)"
  echo "bundle: $ASSET"
  echo "bundle_layout: split=$IS_SPLIT"
  echo "bundle_main_sha256: $ASSET_SHAS"
  echo "bundle_contract: $BUNDLE_META"
  echo "bundle_metadata_sha256: $(shasum -a 256 "$ASSET/metadata.json" | awk '{print $1}')"
  if [ -f "$ASSET/bundle_manifest.json" ]; then
    echo "bundle_manifest_sha256: $(shasum -a 256 "$ASSET/bundle_manifest.json" | awk '{print $1}')"
  else
    echo "bundle_manifest: <absent>"
  fi
  echo "table: $TABLE"
  echo "table_bytes: $(stat -L -f '%z' "$TABLE")"
  echo "table_sha256: $(shasum -a 256 "$TABLE" | awk '{print $1}')"
  echo "tokenizer: $TOKENIZER"
  echo "internal_avail_gb: $INTERNAL_AVAIL_GB"
  echo "external_avail_gb: $EXT_AVAIL_GB"
  echo "free_plus_inactive_mb: $FREE_MB"
  echo "swap_free_mb: $SWAP_FREE_MB"
  echo "page_size: $(page_size)"
} > "$OUT/environment.txt"
cat "$OUT/environment.txt" | tee -a "$RUNLOG"

if [ "$FORCE" -eq 0 ]; then
  [ "${INTERNAL_AVAIL_GB:-0}" -ge 3 ] || die "internal disk < 3 GiB free"
  [ "${EXT_AVAIL_GB:-0}" -ge 20 ] || die "external cache disk < 20 GiB free"
  if [ "${FREE_MB:-0}" -lt 400 ] && [ "${SWAP_FREE_MB:-0}" -lt 400 ]; then
    die "memory pressure too high (free+inactive ${FREE_MB} MB, swap free ${SWAP_FREE_MB} MB); close apps or use --force"
  fi
fi

if [ -d "$EXT_TMP" ] && [ -w "$EXT_TMP" ]; then
  export TMPDIR="$EXT_TMP" TMP="$EXT_TMP" TEMP="$EXT_TMP"
else
  mkdir -p "$SCRIPT_DIR/tmp"
  export TMPDIR="$SCRIPT_DIR/tmp" TMP="$SCRIPT_DIR/tmp" TEMP="$SCRIPT_DIR/tmp"
  log "WARNING: external TMPDIR unavailable; using $SCRIPT_DIR/tmp"
fi

if [ "$PREFLIGHT_ONLY" -eq 1 ]; then
  log "preflight-only complete; no model was loaded"
  exit 0
fi

if [ "$DO_PM" -eq 1 ]; then
  if sudo -v; then
    log "sudo timestamp acquired (password is not stored by this script)"
  else
    DO_PM=0
    log "WARNING: sudo unavailable; powermetrics disabled (ANE evidence will be incomplete)"
  fi
fi

# ---------------------------------------------------------------- monitoring
# Args: <wrap pid> <csv>; samples system pressure and the coreai child RSS.
monitor() {
  local wrap="$1" csv="$2" psize free inactive comp swapf child rss stall=0
  psize=$(page_size)
  echo "timestamp,free_mb,inactive_mb,compressor_mb,swap_free_mb,coreai_rss_mb" > "$csv"
  while kill -0 "$wrap" 2>/dev/null; do
    free=$(vm_pages 'Pages free' 3)
    inactive=$(vm_pages 'Pages inactive' 3)
    comp=$(vm_pages 'Pages occupied by compressor' 5)
    swapf=$(swap_free_mb)
    child=$(pgrep -P "$wrap" 2>/dev/null | head -1)
    rss=0
    if [ -n "$child" ]; then
      rss=$(ps -o rss= -p "$child" 2>/dev/null | tr -d ' ')
      [ -n "$rss" ] || rss=0
    fi
    echo "$(date '+%H:%M:%S'),$(( ${free:-0} * psize / 1048576 )),$(( ${inactive:-0} * psize / 1048576 )),$(( ${comp:-0} * psize / 1048576 )),${swapf:-0},$(( rss / 1024 ))" >> "$csv"
    if [ "$(( ${free:-0} * psize / 1048576 ))" -lt 64 ]; then
      stall=$((stall + 1))
    else
      stall=0
    fi
    if [ "$stall" -ge 5 ] && [ -n "$child" ]; then
      echo "WATCHDOG $(date '+%H:%M:%S'): free<64MB for 5 samples, TERM coreai pid $child" >> "$RUNLOG"
      kill -TERM "$child" 2>/dev/null
      stall=0
    fi
    sleep 1
  done
}

# Read-only inspection of the Core AI cache for this asset's main.mlirb SHA.
# asset-build observed, for the Python namespace, only MPSGraph packages and no
# ANE delegate; the Swift CLI uses a separate host namespace, so re-check after
# the first CLI load. This records compile-artifact presence, not region residency.
cache_scan() {
  local tag="$1" out="$OUT/cache_${tag}.txt" hits h size sha
  {
    echo "cache_link: $(readlink "$EXT_CACHE" 2>/dev/null)"
    echo "cache_real: $CACHE_REAL"
    echo "asset_shas: $ASSET_SHAS"
    echo "scan_tag: $tag"
    if [ -n "${CACHE_REAL:-}" ] && [ -d "$CACHE_REAL" ]; then
      hits=""
      for sha in $ASSET_SHAS; do
        hits="$hits$(find -L "$CACHE_REAL" -maxdepth 4 -type d -name "${sha:0:8}*" 2>/dev/null)"$'\n'
      done
      hits=$(printf '%s' "$hits" | sed '/^$/d' | sort -u)
      echo "hits:"
      echo "${hits:-<none>}"
      while IFS= read -r h; do
        [ -n "$h" ] || continue
        size=$(du -sh "$h" 2>/dev/null | awk '{print $1}')
        echo "--- $h ($size)"
        find "$h" -maxdepth 5 \( -iname '*ane*' -o -iname '*mpsgraph*' -o -iname '*.aimodelx' \) -print 2>/dev/null
        # Correct delegate check (ane-compiler #33): parse the MPSGraph package
        # manifest instead of looking for a folder literally named ANE.
        plists=$(find "$h" -maxdepth 8 -type f -name manifest.plist -path '*main-this-delegates*' 2>/dev/null)
        while IFS= read -r pl; do
          [ -n "$pl" ] || continue
          echo "delegate_manifest: $pl"
          /usr/bin/plutil -p "$pl" 2>/dev/null \
            | grep -E 'ANERegionsHash|fullyPlacedOnANE|noGPUActivity|ANE_region|calleeName' \
            | head -20 | sed 's/^/  /'
          ane_second=$(/usr/bin/plutil -p "$pl" 2>/dev/null \
            | grep -A1 'ANERegionsHash' | tail -1 \
            | sed -E 's/.*_([0-9A-Fa-f]+)".*/\1/')
          if [ -n "$ane_second" ] \
             && [ "$ane_second" != "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855" ] \
             && /usr/bin/plutil -p "$pl" 2>/dev/null | grep -qE 'fullyPlacedOnANE|noGPUActivity|ANE_region|calleeName'; then
            echo "  delegate_verdict: ane_fields_present (candidate; confirm runtime)"
          else
            echo "  delegate_verdict: mpsgraph_only (no non-empty ANE regions/fields)"
          fi
        done <<< "$plists"
      done <<< "$hits"
    else
      echo "cache_real_unavailable"
    fi
  } > "$out"
  log "cache scan[$tag] -> $out"
  grep -E 'hits:|---|ane|mpsgraph|aimodelx|delegate_verdict|delegate_manifest' "$out" 2>/dev/null \
    | tail -n 16 | sed 's/^/    /' | tee -a "$RUNLOG"
}

# Count compiler warnings from both unified logs and CLI stderr.
warning_counts() {
  local tag="$1" out="$OUT/warning_counts_${tag}.txt" src f32 topo failed
  {
    echo "source,F32_I_Os,topological_sort,ANECCompile_FAILED"
    for src in "$OUT"/logs/ane_compile_a0.log "$OUT"/logs/ane_compile_check.log \
               "$OUT"/logs/infer_first.log "$OUT"/logs/infer_runtime.log \
               "$OUT"/phase_check.stderr "$OUT"/phase_short_1.stderr; do
      [ -f "$src" ] || continue
      f32=$(grep -c 'F32 I/Os not supported' "$src" 2>/dev/null || true)
      topo=$(grep -c "Couldn't do topological sort" "$src" 2>/dev/null || true)
      failed=$(grep -c 'ANECCompile() FAILED' "$src" 2>/dev/null || true)
      echo "$(basename "$src"),$f32,$topo,$failed"
    done
  } > "$out"
  log "warning counts[$tag] -> $out"
  cat "$out" | sed 's/^/    /' | tee -a "$RUNLOG"
}

run_measured() {
  local name="$1"; shift
  local wrap mon rc display="$*"
  [ "${#display}" -gt 300 ] && display="${display:0:300}…"
  log "START $name :: $display"
  /usr/bin/time -l "$@" > "$OUT/$name.stdout" 2> "$OUT/$name.stderr" &
  wrap=$!
  monitor "$wrap" "$OUT/monitor_$name.csv" &
  mon=$!
  wait "$wrap"; rc=$?
  kill "$mon" 2>/dev/null; wait "$mon" 2>/dev/null
  if [ "$rc" -ne 0 ]; then
    log "END $name rc=$rc (non-zero; phase handler decides)"
  else
    log "END $name rc=0"
  fi
  grep -E 'tokens=|chunks=|特化完成|load=|maximum resident' "$OUT/$name.stderr" 2>/dev/null \
    | tail -n 4 | sed 's/^/    /' | tee -a "$RUNLOG"
  case "$name" in
    phase_a0_*) ;;
    *)
      if ! grep -q 'padded=8192' "$OUT/$name.stderr" 2>/dev/null \
         && ! grep -q 'chunks=' "$OUT/$name.stderr" 2>/dev/null \
         && ! grep -q '特化完成' "$OUT/$name.stderr" 2>/dev/null; then
        log "WARNING: $name produced no recognised padded/chunks/check marker"
      fi
      ;;
  esac
  return "$rc"
}

# ---------------------------------------------------------------- powermetrics
PM_TAG=""
start_pm() {
  local tag="$1" interval="$2" count="$3" file
  if [ "$DO_PM" -eq 1 ] && ! sudo -v; then
    log "WARNING: sudo timestamp refresh failed; powermetrics[$tag] skipped"
    return
  fi
  file="$OUT/powermetrics_${tag}_${RUN_ID}.txt"
  PM_TAG="$file"
  sudo -n /usr/bin/powermetrics -i "$interval" -n "$count" \
    --samplers ane_power,gpu_power,cpu_power \
    -o "$file" >/dev/null 2>"$OUT/powermetrics_${tag}.err" &
  PM_PID=$!
  sleep 1
  if kill -0 "$PM_PID" 2>/dev/null; then
    log "powermetrics[$tag] started pid=$PM_PID file=$file"
  else
    log "WARNING: powermetrics[$tag] failed to start; see powermetrics_${tag}.err"
    PM_TAG=""
  fi
}
stop_pm() {
  local tag="$1"
  if [ -n "${PM_TAG:-}" ]; then
    if sudo -n pkill -f "powermetrics.*${PM_TAG}" 2>/dev/null; then
      log "powermetrics[$tag] stopped"
    else
      log "WARNING: powermetrics[$tag] stop failed; it will end at its -n count"
    fi
    PM_TAG=""
  fi
}

# ---------------------------------------------------------------- A0: layer_00 load-only (#32)
cache_scan before_a0
if [ "$SKIP_A0" -eq 0 ] && [ "$IS_SPLIT" -eq 0 ]; then
  /usr/bin/log stream --style compact --predicate 'process == "ANECompilerService" OR eventMessage CONTAINS[c] "ANECCompile" OR eventMessage CONTAINS "F32 I/Os"' > "$OUT/logs/ane_compile_a0.log" 2>&1 &
  A0_LOG_PID=$!
  run_measured phase_a0_layer00 env USE_OS_COREAI=1 PYTHONPATH="$ROOT/coreai-models/python/src" \
    "$VENV_PY" "$CHECK_PY" --bundle-dir "$ASSET" --preferred ane \
    --functions layer_00 --json-out "$OUT/a0_layer00/report.json" \
    --expect-layers 24 --expect-context 8192
  A0_RC=$?
  sleep 1
  kill "$A0_LOG_PID" 2>/dev/null
  # rc may be 1 only because manifest_ok sees logs appended after #19 hashed them;
  # success is decided by the recorded layer_00 load_ok.
  /usr/bin/python3 - "$OUT/a0_layer00/report.json" <<'PY' || die "A0 layer_00 load-only failed"
import json, sys
r = json.load(open(sys.argv[1]))
f = r["specialization"]["functions"]["layer_00"]
assert f["load_ok"], f
print("A0 layer_00 load_ok=%s load_s=%s total_s=%s rss=%s->%s MB manifest_ok=%s" % (
      f["load_ok"], f.get("load_s"), r["specialization"].get("total_s"),
      r.get("rss_mb_before"), r.get("rss_mb_after"),
      r.get("checks", {}).get("manifest_ok")))
PY
  log "A0 complete (python rc=$A0_RC)"
else
  if [ "$IS_SPLIT" -eq 1 ]; then
    log "A0 skipped: split bundle (check_full_asset.py expects exactly one .aimodel)"
  else
    log "A0 skipped by --skip-a0"
  fi
fi

# ---------------------------------------------------------------- A: full 26-function check
# 600 x 500 ms = 5 min ceiling; stopped as soon as --check returns. Covers a
# cold ~218 s specialization plus the late ANECCompile message without leaving
# a long-lived root sampler if the sudo timestamp expires.
start_pm check 500 120
/usr/bin/log stream --style compact --predicate 'process == "ANECompilerService" OR eventMessage CONTAINS[c] "ANECCompile" OR eventMessage CONTAINS "F32 I/Os"' > "$OUT/logs/ane_compile_check.log" 2>&1 &
LOG_PID=$!
run_measured phase_check "$BINARY" embed --bundle "$ASSET" --check
CHECK_RC=$?
sleep 2
kill "$LOG_PID" 2>/dev/null
stop_pm check
if [ "$CHECK_RC" -ne 0 ]; then
  die "phase_check failed (rc=$CHECK_RC); not starting inference"
fi
CHECK_LOAD=$(sed -n 's/.*特化完成 \([0-9.]*\)s.*/\1/p' "$OUT/phase_check.stderr" | tail -1)
log "phase_check load/specialization: ${CHECK_LOAD:-unknown}s"
if [ -n "${CHECK_LOAD:-}" ] && awk -v v="$CHECK_LOAD" 'BEGIN{exit !(v>300)}'; then
  die "load took ${CHECK_LOAD}s (>300s); stop to avoid a long heavy run"
fi
cache_scan after_check
warning_counts after_check
log "CLI load ${CHECK_LOAD:-unknown}s: cache before/after diff decides cold vs warm; do not reuse #19's 217.8 s (Python namespace) as CLI cold start"

# ---------------------------------------------------------------- texts
SHORT_TEXT="Core AI BGE-M3 ANE 性能基线测试。"
Q256_ONE="Core AI BGE-M3 retrieval chunk 256 baseline，用于单块首热延迟。"
for i in $(seq 1 30); do
  printf 'Core AI 是一个本地推理项目，本段仅用于 q256 应用层分块性能测量，不包含敏感信息。'
done > "$OUT/texts/q256_multi.txt"
for i in $(seq 1 350); do
  printf 'Core AI 是一个本地推理项目，本行仅用于 8192 上下文性能测量，不包含任何敏感信息。'
done > "$OUT/texts/text8192.txt"
Q256_MULTI=$(cat "$OUT/texts/q256_multi.txt")
TEXT8192=$(cat "$OUT/texts/text8192.txt")

# ---------------------------------------------------------------- B: short x3
# B-1 is the first real inference: the CLI loads embed/cls/layer_00..23 here,
# so cold specialization cost lands in infer= (load= only covers model init).
/usr/bin/log stream --style compact --predicate 'process == "coreai" AND (messageType == error OR messageType == fault OR eventMessage CONTAINS[c] "ANE" OR eventMessage CONTAINS[c] "MPSGraph")' > "$OUT/logs/infer_first.log" 2>&1 &
FIRST_LOG_PID=$!
start_pm first_infer 200 300
sleep 3
run_measured phase_short_1 "$BINARY" embed --bundle "$ASSET" \
  --table "$TABLE" --tokenizer "$TOKENIZER" "$SHORT_TEXT"
FIRST_RC=$?
sleep 5
stop_pm first_infer
kill "$FIRST_LOG_PID" 2>/dev/null
[ "$FIRST_RC" -eq 0 ] || die "phase_short_1 failed"
cache_scan after_first_infer
warning_counts after_first_infer
for i in 2 3; do
  run_measured "phase_short_$i" "$BINARY" embed --bundle "$ASSET" \
    --table "$TABLE" --tokenizer "$TOKENIZER" "$SHORT_TEXT" || die "phase_short_$i failed"
done

# ---------------------------------------------------------------- C: q256 app-level chunks
run_measured phase_q256_single "$BINARY" embed --bundle "$ASSET" \
  --table "$TABLE" --tokenizer "$TOKENIZER" \
  --retrieval-chunks 256 "$Q256_ONE" || die "phase_q256_single failed"
run_measured phase_q256_multi "$BINARY" embed --bundle "$ASSET" \
  --table "$TABLE" --tokenizer "$TOKENIZER" \
  --retrieval-chunks 256 "$Q256_MULTI" || die "phase_q256_multi failed"

# ---------------------------------------------------------------- D: 8192 x3
start_pm infer 200 300
sleep 3
run_measured phase_8192_1 "$BINARY" embed --bundle "$ASSET" \
  --table "$TABLE" --tokenizer "$TOKENIZER" "$TEXT8192"
RC8192=$?
sleep 5
stop_pm infer
[ "$RC8192" -eq 0 ] || die "phase_8192_1 failed"
for i in 2 3; do
  run_measured "phase_8192_$i" "$BINARY" embed --bundle "$ASSET" \
    --table "$TABLE" --tokenizer "$TOKENIZER" "$TEXT8192" || die "phase_8192_$i failed"
done

# ---------------------------------------------------------------- summary
cache_scan after_infer
warning_counts final
{
  echo "finished: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  sysctl -n vm.swapusage
  vm_stat | grep -E 'Pages free|Pages inactive|Pages occupied by compressor'
  echo "coreai_embed_processes:"
  pgrep -fl 'coreai embed' 2>/dev/null || true
  echo "powermetrics_processes:"
  pgrep -fl powermetrics 2>/dev/null || true
} > "$OUT/post_state.txt"
cat "$OUT/post_state.txt" | sed 's/^/    /' | tee -a "$RUNLOG"
grep -h -E 'tokens=|chunks=|特化完成' "$OUT"/phase_*.stderr > "$OUT/stats_lines.txt" 2>/dev/null
log "measurement complete"
log "output: $OUT"
log "confirm the model process has exited before starting parity (#25/#26): pgrep -f 'coreai embed'"
log "next: send this run directory to perf for parsing; do not delete it"
