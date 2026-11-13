#!/bin/bash
# Debug probe for Qwen3-0.6B ctx32768 + FP16 embedding.
#
# Run this from a clean Terminal after closing memory-heavy apps (including
# Claude Code). It starts llm-server with --verbose, records RSS/swap/disk,
# waits for /ready, sends one minimal request, and stops by default.
#
# Examples:
#   ./ctx32768_debug_probe.sh
#   ./ctx32768_debug_probe.sh --clear-cache
#   ./ctx32768_debug_probe.sh --keep-server --timeout 3600
#   ./ctx32768_debug_probe.sh --dry-run

set -uo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BINARY="$ROOT/cache/swift-build/out/Products/Release/llm-server"
MODEL="${COREAI_MODEL_BUNDLE:-$ROOT/models/qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01}"
PORT=8766
MODEL_NAME="${COREAI_MODEL_NAME:-qwen3-0.6b-ctx32768}"

TIMEOUT=1800
PROGRESS_WINDOW=600
MAX_RSS_MB=15000
MIN_SWAP_FREE_MB=100
MIN_DISK_MB=512
CLEAR_CACHE=0
KEEP_SERVER=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Debug probe for Qwen3-0.6B ctx32768 + FP16 embedding.

Run from a clean Terminal after closing memory-heavy apps.
Starts llm-server with --verbose, records RSS/swap/disk, waits for /ready,
sends one minimal request, and stops by default.

Progress display:
  阶段进度 = server.log 中的里程碑（Probe -> Prepared -> 图结构 -> ... -> ready），
             不是 Core AI 内部真实编译百分比。
  等待进度 = 已等待时间 / --progress-window（默认 600s），
             只表示展示窗口，不是加载完成度；--timeout 仍是硬停止时间。

Core AI 缓存已通过 symlink 指向外置盘；运行前确认外置盘仍挂载。
脚本把 TMPDIR/TMP/TEMP 指向 /Volumes/ExternalCoreLibrary/CoreAI/tmp，
用于接住 MPSGraph/LLVM 的 scratchPad；会显示
internal（内部盘）、cache_ext（外置缓存盘）和 tmp_ext（外置临时盘）。

阶段条在 40% 长期不动时，表示 server.log 只到“探测图结构”，
后面的 ANE 编译没有新的里程碑日志；脚本会用“阶段停留/日志增量/CPU”
显示它仍在工作，而不是伪造百分比。


Options:
  --clear-cache           pass --clear-coreai-cache (fresh specialization)
  --keep-server           leave the server running after a successful request
  --timeout SECONDS       hard stop, default 1800
  --progress-window SEC   wait-bar display window, default 600 (not completion)
  --max-rss-mb MB         stop if llm-server RSS exceeds this, default 15000
  --min-swap-free-mb MB   stop if free swap falls below this, default 100
  --min-disk-mb MB        stop if data volume free falls below this, default 512
  --dry-run               print config and preflight only
  -h, --help              show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --clear-cache) CLEAR_CACHE=1 ;;
        --keep-server) KEEP_SERVER=1 ;;
        --timeout) TIMEOUT="${2:?missing value}"; shift ;;
        --progress-window) PROGRESS_WINDOW="${2:?missing value}"; shift ;;
        --max-rss-mb) MAX_RSS_MB="${2:?missing value}"; shift ;;
        --min-swap-free-mb) MIN_SWAP_FREE_MB="${2:?missing value}"; shift ;;
        --min-disk-mb) MIN_DISK_MB="${2:?missing value}"; shift ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

[ "$TIMEOUT" -lt 1 ] && TIMEOUT=1

ORIG_TMPDIR="${TMPDIR:-}"
TMP_ROOT="/Volumes/ExternalCoreLibrary/CoreAI/tmp"
if [ ! -d "$TMP_ROOT" ]; then
    echo "STOP: external TMPDIR is not mounted: $TMP_ROOT" >&2
    exit 1
fi
export TMPDIR="$TMP_ROOT/"
export TMP="$TMP_ROOT"
export TEMP="$TMP_ROOT"

CACHE_DIR="$HOME/Library/Caches/coreai-cache"
CACHE_TARGET=""
if [ -L "$CACHE_DIR" ]; then
    CACHE_TARGET=$(readlink "$CACHE_DIR")
    if [ ! -d "$CACHE_TARGET" ]; then
        echo "STOP: coreai-cache symlink target is missing: $CACHE_TARGET" >&2
        exit 1
    fi
fi

if [ ! -x "$BINARY" ]; then
    echo "STOP: llm-server not executable: $BINARY" >&2
    exit 1
fi
if [ ! -f "$MODEL/metadata.json" ]; then
    echo "STOP: model bundle missing: $MODEL" >&2
    exit 1
fi
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "STOP: port $PORT is already in use" >&2
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2
    exit 1
fi

RUN_DIR="$ROOT/logs/ctx32768-debug-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
SERVER_LOG="$RUN_DIR/server.log"
MONITOR_LOG="$RUN_DIR/monitor.log"
PREFLIGHT="$RUN_DIR/preflight.txt"
RESPONSE="$RUN_DIR/response.json"
SUMMARY="$RUN_DIR/summary.txt"

log() {
    printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$MONITOR_LOG"
}

bar() {
    local pct="${1:-0}" width="${2:-24}" filled i out=""
    [ "$pct" -lt 0 ] && pct=0
    [ "$pct" -gt 100 ] && pct=100
    filled=$((pct * width / 100))
    for ((i = 0; i < width; i++)); do
        if [ "$i" -lt "$filled" ]; then
            out+="#"
        else
            out+="-"
        fi
    done
    printf '[%s] %3d%%' "$out" "$pct"
}

stage_progress() {
    local log="$SERVER_LOG" pct=0 label="等待启动" funcs=""
    funcs=$(grep -m1 -oE 'Probe \(summary\): [0-9]+ functions' "$log" 2>/dev/null | grep -oE '[0-9]+' | head -1)
    if grep -q 'listening on' "$log" 2>/dev/null; then
        pct=100
        label="服务监听/就绪"
    elif grep -q 'Model loaded' "$log" 2>/dev/null; then
        pct=90
        label="模型已加载"
    elif grep -q 'Engine initialized' "$log" 2>/dev/null; then
        pct=80
        label="引擎初始化完成"
    elif grep -q 'Parsed .*decoder functions' "$log" 2>/dev/null; then
        pct=70
        label="解析 decoder 函数"
    elif grep -q 'Static state' "$log" 2>/dev/null; then
        pct=60
        label="分配 KV state"
    elif grep -q 'Loaded .*graphs' "$log" 2>/dev/null; then
        pct=50
        label="加载图"
    elif grep -q 'Probed structure' "$log" 2>/dev/null; then
        pct=40
        label="探测图结构完成，等待 ANE 编译"
    elif grep -q 'PreparedModelAsset' "$log" 2>/dev/null; then
        pct=25
        label="准备模型资产"
    elif grep -q 'Probe (summary)' "$log" 2>/dev/null; then
        pct=15
        label="探测函数"
    elif grep -q 'Creating engine' "$log" 2>/dev/null; then
        pct=8
        label="创建引擎"
    fi
    if [ -n "$funcs" ]; then
        label="$label (${funcs} funcs)"
    fi
    printf '%s|%s' "$pct" "$label"
}

mem_snapshot() {
    local tag="$1"
    {
        echo "===== $tag $(date '+%Y-%m-%d %H:%M:%S') ====="
        sysctl vm.swapusage
        vm_stat | head -10
        df -h /System/Volumes/Data
        echo "--- top RSS ---"
        ps -axo pid,rss,comm | sort -k2 -nr | head -10
    } >> "$MONITOR_LOG"
}

{
    echo "date: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "model: $MODEL"
    echo "binary: $BINARY"
    echo "port: $PORT"
    echo "clear_cache: $CLEAR_CACHE"
    echo "timeout: $TIMEOUT"
    echo "progress_window: $PROGRESS_WINDOW"
    echo "orig_tmpdir: ${ORIG_TMPDIR:-<unset>}"
    echo "tmpdir: $TMPDIR"
    echo "thresholds: max_rss_mb=$MAX_RSS_MB min_swap_free_mb=$MIN_SWAP_FREE_MB min_disk_mb=$MIN_DISK_MB"
    echo "--- os ---"
    sw_vers
    uname -a
    echo "--- hardware ---"
    sysctl -n hw.memsize hw.model hw.ncpu
    echo "--- memory ---"
    sysctl vm.swapusage
    vm_stat | head -12
    echo "--- disk ---"
    df -h /System/Volumes/Data
    echo "--- coreai cache ---"
    ls -ld "$CACHE_DIR" 2>&1 || true
    echo "cache_target: ${CACHE_TARGET:-<not a symlink>}"
    du -shL "$CACHE_DIR" 2>/dev/null || true
    if [ -n "$CACHE_TARGET" ]; then
        df -h "$CACHE_TARGET" 2>&1 || true
    fi
    echo "--- temp dirs ---"
    echo "orig_tmpdir: ${ORIG_TMPDIR:-<unset>}"
    echo "tmpdir: $TMPDIR"
    df -h "$TMPDIR" 2>&1 || true
    echo "--- model bundle ---"
    du -sh "$MODEL"
    ls -lh "$MODEL"
    cat "$MODEL/metadata.json"
    echo "--- env ---"
    env | grep -E '^(COREAI|HF_|TRANSFORMERS_)' | sort || true
    echo "--- top RSS ---"
    ps -axo pid,rss,comm | sort -k2 -nr | head -15
    echo "--- port $PORT ---"
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN 2>&1 || true
} > "$PREFLIGHT" 2>&1

log "run_dir=$RUN_DIR"
log "preflight=$PREFLIGHT"
if [ "$DRY_RUN" -eq 1 ]; then
    cat "$PREFLIGHT"
    log "DRY RUN: not starting llm-server"
    exit 0
fi

CMD=(
    "$BINARY"
    --model "$MODEL"
    --variant static-shape
    --port "$PORT"
    --server-model-name "$MODEL_NAME"
    --no-thinking
    --max-tokens 8
    --temperature 0.0
    --max-queue-depth 1
    --verbose
)
if [ "$CLEAR_CACHE" -eq 1 ]; then
    CMD+=(--clear-coreai-cache)
fi

SERVER_PID=""
CAFFEINATE_PID=""
CLEANED=0
cleanup() {
    if [ "$CLEANED" -eq 1 ]; then
        return
    fi
    CLEANED=1
    if [ -n "$CAFFEINATE_PID" ] && kill -0 "$CAFFEINATE_PID" 2>/dev/null; then
        kill "$CAFFEINATE_PID" 2>/dev/null || true
    fi
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "stopping llm-server pid=$SERVER_PID"
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            log "SIGKILL llm-server pid=$SERVER_PID"
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -dimsu -w $$ &
    CAFFEINATE_PID=$!
fi

log "starting: ${CMD[*]}"
"${CMD[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$RUN_DIR/server.pid"
log "server_pid=$SERVER_PID"
mem_snapshot "after-start"

START=$(date +%s)
READY=0
PEAK_RSS=0
PEAK_SWAP_USED=0
MIN_SWAP_FREE=999999
MIN_DISK=999999
STAGE_START=0
LAST_STAGE_PCT=-1
LAST_LOG_BYTES=0
SPINNER="|/-\\"
log "进度说明：阶段进度来自 server.log 里程碑；等待进度按 --progress-window 计算；Core AI 不暴露真实编译百分比。"
while :; do
    NOW=$(date +%s)
    ELAPSED=$((NOW - START))

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        log "server exited elapsed=${ELAPSED}s"
        break
    fi

    RSS_KB=$(ps -p "$SERVER_PID" -o rss= 2>/dev/null | tr -d '[:space:]')
    RSS_MB=$(( ${RSS_KB:-0} / 1024 ))
    [ "$RSS_MB" -gt "$PEAK_RSS" ] && PEAK_RSS=$RSS_MB

    SWAP_LINE=$(sysctl -n vm.swapusage 2>/dev/null || true)
    SWAP_USED=$(printf '%s\n' "$SWAP_LINE" | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    SWAP_FREE=$(printf '%s\n' "$SWAP_LINE" | sed -E 's/.*free = ([0-9.]+)M.*/\1/')
    SWAP_USED=${SWAP_USED:-0}
    SWAP_FREE=${SWAP_FREE:-0}
    awk -v v="$SWAP_USED" -v p="$PEAK_SWAP_USED" 'BEGIN{exit !(v>p)}' && PEAK_SWAP_USED=$SWAP_USED
    awk -v v="$SWAP_FREE" -v p="$MIN_SWAP_FREE" 'BEGIN{exit !(v<p)}' && MIN_SWAP_FREE=$SWAP_FREE

    DISK_KB=$(df -k /System/Volumes/Data | awk 'END{print $4}')
    DISK_MB=$(( ${DISK_KB:-0} / 1024 ))
    [ "$DISK_MB" -lt "$MIN_DISK" ] && MIN_DISK=$DISK_MB

    CACHE_DISK_MB="?"
    if [ -n "$CACHE_TARGET" ]; then
        if [ ! -d "$CACHE_TARGET" ]; then
            log "STOP: coreai-cache target disappeared: $CACHE_TARGET"
            break
        fi
        CACHE_DISK_KB=$(df -k "$CACHE_TARGET" | awk 'END{print $4}')
        CACHE_DISK_MB=$(( ${CACHE_DISK_KB:-0} / 1024 ))
    fi
    TMP_DISK_KB=$(df -k "$TMPDIR" | awk 'END{print $4}')
    TMP_DISK_MB=$(( ${TMP_DISK_KB:-0} / 1024 ))
    INTERNAL_GIB=$(awk -v m="$DISK_MB" 'BEGIN{printf "%.1f", m/1024}')
    if [ "$CACHE_DISK_MB" = "?" ]; then
        CACHE_GIB="?"
    else
        CACHE_GIB=$(awk -v m="$CACHE_DISK_MB" 'BEGIN{printf "%.1f", m/1024}')
    fi
    TMP_GIB=$(awk -v m="$TMP_DISK_MB" 'BEGIN{printf "%.1f", m/1024}')

    READY_JSON=$(curl -s --max-time 2 "http://127.0.0.1:$PORT/ready" 2>/dev/null || true)
    READY_FLAG=0
    case "$READY_JSON" in
        *'"status":"ready"'*) READY_FLAG=1 ;;
    esac

    STAGE=$(stage_progress)
    STAGE_PCT=${STAGE%%|*}
    STAGE_LABEL=${STAGE#*|}
    if [ "$STAGE_PCT" -ne "$LAST_STAGE_PCT" ]; then
        STAGE_START=$ELAPSED
        LAST_STAGE_PCT=$STAGE_PCT
        log "阶段变化: ${STAGE_PCT}% ${STAGE_LABEL}"
    fi
    STAGE_AGE=$((ELAPSED - STAGE_START))

    LOG_BYTES=$(stat -f%z "$SERVER_LOG" 2>/dev/null || echo 0)
    LOG_DELTA=$((LOG_BYTES - LAST_LOG_BYTES))
    LAST_LOG_BYTES=$LOG_BYTES
    WARN_COUNT=$(grep -c 'ANE regionCall op not found' "$SERVER_LOG" 2>/dev/null || true)
    WARN_COUNT=${WARN_COUNT:-0}
    CPU=$(ps -p "$SERVER_PID" -o %cpu= 2>/dev/null | tr -d '[:space:]')
    CPU=${CPU:-0}
    ANE_CPU=$(ps -axo %cpu=,comm= 2>/dev/null | awk '/ANECompilerService/{s+=$1} END{printf "%.0f", s+0}')
    SPI=${SPINNER:$(((ELAPSED / 5) % 4)):1}

    WINDOW=$PROGRESS_WINDOW
    [ "$WINDOW" -lt 1 ] && WINDOW=1
    TIME_PCT=$((ELAPSED * 100 / WINDOW))
    [ "$TIME_PCT" -gt 100 ] && TIME_PCT=100
    WAIT_LABEL="软窗口${WINDOW}s"
    [ "$ELAPSED" -gt "$WINDOW" ] && WAIT_LABEL="已超软窗口"

    log "t=${ELAPSED}s 阶段 $(bar "$STAGE_PCT") ${STAGE_LABEL} 停留=${STAGE_AGE}s | 等待(${WAIT_LABEL}) $(bar "$TIME_PCT") | rss=${RSS_MB}MiB swap_used=${SWAP_USED}MiB swap_free=${SWAP_FREE}MiB internal=${INTERNAL_GIB}GiB cache_ext=${CACHE_GIB}GiB tmp_ext=${TMP_GIB}GiB cpu=${CPU}% ane_cpu=${ANE_CPU}% log+${LOG_DELTA}B warn=${WARN_COUNT} ${SPI} ready=${READY_FLAG}"

    if [ "$READY_FLAG" -eq 1 ]; then
        READY=1
        log "阶段 $(bar 100) 服务就绪"
        printf '%s\n' "$READY_JSON" > "$RUN_DIR/ready.json"
        break
    fi
    if [ "$RSS_MB" -gt "$MAX_RSS_MB" ]; then
        log "STOP: RSS ${RSS_MB}MiB > ${MAX_RSS_MB}MiB"
        break
    fi
    if awk -v f="$SWAP_FREE" -v m="$MIN_SWAP_FREE_MB" 'BEGIN{exit !(f<m)}'; then
        log "STOP: swap free ${SWAP_FREE}MiB < ${MIN_SWAP_FREE_MB}MiB"
        break
    fi
    if [ "$DISK_MB" -lt "$MIN_DISK_MB" ]; then
        log "STOP: disk free ${DISK_MB}MiB < ${MIN_DISK_MB}MiB"
        break
    fi
    if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
        log "STOP: timeout ${TIMEOUT}s"
        break
    fi
    sleep 5
done

if [ "$READY" -eq 1 ]; then
    log "READY: $(cat "$RUN_DIR/ready.json")"
    curl -sS --max-time 10 "http://127.0.0.1:$PORT/v1/stats" > "$RUN_DIR/stats.json" 2>/dev/null || true
    log "sending minimal request"
    REQUEST_BODY=$(printf '{"model":"%s","messages":[{"role":"user","content":"用一句话介绍你自己"}],"stream":false,"max_tokens":8,"temperature":0.0}' "$MODEL_NAME")
    curl -sS --max-time 300 \
        -H 'Content-Type: application/json' \
        -d "$REQUEST_BODY" \
        "http://127.0.0.1:$PORT/v1/chat/completions" > "$RESPONSE" 2>"$RUN_DIR/response.err" || true
    if [ -s "$RESPONSE" ]; then
        log "response bytes=$(wc -c < "$RESPONSE")"
    else
        log "response is empty; see $RUN_DIR/response.err"
    fi
fi

{
    echo "run_dir=$RUN_DIR"
    echo "server_pid=$SERVER_PID"
    echo "ready=$READY"
    echo "peak_rss_mb=$PEAK_RSS"
    echo "peak_swap_used_mb=$PEAK_SWAP_USED"
    echo "min_swap_free_mb=$MIN_SWAP_FREE"
    echo "min_disk_free_mb=$MIN_DISK"
    echo "timeout_s=$TIMEOUT"
    echo "progress_window_s=$PROGRESS_WINDOW"
    echo "clear_cache=$CLEAR_CACHE"
    echo "keep_server=$KEEP_SERVER"
    echo "cache_dir=$CACHE_DIR"
    echo "cache_target=${CACHE_TARGET:-<not a symlink>}"
    echo "tmpdir=$TMPDIR"
    echo "orig_tmpdir=${ORIG_TMPDIR:-<unset>}"
    if [ -d "$TMPDIR/com.apple.MetalPerformanceShadersGraph" ]; then
        echo "mpsgraph_tmp_external=$(du -sh "$TMPDIR/com.apple.MetalPerformanceShadersGraph" 2>/dev/null | awk '{print $1}')"
    fi
    if [ -n "$ORIG_TMPDIR" ] && [ -d "$ORIG_TMPDIR/com.apple.MetalPerformanceShadersGraph" ]; then
        echo "mpsgraph_tmp_internal=$(du -sh "$ORIG_TMPDIR/com.apple.MetalPerformanceShadersGraph" 2>/dev/null | awk '{print $1}')"
    fi
} > "$SUMMARY"

if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    {
        echo "--- ps ---"
        ps -p "$SERVER_PID" -o pid,rss,vsz,%cpu,etime,command
        echo "--- footprint ---"
        footprint -p "$SERVER_PID" 2>&1 | head -80 || true
        echo "--- vmmap summary ---"
        vmmap -summary "$SERVER_PID" 2>&1 | head -80 || true
    } > "$RUN_DIR/resource-snapshot.txt" 2>&1
    log "resource snapshot: $RUN_DIR/resource-snapshot.txt"
fi

{
    echo "--- server log summary ---"
    grep -E 'Probe|Model loaded|Parsed|Static state|listening|Preparing|warning|Warning|ERROR|Error|error' "$SERVER_LOG" 2>/dev/null | tail -120 || true
    echo "--- server log tail ---"
    tail -80 "$SERVER_LOG" 2>/dev/null || true
} > "$RUN_DIR/server-summary.txt"

log "SUMMARY"
cat "$SUMMARY" | tee -a "$MONITOR_LOG"

if [ "$READY" -eq 1 ] && [ "$KEEP_SERVER" -eq 1 ]; then
    log "KEEP_SERVER=1: leaving llm-server pid=$SERVER_PID running"
    trap - EXIT INT TERM
    if [ -n "$CAFFEINATE_PID" ] && kill -0 "$CAFFEINATE_PID" 2>/dev/null; then
        kill "$CAFFEINATE_PID" 2>/dev/null || true
    fi
    echo "server_pid=$SERVER_PID" > "$RUN_DIR/server.pid"
    exit 0
fi

log "finished; logs in $RUN_DIR"
exit 0
