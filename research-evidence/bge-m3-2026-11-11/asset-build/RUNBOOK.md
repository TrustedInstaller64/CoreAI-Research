# #19 BGE-M3 FP16 资产构建与 ANE 验收手册

日期：2026-11-11 · owner：asset-build · 状态：构建脚本与验收脚本已就绪；结果见同目录 `README.md`/`bundle_manifest.json`。

## 0. 固定输入

| 项 | 值 |
|---|---|
| 权重 | `downloads/bge-m3/model/pytorch_model.bin` |
| 大小 | 2,271,145,830 B |
| SHA-256 | `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38` |
| 来源 | BAAI/bge-M3 @ 5617a9f61b028005a4858fdac845db406aefb181（HF LFS oid 一致） |
| 配置 | `research-evidence/bge-m3-2026-11-11/hf-config/config.json`（24 层 / 1024 / 16 头 / FFN4096 / vocab 250002 / position 8194） |
| 输出目录 | `research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16` |

真实权重关键事实（已由 `--verify-weights-only` 绑定）：391 keys = 389 预期 + `pooler.*` 2（未使用），missing/unexpected 均为 0；`token_type_embeddings` 非零（abs_max 0.1995849609375，SHA-256 fp16 `4f32d9dddd93ef85a6bc37db9451bf44d04cde8d3e33ccf097544c40fa01cbd7`）；position 第 1 行全零；word 第 1 行非零但 pad 被 mask 排除。

## 1. 前置条件

- **裸 Terminal**（关闭 CCHaha；若在会话内跑失败/OOM，改用本手册）。
- 不与其他模型构建/推理并行；本机 16 GiB，构建预计峰值 RSS 2–4 GB；swap 已用 >3 GiB 时风险更高。
- 磁盘输出约 1.2 GB（asset ≈ 630 MB + word table 512,004,096 B + 报告/日志）；建议 ≥ 3 GB 可用。
- 部署 venv：`deployment/qwen3-0.6b/venv/bin/python`（Python 3.12.5、torch 2.9.0、coreai-torch 0.4.3）。
- 失败不自动重试；保留全部输出与日志。

快速预检（可选）：

```bash
shasum -a 256 downloads/bge-m3/model/pytorch_model.bin
df -k . | tail -1
sysctl vm.swapusage
pgrep -fl "coreai_build.py|models/bge_m3/export.py" || true
```

## 2. 构建命令（单进程）

```bash
cd /Users/TrustedInstaller/Documents/CoreAI
mkdir -p research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 24 --block-size 1024 \
  --distinct-layer-weights \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16 \
  --overwrite 2>&1 | tee research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16/build_hf.log
```

说明：默认 `--mask-mode int32`（#15 冻结契约，26 entrypoints：`embed`、`layer_00..23`、`cls`）。若要消除层图 F32 I/O 告警，另建 additive 变体：追加 `--mask-mode additive_f16`，输出到新目录（27 entrypoints，含 `mask`），不要覆盖主资产。

内存监控（另开一个终端）：

```bash
OUT=research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16
while pgrep -f "[P]ython coreai-models/models/bge_m3/export.py" >/dev/null; do
  date "+%H:%M:%S"; PID=$(pgrep -f "[P]ython coreai-models/models/bge_m3/export.py" | head -1)
  ps -o rss=,vsz= -p "$PID"; vm_stat | grep -E "Pages free|Pages inactive|Pages occupied by compressor"; sysctl -n vm.swapusage
  sleep 10
done | tee "$OUT/memory_monitor.log"
```

## 3. 产物与磁盘

| 文件 | 预期 |
|---|---|
| `bge_m3_encoder_fp16.aimodel/` | 24 份真实逐层权重 + position/token_type/LN + CLS；预计 ≈ 0.63 GB |
| `word_embeddings_fp16.bin` | 250002×1×1024 FP16 连续缓冲，**512,004,096 B**；SHA 记入 report/metadata/manifest |
| `metadata.json` | 契约 + 权重来源 SHA + token_type facts + 表 SHA/大小 |
| `export_report.json` | 图统计、liveness、storage、RSS、逐层权重 SHA、表 SHA、int8 说明 |
| `bundle_manifest.json` | 每个文件 bytes + SHA-256 + 总大小 |
| `build_hf.log` | 构建 stdout/stderr |

embed 图说明：`GatherEmbeddings` 携带一个 `p_gather_embeddings_zero_point`（shape `()`、int8、**users=0**）的 dead 标量参数；真正的 `embedding_table` 图输入是 **Float16 (250002,1,1024)**。`export.py` 内置 f16 断言并在 `graphs.embed.int8_placeholders` 记录 users 数；验收脚本要求所有 int8 placeholder 的 users=0。

## 4. 特化 / ANE 验收（资产构建完成后执行）

```bash
OUT=research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16
mkdir -p "$OUT/logs"
# 必须写绝对路径 /usr/bin/log：zsh 内建 log 会报 "too many arguments" 并吞掉统一日志
/usr/bin/log stream --style compact --predicate 'eventMessage CONTAINS[c] "ANECCompile" OR eventMessage CONTAINS "F32 I/Os" OR process == "ANECompilerService"' > "$OUT/logs/unified_ane.log" 2>&1 &
LOG_PID=$!
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python research-evidence/bge-m3-2026-11-11/asset-build/check_full_asset.py \
  --bundle-dir "$OUT" --expect-layers 24 --expect-context 8192 2>&1 | tee "$OUT/logs/specialization.log"
SPEC_RC=${PIPESTATUS[0]}
kill "$LOG_PID" 2>/dev/null
grep -c "F32 I/Os not supported" "$OUT"/logs/*.log || true
grep -c "Couldn't do topological sort" "$OUT"/logs/*.log || true
exit "$SPEC_RC"
```

### 4b. 单 entrypoint 常驻测试（Gate B 条件项，load-only）

```bash
OUT=research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python research-evidence/bge-m3-2026-11-11/asset-build/check_full_asset.py \
  --bundle-dir "$OUT" --functions layer_00 --preferred ane \
  --json-out "$OUT/logs/specialization_layer00.json" \
  --expect-layers 24 --expect-context 8192 2>&1 | tee "$OUT/logs/specialization_layer00.log"
```

记录 `rss_mb_before/after`、`load_s`、stderr 的 F32/拓扑计数。注意：同一 asset 缓存命中时不会重新触发编译告警；0 告警不等于干净冷编译。2026-11-11 已受控执行一次：`load_ok=true`、`load_s=8.964`、RSS 51.8→1239.9 MB、0 告警（缓存命中）。

### 4c. bundle 完整性复核（不 AIModel.load）

```bash
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python research-evidence/bge-m3-2026-11-11/asset-build/check_full_asset.py \
  --bundle-dir "$OUT" --verify-bundle-only --expect-layers 24 --expect-context 8192
```

该脚本**只加载/特化，不推理**。逐函数（26 个）以 preferred `Neural Engine`、allowed `CPU/GPU/ANE` 加载，记录每个函数的 load 时间与 descriptor；任何函数失败即非零退出。

硬验收项：

1. `bundle_manifest.json` 中每个文件存在、字节数与 SHA-256 一致。
2. `weights.usable_asset=true`、`distinct_layer_weights=true`、逐层 SHA 24 条且互不相同。
3. `token_type.abs_max=0.1995849609375` 且未折叠；metadata 与 export report 的 token_type digest 一致。
4. word table 文件存在、大小 **512,004,096 B**、SHA 与 metadata 一致。
5. embed 图输入 `embedding_table` dtype=f16；int8 placeholder 全部 users=0。
6. 26 个函数全部以 preferred-ANE 加载成功，输入名与契约一致。
7. 捕获并计数 ANE 日志：F32 I/O 告警必须为 0（int32 契约预计 2 条——若选 additive 变体应为 0）；`Couldn't do topological sort` 预计仍出现（与 #8/#18 一致），只记录、不宣称已消除。
8. 记录构建进程峰值 RSS、swap 使用与耗时；无 OOM/compressor kill。

## 5. 不能声称的内容

- preferred-ANE 加载成功 ≠ 无 MPSGraph/分区回退，≠ 逐 region ANE 驻留。区域级证据需要 #27 获授权的 Instruments/powermetrics/OS trace。
- int32 mask 契约下 `F32 I/Os not supported` 与拓扑排序失败是已知编译器告警；必须按实际日志计数，不写“ANE-first”。
- 本任务不做 8192 推理；数值 parity 归 #25，延迟/内存归 #27。

## 6. 失败处理

- 任何阶段失败：保留 `full_build_hf_fp16/` 全部内容（含 `.partial` 表、`export_report.failed.json`、日志、内存采样），不删除、不自动重试。
- 重跑前把旧目录改名（例如 `full_build_hf_fp16.attempt1`）；脚本对已有产物只备份不覆盖（`--overwrite` 会改名为 `.bak.<timestamp>`）。
- 回报 team-lead：失败阶段、最后一行日志、峰值 RSS、swap、磁盘剩余。
