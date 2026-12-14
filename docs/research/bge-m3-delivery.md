# BGE-M3 Core AI / ANE 交付说明

- 日期：2026-11-12
- 状态：**交付定稿（FP16，Q-B Bidi tiled q256）**；**Gate C PASS（限定范围，2026-11-13 签署）**（`research-evidence/bge-m3-2026-11-11/gate-c/GATE_C_REPORT.md`）；短上下文质量按 vs 官方 HF-fp16 的 fp16-stats 统计口径 7/7 PASS（recheck）；**exact 8192 真实 token 质量已实测 FAIL**（Bidi dense 0.9981 / hidden 23.06 dB；C-exact 最好 dense 0.9998413 / ColBERT mean 0.999146 / MaxSim 4.1e-4 / hidden 30.76 dB，但 dense/max_abs 未过门；Gate C §6 / `parity/results/exact8192_gate/RESULT.md`），**不得声称 complete-8192 质量**。**canonical 裸 Terminal 运行已 PASS**：`gate-c/evidence-20261113T015952Z/`（Release/bundle SHA 绑定；embed_cold 15.23 s、embed_warm 14.51 s、compute=ANE、cold/warm 向量逐字节相同、39 tests / 5 suites 通过（2 skipped）；**warm-disk-cache cold**，纯冷尝试 013203Z 因 mask-after-cold-layers 失败，见 `CANONICAL_RUN_NOTES_2026-11-13.md`）。
- 用户优先级（2026-11-11）：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确的图内 tiling 可接受）> 速度**。延迟只记录，不作为采用或拒绝条件。
- 一句话：交付路径中 24 层 transformer、CLS 与外部 mask 走 full ANE；embedding gather 是交付路径实际使用的 entrypoints 中唯一非 full 函数（部分 ANE）。layers 资产自带的 int32 内嵌 mask entrypoint 也不是 full，但交付路径不使用它。Q-B“q256”是**图内 query tile**，不是运行时 256 分块。

## 1. 硬约束与 q256 定义

### 1.1 执行硬约束

- **单次调用完整 8192**（`execution_contract=single_call_full_context`）：不做运行时 query 分块，不使用跨调用 KV cache；静态 S=8192。
- 外部输入 `input_ids` / `position_ids` / `attention_mask` 为 int32 `(1,8192)`；右 pad=1（末尾）。`position_ids` 按 HF cumsum：首有效 token=2、pad=1、最大 8193（位置表 8194）。token_type 是图内常量非零行（不折叠）。
- 图结构：embeddings（word + position + token_type 求和）→ embeddings LN（eps=1e-5）→ 24 × post-LN（attn/FFN 各一次）→ 无 final LN；CLS 取 `last_hidden_state` 行 0 后 L2（`normalize_embeddings=true`）。
- 计算与权重 FP16；embedding 表为**外部 f16 图输入** `(250002,1,1024)`，512,004,096 B，每次调用由 runtime 提供；rank≤4；层图 0 F32 I/O。layers 资产的 `mask` entrypoint 有 3 条 F32 I/O 告警（层图 0），不影响 24 层 function 的 full ANE。
- mask 边界布局：外部 mask role 输入 f16 `(1,S)`，输出 additive f16 `(1,S,1,1)`（0 / -40000）；层内再 permute 为 Bidi `(1,1,1,S)`。`(1,S,1,1)` 不得直接进 BidirectionalSDPA；禁止 `-inf`/`finfo.min`。
- 禁止旧键 `query_chunk_size`（parser 直接拒绝）；检索侧分块用 `retrieval_chunk_size=256` / `retrieval_chunk_scope=application`，与图内 tile 无关。

### 1.2 q256 的无损定义

BGE-M3 是双向 encoder，没有 causal KV cache。q256 只表示**图内 attention query tile**：

| 参数 | 值 | 含义 |
|---|---:|---|
| `graph_query_tile` Q_t | 256 | 每层 query 维切成 256 行；8192/256=32 tiles（无 ragged） |
| `runtime_query_len` Q_r | 8192 | 单次调用覆盖的 query 数 |
| `sdpa_query_chunk` Q_c | 576 | `BidirectionalSDPA` 内部实现细节，要求 Q_t ≤ Q_c |
| `retrieval_chunk_size` | 256 | 应用层检索分块，不是模型契约 |

- 每 tile 使用该层**全序列 K/V（8192 keys）**，单次 softmax，tile 间无状态；K/V 每层只投影一次；tile 输出沿 query 维 `cat` 后过 O 投影。
- 与 full attention 数学等价，仅有 fp16 重结合差异；不是 Qwen3 式“运行时 q256 prefill”，也不是 256-token 窗口近似。

## 2. 交付形态与权威契约

### 2.1 Bundle

路径：`research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16/`

| 角色 | 资产 | main.mlirb SHA | ANE 状态 |
|---|---|---|---|
| `layers` | `assets/layers.aimodel`（内嵌 mask + layer_00..23，25 entrypoints） | `ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56` | **24/24 layer fully、noGPUActivity=24、region 非空** |
| `embed` / `cls` | `assets/prepost.aimodel`（2 entrypoints） | `076960b03ee4317b068d09daf5a9ab202d1c26a7696d13facc1dbe1a073e1490` | `cls` fully + noGPU；`embed` 有 ANE region 但**非 fully**（交付路径中唯一非 full 函数，部分放置） |
| `mask`（可选角色） | `assets/mask.aimodel`（`attention_mask_f16 → additive_mask`） | `defe278a6217b80855583712a1e23bba93b09787b21a1a84876243c1055be95c` | **fully、noGPU、region 非空** |

- metadata SHA `8fb081fbda5d7b6e170c611fcfa9df612faedf6bd2b25449fa4dfed60501b0c1`；bundle_manifest SHA `c951970e965b61e33d562b9657f1d7433e9cacb7f4dc6da687ea647b80d8855a`；14 files / 1,158,117,781 B；metadata 修正后静态校验重跑 **158 PASS / 0 FAIL**。
- sidecar `role_assets.prepost.fully_placed_on_ane` 已由 `true` 修正为 `false`（资产二进制未改）：manifest 中 `cls` 为 fully/noGPU，`embed` 非 fully；资产级 fully 标志来自 `cls`，不能据此写 embed 全 ANE。
- 词表 `word_embeddings_fp16.bin`：512,004,096 B，SHA `5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f`；tokenizer 3 文件随 bundle 提供（SHA 记入 `verification.json`）。
- `assets.roles`：`embed`/`cls`→prepost、`layers`→layers、`mask`→mask；`assets.main` 故意缺省，roles 为权威路径。runtime **拒绝任何角色值 `"host"`**；`mask` 缺失时回退到 layers 内嵌 mask；embed 与 cls 允许复用同一资产。
- 角色函数清单在顶层 `metadata.json.role_assets`（layers 25 个：mask + layer_00..23；prepost 2 个：embed、cls）；顶层 `contract.entrypoints` 只描述 layers role。

### 2.2 metadata 权威源（最终裁决 A；B 已撤销）

- **权威源 = bundle sidecar `metadata.json → contract`**，写：`attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、`mask_layout=boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)`。另有 `graph_granularity=per_layer`、`mask=key_only_additive_f16`、`dtype=fp16`、`layers=24`、`context_length=8192`、`token_type=constant_row_nonzero`、`normalize_embeddings=true`、`embedding_table=graph_input`、`embedding_table_dtype=float16`、`attention_key_block_size=n.a.`。
- `.aimodel` 内嵌 creator metadata 只是**非权威镜像**（可为旧 F 的 `full_8192`）；parser **不因 attention 字段差异 fail closed**。交叉校验仅限身份/形状类字段；当前实现只在**无 `assets.roles` 的单资产路径**（且 `query_tile`）读取内嵌 `context_length`，attention 字段允许不同；roles bundle（#42）**不做**内嵌 metadata 交叉校验。
- parser **必须接受 `query_tile`**，并强制：`attention_impl=bidi_tiled`、`query_tile_scope=in_graph`、`query_tile_size=256`、`runtime_query_len=context_length=8192`、`layers=24`、`mask=key_only_additive_f16`；`query_tiling` 仅校验 >0（**不强制 32**）；`mask_layout` 若存在仅做允许形态子串校验（需含 `boundary_f16_(1,S,1,1)`（或 `boundary_int32_(1,S)`）与 `internal_bidi_(1,1,1,S)`）。`mask_input_dtype` 仅为信息字段，行为由 asset descriptor 决定。
- **不使用 `bundle/implementation.json`**（B 方案撤销；Release 二进制 strings `implementation.json` 计数 0）。
- F legacy fallback：`full_build_hf_fp16`（int32、26 entrypoints、main SHA `eeb08e9e…`）继续合法；其 metadata `full_8192` 仍被 parser 接受。`full_build_hf_fp16_additive`（27、`eba6ed1c…`）只是 #33 冷编译 probe，不得作为 F 基线或混用。
- 24L 全量单资产 `bae130bc…`（27 entrypoints）manifest 无 ANE 区域，仅 MPSGraph fallback/数值参考，**不是 ANE 交付路径**。

## 3. 构建 / 特化 / 推理命令

### 3.1 固定输入与环境

| 项 | 值 |
|---|---|
| 权重 | `downloads/bge-m3/model/pytorch_model.bin`，2,271,145,830 B，SHA `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38` |
| 来源 | `BAAI/bge-M3@5617a9f61b028005a4858fdac845db406aefb181` |
| 配置 | `research-evidence/bge-m3-2026-11-11/hf-config/config.json`（24L/1024/16 heads/FFN4096/vocab 250002） |
| Python | `deployment/qwen3-0.6b/venv/bin/python`（torch 2.9.0、coreai-torch 0.4.3） |

构建/冷特化前：裸 Terminal（关闭会话内重负载）、不与其他模型任务并行、`df -k` 与 `sysctl vm.swapusage` 预检；输出用新目录，不覆盖既有资产/缓存。16 GiB 机器上构建峰值 RSS 约 2–4 GB，磁盘输出约 1.2 GB。

### 3.2 导出

> 自研导出源码（`export.py`、`xlmr_encoder.py` 等 4 个文件）同时镜像保存在顶层 [coreai-models-overlay/](../../coreai-models-overlay/README.md)。异地重新 Clone 后，请先按说明克隆上游 `apple/coreai-models` 至 `coreai-models/`，并执行 `python3 coreai-models-overlay/sync_overlay.py --apply` 恢复自研代码。

Q-B 单资产全量（27 entrypoints；builder 的通用路径，24L 版本 `bae130bc…` 无 ANE 区域，仅作 MPSGraph fallback/参考，不是交付形态）：

```bash
cd /Users/TrustedInstaller/Documents/CoreAI
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 24 --block-size 1024 --distinct-layer-weights \
  --attention-mode bidi_tiled --query-tile-size 256 \
  --mask-mode additive_f16 \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/<new_dir>
```

交付用 split bundle 由 #35 的两个资产组装：

```bash
# layers-only（mask + layer_00..23，25 functions）
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 24 --distinct-layer-weights \
  --attention-mode bidi_tiled --query-tile-size 256 --mask-mode additive_f16 \
  --skip-embed --skip-cls \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/<layers_dir>

# prepost（embed + cls，2 functions；layers=0）
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 0 --distinct-layer-weights \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/<prepost_dir>
```

- 组装：`research-evidence/bge-m3-2026-11-11/asset-build/assemble_multi_asset_bundle.py`（只做文件级拷贝/SHA/manifest，不 load）；可选的 mask role 由 `add_mask_role_and_regenerate.py` 加入并重算 metadata/manifest。脚本内固定源目录/SHA，运行前核对路径。
- **builder sidecar 已知问题**：`--skip-embed`/`--skip-cls`/`--layers 0` 时，旧 builder 仍按模板写 `contract.entrypoints`，且 report/manifest `task` 硬编码 `#19`。#35 已手工修正 entrypoints/task 并写 `verification.json`；新构建必须复核 sidecar，不能盲信模板。
- 验收：389/389 权重 key（+pooler 2 ignored）、24 层 SHA 互异、token_type abs_max 0.1995849609375、词表 512,004,096 B、图 rank≤4 / 无 forbidden / 层图无 F32 计算。

### 3.3 特化与 ANE 判据

```bash
OUT=<single_asset_bundle_dir>   # check_full_asset.py 只接受单 .aimodel；roles bundle 用 runtime --check
mkdir -p "$OUT/logs"
/usr/bin/log stream --style compact \
  --predicate 'eventMessage CONTAINS[c] "ANECCompile" OR eventMessage CONTAINS "F32 I/Os" OR process == "ANECompilerService"' \
  > "$OUT/logs/unified_ane.log" 2>&1 &
LOG_PID=$!
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python \
  research-evidence/bge-m3-2026-11-11/asset-build/check_full_asset.py \
  --bundle-dir "$OUT" --expect-layers 24 --expect-context 8192 2>&1 | tee "$OUT/logs/specialization.log"
kill "$LOG_PID" 2>/dev/null
```

- 冷特化用 `cold_asset_check.py`：只归档**新 SHA** 的缓存条目（同卷 rename、不删除），单进程 preferred-ANE 加载全部 entrypoints（不推理），记录 `context_open_s`、RSS、F32/拓扑/ANECCompile 计数。多资产 roles bundle 不能直接喂 `check_full_asset.py`（它只接受单 `.aimodel`，roles 会 A0 自动跳过）；最终 bundle 的加载检查用 `coreai embed --bundle <dir> --check`，逐资产冷检查分别指向 layers/prepost 的单资产目录。
- ANE 判据（解析 MPSGraph manifest）：`ANERegionsHash[h13g]` 第二段非空；Entry Function Attributes 含 `mps.fullyPlacedOnANE`、`mps.noGPUActivity`、`mps.ane.calleeName`/`ANE_region`。**不看** `main-this-delegates/` 是否有独立 ANE 目录，也不以 preferred 请求或 Profiler `delegate_id` 代替。
- 资产级 manifest 的 fully 标志可能来自资产内某个函数；必须逐函数看。prepost 的资产级 fully 来自 `cls`，`embed` 自身无 fully/noGPUActivity。
- 单 entrypoint load-only 复核：`check_full_asset.py --bundle-dir "$OUT" --functions layer_00 --preferred ane --json-out …`（命中缓存时 0 告警不代表干净冷编译）。

### 3.4 推理（Swift CLI）

- Release：`deployment/qwen3-0.6b/swift-cli/.build/out/out/Products/Release/coreai`
  - mtime `2026-11-12 00:25:44`，11,620,968 B，SHA `fd4f6ebd6f3e2c58d2f532acb2fab669cfe45769a34eb0b74e85a39c74191bec`，**39/39 tests**（原始日志 `parity/results/logs/swift_test_2026-11-12.log`；`Test run with 39 tests in 5 suites passed`，exit 0；2 个用例 skipped：1 个 load-only `loadOnlyInterfaceCheck` + `dumpReferenceSamples`；2026-11-12 11:13）。
  - strings 核对：`query_tile`×8、`external mask asset`×1、`implementation.json`×0；parser 接受 `query_tile` 并强制 §2.2 约束。
- **生产路径 `--check` 实测（2026-11-12，team-lead 执行；旧 sidecar `1db1aa7b…`）**：`coreai embed --bundle <4-role bundle> --check` **成功**（load-only，不是 infer）；冷特化 **656.2 s**（wall 656.41 s）、peak RSS **1.97 GB**。**post-change（final sidecar `8fb081fb…`）`--check` 通过（load-only，cache-hit 0.0 s / wall 0.09 s / RSS 21 MB）**；这是缓存命中，不是 cold check。关键输出：
  - `roles: embed=prepost.aimodel layers=layers.aimodel cls=prepost.aimodel mask=mask.aimodel`（unique assets=3）；roles 函数数 `embed[1]`、`layers[24+mask]`、`cls[1]`、`mask[1]`。
  - `contract: query_tile / single_call_full_context`；`graph: per_layer, layers=24, S=8192`；`dtype: fp16`；`hidden: float16 [1,1024,1,8192]`；`cls output: [1,1024]`。
  - 唯一告警：layers 内嵌 mask entrypoint 的 `F32 I/Os not supported for this ANE architecture`（24 层函数不受影响）；无显式 CPU fallback。
  - **656.2 s 是旧 sidecar 上的 load-only 冷特化时间，不等于 final sidecar 冷启动，也不是推理延迟**；post-change `--check` 通过（load-only，cache-hit；见上），不是 cold check；证据 `parity/results/logs/swift_cli_check_postchange.log`。
- **真实 `coreai embed`（final 4-role bundle，2026-11-12）PASS**：`coreai embed --bundle <bundle> "Hello world"`；`compute=ANE`、`tokens=4 padded=8192 dim=1024 layers=24 normalized=1`；三次成功运行 load **0.0–0.1 s**、infer **16.93 / 20.96 / 23.85 s**、wall 21–24 s；max RSS **~2.0 GB（2,036–2,056 MB）**、peak memory footprint **~1.0 GB**。stdout 1024-d dense vs HF `en_short`：cos **0.9999864**、max_abs **0.0009766**、PSNR **75.76 dB**（两次运行逐位一致，与 Python runtime 一致）。这些是 layers/prepost 缓存热、mask 干净特化后的运行；全冷成本见上。
  - 前两次真实 embed（554.13 s、908.55 s）失败于 `Foundation._GenericObjCError`；根因 **mask 资产特化缓存损坏**（Python 侧复现，mask `main` 0.008 s 即失败）。归档 `coreai-cache-archive/` 下 mask 缓存并重新特化后恢复（冷 0.198 s / 热 0.012 s）。**不要删除缓存。**
  - 一次运行报 `tokens=5` 且 dense vs HF cos 0.775；随后两次同命令 tokens=4 且与参考一致，未复现，列为待观察异常。
  - 证据：`parity/results/logs/{swift_cli_embed_live.log,swift_cli_embed_live_retry.log,swift_cli_embed_live_retry2.log,cli_tok_1.*,cli_tok_2.*,swift_cli_embed_incident_2026-11-12.md}`。
- 用法：

```bash
coreai embed --bundle <bundle_dir> --check          # 特化/descriptor 检查
coreai embed --bundle <bundle_dir> "文本"            # 生成 embedding
```

- 可选：`--tokenizer <dir>`（bundle 缺 tokenizer 时）、`--table <f16>`（bundle 缺词表时）、`--retrieval-chunks <n>`（应用层检索分块，每行一个向量，**不等价整篇 8192**）。提供 `--bundle` 后其余参数视为文本。
- 执行顺序：`embed` → `mask` → `layer_00..23` → `cls`；跨资产 NDArray 直接传递（hidden f16 BC1S `(1,1024,1,8192)`，mask f16 `(1,S,1,1)`），角色/函数缺失、dtype/shape 不符、非 contiguous 均 **fail-closed**。
- **首次 infer 含惰性特化**（旧 sidecar `--check` 冷特化 656.2 s ≈ 10.9 min；final sidecar 真实 embed 已 PASS，见上）。656.2 s 是 load-only 历史，不能当作一次 embed 的推理时长；冷/热需分开报告。

## 4. 质量验收（parity）

- 参考：官方 HF/FlagEmbedding BGE-M3 **FP16** 输出，7 例（empty、en_short、zh_short、control_chars、rare_han、mixed、zh_long）；判定器 `parity/judge.py --mode fp16-stats`。
- 门限与结果：

| 头 | 硬门 | 结果 |
|---|---|---|
| dense | cos≥0.9999、max_abs≤0.01、PSNR≥50 dB | **7/7 PASS**（cos 0.9999492–0.9999865） |
| sparse | cos≥0.999、Jaccard≥0.98、PSNR≥50 dB | **7/7 PASS**（Jaccard 全 1.0） |
| ColBERT | token-cos **mean**≥0.999、MaxSim diff≤0.001、max_abs≤0.06、PSNR≥50 dB | **7/7 PASS**（mean ≥0.99941） |
| 诊断 | token-min、hidden PSNR | 仅记录：zh_long min 0.9313 / hidden 32.96 dB |

- 各头最差：dense 最小值是 **control_chars**（cos 0.9999492）；sparse/ColBERT 最差样本是 **zh_long**（dense cos 0.9999611、sparse cos 0.999978、ColBERT mean 0.9994117、MaxSim diff 2.95e-4）。证据：`judge_fp16_stats_all7.json`（原始 judge，09:32，candidate_meta 仍写 4-role）与 `judge_fp16_stats_all7_recheck.json`（对 10:46 当前 candidate 重跑，数值逐项一致；candidate spec = 6 例 host-head candidates + zh_long 3-role 602 s dump，原 candidate_meta 旧）。
- **为什么 token-min / hidden PSNR 不作硬门**：官方 HF-fp16 参考自身 vs HF-fp32 也只有 hidden 43.04 dB、ColBERT token-min 0.9951；24 层 fp16 下这两项不可达。逐层归因显示误差从 emb 64.79 dB 逐层累积到 layer_23 32.96 dB，每层实现对自身输入是忠实的（约 55.8–58.4 dB）；GELU 近似约占每层 1–2 dB，其余来自 LN/softmax/residual 的 fp16 实现差。
- **同 padding 定因**：zh_long 同 padding（512 valid + 8192 pad）已生成；HF-512 与 HF-8192-padded 的 dense/sparse/ColBERT 全部 max_abs=0.0，padding 效应为零；`padding_effect.json` 不含 hidden 对比，**hidden 不作此声明**。zh_long ColBERT 漂移不是 padding 伪差（证据 `parity/results/padded_ref_8192/padding_effect.json`）。
- **exact 8192 真实 token：FAIL（2026-11-12 实测）**：8192 个真实 token 无 padding vs query-blocked HF-identical 参考（3752.7 s、RSS 3.96 GB）→ dense cos **0.9981171**、sparse common_max_abs **0.01373**、ColBERT mean **0.994057** / MaxSim **0.00525** / min **0.4193** / PSNR 49.35、hidden **23.06 dB**，全部低于 fp16-stats 门。排除 embeddings（64.70 dB、全 8192 位置一致）、ANE 放置、layers 缓存（512 对照 L20/L22/L23 = 57.72/56.85/55.76 dB）；局部归因随深度劣化（L00 52.35 → L11 54.25 → L20 38.23 → L22 33.63 → L23 26.08 dB）。原因是 8192 个非零 key 下 fp16 attention 累加误差在深层放大；**不得声称 complete-8192 质量**。证据 `parity/results/exact8192_gate/RESULT.md`、Gate C §6。检索侧应使用 `retrieval_chunks`（应用层分块）规避。
- 中间门：4L fully-ANE 资产（S=8192）vs HF fp32 已 PASS（dense cos 0.9999986 / 85.2 dB；sparse 0.999998 / Jaccard 1.0；ColBERT token-min 0.9999797 / 79.9 dB；hidden 51.84 dB），证据 `parity/results/4l_hf_gate/`。
- 静态校验（current bundle）：reference/asset/tokenizer/roles/manifest **158 PASS / 0 FAIL**（`parity/results/static_validation_42_aneclaimfix.json`）；旧 `static_validation_42_maskrole.json` 保留为历史（旧 sidecar）。
- sparse/ColBERT 为 **ANE final hidden + 官方 FP16 CPU heads**（host CPU），是 hybrid，不是端到端 ANE 三头。

**判据口径注记（Gate C）：**

- **7/7 PASS 是 fp16-stats 口径，不是 same-pad**：ColBERT 硬门是 token-cos **mean≥0.999** + MaxSim abs diff≤0.001，token-min 仅诊断。zh_long token_min **0.9313** / mean **0.99941165** 在 same-pad 严格阈值下会 FAIL，这是已知口径差，不是 8192 新回退；exact-8192 same-pad 的 zh_long 数字与 7/7 fp16-stats 的 zh_long **逐位相同**（`judge_samepad_8192.json` vs `judge_fp16_stats_all7_recheck.json`）。
- **hidden≥50 dB 只适用于 4L 中间门**（51.84 dB PASS）。24L final hidden 是诊断值：candidate vs padded FP16 ref **32.96 dB**、vs HF FP32 **33.35 dB**；纯 HF FP16 vs HF FP32 final 也只有 **43.04 dB**（`parity/results/layer_dumps/hf_fp16_vs_fp32_layers.json`）。不得把 24L final hidden 50 dB 写成当前已过/应过的 Gate C 项；最终措辞待 team-lead 裁决。
- **padded 参考本身无偏差**：`padded_ref_8192/ref_zh_long_pad8192.json` 的 zh_long heads（dense/sparse/ColBERT）与 shipped 512 FP16 reference **逐字节相同**，`input_ids/attention_mask/position_ids` 前 512 项相同；`padded_ref_8192/hidden4l_zh_long.f16`（实为 24L final）与 `layer_dumps/hf512/layer_23_zh_long.f16` 的 SHA-256 完全相同（`40a751fab6c5ca298452c60d0f48eb97fd0d69e875d47a9e4cbd07dda8e3ab82`）。因此 same-pad ColBERT FAIL 只是阈值口径差，24L hidden 32.96 dB 是深度累积、不是 padding。

## 5. ANE 覆盖与性能

### 5.1 ANE 覆盖

| 组件 | 放置 | 证据 |
|---|---|---|
| 24 层 transformer | **24/24 fullyPlacedOnANE、noGPUActivity=24、region 非空** | layers `ba55af2c…`；F32=3/拓扑=0/FAILED=0 |
| `cls` | **fully + noGPU** | prepost `076960b0…` |
| `mask`（外部角色，f16） | **fully + noGPU + region 非空** | mask `defe278a…`；输出与 CPU additive max_abs=0.0 |
| `embed`（word gather） | **部分 ANE**：有 region，但无 fully/noGPUActivity | prepost 内 `embed`；上游 gather lowering 限制 |

- embedding gather 穷举（f16 外部表/常量表、32k/1024 行小表、`index_select`、int8 fused、`iosurface_view`）全部 `fullyPlacedOnANE=0`；2 MB 小表仍失败，排除“表太大”，是 gather 算子本身无法整图放置。整管线 100% ANE 在当前工具链不可达。“唯一非 full 是 embed”仅指**交付路径实际使用的 entrypoints**（embed、cls、24×layer、外部 mask）；layers 自带的 int32 内嵌 mask entrypoint 在 25 个函数中也不是 full，但交付路径改用外部 f16 mask role，不使用它。
- **FP32 与 FULL ANE 互斥**：同一 Bidi q256 单层 S=8192，fp16 图 fully+noGPU+region；fp32 图 `fully=0`、`ANERegionsHash` 空（cold 1.48 s，未触发 ANE 编译）。用户确认保持 FP16；FP32 仅作数值参考/诊断。
- 真实 CLI embed 输出 `compute=ANE`（final 4-role；无显式 CPU fallback）；这是 CLI 的 compute 字段，不是整管线 100% ANE 声明。
- 4-role 真机（zh_long）：外部 mask role 与 3-role（layers 内嵌 mask）的 dense/hidden 输出**逐字节相同**（dense `4c088ead…`、hidden `159ae137…`，dense_norm 0.9997297525）→ mask role 数值精确。首次加载 mask 曾报 `Foundation._GenericObjCError`，原因是旧特化缓存损坏；归档该缓存条目后干净特化即可（0.01 s），不是资产缺陷。

### 5.2 性能记录（record-only）

| 项目 | 数值 |
|---|---:|
| layers 冷特化（`ba55af2c…`） | 635.3 s；RSS 51.8→2,271.95 MB |
| final roles 冷链（prepost→layers→cls） | 602 s（layers 特化 585.9 s） |
| 4-role 冷运行（含惰性 layers 特化） | 534.21 s；peak RSS 1.81 GB |
| 生产 `--check` 冷特化（4-role，Swift CLI，**旧 sidecar**） | 656.2 s（wall 656.41 s）；peak RSS 1.97 GB（load，不是推理） |
| post-change `--check`（final sidecar，热缓存） | 特化 0.0 s（跳过重编译）；wall 0.09 s；max RSS 21 MB（load-only） |
| 24L 热推理（layers 缓存热，S=8192） | **13.6 s**（24 层合计）；cls 0.01 s、mask 0.01 s、embed 0.15–0.31 s |
| 真实 CLI embed（final 4-role，缓存热） | load 0.0–0.1 s；infer **16.93 / 20.96 / 23.85 s**（3 次）；wall 21–24 s；max RSS **~2.0 GB（2,036–2,056 MB）**；peak footprint **~1.0 GB** |
| 4L 推理（S=8192，warm） | 2.66 s；wall 88.16 s（load 主导）；RSS 1.29 GB |
| prepost 冷加载 | 0.784 s；0 F32/0 拓扑 |
| mask f16 资产冷加载 | 0.53 s；RSS 408.6 MB |
| FP32 单层冷加载（对照） | 1.48 s；无 ANE 区域 |

- 首次/冷特化实测 **585.9 s（Python runtime）/ 656.2 s（旧 sidecar Swift CLI `--check`，load-only）**，约 9.8–10.9 min，是冷 load/特化上界，不是推理延迟；final sidecar 真实 embed 与 post-change `--check` 均已 PASS（上表为缓存热运行）；**656.2 s 是旧 sidecar 冷特化，不等于 final sidecar 冷启动，也不是推理延迟**。
- **未执行正式 powermetrics 基准/冷热分源统计**；真实 CLI embed 已有 3 次热运行记录（上表），但不是正式基准；上表只汇总已有实测，速度只记录、不作为交付门槛。详见 [perf record](../../research-evidence/bge-m3-2026-11-11/perf/PERF_RECORD_2026-11-12.md)。

## 6. 已知限制与未验证项

1. `embed` 非 fully ANE（word gather，上游 compiler/lowering 限制）；GPU/CPU 时间占比未测（无 profiler 数据）。交付口径是“24 层 + cls + 外部 mask full ANE，embed 部分放置”，不是整管线全 ANE。“唯一非 full 是 embed”仅指交付路径实际使用的 entrypoints；layers 自带的 int32 内嵌 mask entrypoint 也不是 full，但交付路径不使用它。
2. **exact 8192 真实 token 质量 FAIL**（2026-11-12 实测）：dense cos 0.9981、ColBERT mean 0.9941 / min 0.419、hidden 23.06 dB；短上下文（≤512 有效 token）仍 7/7 PASS。不得声称 complete-8192 质量；检索侧应使用 `retrieval_chunks` 分块。证据 `parity/results/exact8192_gate/RESULT.md`、Gate C §6。
3. sparse/ColBERT 头是 host CPU FP16 实现（官方权重），不是 ANE 头；端到端三头标 hybrid。
4. ColBERT 逐 token min 在长文本上对 fp16 实现选择敏感，仅作诊断；官方 HF-fp16 自身也不满足严格 min 门。
5. 正式 powermetrics 基准未跑；13.6 s 与真实 CLI infer 16.93–23.85 s 是记录值，不是性能承诺。
6. 冷启动成本高（首次 layers 特化约 9.8–10.9 min：585.9 s Python runtime / 656.2 s 旧 sidecar CLI `--check`；final sidecar 真实 embed 已 PASS，但为缓存热运行）；16 GiB 机器在磁盘/swap 紧张时会遇 `Failed to allocate memory for file backing`，这是资源失败而非 ANE 不支持；构建/冷测前必须检查磁盘与 swap。
7. 内部盘只保留源码/venv 等；`deployment/qwen3-0.6b/models` 与 `cache` 已外置为 symlink（外置卷 `internal-offload`），`downloads/` 已原样搬回内部。不要移动/删除这些目录或改 symlink。
8. builder sidecar 模板问题（entrypoints/task 标签）需在新构建后人工复核；#35 产物已修正。
9. `.aimodel` 内嵌 metadata 可能是旧 `full_8192` 镜像，不是权威；只读 bundle sidecar `metadata.json → contract`。
10. `retrieval_chunk_size=256` 是应用层检索策略，不是图内 q256，也不能替代完整 8192 上下文。
11. 24L 全量单资产 `bae130bc…` 无 ANE 区域，仅作 MPSGraph fallback/参考；F fallback 使用 int32 `full_build_hf_fp16`（`eeb08e9e…`），additive `eba6ed1c…` 仅 probe。
12. **mask 特化缓存损坏可致 `Foundation._GenericObjCError`**：2026-11-12 两次真实 embed（554.13 s、908.55 s）失败；根因是 mask 资产特化缓存损坏（Python 侧可复现，mask `main` 0.008 s 即失败）。归档 `coreai-cache-archive/` 下 mask 缓存条目并重新特化后恢复（冷 0.198 s / 热 0.012 s）。**不要删除缓存**；部署需保留“归档 mask 缓存并重新特化”的恢复步骤。
13. 一次真实 embed 运行报 `tokens=5` 且 dense vs HF cos 0.775；随后两次同命令均 tokens=4 且与参考一致，未复现，列为待观察异常。

## 7. 与 Qwen3 部署的关系

- **同一运行时，不同模型类型**：BGE-M3 与 Qwen3 都使用 `deployment/qwen3-0.6b/swift-cli` 的 `coreai` Release 与同一 venv；BGE-M3 是 `kind: embedding`，Qwen3 是 `kind: llm`，分别走 `coreai embed` 与 `coreai run/chat/serve`。BGE-M3 的交付不改变 Qwen3 的 ctx256 默认部署，也不替换其 bundle。
- **独立 bundle、独立进程**：BGE-M3 bundle 位于 `research-evidence/.../bge_m3_multi_asset_fp16`，未安装进默认 `deployment/qwen3-0.6b/models` catalog；通过 `--bundle <dir>` 直接使用。它与 Qwen3 模型服务不共享进程或缓存条目（特化按 `main.mlirb` SHA 区分）。
- **同一台 16 GiB / ANE 资源池**：两者都依赖 ANE 特化与统一内存；不要并行启动重负载加载/特化。BGE-M3 首次 layers 特化会占用 ANECompiler 与磁盘缓存，Qwen3 聊天服务应避开该窗口。
- Qwen3-Embedding 系列 bundle（`qwen3-embedding-0.6b-*`）是另一条独立 embedding 路线；本交付只描述 BGE-M3，不把两者混写。
- 应用侧：BGE-M3 的 dense 向量可直接用于本地检索；sparse/ColBERT 头在 host CPU；`--retrieval-chunks` 仅是应用层分块策略。

## 8. 证据索引

- 契约锚点：[bge-m3-bidi-tiled-contract.md](bge-m3-bidi-tiled-contract.md)；q256 语义：[bge-m3-q256-contract.md](bge-m3-q256-contract.md)；split bundle 设计：[bge-m3-layers-only-bundle.md](bge-m3-layers-only-bundle.md)。
- FULL ANE 上限与 FP32 探针：`research-evidence/bge-m3-2026-11-11/ane-compiler/ane-full-ceiling.md`。
- 24L 放置：`research-evidence/bge-m3-2026-11-11/asset-build/ANE_24L_SCALE_FINDING.md`；#35 计划与构建：`.../asset-build/BIDI_TILED_35_PLAN.md`。
- 质量：`research-evidence/bge-m3-2026-11-11/parity/results/24l_final_hf_gate/judge_fp16_stats_all7.json` 与 `judge_fp16_stats_all7_recheck.json`（当前 candidate）；同 padding 定因：`.../parity/results/padded_ref_8192/`（dense/sparse/ColBERT，无 hidden）；静态校验（current）：`.../parity/results/static_validation_42_aneclaimfix.json`；旧 maskrole 为历史。
- 4-role 真机：`.../parity/results/24l_final_hf_gate/roles4_mask/{manifest.json,compare_vs_3role.json}`。
- 性能记录：`research-evidence/bge-m3-2026-11-11/perf/PERF_RECORD_2026-11-12.md`；运行时字符串/测试记录：`.../perf/README.md`。
- 运行手册：`research-evidence/bge-m3-2026-11-11/parity/RUNBOOK.md`；构建手册：`.../asset-build/RUNBOOK.md`。
- **Gate C 最终验收报告：[GATE_C_REPORT.md](../../research-evidence/bge-m3-2026-11-11/gate-c/GATE_C_REPORT.md)（PASS（限定范围），2026-11-13 签署；条件见报告 §3/§4）。** Canonical 证据：[evidence-20261113T015952Z](../../research-evidence/bge-m3-2026-11-11/gate-c/evidence-20261113T015952Z/)（`summary.txt`、`embed_cold/warm`、`check.stdout`、`swift-test.log`、`release-identity.txt`）；纯冷失败与机制说明：[CANONICAL_RUN_NOTES_2026-11-13.md](../../research-evidence/bge-m3-2026-11-11/gate-c/CANONICAL_RUN_NOTES_2026-11-13.md)；会话内支持证据：`.../parity/results/logs/{swift_cli_embed_live*.log,cli_tok_1.*,cli_tok_2.*,swift_cli_check_postchange.log,swift_test_2026-11-12.log,swift_cli_embed_incident_2026-11-12.md}`。
