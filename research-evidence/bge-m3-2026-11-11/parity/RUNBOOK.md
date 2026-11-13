# BGE-M3 parity runbook（#25 dense / #26 sparse+ColBERT）

日期：2026-11-11 · owner：parity · 状态：脚本与判定器就绪；**本会话未加载资产、未跑推理**。
执行位置：**裸 Terminal，单会话、严格串行、同一时刻只允许一个模型进程**。与 #27 合并执行，perf 段在前（冷启动指标），parity 段在后（不看时延）。

## 0. 证据边界（先读）

| 层级 | 本会话已完成 | 说明 |
| --- | --- | --- |
| 参考/资产静态一致性 | **PASS**（144 项） | `results/static_validation.json`：参考 SHA、7 例 ids/mask/position 逐 id 复现、dense/colbert/sparse 契约、资产指纹与 24 层 distinct、bundle tokenizer 字节一致 |
| 判定器正确性 | **PASS** | 自检 ref-vs-ref 全 PASS；负例（dense 噪声 / sparse 0.9 缩放 / colbert 行取反 / 缺样本 / 缺 head）全部按预期 FAIL 或 UNVERIFIED |
| Core AI 数值 parity | **UNVERIFIED** | 需裸 Terminal 加载 `full_build_hf_fp16`；本会话明确未执行 |
| sparse/ColBERT 端到端 ANE | **UNVERIFIED（当前不存在）** | 资产只有 `embed/layer_00..23/cls`，无 head 图；#26 验证的是“ANE final hidden + 官方 FP16 CPU heads” |

**不得声称 ANE-first、全算子 ANE 或三头端到端 ANE。** preferred-ANE 加载成功不等于无分区回退；区域级证据归 #27。

**路径标注（2026-11-11 更新）**：当前 F 资产（int32 与 additive）是 **MPSGraph 路径，不是 ANE**；本 runbook 主路径的 F parity 只证明该路径的数值质量。ANE 候选是 **Q-B（Bidi q256）**，走 #35 新 SHA + #36 parity + #37 冷编译/ANE/perf，结果单独记，不与 F 混算。若同一合并窗口同时跑 #27 与 parity，`PARITY_BUNDLE` 必须与 #27 的 `BGE_BUNDLE` 一致；`run_bare_terminal.sh` 会在两者不一致时拒绝执行。

## 1. 固定输入

| 项 | 路径 / 值 |
| --- | --- |
| 资产 bundle | F 生产 fallback：`research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16`（int32、26 entrypoints、SHA `eeb08e9e…`）。`full_build_hf_fp16_additive`（SHA `eba6ed1c…`）只是 #33 probe，不得作基线。Q-B 生产目标用 `PARITY_BUNDLE=<#35 bundle>` |
| 主图 | `bge_m3_encoder_fp16.aimodel/main.mlirb` 629,754,162 B，SHA-256 `eeb08e9e…`（完整值见 `bundle_manifest.json`） |
| 词表 | `word_embeddings_fp16.bin` 512,004,096 B，SHA-256 `5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f` |
| tokenizer | `full_build_hf_fp16/tokenizer/`（fast；与生成参考的 `hf-config` **逐字节相同**，SHA 已由 `validate_reference.py` 校验） |
| 参考向量 | `research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json`，1.72 MB，SHA-256 `f73349d4e8db065cc92da02a7e8a67cd353bda1f6e739e5293df45a03f8f9589` |
| 权重 | `downloads/bge-m3/model/pytorch_model.bin` 2,271,145,830 B，SHA-256 `b5e0ce34…`（账本 `downloads/bge-m3/download-ledger.json`） |
| head 权重 | `hf-config/colbert_linear.pt`（FP16 1024×1024+bias）、`sparse_linear.pt`（FP16 1×1024+bias） |
| 7 个样例 | empty `[0,2]`；en_short 4；zh_short 32(pad)；control_chars 5；rare_han 4；mixed 64(pad)；zh_long 512（右截断保留 EOS） |

## 2. 为什么主路径是 Swift dump，而不是直接跑 CLI

1. **固定 S=8192**：`BgeEmbeddingModel` 强制 `paddedLength == 8192`；参考样例长度 2..512。CLI 每次 `prepare(text, truncation:.truncate)` 都会 pad 到 8192，无法对齐参考长度，也无法为 `zh_long` 固定 `maxLength=512`（CLI 会重新编码约 726 token）。
2. **sparse/ColBERT 需要 final hidden**：CLI 只打印 dense；`BgeEmbeddingResult.hiddenStates` 在 API 内已保留但未导出。parity dump 测试直接调用 `BgeEmbeddingModel.embed()`，一次加载资产，输出 dense + final hidden。
3. **空串**：CLI 对空文本 trim 后报 `embed 需要文本`，无法覆盖参考的 `empty=[0,2]`；dump 走 tokenizer API，可覆盖。这是 CLI 接口限制，不通过改模型代码规避。

## 3. 执行方式

推荐使用 `run_bare_terminal.sh`（复制/perf 段填入后执行）：

```bash
cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/parity
# 先把 perf #27 的命令粘贴到脚本中的 “PASTE PERF #27 COMMANDS HERE” 标记处：
#   cd "$ROOT/research-evidence/bge-m3-2026-11-11/perf" && bash measure_bge_perf.sh
# perf 结束后先核对 perf/run-<ts>/post_state.txt（swap/vm_stat/coreai/powermetrics）
bash run_bare_terminal.sh 2>&1 | tee results/logs/run_bare_terminal.log
```

脚本严格串行：preflight → **Swift 测试编译（不加载模型）** → **perf 段** → 静态复核 → Swift dump（一次资产加载）→ host heads（CPU）→ judge →（可选）8192 exact 参考 →（可选）CLI smoke。编译必须放在任何模型 load 之前，避免编译负载叠加到 perf 的 load/采样或 parity 的加载。

单独执行各段的等价命令：

```bash
ROOT=/Users/TrustedInstaller/Documents/CoreAI
E=$ROOT/research-evidence/bge-m3-2026-11-11
PARITY=$E/parity
BUNDLE=$E/asset-build/full_build_hf_fp16
REF=$E/ref-impl/results/bge_m3_reference_fp16.json
SWIFTCLI=$ROOT/deployment/qwen3-0.6b/swift-cli
PY=$ROOT/deployment/qwen3-0.6b/venv/bin/python
LOGS=$PARITY/results/logs; mkdir -p "$LOGS" "$PARITY/results/ane_dump"

# 1) 静态复核（不加载资产）
"$PY" "$PARITY/validate_reference.py" 2>&1 | tee "$LOGS/static_validation.log"

# 2a) 先编译测试目标（不加载模型；必须在 perf 段之前完成）
cp "$PARITY/BgeParityDumpTests.swift" "$SWIFTCLI/Tests/coreaiTests/"
swift build --package-path "$SWIFTCLI" --scratch-path "$SWIFTCLI/.build/out" \
  --build-tests 2>&1 | tee "$LOGS/parity_test_build.log"

# 2b) ANE dump（一次资产加载；约 7×(S=8192) 次推理 + 可选 boundary；--skip-build）
COREAI_BGE_PARITY_DUMP=1 \
COREAI_BGE_PARITY_BUNDLE="$BUNDLE" \
COREAI_BGE_PARITY_TOKENIZER="$BUNDLE/tokenizer" \
COREAI_BGE_PARITY_REF="$REF" \
COREAI_BGE_PARITY_OUT="$PARITY/results/ane_dump" \
COREAI_BGE_PARITY_COMPUTE=ane \
COREAI_BGE_PARITY_BOUNDARY8192=1 \
swift test --package-path "$SWIFTCLI" --scratch-path "$SWIFTCLI/.build/out" \
  --skip-build --filter BgeParityDumpTests 2>&1 | tee "$LOGS/parity_dump.log"

# 3) 官方 FP16 head 用 CPU 作用于 ANE hidden（不加载资产）
"$PY" "$PARITY/host_heads_candidate.py" --ref "$REF" \
  --manifest "$PARITY/results/ane_dump/manifest.json" \
  --out "$PARITY/results/candidate_full.json" 2>&1 | tee "$LOGS/host_heads.log"

# 4) 判定（cross-padding 容差；exact 保持 UNVERIFIED）
"$PY" "$PARITY/judge.py" --ref "$REF" \
  --candidate "$PARITY/results/candidate_full.json" --mode cross-pad \
  --out "$PARITY/results/judge_cross_pad.json" 2>&1 | tee "$LOGS/judge_cross_pad.log"
```

注意：`BgeParityDumpTests.swift` 本会话只做了 `swiftc -parse` 语法检查，未做类型检查/编译（避免与 #33 的 ANE delegate 攻坚抢构建资源）。`swift test` 会先编译测试目标；若编译失败，不会加载资产。编译通过后才会进入一次资产加载与 7 例推理。

预期输出/检查点：

- dump manifest：`tokenizer_all_match=true`；每例 `token_count == valid_tokens`、`position_max == valid_tokens+1`、`dense_norm ∈ (0.99,1.01)`；7 个 `hidden_*.f16` 每个 16,777,216 B。
- `candidate_full.json`：每例含 `dense` + `sparse` + `colbert`；colbert 行数 = `valid_tokens-1`。
- judge：`summary.overall.FAIL=0`；`exact_parity=UNVERIFIED`（cross-pad 模式固定如此）；各 head 的 PASS/UNVERIFIED 计数。
- 日志：`results/logs/{preflight,static_validation,parity_dump,host_heads,judge_cross_pad}.log`。

## 4. 阈值（判定器内置）

| head | cross-padding（主路径） | same-padding（可选 8192 参考） |
| --- | --- | --- |
| dense | cosine ≥ **0.999**；max_abs ≤ **0.06**；PSNR(peak=1) ≥ **50 dB** | cosine ≥ **0.9999**；max_abs ≤ **0.01**；PSNR ≥ **50 dB** |
| sparse | score_ratio（dot/self_ref）∈ [0.99,1.01]；self_ratio ∈ [0.98,1.02]；jaccard ≥ 0.98；cosine ≥ 0.999；公共 key max_abs ≤ 0.01；全词表 PSNR ≥ 50 dB（权重未归一化，PSNR 对尺度敏感） | 同左（padding 不影响聚合规则） |
| ColBERT | 逐 token cosine min ≥ 0.999，mean ≥ 0.9995；max_abs ≤ 0.06；PSNR ≥ **50 dB**；行数 = valid-1；记录 MaxSim 差 | min ≥ 0.9999，mean ≥ 0.99995；max_abs ≤ 0.01；PSNR ≥ 50 dB |

PSNR 约定：`10*log10(1/MSE)`，peak=1.0（与 #8 probe 一致）。Bidi vs F（同一输入、同一 tiling 语义）可按 #7 的更严阈值：PSNR ≥ **60 dB**、cosine ≥ **0.99999**，用 `judge.py --dense-psnr-min 60 --dense-cosine-min 0.99999` 覆盖。

依据：FP16 下同一内容 pad 到不同长度实测 dense max_abs 可达 **0.046**（#12）；cross-padding 走廊不能用于宣称 exact parity。token_type 折叠的影响（dense cosine 0.9959–0.9998）会落在走廊外，应判 **FAIL**，而不是用容差掩盖。

## 5. 8192 边界

主路径每例都在 **S=8192** 图上执行（真实 8192 图；不是 512 静态桶）：

- 参考样例的 valid token 2..512，pad 到 8192；**这是 cross-padding 数值比较**。
- `COREAI_BGE_PARITY_BOUNDARY8192=1` 追加一例 **8192 有效 token**：检查 `tokenCount=8192`、`position_max=8193`、dense 有限且单位范数；只有运行时边界，**没有 HF 数值参考** → 数值 parity 仍 UNVERIFIED。
- 若需要 **exact same-padding** 数值：必须另生成 S=8192 的 HF 参考，重步骤，默认不在主路径：

```bash
# HEAVY：eager attention 在 8192 下每层 scores ~2.15 GB；峰值 4–8 GB，数十分钟/样例
RUN_HEAVY_8192=1 bash run_bare_terminal.sh
# 等价：
"$PY" "$PARITY/generate_ref_8192.py" --model-dir "$ROOT/downloads/bge-m3/model" \
  --source-ref "$REF" --ids en_short,mixed --acknowledge-heavy \
  --out "$PARITY/results/bge_m3_reference_fp16_pad8192.json" \
  2>&1 | tee "$LOGS/generate_ref_8192.log"
"$PY" "$PARITY/judge.py" --ref "$PARITY/results/bge_m3_reference_fp16_pad8192.json" \
  --candidate "$PARITY/results/candidate_full.json" --mode same-pad \
  --out "$PARITY/results/judge_same_pad.json" 2>&1 | tee "$LOGS/judge_same_pad.log"
```

## 5b. 预计时长与内存（估计；以实测为准）

| 段 | 预计 | 依据 |
| --- | --- | --- |
| Swift 测试编译（不加载模型） | 1–3 min（增量；未实测） | 首次 `swift build --build-tests`；失败不会加载资产 |
| parity dump：26 函数 load | 热缓存数秒–数十秒；冷命名空间可能 ~218 s | #19 load-only 实测 `total_s=217.8`、RSS 51.4→2190.3 MB；`layer_00` 缓存命中 8.964 s / 1239.9 MB |
| parity dump：7×(S=8192) + 可选 boundary | 估计 5–15 min（推理时长未知，等 #27） | 每例一次 full-context 前向；不含 perf 的时延结论 |
| parity dump 峰值 RSS | 估计 2.2–3.0 GB | 资产 load-only 实测 2.19 GB + hidden/输出缓冲（每例 16 MB） |
| host heads + judge（CPU） | 1–2 min，< 2 GB | 只加载 2 MB head 权重与 16 MB hidden/例 |
| CLI smoke（可选） | 额外一次 load + 1 次推理 | 每次 CLI 独立进程 |
| same-pad 8192 HF 参考（可选重） | 4–8 GB；数十分钟/样例 | eager attention `(1,16,8192,8192)` fp16 ≈2.15 GB/层 |

输出磁盘：`ane_dump` ≈112 MB（7×16 MB hidden + dense/manifest）；`candidate_full.json` ≈数 MB（colbert 只存有效行）；日志 <5 MB。

## 6. q256 边界（应用层，非模型契约）

`retrieval_chunk_size=256` 是检索侧分块（metadata `retrieval_chunk_scope=application`），不是图内 query tile；资产仍是 `full_8192 / single_call_full_context`。

已定义但**未执行**的检查（需额外 CLI 加载，不使用主路径）：

```bash
# 同一短文本，普通模式与 chunk 模式应产生逐位相同的 dense（单 chunk 时为同一输入）
COREAI_ROOT="$PARITY/results/cli_root" "$CLI" embed bge-m3-ctx8192 \
  --table "$BUNDLE/word_embeddings_fp16.bin" --tokenizer "$BUNDLE/tokenizer" -- "Hello world"
COREAI_ROOT="$PARITY/results/cli_root" "$CLI" embed bge-m3-ctx8192 \
  --table "$BUNDLE/word_embeddings_fp16.bin" --tokenizer "$BUNDLE/tokenizer" \
  --retrieval-chunks 256 -- "Hello world"
```

多 chunk 的 HF 参考需要 chunk 文本导出（当前未实现），因此多块 q256 数值 parity 标 **UNVERIFIED**；不得把分块向量当作整篇 8192 向量。`cli_root` 的 symlink 准备见 `run_bare_terminal.sh` 第 6 段。

## 7. 已知差异与解释

| 现象 | 处理 |
| --- | --- |
| CLI 空串被拒绝 | **接口限制**；dump 路径覆盖 empty。CLI 路径该例 UNVERIFIED，不修改模型代码规避 |
| CLI 无法固定 `maxLength=512` 编码 zh_long | CLI 会编码约 726 token；主路径用 tokenizer API 固定到参考 512。CLI 只做 smoke，不做数值 parity |
| 参考样例长度 ≠ 8192 | 必然 cross-padding；exact parity 只能靠可选 8192 参考 |
| 参考 colbert 含 pad 零行 | judge 只比前 `valid_tokens-1` 行；候选按公开 API 只存有效行 |
| token_type 非零 | 资产已保留（abs_max 0.199584961）；折叠会导致 dense 偏差并在 cross-pad 走廊外 FAIL |
| FP16 normalize 的零向量 NaN | 参考与 host heads 都是“先 normalize 后置零 pad 行”；只比较有效行 |

## 8. 失败处理

- 任何阶段失败：保留 `results/ane_dump/`、`results/logs/`、`candidate_full.json`、judge JSON；不自动重试。
- `tokenizer_all_match=false`：停止数值判定，先把 mismatch 报给 runtime-cli（tokenizer 层问题，不是 ANE 数值问题）。
- `same-pad FAIL`：是真实 parity 失败，不能用 pad 方差解释。
- OOM/compressor：确认进程退出，记录 swap/RSS，改到单独裸 Terminal 会话；不要并发重跑。

## 9. Q-B（Bidi tiled）质量验证（#25/#26/#36 最终目标）

用户已 pivot 到 Q-B：质量目标资产是 #35 新 SHA（`PARITY_BUNDLE` 指向它），F/MPSGraph 仅作参考。用户优先级（覆盖速度门禁）：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确图内 tiling 可接受）> 速度**；速度只记录、不作拒绝条件，F/MPSGraph 仅无 full-ANE 路径时 fallback。Q-B 接口已选 **A=27 additive_f16**：mask entrypoint 输出 f16 `(1,S,1,1)`，与当前 Swift runtime 兼容（B=26 已拒绝）。合并窗口顺序（与 perf 对齐）：**parser Release（已完成 19:08:06）→ #35/#38/#39 → #27 → #36 parity**。Release gate 证据：`results/logs/runtime_release_gate.log`（strings 含 query_tile/bidi_tiled，implementation.json=0）；执行 Q-B dump 前仍记录一次。门槛 = **ANE 结构 + parity**；延迟单列。按 team-lead 最终裁决 A：bundle `metadata.json.contract` 是权威，写 `attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、`mask_layout`；`.aimodel` 内嵌 full_8192 仅非权威镜像；**不使用 implementation.json**。等 runtime-cli tests→Release（parser 接受 query_tile）。

两次串行 dump（F 在前，Q-B 在后，各自一次 load；`PARITY_TAG` 区分输出）：

```bash
ROOT=/Users/TrustedInstaller/Documents/CoreAI
E=$ROOT/research-evidence/bge-m3-2026-11-11
PARITY=$E/parity
PY=$ROOT/deployment/qwen3-0.6b/venv/bin/python
REF=$E/ref-impl/results/bge_m3_reference_fp16.json
cd "$PARITY"

# F 生产基线（MPSGraph；仅用于 Q-B vs F 参考）
PARITY_BUNDLE=$E/asset-build/full_build_hf_fp16 PARITY_TAG=f PARITY_BOUNDARY8192=0 \
  bash run_bare_terminal.sh

# Release gate（team-lead 要求）：核对 runtime-cli Release 时间戳/strings
stat -f '%Sm %N' "$ROOT/deployment/qwen3-0.6b/swift-cli/.build/out/release/coreai" \
  2>&1 | tee results/logs/runtime_release_gate.log
strings "$ROOT/deployment/qwen3-0.6b/swift-cli/.build/out/release/coreai" \
  | grep -i query_tile | head -10 | tee -a results/logs/runtime_release_gate.log

# Q-B（ANE；等 #35 + runtime-cli Release；sidecar contract 权威，接受 query_tile）
PARITY_BUNDLE=<Q-B bundle> PARITY_TAG=qb PARITY_BOUNDARY8192=1 \
PARITY_TOKENIZER=<Q-B bundle 的 tokenizer 目录；若未内置用 $E/hf-config> \
  bash run_bare_terminal.sh

# ① 实现 parity：Q-B vs F（同 ids/mask、S=8192；PSNR≥60、cos≥0.99999）
"$PY" "$PARITY/compare_candidates.py" \
  --f results/candidate_f.json --q results/candidate_qb.json \
  --out results/judge_qb_vs_f.json

# ② Q-B vs HF（≤512 valid，cross-padding 容差）
"$PY" "$PARITY/judge.py" --ref "$REF" --candidate results/candidate_qb.json \
  --mode cross-pad --out results/judge_qb_vs_hf.json
```

- Q-B 若被 Swift runtime 拒绝（metadata/mask 兼容问题），立即报 architect-lead；fallback 为 `run_bidi_asset.py`（asset-level、hybrid heads、非 CLI 集成证据）。
- exact 8192 仍需可选 S=8192 HF 参考；否则 UNVERIFIED。sparse/ColBERT 始终标 **hybrid**。
- **最终多资产 bundle #42（2026-11-12 mask role 更新）**：`asset-build/bge_m3_multi_asset_fp16`（`assets.roles` 4 项：embed/cls→prepost、layers→layers、mask→`assets/mask.aimodel`；layers SHA ba55af2c、prepost 076960b0、mask main defe278a（1052 B，`attention_mask_f16`→`additive_mask`）；layers 24/24 fully，prepost 仅 cls fully、embed 部分）。mask dtype metadata 已修正（`mask_entrypoint_input_dtype=int32`、`layer_mask_input_dtype=fp16_additive`）。**metadata SHA `8fb081fb…`、manifest SHA `c951970e…`（14 files / 1,158,117,781 B）**（2026-11-12 10:45 sidecar freeze）；旧 `1db1aa7b…`/`9182e25f…`（1,158,117,487 B）及更早的 `6671dc98…`/`4cdaeb59…` 已过期。`role_assets.prepost.fully_placed_on_ane` 已由 true 修正为 false（per-function：cls fully/noGPU、embed 部分）；资产二进制未改；静态校验在当前 bundle 重跑 **158 PASS**（`results/static_validation_42_aneclaimfix.json`；旧 maskrole validator 证据保留）。最终 parity 设 `PARITY_BUNDLE` 指向 #42，bundle 自带 `tokenizer/`；bundle contract 的 `entrypoints` 只描述 layers role（`layer_NN`/`mask`），embed/cls 在 prepost 资产内。**runtime #41 Release `21:50:54` 为历史版本，已被 `00:25:44` 替换**：历史 describe-only 38/38（二手记录），roles/dedupe/functions/mask descriptor 校验通过（未 load）；strings 含 `assets.roles`/`BgeAssetRoles`/`query_tile`。**4-role Python load/推理已完成；旧 sidecar CLI `--check` 已完成 load-only 检查；final sidecar CLI infer 仍 pending。** 裸 Terminal 仅用于重负载复测；layer-level B 参考仍 bae130bc。
- 详细矩阵与命令见 `BIDI_PARITY_PLAN.md`。

## 10. 4L HF 中间门 — 下一轮执行（当前不跑）

本轮已在 GO 下完成 **4L 资产 dump**（`74cb65bc`，zh_long）：wall 88.16 s、infer 2.66 s、RSS 1285.8 MB、dense norm 1.000524、无 NaN；产物 `results/4l_hf_gate/`。随后用 shipped 24L ref JSON 比较得到 dense cos 0.221 —— **基线错误，不是 4L 失败**（4L 资产 vs 24L 参考无效）。architect 已将 H2H HF parity 移到下一轮，当前范围收口为 ANE 结构。

下一轮（裸 Terminal、单进程；先查 swap/磁盘；预计 HF 参考 1.5–2 GB）：
```bash
# 1) HF 4-layer fp32 reference (<=512, zh_long)
deployment/qwen3-0.6b/venv/bin/python \
  research-evidence/bge-m3-2026-11-11/parity/hf_4l_ref.py --samples zh_long \
  --out research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/hf_ref

# 2) CLS/sparse/ColBERT judge vs the 4L reference (NOT the 24L ref JSON)
deployment/qwen3-0.6b/venv/bin/python \
  research-evidence/bge-m3-2026-11-11/parity/judge.py \
  --ref research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/hf_ref/ref4l.json \
  --candidate research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/candidate.json \
  --mode cross-pad --dense-cosine-min 0.9999 \
  --out research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/judge_4l.json

# 3) valid-token hidden PSNR >= 50
deployment/qwen3-0.6b/venv/bin/python \
  research-evidence/bge-m3-2026-11-11/parity/judge_hidden.py \
  --manifest research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/manifest.json \
  --hf-dir research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/hf_ref \
  --out research-evidence/bge-m3-2026-11-11/parity/results/4l_hf_gate/hidden_4l.json
```
门槛：CLS cos ≥0.9999、hidden PSNR ≥50、无 NaN/Inf；通过后才生成 24L HF 参考；exact 8192 UNVERIFIED。`STATUS.json` 已标注当前 partial/无效基线。
