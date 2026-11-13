# Q-B (Bidi tiled) parity 计划（#25/#26/#36）

日期：2026-11-11 · owner：parity · 状态：脚本就绪；**parser Release 已完成（19:08:06，strings 含 query_tile/bidi_tiled，implementation.json=0）**，现在只等 #35 新资产与 GO。本会话未加载资产。以下按 team-lead 最终裁决 A（B 已撤销）：sidecar `metadata.json → contract` 为权威，不使用 `implementation.json`。

## 1. 目标与资产身份

| 角色 | 资产 | 说明 |
| --- | --- | --- |
| 质量目标 | **Q-B Bidi tiled**（#35 新 SHA；若最终以 #39 目录交付，用 `PARITY_BUNDLE` 指向实际 bundle） | ANE 主候选；bundle `metadata.json.contract` 为权威：`attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、`mask_layout`。`.aimodel` 内嵌 `full_8192` 仅非权威镜像。parser 必须接受 query_tile；等 runtime-cli tests→Release |
| F 参考 | `asset-build/full_build_hf_fp16`（int32、26 entrypoints、main.mlirb SHA `eeb08e9e…`） | **生产 fallback**；F parity 只作参考，不替代 Q-B |
| 禁止作基线 | `full_build_hf_fp16_additive`（27、mask entrypoint、SHA `eba6ed1c…`） | 仅 #33 probe 变体 |
| HF 参考 | `ref-impl/results/bge_m3_reference_fp16.json`（SHA `f73349d4…`） | 7 例，最长 512 valid |

用户优先级（2026-11-11，覆盖速度门禁）：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确的图内 tiling 可接受）> 速度**。速度只记录，不作拒绝条件；F/MPSGraph 仅在无 full-ANE 路径时作 fallback；不得为速度牺牲 full ANE。Q-B A 与 C 均按“full ANE + 质量”评估；C 修复后 parity 达标可优先于 Q-B。不得声称 ANE-first；区域/驻留证据归 #37。

### ANE 结构状态与多资产方向（与 parity 分开记录，2026-11-11）

- **24L 全量资产** `bae130bc`（27 entrypoints）：27/27 load，但 manifest 无 ANE 区域（`ANERegionsHash` 第二段空，`fullyPlacedOnANE=0`；`ANECCompile FAILED=0`）→ 只能作 MPSGraph fallback/parity 参考。
- **24L layers-only 资产** `ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56`（mask + layer_00..23，25 entrypoints，路径 `asset-build/full_build_hf_fp16_bidi_tiled_layers24_verify/`）：`fullyPlacedOnANE=24`、`noGPUActivity=24`、ANERegionsHash 非空；F32=3、topo=0、`ANECCompile FAILED=0`；cold 635.3 s / RSS 2.27 GB。**当前 ANE 交付目标**。
  - 该资产契约 **S=8192**（layer 输入 hidden `(1,1024,1,8192)`、mask `(1,8192,1,1)`；metadata context_length=8192），**不能直接做 S=1024 parity**。
- **4L 资产** `74cb65bc`（embed/mask/layer00-03/cls）：fully ANE，context 99.9 s。
- **embed-only** `c6b0982b`：有非空 ANE region（`ane.calleeName=1`）但 `fullyPlacedOnANE=0`；cls 未单独测。
- 交付可能改为**多资产**：layers-only（fully ANE）+ embed/cls 独立，需要 runtime 编排。因此 #36 将变为**多资产管线 vs 24L 全量 MPSGraph 资产/HF**，不再假设单 27-entrypoint 资产；等 team-lead/用户批准与 runtime 就绪后再跑。
- **最终多资产 bundle（#42，2026-11-12 mask role 更新；2026-11-12 10:45 sidecar freeze）**：`asset-build/bge_m3_multi_asset_fp16`，roles 4 项 embed/cls→prepost、layers→layers、mask→`assets/mask.aimodel`；layers 24/24 fully，prepost 仅 cls fully、embed 部分；contract query_tile/A；main SHA layers `ba55af2c` / prepost `076960b0` / mask `defe278a`（1052 B）。mask dtype metadata 已修正（int32/additive_f16）；**metadata `8fb081fb…`、manifest `c951970e…`（14 files/1,158,117,781 B）**；旧 `1db1aa7b…`/`9182e25f…`（1,158,117,487 B）及更早 `6671dc98…`/`4cdaeb59…` 为历史。`role_assets.prepost.fully_placed_on_ane` true→false（per-function：cls fully/noGPU、embed 部分）；资产二进制未改；静态校验 **158 PASS**（`static_validation_42_aneclaimfix.json`；旧 maskrole 为历史）。**runtime #41 Release `21:50:54` 为历史版本（已被 `00:25:44` 替换）**：历史 describe-only 38/38（二手记录）；当前 39/39（原始日志 `parity/results/logs/swift_test_2026-11-12.log`；2 skipped，exit 0）。旧 sidecar CLI `--check` 已完成 load-only 检查（656.2 s，非 infer）；**final sidecar 真实 embed 与 post-change `--check` 均已 PASS（check 热缓存 0.0 s 特化 / wall 0.09 s / RSS 21 MB；embed compute=ANE、infer 16.93–23.85 s、dense vs HF en_short cos 0.9999864）**；656.2 s 是旧 sidecar 冷特化，不等于 final 冷启动/推理延迟。后续 F/Q-B parity 使用该 bundle，`PARITY_BUNDLE` 与 #27 的 `BGE_BUNDLE` 一致，顺序 #27→gate→parity，不并发。
- **分进程 layer_00 资产对资产 parity（2026-11-11 已跑）**：A=layers-only ba55af2c（layer_00 0.56 s，总 538 s，RSS 1205.8 MB）；B=24L full bae130bc（1.17 s，总 9.1 s，RSS 1331.3 MB）；两资产 mask 与本地 additive 均 max_abs=0。比较：PSNR **58.88 dB**、cos_mean **0.99999863**、cos_min 0.99999642、max_abs 0.042969 → **严格 60/0.99999 FAIL（PSNR 差 1.12 dB），Gate A 最低 50 dB PASS**。这是 ANE（layers-only）vs MPSGraph（full）的执行引擎 FP16 差异，**不是 HF parity**；24L 结果待决定。证据：`results/layers_vs_full_layer00_s8192.json`。
- 旧 torch Q-B S=8192 L1 尝试已标 failed/aborted（无 JSON；资产层 1.42 s 正常，torch 阶段被停止）；不再跑 24L torch 8192 参考。证据：`results/layers24_asset_vs_torch_L1.failed.json`。
- **4L HF 中间门（evidence PASS；exact 8192 UNVERIFIED，2026-11-11）**：4L fully-ANE 资产 `74cb65bc` 完成 zh_long dump：wall 88.16 s、infer 2.66 s、RSS 1285.8 MB、dense norm 1.000524、无 NaN；`results/4l_hf_gate/`。team-lead 运行 HF 4L fp32 参考 + judge：dense PASS cos 0.9999986/85.2 dB；sparse PASS cos 0.999998/jac1.0；colbert PASS tokcos_min 0.9999797/79.9 dB；hidden PASS 51.84 dB/cos_mean 0.99999571（硬门 50，目标 55 未到）。证据 `judge_4l.json`/`judge_hidden_4l.json`/`hf_ref/ref4l.json`（SHA 见 STATUS.json）。与 shipped 24L ref JSON 的 0.221 是**无效基线**。architect 已核对证据并更正为 **4L intermediate PASS（cross-pad）**；24L HF 已由 team-lead 完成 7 样本运行（见下条），Gate C 因 zh_long ColBERT min 未通过（历史 strict 口径；最终 fp16-stats 7/7 PASS，见 `judge_fp16_stats_all7_recheck.json`）。
- **下一步诊断（architect 提议，待 team-lead GO；裸 Terminal、单进程）**：
  1) same-engine：A layers-only 资产用 `--compute cpu` 跑 layer_00，比较 A-ANE vs A-CPU（归因引擎 vs 导出）；再比较 A-CPU vs B-MPSGraph。
  2) 24L split：A/B 各 `--max-layers 24 --per-layer-dir ...`，`compare-series` 输出每层 + final hidden + host CLS（position 0 + L2）。
  3) 阈值双记：同引擎导出严格 60/0.99999；跨引擎分层 hidden ≥50 dB、CLS cos ≥0.9999/0.99999（待 team-lead 定稿）。
  命令：`layers_vs_full_s8192.py run/compare/compare-series`；预计 A ~550 s、B ~40 s、RSS 1.2–1.3 GB/进程。
- **最终 #42 24L zh_long 端到端 parity 尝试被资源守卫停止（2026-11-11，已被取代）**：Swift 测试目标编译成功；运行时加载即触发 ANECompiler CPU 49.1%，internal disk free 跌至 **142 MB**、swap free **202.5 MB**，按停止条件杀掉 xctest，无样本输出。停止后 disk 1.7 GiB、swap free 136 MB、ANECompiler 空闲。证据 `results/24l_final_hf_gate/FAILED_resource_stop.json`；不是 parity 结果。该停止已被 team-lead 后续 7 样本成功运行取代；`python/FAILED_recompile_stop.json` 标 SUPERSEDED。
- **最终 #42 24L 7 样本 HF parity（team-lead 完成，2026-11-11）**：Python runtime，layers 特化 585.9 s（cache key 未命中的预期重编译）、24 层推理 13.6 s。**dense/sparse 7/7 PASS**；empty/en_short/zh_short/control_chars/rare_han/mixed 三头全 PASS；**仅 zh_long ColBERT FAIL**（tokcos_min 0.9313445、mean 0.9994117、PSNR 59.40、max_abs 0.03949）。MPSGraph 对照 zh_long ColBERT 也 FAIL min 0.9801365/mean 0.9998821 → 非 ANE 独有，ANE min 更低。exact 8192 UNVERIFIED；逐样本 `*/judge.json` 为矩阵（聚合 `judge_24l.json` 仅含 zh_long，其余 6 样本 UNVERIFIED）。Gate C 未通过，dense/sparse PASS。
- 当前暂停所有新重负载 parity（C vs F / 多资产链）；**不声称 ANE-first；不删除/移动缓存。**

### 分层阈值（PROPOSAL，待 team-lead 定稿；不覆盖现有严格阈值）

| 项 | 建议阈值 |
| --- | --- |
| 1L fp32 | PSNR ≥ **60 dB**，cos ≥ 0.99999 |
| 1L fp16 | PSNR ≥ **55 dB** |
| 4L fp32 | PSNR ≥ **55 dB** |
| 4L fp16 | PSNR ≥ **50 dB** |
| cosine | ≥ 0.99999（1L）/ ≥ 0.9999（4L） |
| C vs A/F | PSNR 差 ≤ **0.5 dB** |
| 最终 #25/#36 vs HF fp32 | CLS cos ≥ 0.9999；hidden PSNR ≥ 50 dB；dense/sparse/colbert 指标另行记录 |

状态：**proposal**；team-lead 未定稿前，报告同时保留原有 50 dB 最低 / 60 dB 严格双记。速度不作门槛。

### 已有预检输入（2026-11-11，不得当作最终 parity 结论）

- `results/inputs/qb_parity_report_vs_hf_s1024.json`（源 `graph-export/qb_parity_report.json`，SHA `b5e8c34c…`）：Q-B A（bidi_tiled q256）**层模拟 vs HF**，S=1024/valid=896：
  - 1L fp16：PSNR 59.75 dB，cos 0.99999917；1L fp32：62.97 dB，0.99999970。
  - 4L fp16：PSNR 56.09 dB，cos 0.99999839；4L fp32：58.35 dB，0.99999905。
  - **严格 60 dB/0.99999：4L FAIL，1L PSNR 略低于 60；Gate A 最低 50 dB：PASS**。
  - 24L **UNVERIFIED**；这是层模拟，不是 #35 资产 runtime，也不是 dense CLS/sparse/ColBERT。**不得写 parity 通过**。
  - 摘要：`results/qb_vs_hf_preliminary_summary.json`。
- `results/inputs/qb_vs_f_layer_report_graph_export.json`（源 `graph-export/qb_vs_f_report.json`，SHA `1c1bc49e…`）：**Q-B vs F 层模拟**（同真实权重/hidden/int32 mask，S=1024）：
  - 1L fp16：69.48 dB，cos 1.0；4L fp16：62.82 dB，cos 0.99999905；fp32 1L 134.12 / 4L 127.98 dB，cos 1.0。
  - **严格 60 dB/0.99999：1L/4L 均 PASS**（实现 parity）；不是资产级、不是 24L。
- `results/f_vs_hf_layer_report.json`（F vs HF 校准，`f_vs_hf_parity.py`，同 hidden/mask）：1L fp16 **59.65 dB / cos 0.99999917**；4L fp16 **55.91 dB / cos 0.99999827**。
  - 与 Q-B vs HF（59.75 / 56.09）相差 ~0.2 dB → **56–59 dB 是共享 FP16 累积，不是 Q-B 实现缺陷**。
  - **HF 绝对误差不写 parity 通过**；exact 8192 UNVERIFIED。
  - 汇总：`results/layer_calibration_summary.json`。
- C vs F：**UNVERIFIED**。C 修复后 vs HF 报告 fp32 62.98 dB/cos 0.9999998（PASS strict）、fp16 59.70/cos 0.9999992（PSNR 差 0.3 dB，不单独淘汰）；但当前 `coreai_models` 源拒绝 `attention_mode=vec_blocked`，等 graph-export 新 SHA/实现后再跑 C vs F。资产级 ① 仍需 #35 后按 RUNBOOK 执行。

### 候选与目标切换（2026-11-11）

#34 pilot 现包含三候选；parity 目标是最终胜出并由 user 确认契约的资产：

| 候选 | 契约 | mask | 状态 |
| --- | --- | --- | --- |
| Q-B（Bidi q256） | sidecar `query_tile/in_graph/8192/single_call` | **A=27 additive_f16 已选定**：mask entrypoint 输出 f16 `(1,S,1,1)`；B=26 拒绝 | 真权重单层 fully ANE；等 #35 |
| C（vec-blocked full-8192） | full-8192 | `(1,S,1,1)` | 旧 7 dB 作废（scale bug 修复）；修复后 vs HF S=1024：fp32 62.98/cos 0.9999998 PASS strict；fp16 59.70/cos 0.9999992（差 0.3 dB，不单独淘汰）。standalone layer_00 asset 当前 main SHA **c6b31983…**（25.27 MB，S=8192/valid=7168；`382878…` 为旧值）；C vs F attempt 1 在 `AIModel.load` wrapper 上失败（Foundation error 0，390.8 s / RSS 523 MB，无输出，不作 parity 结论）；ane-compiler 确认唯一可用路径为 **`AIModelAsset.load(...).executable(opts)`**（该 asset cold 103.51 s、warm 多次成功），脚本已采用；等裸 Terminal 低内存窗口重试 |

若 C 胜出并确认契约切换：#36/#25/#26 目标改为 C，harness 不变，只把 `PARITY_BUNDLE` 指向 C；C 的 mask `(1,S,1,1)` 与当前 Swift runtime 兼容，A 路径不需要 metadata/query_tile 前提。F 参考资产身份不变。当前等 #34 三候选对比，不提前跑。

## 2. 质量矩阵

| # | 对比 | 输入 | 判据 |
| --- | --- | --- | --- |
| ① | **Q-B vs F（最重要，实现 parity）** | 同一真实权重、同一 input_ids/mask/position、S=8192 | dense cosine ≥ **0.99999**、PSNR(peak=1) ≥ **60 dB**；ColBERT mean token cosine ≥ 0.99999、PSNR ≥ 60；sparse jaccard ≥ 0.99、score ratio ∈ [0.999,1.001]、全词表 PSNR ≥ 60 |
| ② | Q-B vs HF | ≤512 valid，生产 padding 到 8192 | dense cosine ≥ 0.999、max_abs ≤ 0.06（cross-padding）；exact 不宣称 |
| ③ | exact 8192 | 可选 S=8192 HF 参考 | 仅在合并裸 Terminal 生成后比对；否则 **UNVERIFIED** |
| ④ | sparse/ColBERT | ANE final hidden + 官方 FP16 CPU heads | **hybrid**，不是端到端 ANE 三头 |

## 3. 执行路径

### A（首选）：Swift parity dump

前置：**runtime-cli Release 已完成**（parser 接受 sidecar `query_tile*`；时间戳 `Nov 11 19:08:06 2026`，perf 独立核验 33/33；parity 侧已记录 `results/logs/runtime_release_gate.log`，strings 含 `query_tile`/`bidi_tiled`；implementation.json=0）。执行 Q-B dump 前仍记录一次：
```bash
stat -f '%Sm %N' deployment/qwen3-0.6b/swift-cli/.build/out/release/coreai
strings deployment/qwen3-0.6b/swift-cli/.build/out/release/coreai | grep -i query_tile | head
```
`metadata.json.contract` 是权威；不使用 `implementation.json`。Q-B 已选 **A=27 additive_f16**：mask entrypoint 输出 f16 `(1,S,1,1)`，与当前 Swift runtime 的 `additiveF16Entrypoint` 模式一致；B=26 已被拒绝。C 若胜出则为 full-8192/`(1,S,1,1)`（同样兼容）。若最终资产出现 f16 `(1,1,1,S)` 直连 layer 的变体，A 会被拒，**立即报 architect-lead/runtime-cli**。等 #35。

```bash
PARITY=$PWD
# 0) 预编译（任何 load 之前）
cp "$PARITY/BgeParityDumpTests.swift" deployment/qwen3-0.6b/swift-cli/Tests/coreaiTests/
swift build --package-path deployment/qwen3-0.6b/swift-cli \
  --scratch-path deployment/qwen3-0.6b/swift-cli/.build/out --build-tests

# 1) F 生产基线 dump（MPSGraph；仅用于①参考）
PARITY_BUNDLE=research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16 \
PARITY_TAG=f PARITY_BOUNDARY8192=0 \
  bash "$PARITY/run_bare_terminal.sh"

# 2) Q-B dump（ANE；等待 #35 与 runtime Release）
PARITY_BUNDLE=<Q-B bundle> PARITY_TAG=qb \
PARITY_TOKENIZER=<Q-B tokenizer 目录，若 bundle 未带> \
PARITY_BOUNDARY8192=1 \
  bash "$PARITY/run_bare_terminal.sh"

# 3) ① Q-B vs F
deployment/qwen3-0.6b/venv/bin/python "$PARITY/compare_candidates.py" \
  --f "$PARITY/results/candidate_f.json" \
  --q "$PARITY/results/candidate_qb.json" \
  --out "$PARITY/results/judge_qb_vs_f.json"

# 4) ② Q-B vs HF（cross-padding 容差）
deployment/qwen3-0.6b/venv/bin/python "$PARITY/judge.py" \
  --ref research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json \
  --candidate "$PARITY/results/candidate_qb.json" --mode cross-pad \
  --out "$PARITY/results/judge_qb_vs_hf.json"
```

两次 dump 必须串行（各自一次资产 load）；F 与 Q-B 的 `PARITY_TAG` 不同，输出不覆盖。

### B（fallback）：Python asset-level runner

`run_bidi_asset.py` 已准备（未执行）：直接 `coreai.runtime.AIModel` 跑 `embed→layer_NN→cls`，输出与 Swift dump 相同的 manifest/dense/hidden，可继续用 host heads + judge。标注 **asset-level / hybrid heads / 非 CLI 集成证据**；512 MB 词表作为 NDArray 传入，峰值内存更高。仅在 A 被 runtime 阻塞时使用。

```bash
USE_OS_COREAI=1 deployment/qwen3-0.6b/venv/bin/python "$PARITY/run_bidi_asset.py" \
  --bundle <Q-B bundle> --ref <ref.json> --out "$PARITY/results/qb_dump_b" --compute ane
```

## 4. 8192 exact（可选重）

`generate_ref_8192.py` 生成 S=8192 HF 参考（CPU eager，峰值 4–8 GB、数十分钟/样例），然后：

```bash
judge.py --ref results/bge_m3_reference_fp16_pad8192.json \
  --candidate results/candidate_qb.json --mode same-pad --out results/judge_qb_samepad.json
```

未生成时 exact 8192 = UNVERIFIED。

## 5. 交付物

- `results/ane_dump_f/`、`results/ane_dump_qb/`（manifest + dense/hidden）
- `results/candidate_f.json`、`results/candidate_qb.json`
- `results/judge_qb_vs_f.json`（①）、`results/judge_qb_vs_hf.json`（②）
- 可选 `judge_qb_samepad.json`（③）
- REPORT.md 增补 Q-B 行：PASS/FAIL/UNVERIFIED、hybrid、ANE 结构/parity 结论；延迟引用 #37，不混入门槛。

## 6. 待确认 / 风险

1. Q-B bundle 是否自带 `tokenizer/`；否则用 `PARITY_TOKENIZER` 指向 hf-config（SHA 与参考一致）。
2. layer mask：Q-B 已选 A=27，mask entrypoint 输出 f16 `(1,S,1,1)`（兼容）；C 为 `(1,S,1,1)`（兼容）。若最终资产改成 f16 `(1,1,1,S)` 直连 layer，A 会被当前 runtime 拒绝，需 runtime 更新或改图。
3. 图是否仍固定 S=8192；若提供 ≤512 桶/动态 S，可做逐数组 exact ①（否则①也是 S=8192 同数组，仍满足 architects 的“同 ids/mask”要求）。
4. `PARITY_BUNDLE` 必须与 #27 的 `BGE_BUNDLE` 一致；脚本已强制。
5. F dump 是 MPSGraph 路径，Q-B dump 是 ANE 候选；两者结果不得混算，F 只作①参考。
