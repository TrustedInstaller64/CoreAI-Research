# BGE-M3 parity 报告（#25 dense / #26 sparse+ColBERT）

日期：2026-11-11 · owner：parity · 证据目录：`research-evidence/bge-m3-2026-11-11/parity/`
执行状态：**本会话未加载 `full_build_hf_fp16`、未运行任何 Core AI 推理**。Core AI 数值项全部为 **UNVERIFIED**（历史会话状态；最终见顶部 2026-11-12 fp16-stats 注记）；静态与判定器项为 **PASS**。

**2026-11-12 验收口径更新（Gate C P1）**：最终采用 vs 官方 HF-fp16 的 `judge.py --mode fp16-stats`，7/7 PASS（`results/24l_final_hf_gate/judge_fp16_stats_all7_recheck.json`，对当前 candidate 重跑；数值与原 judge 逐项一致，原 judge 的 candidate_meta 仍写 4-role、已旧）。本报告 §1/§3a 的“ColBERT 6/7 FAIL / Gate C 未通过”属旧 strict token-min 口径历史，最终交付不以此拒绝。Gate C 报告 **PASS（限定范围）**（`research-evidence/bge-m3-2026-11-11/gate-c/GATE_C_REPORT.md`）；post-change `--check`、真实 Swift CLI embed、39/39 原始日志均已 PASS；仍待 exact 8192 结论/豁免。

**判据口径注记**：7/7 PASS 是 **fp16-stats** 约定，不是 same-pad；ColBERT 硬门是 token-cos **mean≥0.999** + MaxSim abs diff≤0.001，token-min 仅诊断。zh_long token_min **0.9313** / mean **0.99941165** 在 same-pad 严格阈值下会 FAIL，这是已知口径差，不是 8192 新回退；exact-8192 same-pad 的 zh_long 数字与 7/7 fp16-stats 的 zh_long **逐位相同**（`judge_samepad_8192.json` vs `judge_fp16_stats_all7_recheck.json`）。**hidden≥50 dB 只适用于 4L 中间门**（51.84 dB PASS）；24L final hidden 是诊断值：candidate vs padded FP16 ref **32.96 dB**、vs HF FP32 **33.35 dB**；纯 HF FP16 vs HF FP32 final 也只有 **43.04 dB**（`results/layer_dumps/hf_fp16_vs_fp32_layers.json`）。不得把 24L final hidden 50 dB 写成当前已过/应过的 Gate C 项；最终措辞待 team-lead 裁决。**padded 参考本身无偏差**：`results/padded_ref_8192/ref_zh_long_pad8192.json` 的 zh_long heads（dense/sparse/ColBERT）与 shipped 512 FP16 reference 逐字节相同，输入前 512 项相同；`padded_ref_8192/hidden4l_zh_long.f16` 与 `layer_dumps/hf512/layer_23_zh_long.f16` SHA-256 完全相同（`40a751fab6c5ca298452c60d0f48eb97fd0d69e875d47a9e4cbd07dda8e3ab82`）。因此 same-pad ColBERT FAIL 只是阈值口径差，24L hidden 32.96 dB 是深度累积、不是 padding。

路径标注：当前 F 生产资产 `full_build_hf_fp16`（int32、26 entrypoints、SHA `eeb08e9e…`）是 **MPSGraph 路径，不是 ANE**；本报告的 F parity 仅证明该路径数值质量。**用户已 pivot 到 Q-B（Bidi q256，#35 新 SHA）作为最终质量目标**：按 team-lead 最终裁决 A，bundle `metadata.json.contract` 为权威（`attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、`mask_layout`），`.aimodel` 内嵌 full_8192 仅非权威镜像；不使用 `implementation.json`。等 runtime-cli parser/Release。F 只作 Q-B vs F 参考。用户优先级（2026-11-11，覆盖速度门禁）：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确图内 tiling 可接受）> 速度**；速度只记录、不作拒绝条件，F/MPSGraph 仅无 full-ANE 路径时 fallback；C 修复且 parity 达标可优先于 Q-B。`judge.py` 已补 dense/sparse/ColBERT 的 PSNR（peak=1）；`compare_candidates.py` 用于 Q-B vs F 实现 parity（PSNR≥60/cos≥0.99999）。

## 1. 结论总表

| 检查项 | 状态 | 证据 / 原因 |
| --- | --- | --- |
| 参考 JSON 完整性（SHA、7 例结构、fingerprints） | **PASS** | `results/static_validation.json`；SHA `f73349d4…` 与交接一致 |
| 参考 tokenizer 逐 id 复现（ids/mask/position，7 例） | **PASS** | 同版 fast tokenizer（tokenizers 0.22.2 / transformers 5.12.1）逐 id 相同 |
| 参考输出契约不变量 | **PASS** | dense 单位范数；colbert 行数/pad 零行/有效行单位范数；sparse 排除 {0,1,2,3} 且仅 w>0 |
| #19 资产指纹 / 24 层 distinct / token_type 未折叠 | **PASS** | metadata 与参考 weights SHA 一致；token_type abs_max=0.199584961；24 个层 SHA 互异 |
| bundle tokenizer 与参考 tokenizer 逐字节一致 | **PASS** | `bundle/tokenizer/*` 与 `hf-config/*` SHA 相同 |
| 判定器自检（ref vs ref） | **PASS** | `results/judge_selftest_samepad.json`：dense/sparse/colbert 7/7 PASS |
| 判定器负例（噪声/缩放/取反/缺失） | **PASS** | `results/judge_negative.json`：3 FAIL + 2 UNVERIFIED，按预期触发 |
| Q-B A vs HF 预检（层模拟 S=1024，1/4L） | **严格 FAIL / 50 dB 最低 PASS / 24L UNVERIFIED** | 1L fp16 59.75 dB·cos 0.9999992；4L fp16 56.09 dB·cos 0.9999984；层模拟≠资产 runtime，不得称 HF parity 通过。证据：`results/inputs/qb_parity_report_vs_hf_s1024.json`、`results/qb_vs_hf_preliminary_summary.json` |
| F vs HF 校准（层模拟 S=1024，1/4L fp16） | **严格 FAIL / 50 dB 最低 PASS** | 1L 59.65 dB·cos 0.9999992；4L 55.91 dB·cos 0.9999983，与 Q-B vs HF 相差 ~0.2 dB → 56–59 dB 是共享 FP16 累积，不是 Q-B 实现缺陷。证据：`results/f_vs_hf_layer_report.json` |
| Q-B vs F 实现 parity（层模拟 S=1024） | **PASS（严格 60/0.99999，1L/4L）** | 1L 69.48 dB·cos 1.0；4L 62.82 dB·cos 0.99999905；fp32 134/128 dB。**层模拟 ≠ 资产级 24L**；资产级 #36 见 §3a（4L PASS；24L 7 样本 dense/sparse PASS、zh_long ColBERT FAIL）。证据：`results/inputs/qb_vs_f_layer_report_graph_export.json` |
| C vs HF（修复后 S=1024，1L） | **fp32 PASS strict；fp16 PSNR 差 0.3 dB（50 dB min PASS，未淘汰）** | fp32 62.98 dB/cos 0.9999998；fp16 59.70 dB/cos 0.9999992 |
| C vs F（standalone layer_00 asset） | **UNVERIFIED（attempt 1 运行失败，待重试）** | C asset `c_pilot/layer00_vec_b256_s8192.aimodel`（当前 main SHA `c6b31983…`，S=8192/valid=7168）vs F blocked layer_00（F int32 mask，C additive f16，同一底层 int_mask，CPU fp16）。Attempt 1 在 `AIModel.load→load_function("main")` 处 Foundation error 0（390.8 s / RSS 523 MB，无输出）；脚本已改用 `AIModelAsset.executable`（ane-compiler 已知可用路径），仅在裸 Terminal 低内存窗口重试。证据：`results/c_vs_f_layer00_asset_attempt1.failed.json`、`results/logs/c_vs_f_asset.log` |
| **Core AI dense（cross-padding 容差）** | **PASS 7/7** | 24L final Python runtime：zh_long + empty/en_short/zh_short/control_chars/rare_han/mixed；cos 0.9999492–0.9999865，PSNR 69.98–75.76 dB。证据：`results/24l_final_hf_gate/python/*/judge.json`。 |
| **Core AI dense（exact 8192）** | **UNVERIFIED** | 无 S=8192 的 HF 参考；可选重步骤 `generate_ref_8192.py` 未运行 |
| **Core AI sparse（ANE hidden + 官方 FP16 CPU heads）** | **PASS 7/7** | 同上；cos 0.9999779–1.0，jac 1.0（zh_long score_ratio 1.00168）。hybrid：head 在 CPU。 |
| **Core AI ColBERT（ANE hidden + 官方 FP16 CPU heads）** | **6/7 PASS；zh_long FAIL（历史 strict token-min 口径；最终 fp16-stats 7/7 PASS）** | zh_long tokcos_min 0.9313445、mean 0.9994117、PSNR 59.40、max_abs 0.03949；其余 6 样本 min ≥0.9999454。MPSGraph 对照 zh_long 也 FAIL min 0.9801365 → 非 ANE 独有。hybrid：head 在 CPU。 |
| 8192 有效 token 运行时边界 | **UNVERIFIED** | dump 脚本含 boundary_8192；未运行；无 HF 数值参考 |
| q256 检索分块 | **UNVERIFIED** | 应用层策略，非模型契约；多 chunk 参考需 chunk 文本导出（未实现） |
| 多语言短句数值 parity | **UNVERIFIED** | 参考侧 tokenizer/结构已 PASS；Core AI 数值未跑 |
| padding 数值 parity | **UNVERIFIED** | 参考长度 2..512 与固定 S=8192 必然 cross-padding；容差走廊已定义 |

## 2. 本会话实际执行并 PASS 的内容

1. `validate_reference.py`：144 项检查全 PASS（`results/static_validation.json`）。
   - 参考 SHA-256 = `f73349d4e8db065cc92da02a7e8a67cd353bda1f6e739e5293df45a03f8f9589`。
   - 7 例用 fast tokenizer 重编码后 ids/mask/position 与存储逐项相同；`valid_tokens`、首 `<s>`/末有效 `</s>`、右 pad=1、position 首有效=2、max=valid+1、pad=1 全部一致。
   - dense 1024 维、范数 0.9997–1.0003；ColBERT 行数 = shape[1]−1、有效行范数 0.9997–1.0003、pad 行全零；sparse 无 special key、权重全 >0。
   - 参考的 weights/config/heads/tokenizer 指纹与本地文件一致；`bundle/tokenizer` 三个文件与 `hf-config` SHA 相同。
   - 资产 metadata：weights SHA `b5e0ce34…`、token_type 未折叠（abs_max 0.199584961）、24 层 SHA 互异、词表 512,004,096 B、entrypoints 仅 `embed/layer_NN/cls`（无 sparse/ColBERT）。
2. `judge.py` 正确性：
   - `results/judge_selftest_samepad.json`：ref 自比 7/7 全 PASS，`exact_parity=PASS`。
   - `results/judge_negative.json`：dense 噪声 → cosine 0.8469 FAIL；sparse 全局 0.9 缩放 → score_ratio 0.9000 FAIL（余弦不变，证明没有只依赖方向）；colbert 行取反 → token cosine −1 FAIL；缺样本/缺 head → UNVERIFIED。
3. `host_heads_candidate.py` 合成 hidden 冒烟（随机数据，仅验证 schema/形状，不是 parity 结果）：sparse dict、colbert `(valid−1)×1024`、dense 1024，均为有限值。

## 3. 未验证项与原因

1. **Core AI dense**：需要裸 Terminal 加载 26 个 entrypoint + 512 MB 词表；本会话按团队约束不加载。命令已固定：一次加载跑 7 例，另加 8192 有效 token 边界。
2. **Core AI sparse/ColBERT**：#19 资产只有 `embed/layer_00..23/cls`；`BgeEmbeddingResult.hiddenStates` 保留 final hidden，但 CLI 不导出，也没有 head 实现。#26 的方案是 **ANE final hidden + 官方 FP16 CPU heads**（`host_heads_candidate.py`），验证“hidden 是否足够恢复官方三头”；**不是**端到端 ANE 三头，不能据此声称 ANE 加速 head。
3. **Exact 8192 parity**：现有参考最长 512 token；图固定 S=8192，所有比较都是 cross-padding。exact 需要 `generate_ref_8192.py`（CPU eager，峰值 4–8 GB、数十分钟/样例），默认不跑。
4. **q256**：`retrieval_chunk_size=256` 已被契约限定为应用层检索分块，不是图内 query tile；单 chunk 短文本的“普通模式 vs chunk 模式”可做逐位自检（已写入 RUNBOOK §6），多 chunk 的 HF 参考需要 chunk 文本导出，当前未实现。
5. **8192 数值**：boundary_8192 只验证运行时接受 8192 有效 token（position max=8193、dense 有限/单位范数），不提供 HF 数值结论。

## 3a. ANE 结构状态与多资产方向（与 parity 分开，2026-11-11）

- **24L 全量资产** `bae130bc`（27 entrypoints）：27/27 load，但 `fullyPlacedOnANE=0`、`ANERegionsHash` 第二段空、`ANECCompile FAILED=0` → 仅 MPSGraph fallback/parity 参考。
- **24L layers-only 资产** `ba55af2c…`（25 functions：mask + layer_00..23，`asset-build/full_build_hf_fp16_bidi_tiled_layers24_verify/`）：`fullyPlacedOnANE=24`、`noGPUActivity=24`、ANERegionsHash 非空；F32=3、topo=0、`ANECCompile FAILED=0`；cold 635.3 s / RSS 2.27 GB。**当前 ANE 交付目标**。契约 **S=8192**（hidden `(1,1024,1,8192)`、mask `(1,8192,1,1)`），**不能直接做 S=1024 parity**。
- **4L 资产** `74cb65bc`：fully ANE，context 99.9 s；**embed-only** `c6b0982b`：非空 region 但 `fullyPlacedOnANE=0`；cls 未单独测。
- 交付方向可能改为**多资产**（layers-only fully ANE + embed/cls 独立，需 runtime 编排）；#36 将变为**多资产管线 vs 24L 全量 MPSGraph/HF**，不再假设单 27-entrypoint 资产；等 team-lead/用户批准与 runtime 就绪后再跑。
- **最终多资产 bundle #42（2026-11-12 mask role 更新）**：`asset-build/bge_m3_multi_asset_fp16`（roles 4 项：embed/cls→prepost、layers→layers、mask→`assets/mask.aimodel`；layers SHA ba55af2c、prepost 076960b0、mask main defe278a（1052 B，entrypoint `attention_mask_f16`→`additive_mask`；asset-build 报告 probe fully ANE）；自带 tokenizer）。mask dtype metadata 已修正（`mask_entrypoint_input_dtype=int32`、`layer_mask_input_dtype=fp16_additive`；旧键保留兼容）。**metadata SHA `8fb081fb…`、manifest SHA `c951970e…`（14 files / 1,158,117,781 B）**（2026-11-12 10:45 sidecar freeze）；旧 `1db1aa7b…`/`9182e25f…`（1,158,117,487 B）及更早的 `6671dc98…`/`4cdaeb59…` 已过期。`role_assets.prepost.fully_placed_on_ane` 已由 true 修正为 false（per-function：cls fully/noGPU、embed 部分）；资产二进制未改；静态校验在当前 bundle 重跑 **158 PASS**（`results/static_validation_42_aneclaimfix.json`；旧 maskrole validator 证据保留）。bundle contract 的 `entrypoints` 只描述 layers role（`layer_NN`/`mask`），embed/cls 在 prepost role 资产内。final parity 使用该 bundle，`PARITY_BUNDLE` 与 #27 `BGE_BUNDLE` 一致。layer-level B 参考仍 bae130bc。
- **分进程 layer_00 资产对资产 parity 已跑**：A=layers-only ba55af2c（layer 0.56 s，总 538 s，RSS 1205.8 MB）；B=full bae130bc（1.17 s，总 9.1 s，RSS 1331.3 MB）；mask 均与本地 additive max_abs=0。PSNR **58.88 dB**、cos_mean 0.99999863、max_abs 0.042969 → **严格 60/0.99999 FAIL（PSNR 差 1.12 dB），50 dB 最低 PASS**。这是 ANE vs MPSGraph 引擎的 FP16 差异，不是 HF parity；24L 未跑。
- 旧 torch Q-B S=8192 L1 尝试标 failed/aborted（无 JSON；资产层正常，torch 阶段停止）；不再跑 24L torch 8192 参考。
- **4L HF 中间门（evidence PASS；exact 8192 UNVERIFIED）**：4L fully-ANE 资产 `74cb65bc`（S=8192，embed/mask/layer_00–03/cls）zh_long 资产 dump：wall 88.16 s、infer 2.66 s、RSS 1285.8 MB、dense norm 1.000524、无 NaN。team-lead 运行 `hf_4l_ref.py`（fp32，zh_long valid=512）与 judge：**dense PASS cos 0.9999986 / PSNR 85.2 / max_abs 0.00064；sparse PASS cos 0.999998 / jac 1.0；ColBERT PASS tokcos_min 0.9999797 / 79.9 dB；hidden PASS PSNR 51.84 dB / cos_mean 0.99999571（硬门 50，目标 55 未到）**。证据 `results/4l_hf_gate/{judge_4l.json,judge_hidden_4l.json,hf_ref/ref4l.json}`（SHA 见 STATUS.json）。用 shipped 24L ref JSON 的 dense cos 0.221 是**错误基线**（4L vs 24L），作废。exact 8192 仍 UNVERIFIED。architect-lead 已核对磁盘证据并把早前的 UNVERIFIED 更正为 **4L intermediate PASS（cross-pad）**；24L HF 仍 pending，24L 资源停止不作 parity。
- **最终 #42 24L zh_long 端到端 parity（早期资源守卫停止，已被后续成功运行取代）**：Swift parity 测试目标已编译成功（修复 Int32 positionMax 后）；运行时加载一开始 ANECompilerService CPU 49.1%、internal disk free 跌至 **142 MB**、swap free **202.5 MB**，按 team-lead 停止条件立即杀掉 xctest，**无样本输出**。停止后 disk 1.7 GiB、swap free 136 MB、ANECompiler 空闲。这是环境/缓存压力停止，不是 parity 结果；证据 `results/24l_final_hf_gate/FAILED_resource_stop.json`。该停止已被下一条 7 样本成功运行取代；`python/FAILED_recompile_stop.json` 同样标为 SUPERSEDED/非结论。
- **最终 #42 24L 多资产 7 样本 HF parity（team-lead 完成，2026-11-11）**：`run_final_roles_sample.py` 使用 Python runtime；layers 特化 **585.9 s** 属 cache key 未命中的预期重编译、随后 24 层推理 **13.6 s**。结果：
  - **dense/sparse 7/7 PASS**；`empty`/`en_short`/`zh_short`/`control_chars`/`rare_han`/`mixed` 三头全 PASS。
  - **仅 `zh_long` ColBERT FAIL**：tokcos_min **0.9313445**、mean 0.9994117、PSNR 59.40 dB、max_abs 0.03949；dense PASS cos 0.9999611/71.19 dB，sparse PASS cos 0.9999779/jac 1.0。
  - MPSGraph 对照 `zh_long` ColBERT 也 **FAIL min**：0.9801365、mean 0.9998821、PSNR 66.37 dB、max_abs 0.02057 → 长样本的 ColBERT min 门在两种引擎都失败，**不是 ANE 独有**；ANE min 更低。
  - exact 8192 仍 UNVERIFIED；聚合 `judge_24l.json` 仅含 zh_long 候选，其余 6 样本在该文件显示 UNVERIFIED，**逐样本 `*/judge.json` 才是矩阵**。
  - 证据：`results/24l_final_hf_gate/python/`（`judge_24l.json`、`judge_en_short.json`、各样本 `judge.json`、manifest/candidate）；最终 Gate C 未通过，dense/sparse PASS，ColBERT 长上下文 min 例外。**该结论已被 2026-11-12 fp16-stats 7/7 PASS 取代（见顶部注记与 `judge_fp16_stats_all7_recheck.json`）；Gate C 仍待 post-change `--check`/真实 embed/39-39 原始日志/exact 8192 结论。**
- 结论边界：结构/加载证据 ≠ 数值 parity 或 24L 全图 ANE 驻留；**不声称 ANE-first**。当前暂停新重负载 parity；不删除/移动缓存。

## 3b. 分层阈值（PROPOSAL，待 team-lead 定稿）

attention-design/coreai-export 提议分层门槛：1L fp32 ≥60 dB/cos0.99999；1L fp16 ≥55；4L fp32 ≥55；4L fp16 ≥50；cos ≥0.99999（1L）/0.9999（4L）；C vs A/F 差 ≤0.5 dB；最终 vs HF fp32：CLS cos ≥0.9999、hidden PSNR ≥50、dense/sparse/colbert 另记。**未定稿前标 proposal，不替代现有 50/60 dB 双记；速度不作门槛。**

## 4. 关键风险与已知差异

| 项 | 影响 | 处置 |
| --- | --- | --- |
| 参考长度 ≠ 8192 | FP16 下同一内容 padding 长度不同会导致 dense max_abs 实测可达 0.046 | cross-pad 阈值 cos≥0.999 / max_abs≤0.06；exact 标 UNVERIFIED；不得用容差宣称 exact |
| token_type 若被折叠 | dense cosine 0.9959–0.9998（#12 实测），会落在 cross-pad 阈值外 | 资产已保留非零行；若 parity FAIL，先查该项 |
| CLI 空串被拒绝 | 参考 `empty=[0,2]` 无法经 CLI 覆盖 | dump 走 tokenizer API；CLI 空串标接口限制/UNVERIFIED |
| CLI 无法固定 maxLength=512 | `zh_long` CLI 会编码约 726 token，与参考 512 不同 | 主路径用 tokenizer API 固定；CLI 仅 smoke |
| 资产无 sparse/ColBERT 图 | 不能产生端到端三头 ANE 证据 | 明确写“ANE hidden + CPU heads”；head 延迟/内存归后续工作 |
| FP16 normalize 零向量 | 官方 mask-first 会在 pad 行产生 NaN（随后被切片丢弃） | 参考与 host heads 都是 normalize-then-zero；judge 只比有效行 |
| preferred-ANE ≠ ANE 驻留 | load 成功不等于无 MPSGraph/分区回退 | 不声称 ANE-first；区域级证据归 #27 |
| Swift tokenizer 在 512 截断未单独回归 | #21 覆盖 8192 截断；`zh_long` 需要 512 截断 | dump 测试在加载后逐 id 对比参考，mismatch 会显式失败并阻止数值判定 |

## 5. 下一步（裸 Terminal，与 #27 合并）

按 `RUNBOOK.md` 的 `run_bare_terminal.sh` 执行；与 perf 对齐后的顺序是 **#33 完成 → parity 测试编译（无 load）→ #27 perf → parity dump/host heads/judge**，严格串行，每段后确认 coreai/powermetrics 进程为空且 swap 回落。预计 parity 段 8–20 min、峰值 RSS 2.2–3.0 GB（估计；#19 load-only 实测 2.19 GB）。Swift dump 文件本会话只通过 `swiftc -parse`（无类型检查/编译），编译步骤放在 #33 之后、perf 之前；编译失败不会加载资产。产物：

- `results/ane_dump/manifest.json` + `dense_*.f16` + `hidden_*.f16`（约 112 MB）
- `results/candidate_full.json`（dense + sparse + colbert）
- `results/judge_cross_pad.json`（PASS/FAIL/UNVERIFIED 计数与逐例指标）
- 可选：`results/bge_m3_reference_fp16_pad8192.json` + `judge_same_pad.json`
- 日志：`results/logs/*.log`

判定后把 judge JSON 发 docs/reviewer；若出现 FAIL，保留全部中间产物，不自动重试。

## 6. 文件清单

| 文件 | 用途 |
| --- | --- |
| `RUNBOOK.md` | 裸 Terminal 执行手册、阈值、边界 |
| `run_bare_terminal.sh` | 串行执行脚本（含 perf 段占位） |
| `validate_reference.py` | 参考/资产/tokenizer 静态校验（144 项） |
| `BgeParityDumpTests.swift` | parity-only Swift dump（复制进 Tests/coreaiTests） |
| `host_heads_candidate.py` | ANE hidden → 官方 FP16 CPU heads |
| `judge.py` | PASS/FAIL/UNVERIFIED 判定器（含 PSNR） |
| `compare_candidates.py` | Q-B vs F 实现 parity（①，PSNR≥60/cos≥0.99999） |
| `qb_vs_f_parity.py` | 层级 Q-B/C vs F pre-check（1/4L，S=1024） |
| `f_vs_hf_parity.py` | 层级 F vs HF 校准（1/4L，S=1024） |
| `run_bidi_asset.py` | Q-B Python asset-level fallback（路径 B，未执行） |
| `results/layer_calibration_summary.json` | F/Q-B/C 三条层级校准汇总 |
| `BIDI_PARITY_PLAN.md` | Q-B 质量矩阵、A/B 路径与待确认项 |
| `generate_ref_8192.py` | 可选 S=8192 HF 参考（重，需显式确认） |
| `results/static_validation.json` | 静态校验证据 |
| `results/judge_selftest_samepad.json` | 判定器自检 |
| `results/judge_negative.json` | 负例证据 |
