# Gate C：BGE-M3 Core AI / ANE 最终验收报告

- 日期：2026-11-13（初版 2026-11-12）
- 范围：`asset-build/bge_m3_multi_asset_fp16/`（4-role bundle）、Swift CLI Release `fd4f6ebd…`、Python Core AI runtime 4-role 路径
- 交付口径（用户 2026-11-11/12）：**FULL ANE > 完整上下文/FP16 > 速度**；embed 接受 GPU/部分放置；质量按 **vs 官方 HF-fp16** 的 fp16-stats 统计口径；FP32 不作交付（与 FULL ANE 互斥）。

## 1. 结论

**PASS（限定范围，2026-11-13 签署）**：24 层 + cls + mask fully ANE；8192 静态上下文、全程 FP16；短上下文 fp16-stats 7/7 PASS；bundle 静态校验 158 PASS；**canonical 裸 Terminal 运行**（`gate-c/evidence-20261113T015952Z/`）已完成：Release/bundle SHA 绑定正确，`embed_cold`/`embed_warm`/`--check` 全部 exit 0，cold/warm 向量逐字节相同，`swift test` 39/39。  
**冷却说明**：该 canonical 运行的 `embed_cold` 使用**热磁盘特化缓存**（load 0.0 s）；更早的纯冷尝试 `evidence-20261113T013203Z/` 在 24 层冷编译后加载 mask 时失败（`Foundation._GenericObjCError`，运行时顺序问题，已记录于 `CANONICAL_RUN_NOTES_2026-11-13.md`）。canonical 证据证明真实推理与生产链，但**不重新证明“冷编译 + 首载 mask”这一组合**；部署时需保留 mask 缓存恢复步骤。  
**限定项**：exact 8192 个真实 token 质量 **FAIL**（§6；C-exact 最好：dense 0.9998413、ColBERT mean 0.999146 / MaxSim 4.1e-4、hidden 30.76 dB，但 dense/max_abs 未过门）；embed 部分 ANE（用户已接受）；sparse/ColBERT 为 host CPU FP16；mask 特化缓存脆弱；正式性能基准未跑（速度只记录）。**对外不得声称 complete-8192 质量**；检索侧应使用分块（`retrieval_chunks`）。

## 2. 验收项与证据

| # | 验收项 | 结果 | 证据 |
|---|---|---|---|
| 1 | Full ANE（layers） | **24/24 fully、noGPUActivity=24、region 非空** | layers `ba55af2c…` manifest；`ANE_24L_SCALE_FINDING.md` |
| 2 | Full ANE（cls / mask） | **cls fully/noGPU；mask fully/noGPU** | prepost `076960b0…` per-function manifest；mask `defe278a…` |
| 3 | embed | **部分 ANE**（唯一非 full；用户接受） | prepost manifest：embed 无 fully/noGPU 标志；`ane-full-ceiling.md` |
| 4 | 上下文/精度 | 8192 静态、单次调用；全程 FP16（无 INT8） | bundle contract；CLI `--check` 输出 |
| 5 | 质量（fp16-stats，vs 官方 HF-fp16） | **7/7 PASS**：dense cos≥0.999949、sparse Jaccard 1.0、ColBERT mean 0.99941 / MaxSim 2.95e-4（zh_long） | `parity/results/24l_final_hf_gate/judge_fp16_stats_all7.json` |
| 6 | padding 归因 | 效应为零；HF-512 与 HF-8192-padded heads/hidden 逐比特一致 | `padded_ref_8192/padding_effect.json` |
| 7 | Bundle 完整性 | **158 PASS / 0 FAIL**（current sidecar）；metadata `8fb081fb…`、manifest `c951970e…`、1,158,117,781 B | `parity/results/static_validation_42_aneclaimfix.json` |
| 8 | Python runtime 4-role 真机 | **PASS**：534.21 s（含惰性特化）、peak RSS 1.81 GB；mask max_abs 0.0；输出与 3-role 逐字节相同 | `roles4_mask/{manifest.json,compare_vs_3role.json}` |
| 9 | Swift CLI `--check` | **支持证据（非 canonical）**：656.2 s 冷特化属**旧 sidecar `1db1aa7b…`（10:32–10:43）**，早于 10:45/10:52 修正至 final `8fb081fb…`，**不得引用为 final/post-change 冷验证**；post-change 日志为**热缓存命中：0.0 s 特化、wall 0.09 s、RSS 21 MB**；roles unique=3；contract/descriptor 正确。日志未绑定 bundle 路径/Release SHA | 交付文档 §3.4；`parity/results/logs/swift_cli_check_postchange.log`（cache-hit） |
| 10 | Swift CLI 真实 embed | **支持证据（非 canonical）**：compute=ANE、load 0.0–0.1 s、infer 16.93–23.85 s、wall 21–24 s、RSS ≈2.0 GB；dense vs HF `en_short` cos 0.9999864 / max_abs 0.0009766 / PSNR 75.76 dB。`cli_tok_{1,2}.meta` **未绑定 bundle 路径/Release SHA**，为会话内运行（先归档 mask 缓存），无 `gate-c/evidence-<UTC>/` | `parity/results/logs/cli_tok_{1,2}.{vec,meta}`、`swift_cli_embed_live_retry2.log` |
| 11 | 测试（会话内预检） | **39 tests / 5 suites 通过（2 个用例 skipped：`loadOnlyInterfaceCheck`、`dumpReferenceSamples`）**，exit 0；该日志为预检、未绑定 Release SHA；**canonical 绑定见第 13 项**（`evidence-20261113T015952Z/swift-test.log`） | `parity/results/logs/swift_test_2026-11-12.log` |
| 12 | 对抗性审查 | 无阻断性证据错误遗留；High 已修复并重签/重验 | `parity/results/ADVERSARIAL_REVIEW_2026-11-12.md` |
| 13 | **Canonical 裸 Terminal（final sidecar）** | **PASS（warm-disk-cache cold）**：`embed_cold` exit0（load 0.0 s、infer **15.23 s**、compute=ANE）；`--check` exit0（0.0 s，roles unique=3，24L/S=8192/query_tile 正确）；`embed_warm` exit0（infer **14.51 s**）；cold/warm 向量**逐字节相同**（dim 1024、norm 1.0000015461529466、finite）；`swift test` **39/39**；max RSS **2.06 GB**；Release `fd4f6ebd…`、metadata `8fb081fb…`、manifest `c951970e…` | `gate-c/evidence-20261113T015952Z/`；冷失败历史 `evidence-20261113T013203Z/`；说明 `CANONICAL_RUN_NOTES_2026-11-13.md` |

## 3. 未关闭/限定项（必须在对外表述中保留）

1. **exact 8192 真实 token 质量 FAIL**（2026-11-12 实测）：Bidi ANE dense 0.998117 / hidden 23.06 dB；C-exact ANE 最好到 dense 0.9998413 / hidden 30.76 dB / ColBERT mean 0.999146（过）/ MaxSim 4.1e-4（过），但 dense 与 max_abs 仍未过门。共享 fp16 图残差（GPU 同样差 1.6e-5 过 dense 门）；不得声称 complete-8192。检索建议 `retrieval_chunks`。
2. **embed 非 fully ANE**：属上游 compiler/lowering 限制；用户已接受 GPU/部分放置。
3. **sparse/ColBERT 头为 host CPU FP16**（官方权重），不是 ANE 头；不得写成端到端三头全 ANE。
4. **性能仅记录**：正式基准（powermetrics/重复热推理）未执行；冷特化时间不得当作推理延迟。

## 4. 已知运行时脆弱性与恢复

- 现象：Swift CLI / Python runtime 均出现过 `Foundation._GenericObjCError`，定位为 **mask 资产特化缓存损坏**（mask `main` 立即失败；其它资产正常）。
- 恢复：归档 `coreai-cache/26A434/{coreai,org.python.python}/defe278a…/` 到 `coreai-cache-archive/`，重新特化；**不要删除缓存**。归档后实测 mask 冷 0.198 s / 热 0.012 s。
- 观察项：一次 CLI 运行报 `tokens=5` 且向量与参考 cos 0.775；随后两次同命令 tokens=4 且与参考一致，未复现；列待观察。

## 5. 签署

- 结论：**Gate C PASS（限定范围）**，2026-11-13 由 team-lead 签署。范围与条件见 §1/§3/§4；canonical 证据 `gate-c/evidence-20261113T015952Z/`（脚本 `run_gate_c.sh` SHA `2ebe6d75c5d2f8fb5eb620f4919bbe2c247ef330820d9ee761cc1c699dda29b3`；Release `fd4f6ebd…`；metadata `8fb081fb…`；manifest `c951970e…`）。
- 不得表述：完成/满血/全 ANE/complete-8192/27-entrypoint 单资产可 ANE。correct 表述：4-role FP16、24 层+cls+mask fully ANE、embed 部分 ANE、短上下文 fp16-stats 7/7 PASS、exact 8192 FAIL、CPU heads。
- 证据索引：`docs/research/bge-m3-delivery.md`、`docs/research/bge-m3-bidi-tiled-contract.md` §6、`parity/results/ADVERSARIAL_REVIEW_2026-11-12.md`、`perf/PERF_RECORD_2026-11-12.md`、`gate-c/CANONICAL_RUN_NOTES_2026-11-13.md`。

## 6. exact 8192 真实 token 质量（2026-11-12，FAIL）

- 输入：8192 个真实 token（BOS…EOS，无 padding；位置 2..8193）；参考：query-blocked HF-identical forward（3752.7 s、peak RSS 3.96 GB）。
- 排除项：资产 embeddings 与 HF 在全部 8192 位置一致（64.70 dB）；ANE 放置未变；layers 缓存健康（512 对照 L20/L22/L23 = 57.72/56.85/55.76 dB）。
- 结果：**FAIL** —— dense cos **0.9981171**（<0.9999），sparse common_max_abs **0.01373**（>0.01），ColBERT mean **0.994057**（<0.999）/ MaxSim diff **0.00525**（>0.001）/ PSNR 49.35（<50），hidden PSNR **23.06 dB**（cos_mean 0.99631）。
- 对照：512 个真实 token + 8192 pad 时 dense 0.9999611、ColBERT mean 0.9994117、hidden 32.96 dB。
- 归因：同一局部归因（HF 单层 vs 资产层，输入相同）在 8192 下随深度劣化：L00 52.35、L11 54.25、L20 38.23、L22 33.63、L23 **26.08 dB**。属 8192 个非零 key 下 fp16 attention 累加误差在深层放大，不是 padding/缓存/GPU 放置问题。
- 证据：`parity/results/exact8192_gate/RESULT.md` 及同目录全部 JSON/日志。
- **fp16 修复实验（C-exact，非交付）**：C（vec-blocked exact online softmax）单层真实权重 fully ANE，L00/L11/L23 vs HF = **58.85/57.80/54.70 dB**；exact erf GELU 再加 +0.96 dB（L23 55.66）且 fully；分块 LN 变差（不采用）。C-exact 24 层以 **6 段 × 4 层单层资产**实现真 ANE，exact8192：dense **0.9998413**、hidden **30.76 dB**、ColBERT mean **0.999146（过）** / MaxSim **4.1e-4（过）**，但 dense/max_abs 未过门。GPU 版 C24 同样过不了 max_abs → 剩余为**共享 fp16 图残差**。C **未纳入交付 bundle**（24-function C 资产无 ANE 区域；每进程约 4 个 ANE 上下文）。
- 影响：Gate C 的 exact-8192 项由 UNVERIFIED 改为 **FAIL**；短上下文质量门仍 7/7 PASS；检索应分块。
