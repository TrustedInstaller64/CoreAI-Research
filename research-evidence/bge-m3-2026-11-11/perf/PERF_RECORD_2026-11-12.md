# BGE-M3 perf record（2026-11-12，record-only）

- 任务：#27
- 口径（用户 2026-11-11）：**FULL ANE > 完整上下文/FP16 > 速度**；速度只记录，不作为拒绝条件。
- 说明：本文件只汇总已有实测数字，**不新增跑分**。Swift CLI perf kit（`measure_bge_perf.sh`）的 7 次运行均为 `--preflight-only`，没有加载模型；正式热/冷基准未执行（用户已取消跑分轮次）。

## 1. 已记录数字

| 项目 | 数值 | 来源 |
|---|---:|---|
| 24L layers-only 冷上下文（`ba55af2c…`） | 635.3 s；RSS 2.27 GB；F32=3、topo=0、ANEC=0 | `asset-build/ANE_24L_SCALE_FINDING.md` |
| 24L 全量单资产冷编译（`bae130bc…`，无 ANE 区域） | 660 s（首次）/ 137 s（干净重跑） | 契约 §6 |
| 4L 全量资产冷编译（`74cb65bc…`） | 99.88 s；RSS 534 MB | `asset-build/ANE_24L_SCALE_FINDING.md` |
| 4L 推理（S=8192，warm） | 2.66 s；wall 88.16 s（load 主导）；RSS 1.29 GB | 契约 §6 |
| final roles 冷链（prepost→layers→cls） | 602 s（layers 特化 585.9 s） | 契约 §6 |
| 4-role 冷运行（含惰性 layers 特化） | **534.21 s**；layer_00 521.31 s、layer_23 533.58 s；peak RSS 1.81 GB | `parity/results/24l_final_hf_gate/roles4_mask/manifest.json` |
| **Swift CLI `--check` 冷特化（旧 sidecar `1db1aa7b…`，历史）** | **656.2 s**（wall 656.41 s）；peak RSS 1.97 GB；无推理。**final sidecar 的 post-change check 为热缓存 0.0 s 特化、wall 0.09 s、RSS 21 MB（load-only）；canonical final cold 待补。** | `parity/results/logs`、`swift_cli_check_postchange.log` 与交付文档 §3.4 |
| **Swift CLI 真实 embed（热缓存，支持证据）** | load **0.0–0.1 s**、infer **16.93–23.85 s**、wall 21–24 s；max RSS ≈2.0 GB；compute=ANE；会话内运行、未绑定 bundle/Release SHA；canonical 已 PASS（见下） | `parity/results/logs/cli_tok_{1,2}.meta`、`swift_cli_embed_live_retry2.log` |
| **Canonical 裸 Terminal（warm-disk-cache cold）** | embed_cold load **0.0 s**、infer **15.23 s**；check 0.0 s；embed_warm infer **14.51 s**；max RSS **2.06 GB**；cold/warm 向量逐字节相同；39/39 tests；Release/metadata/manifest SHA 绑定 | `gate-c/evidence-20261113T015952Z/summary.txt` |
| Swift 测试套件 | 39 tests / 5 suites，36.82 s，max RSS 506 MB，exit 0（**2 个 skipped：`loadOnlyInterfaceCheck`、`dumpReferenceSamples`**）；canonical 运行已绑定 Release SHA | `parity/results/logs/swift_test_2026-11-12.log`、`gate-c/evidence-20261113T015952Z/swift-test.log` |
| 24L 热推理（layers 缓存热） | **13.6 s**（24 层合计，`parity/REPORT.md:65` 与 `roles4_mask/compare_vs_3role.json`）；逐层 dump 热运行 24 层 14.13 s、总计 27.66 s；cls 0.00–0.01 s；mask 0.01 s；embed 0.15–0.31 s | `parity/results/logs/layer_dump_asset_zh_long.log`、`parity/REPORT.md` |
| prepost 冷加载（`076960b0…`） | 0.784 s；0 F32/0 拓扑 | `full_build_hf_fp16_bidi_tiled_prepost_verify/logs/cold_asset_check/cold_summary.json` |
| mask f16 资产冷加载 | 0.53 s；RSS 408.6 MB | bundle `metadata.json` → `role_assets.mask.{load_s,rss_mb}` |
| FP32 单层冷加载（对照） | 1.48 s；**无 ANE 区域** | `ane-compiler/probe/fp32_layer_probe.json` |

## 2. 解释与边界

- **冷启动由特化主导**：24 层首次特化约 8.8–9.8 min；这段时间不是推理延迟，不能作为延迟指标。
- **热推理**：24 层约 13.6 s（S=8192、FP16、单次完整上下文），cls/mask 可忽略；embed 取决于 GPU/CPU 路径。生产 Swift CLI 热缓存实测 infer 16.93–23.85 s（含 `compute=ANE`），wall 21–24 s。
- **CLI 冷启动**：656.2 s 是**旧 sidecar `1db1aa7b…`** 的 `--check` 冷特化（历史）；final sidecar 的 post-change check 为热缓存 0.0 s（wall 0.09 s / RSS 21 MB）。canonical 裸运行已完成（`gate-c/evidence-20261113T015952Z/`）：其 `embed_cold` 使用**热磁盘特化缓存**（load 0.0 s、infer 15.23 s），不是冷编译；纯冷尝试 `evidence-20261113T013203Z/` 在 24 层冷编译后加载 mask 时 `_GenericObjCError`（运行时顺序问题，见 `gate-c/CANONICAL_RUN_NOTES_2026-11-13.md`）。真实 embed 前两次失败源于同一 mask 缓存问题（归档后恢复）。冷特化时间不是推理延迟。
- **内存**：4-role 冷运行 peak RSS 1.81 GB；layers 冷特化 RSS 2.27 GB。
- 未执行项：Swift CLI 正式基准（powermetrics、重复热推理、冷/热分源统计）；用户已明确取消跑分轮次，本记录不重新启动。
- 结论：速度只作记录；不因延迟拒绝交付。

## 3. 证据路径

- `research-evidence/bge-m3-2026-11-11/parity/results/24l_final_hf_gate/roles4_mask/manifest.json`
- `research-evidence/bge-m3-2026-11-11/parity/results/logs/layer_dump_asset_zh_long.log`
- `research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_bidi_tiled_prepost_verify/logs/cold_asset_check/cold_summary.json`
- `research-evidence/bge-m3-2026-11-11/perf/run-2026111*-*/run.log`（均为 preflight-only）
