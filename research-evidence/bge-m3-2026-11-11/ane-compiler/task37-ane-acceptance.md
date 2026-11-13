# Task #37：Bidi tiled 冷编译 / ANE 验收（证据整理）

日期：2026-11-11 · 负责人：ane-compiler · 本轮只整理既有 cold 证据与 manifest，**未重跑冷编译/加载**；未跑 perf/Instruments（team-lead 指示）；速度仅记录。

## 0. 结论（边界先写）

1. **24 层本体可以 full ANE**：layers-only 资产（mask + layer_00..23，25 entrypoints）24/24 `fullyPlacedOnANE`，`noGPUActivity`，`ANERegionsHash` 非空。
2. **24 层全量单资产（27 entrypoints，含 embed/cls）不能 full ANE**：27/27 load 成功，但 manifest 无 ANE 区域（空 hash、fullyPlacedOnANE=0）；干净重跑 ANECCompile FAILED=0 后仍无区域 → **结构性 all-or-nothing，不是偶发资源错误**。该资产只能作为 MPSGraph fallback / parity 资产，**不得称 ANE-first**。
3. **4 层全量资产（7 entrypoints）full ANE 通过**；**embed-only 只有 ANE region、非 fully placed**（部分放置）。
4. 交付路径应是 **layers-only 24L ANE 资产 + 独立 embed/cls 小资产**；不需要 6×4 分组。单资产全量需拆分。
5. Gate C 仍需 **#36 parity**；本报告只覆盖 cold/ANE 放置证据，不构成质量通过。
6. **决策（team-lead，2026-11-11）**：A（24L layers-only `ba55af2c`，24/24 fully ANE）为主交付；C 仅单层 full ANE，作为可选优化**暂不集成**；B=512/q 阶梯继续停止、不做测量；perf 另列、测量暂停。

## 1. 判据与方法

- 方法：`asset-build/cold_asset_check.py` / `check_full_asset.py` cold load-only，preferred `Neural Engine`，无推理。
- ANE 判据（#33 修正）：解析 `main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist`：
  - `ANERegionsHash[h13g]` 第二段 ≠ 空 SHA `E3B0C442…B855`；
  - `mps.fullyPlacedOnANE`、`mps.noGPUActivity`、`mps.ane.calleeName`（`…_ANE_region_*`）、`ANE_region`。
  - 不以 delegate 目录有无 `ANE/` 判断。
- 本轮所有 SHAs 的 manifest 由缓存文件**重新实读**核对（未加载模型）。

## 2. 证据表

| 资产 | main.mlirb SHA-256 | 函数 | cold context / wall | RSS | F32 | topo | ANECCompile FAILED | manifest ANE |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 24L 全量（embed/mask/24×layer/cls） | `bae130bc2cfb26cd01ff0dbdf1e1246a578bdf765c45a41b688319929dd3efa1` | 27 | 660.33 s / 664.14 s（首次）；137.10 s / 142.66 s（干净重跑） | 2.02–2.23 GB | 3 | 0 | 2（首次）/ **0（干净重跑）** | **无区域**；空 hash；aneAlignedIO=27 |
| 24L layers-only（mask/24×layer） | `ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56` | 25 | 635.30 s / 651.19 s | 2.27 GB | 3 | 0 | 0 | **fully ANE**；24/24；hash `4277A6E1…_99267883…` |
| 4L 全量（embed/mask/layer_00–03/cls） | `74cb65bc6b73b4126056fb391b755de73ccaa920e54bdcdd26dc6770b53c4e2f` | 7 | 99.88 s / 100.54 s | 534 MB | 3 | 0 | 0 | **fully ANE**；hash `316D8448…_B0BDB9F8…` |
| embed-only | `c6b0982b95ef21a3558cf88a4d2235a4131e59c87cb6356705b613384f820026` | 1 | 0.438 s / 0.68 s | 103 MB | 0 | 0 | 0 | **部分 ANE**：ANE_region + ane.calleeName；fullyPlacedOnANE=0 / noGPUActivity=0；hash `FCE22283…_79060F5C…` |

所有资产 `all_functions_load=true`、`wiring_ok=true`；cold_requested=true、fresh cache。

## 3. Manifest 实读值

| SHA | fullyPlacedOnANE | noGPUActivity | ane.calleeName | ANE_region | ANERegionsHash[h13g] 第二段 |
| --- | --- | --- | --- | --- | --- |
| `bae130bc…` | 0 | 0 | 0 | 0 | **空（E3B0…B855）** |
| `ba55af2c…` | ✓ | ✓ | ✓ | ✓ | `99267883…` 非空 |
| `74cb65bc…` | ✓ | ✓ | ✓ | ✓ | `B0BDB9F8…` 非空 |
| `c6b0982b…` | 0 | 0 | ✓ | ✓ | `79060F5C…` 非空（仅区域，非 fully） |

## 4. 失败与归因

- 24L 全量**首次** cold：2 次 `ANECCompile() FAILED`，文本为 `Failed to allocate memory for file backing`；当时内部盘仅 1.7 GiB free。
- 归档失败缓存、使用外置 TMPDIR 干净重跑：`ANECCompile FAILED=0`、topo=0、F32=3，但 ANE 区域仍为空 → **失败不是资源偶发，而是 27-entrypoint 全资产的放置策略（all-or-nothing）**。
- 24L layers-only 在相同资源条件下 fully ANE；4L 全量也 fully ANE → 阻断项是 **embed/cls 与 24 层同资产**，不是 24 层注意力本身。
- embed-only 仅部分 ANE（有区域、非 fully），因此“独立 embed 小资产”也只能声明“存在 ANE 区域”，不能声明 fully placed。
- F32=3 出现在 24L/layers/4L：来自 int32 mask/embed 边界（按此前的计数归因），不是 24L attention；embed-only F32=0。

## 5. 产物路径

- 24L 全量：`asset-build/full_build_hf_fp16_bidi_tiled/`
  - 首次冷证据：`logs/cold_asset_check/cold_summary.json`（664.14 s、ANEC=2）
  - 干净重跑：`logs/cold_asset_check_retry2/cold_summary.json`（142.66 s、ANEC=0、仍无 ANE）
- 24L layers-only：`asset-build/full_build_hf_fp16_bidi_tiled_layers24_verify/logs/cold_asset_check/cold_summary.json`
- 4L 全量：`asset-build/full_build_hf_fp16_bidi_tiled_4l_verify/logs/cold_asset_check/cold_summary.json`
- embed-only：`asset-build/full_build_hf_fp16_bidi_tiled_embed_verify/logs/cold_asset_check/cold_summary.json`
- 既有汇总分析：`asset-build/ANE_24L_SCALE_FINDING.md`
- manifest 缓存：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434/org.python.python/<sha>/…/manifest.plist`
- 缓存归档：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache-archive/bae130bc…/pre_cold/`（未删除旧 F 缓存）

## 6. 结论边界（必须保留）

- **可以写**：24L layers-only 资产 24/24 fully ANE；4L 全量资产 fully ANE；24L 全量单资产 27/27 可加载但 **无 ANE 区域**，只能 MPSGraph fallback。
- **不得写**：24L 全量单资产 ANE-first；embed-only fully ANE；任何推理性能/利用率结论（perf/Instrument 未跑）。
- 速度/context 时间仅作记录，不作质量或采用门槛。
- 本报告不覆盖 parity；Gate C 等待 **#36 parity**（dense/sparse/colbert）。
- #37 原文的“24 个 per-layer 独立资产冷 load”未执行；执行的是 **24L layers-only 单资产（25 functions）cold load**。若 Gate 要求逐层独立资产，需另立实验（每层独立 SHA，成本高）。
- powermetrics/OS trace 未执行（team-lead 指示）；无逐 region 利用率证据。

## 7. #37 完成状态

- 证据整理/冷编译与 ANE manifest 复核已完成；perf 按指示 descope；决策已记录。
- 任务系统当前仍因 **#35 未完成**而禁止将 #37 标 completed；需 asset-build/team-lead 先收口 #35，我再标记 #37 completed。
- Gate C 仍需 #36 parity；#37 只证明“24L layers-only/4L full ANE、24L 全量无 ANE”的放置事实。
- **决策记录（2026-11-11）**：A 为主交付；C 单层候选/未采用；B=512 与 q 阶梯停止；速度/测量暂停；24L 全量仅 MPSGraph fallback，不写 ANE-first。
