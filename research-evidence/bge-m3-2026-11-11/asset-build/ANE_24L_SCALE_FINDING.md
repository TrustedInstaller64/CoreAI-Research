# 24 层整资产 ANE 放置失败与 4 层分组可行（2026-11-11）

负责人：team-lead · 范围：#35/#37 冷编译证据 · 未修改生产 builder 之外的交付契约。

## 0. 结论

- **24 层 Q-B A 单资产（27 entrypoints）不能 full ANE**：cold load 27/27 成功、wiring 正确，但 MPSGraph manifest 的 `ANERegionsHash[h13g]` 第二段为空（`E3B0C442…`），`fullyPlacedOnANE/noGPUActivity/ANE_region` 均为 0，仅 `aneAlignedIO=27`。
- **4 层真实权重 Q-B A 资产（7 entrypoints）full ANE 通过**：`fullyPlacedOnANE=true`、`noGPUActivity=true`、`ANERegionsHash` 非空；F32=3（mask）、拓扑=0、ANECCompile FAILED=0。
- **24 层 layers-only 资产（mask + layer_00–23，跳过 embed/cls）full ANE 通过**：`fullyPlacedOnANE=24`、`noGPUActivity=24`、`ANERegionsHash` 非空；F32=3（mask）、拓扑=0、ANECCompile FAILED=0；context 635.3 s、RSS 2.27 GB。
- 结论：24 层图本身可 full ANE；**embed/cls 与 24 层合在同一资产时导致整资产 ANE 放置被放弃**（all-or-nothing）。交付路径 = layers-only 24L ANE 资产 + 独立 embed/cls 小资产；不需要 6×4 层分组。
- 当前 24 层全量单资产只能作为 **MPSGraph fallback / parity 资产**，不得写 ANE-first。

## 1. 证据表（cold load-only，preferred Neural Engine）

| 资产 | SHA-256 (main.mlirb) | entrypoints | context_open | RSS | F32 | topo | ANECCompile FAILED | manifest ANE |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 24L 全量（embed/mask/24×layer/cls） | `bae130bc2cfb26cd01ff0dbdf1e1246a578bdf765c45a41b688319929dd3efa1` | 27 | 660.33 s（首次） / 137.10 s（干净重跑） | 2.02–2.24 GB | 3 | 0 | 2（首次） / 0（干净重跑） | **无区域（空 hash）** |
| 24L layers-only（mask/24×layer） | `ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56` | 25 | 635.30 s | 2.27 GB | 3 | 0 | 0 | **fully ANE，24×fullyPlaced，region 非空** |
| 4L 真实权重（embed/mask/layer_00–03/cls） | `74cb65bc6b73b4126056fb391b755de73ccaa920e54bdcdd26dc6770b53c4e2f` | 7 | 99.88 s | 534 MB | 3 | 0 | 0 | **fully ANE，region 非空** |

24L 全量首次失败文本：`ANECCompile() FAILED … Failed to allocate memory for file backing`（当时内部盘仅 1.7 GiB free）。归档失败缓存后用外置 `TMPDIR` 干净重跑：`ANECCompile FAILED=0`，但 ANE 区域仍为空 → 不是偶发资源错误。随后 layers-only 24L 在相同资源条件下 fully ANE，确认 **embed/cls 是整资产 ANE 放置的阻断项**（all-or-nothing）。

## 2. 产物路径

- 24L：`asset-build/full_build_hf_fp16_bidi_tiled/`，冷证据 `logs/cold_asset_check/`（首次）、`logs/cold_asset_check_retry2/`（干净重跑）。
- 4L：`asset-build/full_build_hf_fp16_bidi_tiled_4l_verify/`，冷证据 `logs/cold_asset_check/`。
- 缓存归档：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache-archive/bae130bc…/pre_cold/`。

## 3. 约束与注意

- 内部盘 `/System/Volumes/Data` 一度仅剩 425 MiB；重负载编译会写 `$TMPDIR/com.apple.MetalPerformanceShadersGraph` 与 swap。外置 `TMPDIR` 未改变 MPSGraph 实际临时路径；后续重编译需先确认内部盘余量。
- 不要删除/移动旧 F 资产缓存；本次只归档了 `bae130bc…` 的新 SHA 条目。
- 24L 资产仍是 #36 parity 的有效对象；ANE 判据不因加载成功而改变。
