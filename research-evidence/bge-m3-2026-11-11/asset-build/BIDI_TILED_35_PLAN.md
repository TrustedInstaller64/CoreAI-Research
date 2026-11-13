# #35（canonical）Q-B（Bidi tiled q256）split bundle — 结果

状态：**A 采用 split bundle：layers-only + prepost（embed+cls），均已 cold 验证；24 层 24/24 fully ANE，prepost fully ANE。** C 未采用。最终多资产目录组装与 tokenizer 放顶层仍待后续任务（#41/docs）。

## 最终 roles（team-lead 定稿）

- `roles.layers = assets/layers.aimodel` → `ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56`（25 entrypoints：mask + layer_00..23）。
- `roles.embed = assets/prepost.aimodel`、`roles.cls = assets/prepost.aimodel` → `076960b03ee4317b068d09daf5a9ab202d1c26a7696d13facc1dbe1a073e1490`（2 entrypoints：embed + cls）。
- 无 host CLS；embed/cls 复用同一 prepost 资产。

## 实测证据

| 资产 | 函数 | cold context | RSS | F32 / 拓扑 / FAILED | manifest |
|---|---:|---:|---:|---|---|
| layers `ba55af2c…` | 25 | 635.304 s | 51.8→2271.95 MB | 3 / 0 / 0 | fullyPlacedOnANE=true, noGPUActivity=true, ANE region 非空 |
| prepost `076960b0…` | 2 | 0.784 s | 51.8→103.5 MB | 0 / 0 / 0 | fullyPlacedOnANE=true, noGPUActivity=true, callee=2, ANE_region=2 |

prepost 的 `embed` load_s 0.027 s、`cls` 0.002 s（cold 窗口后的 warm_handle）。layers 的 per-function loads 为 warm_handle。cold check 在 parity torch 参考仍运行时执行，但 parity 的资产 ANE 特化阶段已完成（`asset layer_00: 1.42s`），prepost 为独立新 SHA、无缓存冲突。

## 文件与 SHA

- layers bundle：`full_build_hf_fp16_bidi_tiled_layers24_verify/`；sidecar entrypoints 已修正为 mask+layer_NN；manifest task `#35`、12 files、SHA `98cadc13a1d19e4613da6edc4803e3926b119712c1db77a33553afcb3b2cad5f`、`manifest_ok=true`；`verification.json`。
- prepost bundle：`full_build_hf_fp16_bidi_tiled_prepost_verify/`；sidecar entrypoints 修正为 embed+cls；manifest task `#35`、11 files、SHA `c10c5be36191247491c0534c4a26d06d7f31040c333cbe476308f9910b644dcc`、`manifest_ok=true`；`verification.json` 含 cold facts。
- roles 草稿：`QB_MULTI_ASSET_ROLES_DRAFT.json` 与 layers bundle 内 `metadata.roles-draft.json`（按 docs/research/bge-m3-layers-only-bundle.md 的 `assets.roles` 结构）。
- word table 两 bundle 均为 512,004,096 B / `5b33515c…`；tokenizer 不在 role bundle，可用 `full_build_hf_fp16/tokenizer`（3 文件 SHA 已记录）。
- 24L 全量 `full_build_hf_fp16_bidi_tiled/`（`bae130bc…`，27 函数）保留为 MPSGraph fallback，不是 ANE 交付路径。

## 旧 27-entrypoint 全量资产（fallback）

- 构建在 hold 前启动并完成（535 s，peak 2900 MB，无 OOM）；asset 629,004,869 B；27 entrypoints；sidecar contract A；无 implementation.json；manifest 已修复、bundle_verify 全 true。
- cold 全资产仍 MPSGraph fallback（#35 24L scale finding），不作为 ANE 声明主体。

**等待用户 A/C 选择**：选 A 则补 tokenizer + cold load + 交 #36/#37；选 C 则需 graph-export 集成后重建（A 资产保留作 fallback，不删除，除非另行指示）。

## 24L scale finding（2026-11-11，暂停构建）

- layers-only（新 SHA `ba55af2c…`）**24/24 fully ANE**；4L 全量 full ANE；**27-entrypoint 全资产仍 MPSGraph fallback**。
- 建议（待 team-lead/用户批准）：bundle 拆分 **layers-only** + **embed/cls**；先测 embed+cls 合并小资产能否 full ANE，否则 pre/post 走 CPU/MPS，ANE 声明仅限 24 层。
- **暂停所有新构建/冷 load/tokenizer 打包**；重编译前检查内部盘（architect 报约 425 MiB；本地 `df -k` 于 19:33 显示约 2.7 GiB 可用，需复核时点/卷；不得删除他人资产）。
- A 为主，C 可选。

## 0. 输入

- 真实权重：`downloads/bge-m3/model/pytorch_model.bin`，2,271,145,830 B，SHA `b5e0ce34…6aad38`。
- #34 builder 已报告 **Q-B A 冻结**（2026-11-11）：27 entrypoints、sidecar contract A、单层 manifest fully ANE；任务状态仍 in_progress，#35 等 team-lead/用户 **GO** 才构建。
- 输出目录待确认：graph-export 冻结命令示例用 `full_build_hf_fp16_bidi`，canonical #35 任务写 `full_build_hf_fp16_bidi_tiled`；构建前以 team-lead 确认为准。
- #34 当前有**三个候选**：A/B（Bidi tiled q256，sidecar query_tile 契约）+ **C（vec-blocked，full_8192）**。
- **A（27, additive_f16）已选定为 #35 默认形态**（真实权重单层已 fully ANE；B=26 int32 仅部分 ANE）。C（vec-blocked）因实现 bug **暂停**；修复后重跑 parity，若 S=1024 达到 60 dB / cosine 0.99999 再重评；**未达标即停止 C**，按 A=27 构建。
- Q-B 单层/4 层 parity 实测 **59.75 / 56.08 dB**，低于严格 60 dB / cosine 0.99999；用户仍保留 A 并继续 ANE 尝试（延迟单列）。最终选择前不构建。
- **在最终候选选择前不构建、不创建输出目录**。
- **用户优先级（2026-11-11，覆盖速度门禁）**：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确的图内 tiling 可接受）> 速度**。速度只记录，不作为拒绝条件；F/MPSGraph 仅在没有 full-ANE 路径时作 fallback；不得为速度牺牲 full ANE。Q-B A 与 C 均按“full ANE + 质量”评估；C 修复后 parity 达标可优先于 Q-B。参考 `bge-m3-bidi-tiled-contract.md` §0 与 Gate A §5。

## 1. 最终 mask/entrypoints（architect 2026-11-11）

- **A = 27**：`--mask-mode additive_f16`；`mask` entrypoint 输出 f16 `(1,S,1,1)`；layer 输入 f16，层内 permute 到 `(1,1,1,S)`。
- **B = 26**：`--mask-mode int32`；layer 输入 int32，层内 cast/additive/permute。
- 两者 ANE 都通过时默认 **A**；否则用通过者（以 #38 pilot 的 manifest 放置与告警为准）。

## 2. 构建（参数待 #38 冻结）

输出：`research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_bidi_tiled/`（新目录；若任务编号合并，以最终指定为准）。

```bash
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 24 --distinct-layer-weights \
  --attention-mode bidi_tiled \
  --query-tile-size 256 \
  --mask-mode additive_f16 \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_bidi_tiled
```

A 形态 = **27 entrypoints**：`embed`、`mask`（int32 `(1,S)` → f16 `(1,S,1,1)`）、`layer_00..23`（f16 mask，层内 permute 到 `(1,1,1,S)`）、`cls`。

#34 pilot 预期/已知（真实 layer_00）：
- 单层 11,744 节点、liveness 252.8 MB、rank 4、层图 0 F32、0 拓扑；manifest fullyPlacedOnANE/noGPUActivity/ANE region。
- `mask` entrypoint 有 **3 条 F32 I/O 警告**（层图 0）；冷 load 单层资产 context_open ≈ 29.5 s；24L 总冷编译未测。
- HF parity S=1024：1L fp16 59.75 dB / 4L 56.08 dB（未达严格 60，不得写 parity 通过；#36 守门）。

metadata 口径（**team-lead 最终裁决 A**，2026-11-11；明确撤销 B）：

> 最终口径（team-lead / architect-lead / attention-design 2026-11-11 一致确认）：**A 唯一有效；B 与 `bundle/implementation.json` 全部撤销**，不再讨论 metadata 权威源。**当前不构建，等 #34 freeze。**

- bundle sidecar `metadata.json → contract` 为权威，写：
  - `attention_impl=bidi_tiled`
  - `attention_query_mode=query_tile`
  - `query_tile_scope=in_graph`
  - `query_tile_size=256`
  - `query_tiling=32`
  - `runtime_query_len=8192`
  - `execution_contract=single_call_full_context`
  - `mask_layout`（A/B 边界，见下）
- `.aimodel` 内嵌 full_8192 仅**非权威镜像**；parser 不因差异 fail closed；parser 必须接受 `query_tile`（runtime-cli tests→Release，报时间戳/strings）。
- **不使用 `bundle/implementation.json`**。
- `mask_layout` 边界口径：
  - A（27）：`boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)`
  - B（26）：`boundary_int32_(1,S); internal_bidi_(1,1,1,S)`
- F fallback：int32 `full_build_hf_fp16`（main.mlirb `eeb08e9e…`），保留不动。

## 3. 构建验收

- 权重：389/389（+pooler 2 ignored）、24 层 SHA 互异、token_type abs_max 0.1995849609375。
- 词表：512,004,096 B，SHA 与源一致；tokenizer 3 文件。
- 图：单层约 11.7k 节点（#33）、rank≤4、无 forbidden、无 f32 计算 dtype；storage 审计（Float16 主，1×F32/1×UInt64 asset 级）。
- **新 main.mlirb SHA ≠ `eeb08e9e…`**；旧缓存不动、不复用旧 SHA 缓存。
- bundle manifest 覆盖资产/词表/tokenizer/最终日志；文件数按实际清单记录（不强凑 19）。
- sidecar `metadata.json.contract` 为权威（query_tile/q256/32/mask_layout）；`.aimodel` 内嵌 full_8192 镜像允许；parser 接受 `query_tile`；不生成/不使用 `implementation.json`。

## 4. 冷编译策略（architect 修正）

- 一个资产只有一个 `main.mlirb` SHA，**特化是整资产一次**；不要逐层移动缓存。
- 正确流程（`cold_asset_check.py`，已准备未执行）：
  1. 冷跑前把**仅新 SHA** 的缓存条目一次性 rename 到外部归档（同卷，不删除、不碰旧 F 缓存）；
  2. 单进程 preferred-ANE 打开整资产并 load 全部 entrypoints（不推理）；
  3. 记录 `context_open_s`（冷特化窗口）、RSS、F32/拓扑/ANECCompile 计数；
  4. 逐函数 load 时间标注 **warm_handle**；manifest 解析 `ANERegionsHash` 第二段、`fullyPlacedOnANE`、`noGPUActivity`、`ane.calleeName`、`ANE_region`。
- 若确需逐层冷证据：只能构建 24 个单层独立 SHA 资产（可选实验，非 Gate C 必需）。

## 5. 待确认 / 依赖

1. #34 完成 C 单层对照并 freeze builder CLI/参数；A 已是 #35 默认形态。
2. 若最终改选 C（full_8192/vec_blocked），需 team-lead/用户确认并重写本计划。
3. 冷跑缓存归档目录批准（默认 `/Volumes/ExternalCoreLibrary/CoreAI/tmp/bge-bidi-cold/`，同卷 rename）。
4. 输出目录 `full_build_hf_fp16_bidi_tiled`（创建目录也等 freeze）。

## Builder metadata template bug（2026-11-11，未改生产 builder）

实测（layers-only `full_build_hf_fp16_bidi_tiled_layers24_verify`、embed-only `..._embed_verify`）：

- `--skip-embed`/`--skip-cls`（以及 `--layers 0`）时，sidecar `contract.entrypoints` 仍模板化列出 `embed`/`mask`/`layer_NN`/`cls`，与资产实际函数不符。
- `export_report.task` 与 `bundle_manifest.task` 硬编码 `"#19 full FP16 asset build"`，Q-B 构建仍是 #19 标签。
- 已在 layers-only bundle 手工修正 entrypoints、report/manifest task 与日志哈希，并写 `verification.json`。
- 建议（待 architect 确认后再改 builder）：entrypoints 由 converter 实际 program 列表派生，或在 `--skip-*`/`layers=0` 时条件生成；增加 `--task-label` 写入 report/manifest；为 skip 组合加测试。当前不改生产 builder。
