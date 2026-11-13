# #34 Q-B A/B pilot — A 选定（Bidi tiled q256, 27 entrypoints）

日期：2026-11-11 · 负责人：graph-export · 范围：真实权重单层 S=8192 cold load + S=1024 parity。**未重建 24 层、未跑 8192 推理。**

## 结论

- **A 选定**：27 entrypoints（`embed`、`mask`、`layer_00..23`、`cls`），`mask` entrypoint 输出 f16 `(1,S,1,1)`，layer 内 `permute(0,2,3,1)` → Bidi `(1,1,1,S)`。
- **B 拒绝**：26 entrypoints（layer 直接 int32）冷 load `fullyPlacedOnANE=false` / `noGPUActivity=false`。
- 仍不能写“ANE-first 已通过”：只有单层资产 cold load 证据；24 层资产、4 层 cold load、真实 HF parity 的门槛结论属于 #35/#36/#37。

## A/B manifest（真实 layer_00 权重，S=8192，cold load-only）

| 指标 | A（additive_f16, 27） | B（int32, 26） |
|---|---|---|
| manifest `fullyPlacedOnANE` | **true** | false |
| `noGPUActivity` | **true** | false |
| `ane.calleeName` / `ANE_region` | true / true | true / true |
| `ANERegionsHash[h13g]` 第二段非空 | **true** | true（仅部分区域） |
| context_open_s | 29.54 | 53.01 |
| F32 I/O 警告 | 3（mask entrypoint） | 3 |
| 拓扑排序错误 / ANECCompile FAILED | 0 / 0 | 0 / 0 |
| layer 图节点 / liveness | 11,744 / 252.8 MB | 11,752 / 252.8 MB |
| rank / forbidden | 4 / none | 4 / none |
| 层图 dtypes | 全 f16 | f16 + int32（无 F32） |

产物：

- `qb_pilot_A/bge_m3_encoder_fp16.aimodel`（25.5 MB 层权重；`word_embeddings_fp16.bin` 488 MB）
- `qb_pilot_A/logs/cold_asset_check/cold_summary.json`
- `qb_pilot_B/...`（对照）

## metadata（最终裁决 A）

bundle `metadata.json → contract`（权威）：

```
attention_impl=bidi_tiled
attention_query_mode=query_tile
query_tile_size=256
query_tile_scope=in_graph
query_tiling=32
runtime_query_len=8192
execution_contract=single_call_full_context
attention_key_block_size=n.a.
mask_input_dtype=fp16_additive
mask_layout=boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)
```

`.aimodel` 内嵌 metadata 保持 `attention_query_mode=full_8192` 非权威镜像。**未创建 implementation.json**。

## parity（真实权重，S=1024，4 tiles，右 pad 128）

vs **HF encoder layers**：

| 层数/dtype | PSNR (all) | max_abs | cosine |
|---|---:|---:|---:|
| 1L fp32 | 62.98 dB | 0.0167 | 0.9999997 |
| 1L fp16 | 59.75 dB | 0.0234 | 0.9999992 |
| 4L fp32 | 58.35 dB | 0.0179 | 0.9999990 |
| 4L fp16 | 56.08 dB | 0.0469 | 0.9999983 |

vs **F/BlockedSDPA（同权重/输入/mask）**：

| 层数/dtype | PSNR | max_abs | cosine |
|---|---:|---:|---:|
| 1L fp32 | 134.14 dB | 6.7e-6 | 1.0 |
| 1L fp16 | 69.44 dB | 0.0156 | 1.0 |
| 4L fp32 | 127.98 dB | 1.1e-5 | 1.0 |
| 4L fp16 | 62.83 dB | 0.0469 | 0.9999990 |

说明：Q-B 与 F 的相对差异很小；绝对 HF 误差在 fp16 下为 59.75/56.08 dB，**未达严格 60 dB**，不得写“HF parity 通过”（归 #36/#25）。exact 8192 HF 参考未生成，标 UNVERIFIED。

## 数值/结构测试

`pytest_xlmr_encoder.log`：**19 passed**（15.14 s）。新增：

- tile q256 vs full-query Bidi：fp32 ≥70 dB、fp16 ≥55 dB；
- tile 边界 S=512（2 tiles）与 padding 不变性；
- mask 布局：boundary `(1,S,1,1)` 不直接进 Bidi，层内 permute；
- Bidi 层导出 rank≤4、无 matmul/reshape/unflatten 残留、graph 内无 Float32。

## 后续证据（ane-compiler / team-lead；仅记录，不改变本 pilot 结论）

- **C（vec_blocked）standalone 单层**：SHA `c6b31983`，fully ANE（0 F32 / 0 拓扑，1098 节点、238.1 MB），parity 与 Q-B A 差 ≤0.2 dB。未集成 production。
- **A layers-only 资产 `ba55af2c`：24/24 layers fully ANE**；但 27-entrypoint 全资产（embed + mask + layers + cls）为 MPSGraph；4 层全量资产 ANE。
- 因此 A 仍是主路径；**split bundle**（layers-only 与 embed/mask/cls 分开）需 team-lead/用户批准后才改 builder。24L parity 由 team-lead 单独调度。

## 限制

- 本 pilot 只冷 load 了单层资产；4 层只有 CPU parity，没有 4 层 cold load。
- 本 pilot 未重建 24L；后续 layers-only 24/24 ANE 证据来自 team-lead 调度，不是本资产的结论。
- A 的 3 条 F32 警告来自 `mask` entrypoint 的 int32→f16 cast；层图 0 F32。manifest 仍 fully-placed。
- 速度不作为门槛（用户优先级 FULL ANE > 质量 > 速度）。
