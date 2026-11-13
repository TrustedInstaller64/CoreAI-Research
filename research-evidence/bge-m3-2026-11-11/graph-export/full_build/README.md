# #18 full FP16 graph build — evidence index

日期：2026-11-11 · 负责人：graph-export · 范围：S=8192、24 层 per-layer 图探针。**未加载 BGE-M3 权重，未做完整资产特化，未做 8192 推理。**

## 产物

| 目录/文件 | 内容 |
|---|---|
| `full_build/` | 主资产 `bge_m3_encoder_fp16.aimodel`（契约默认 int32 layer mask） |
| `full_build/metadata.json` | bundle 契约元数据（#15 键 + `retrieval_chunk_size=256/scope=application`） |
| `full_build/export_report.json` | 图统计、liveness、storage、metadata、RSS |
| `full_build/build.log` | 构建日志（无 F32/拓扑警告；编译警告只在 load 时出现） |
| `full_build/layer_load_check.log` | 单层 int32-mask、preferred-ANE **仅 load**（无推理） |
| `full_build_additive/` | 消除实验资产（`mask` entrypoint + f16 additive layer mask） |
| `full_build_additive/layer_load_check_additive.log` | 单层 additive-mask load 检查 |
| `full_layer_load_check.py` | 单层 S=8192 特化检查脚本（不调用推理） |
| `coreai-models/models/bge_m3/export.py` | 构建脚本 |
| `coreai-models/models/bge_m3/README.md` | 使用说明 |

## 几何与 entrypoints

config 来自 `research-evidence/bge-m3-2026-11-11/hf-config/config.json`：hidden 1024、24 层、16 头（head_dim 64）、FFN 4096、vocab 250002、position 表 8194、eps 1e-5、S=8192、BC1S、B_k=1024、fp16。

主资产（26 functions）：

- `embed(input_ids int32 (1,8192), position_ids int32 (1,8192), embedding_table f16 (250002,1,1024)) -> hidden_states f16 (1,1024,1,8192)`；word 表是图输入，不物化（示例用 stride-0 占位）。
- `layer_00..layer_23(hidden_states, attention_mask int32 (1,8192)) -> hidden_states`；24 个 entrypoint **共享同一随机层权重**（图探针模式）。
- `cls(hidden_states) -> cls_embedding f16 (1,1024)`；CLS row0 + L2 `max(norm,1e-6)`。

additive 实验资产（27 functions）额外含 `mask(attention_mask int32) -> additive_mask f16 (1,8192,1,1)`，layer 输入改为 f16 additive mask；其余相同。

## 图统计（S=8192）

| 图 | raw export | decomp | max rank | forbidden | 未融合 liveness |
|---|---:|---:|---:|---|---:|
| embed | 28 | 27 | 4 | none | 50.4 MB |
| layer (int32) | 4381 | 5512 | 4 | none | **226.5 MB** |
| layer (additive_f16) | 4372 | 5504 | 4 | none | **226.5 MB** |
| mask | 12 | 11 | 4 | none | 0.0 MB |
| cls | 13 | 12 | 4 | none | 16.8 MB |

liveness 口径与 #8 相同（节点输出 live 到 last use；小输入计入，>64 MiB 的 external embedding 表输入不计）。整层 226.5 MB 介于 #8 的 attention 87.2 MB + FFN 209.7 MB 的叠加区间，符合“峰值由 FFN/GELU 主导”。

asset：50.3 MB（共享层权重 ~25.5 MB + position 表 16.8 MB + 图元数据），storage `Float16 20.99M 元素 / Int32 / UInt32 / Float32(1) / UInt64(1)`；MLIR 严格类型检查 `xf32`/`f32>`/`Float32` 均为 0 —— 那 1 条 Float32 是 asset 级条目，不在计算图。

### embed 图的 1 个 int8 节点（#22 接口澄清）

`graphs.embed.dtypes` 中的 `torch.int8: 1` 不是 word 表，也不是量化表：

- 节点名 `p_gather_embeddings_zero_point`，shape `()`，**users=0**；来自 `GatherEmbeddings` 的 int8 量化占位参数（`nn.Parameter(torch.zeros([], dtype=torch.int8))`），在 f16 表路径中完全没有参与计算。
- 真正的 `embedding_table` 图输入是 **Float16 `(250002,1,1024)`**；导出脚本现在会在图内断言该 placeholder dtype 为 float16，并把 `embedding_table_input_dtype=float16` 与 `int8_placeholders`（name/shape/users）写入 `export_report.json`。
- 运行时按 asset descriptor fail-closed（不要把 int8 标量当成表）是正确的。`#19` 真实资产必须保持 `embedding_table` 输入为 f16；若要改用 int8 表，需单独验证 `GatherEmbeddings` 的 int8 scale/zero_point 路径后再改 descriptor。

构建进程 RSS：344 MB（起）→ 1319 MB（终），无 OOM/降级。

## metadata

资产 `creator_defined_metadata` 与 sidecar 均写入：`attention_query_mode=full_8192`、`execution_contract=single_call_full_context`、`runtime_query_len=8192`、`attention_key_block_size=1024`、`graph_granularity=per_layer`、`mask=key_only_additive_f16`、`dtype=fp16`、`layers=24`、`context_length=8192`、`token_type=constant_row`、`normalize_embeddings=true`、`embedding_table=graph_input`、`embedding_table_dtype=float16`、`weights=random_shared_graph_probe`、`distinct_layer_weights=false`；sidecar 另有 `retrieval_chunk_size=256`、`retrieval_chunk_scope=application`（检索侧，不进图）。

## F32 I/O + ANECCompile 告警（#18 必查）

单层 S=8192、preferred-ANE **仅 load**（不推理）：

| 模式 | F32 I/O 告警 | ANECCompile 拓扑排序失败 | load | 结果 |
|---|---:|---:|---:|---|
| int32 layer mask（默认契约） | 2 | 2 | 10.29 s | load OK（preferred ANE；allowed CPU/GPU/ANE） |
| additive_f16（`mask` entrypoint） | **0** | 2 | 9.67 s | load OK |

结论：

- F32 I/O 告警来自 int32→f16 mask cast（与 #8 `maskcast.log` 一致）；**additive_f16 可以把该告警降为 0**。
- ANECCompile 拓扑排序失败在两种模式都出现，且 #8 的 q8192 BlockedSDPA 日志也有同样错误 → 是 q8192/SDPA 图在该编译器上的分区问题，不是本 mask 改动引入，也未被消除。
- 因此当前 full asset：**requested preferred-ANE、无显式 CPU fallback、load 成功**；但**不能声称无 MPSGraph/分区回退，也不能声称逐 region ANE 驻留**。若 #19/#27 要 ANE-first，需继续消除拓扑排序失败或给出 region 级证据。

## 重要限制

- 24 个 layer entrypoint 共享一份随机权重；资产结构完整但**不可用于推理/质量评估**。metadata 已标 `weights=random_shared_graph_probe`、`distinct_layer_weights=false`。
- #19 必须用真实 HF 权重 + `--distinct-layer-weights` 重建；预计权重常驻 ~604 MB（24×25.2 MB），需按 Gate B/内存计划顺序执行。
- 未加载 BGE-M3 权重、未做完整 26/27 entrypoint 资产特化、未运行 8192 推理（用户裸 Terminal）。
- 未做真实权重 LN feature variance（#19），未做 powermetrics/Instruments（#27）。
