# #17 tiny XLM-R export smoke — evidence index

日期：2026-11-11 · 负责人：graph-export · 范围：tiny 随机权重，**未加载 BGE-M3 权重，未构建 24×8192 图**。

## 文件

| 文件 | 内容 |
|---|---|
| `coreai-models/python/src/coreai_models/models/ios/xlmr_encoder.py` | 重写 encoder（#16 交付） |
| `coreai-models/python/tests/test_model_units/test_models/test_ios_layers/test_xlmr_encoder.py` | 12 项 tiny 测试 |
| `research-evidence/bge-m3-2026-11-11/graph-export/tiny_smoke.py` | 导出/转换/asset/runtime/LN 烟测脚本 |
| `research-evidence/bge-m3-2026-11-11/graph-export/tiny_smoke_report.json` | 本次全部数值（cast / runtime / LN） |
| `research-evidence/bge-m3-2026-11-11/graph-export/tiny_smoke.log` | 原始运行日志（含一次 ANE transient OOM 与重试） |
| `research-evidence/bge-m3-2026-11-11/graph-export/pytest_xlmr_encoder.log` | pytest 命令与结果：**15 passed**（8.39 s；#17 复核时 12 项，#18 新增 external-embedding、additive-mask、int8-zero-point 三项） |
| `research-evidence/bge-m3-2026-11-11/graph-export/ln_mlir.txt` | LayerNorm 资产 MLIR：**f32 出现次数 = 0**，Float32 storage 定位 |
| `research-evidence/bge-m3-2026-11-11/ane-compiler/probe/task8-tiny-ane-probe.md` | #8 的 mask/q 负例与 BlockedSDPA q8192 观测 |

环境：Apple M1 / macOS 27.0.1；torch 2.9.0、transformers 5.12.1、coreai-torch 0.4.3、coreai-opt 0.3.0；`USE_OS_COREAI=1`。pytest 隔离安装于 `/tmp/bge_m3_test_pkgs`，未改动部署 venv。

## 结构（#31 复核项 1）

- embeddings：`word + position + token_type` 求和 → permute 到 BC1S → **LayerNormReauthored(eps=1e-5)**（`xlmr_encoder.py` 的 `XLMRobertaEmbeddingsForiOS`）。
- 每层 post-LN：`x = LN1(x + out_proj(BlockedSDPA(qkv(x))))`；`x = LN2(x + fc2(GELU(fc1(x))))`。
- **24 层后无 final LayerNorm**；CLS = `last_hidden_state` row 0，dense 再做 L2 `max(norm, 1e-6)`。
- 证据：`test_architecture_matches_hf_snapshot`（embeddings LN 存在、两层 LN eps 与 HF 一致、无 `final_layer_norm`）；`test_embeddings_parity_with_hf`（embeddings 段单独对 HF，PSNR ≥90 dB 门槛）；`test_fp32_parity_with_hf[False/True]`（右 pad / 全有效）。

## 数值（#31 复核项 3、4、5）

| 项 | 结果 | 证据 |
|---|---|---|
| fp32 vs HF（右 pad，S=32） | PSNR 125.16 dB，max_abs 1.86e-6 | #16 报告 / 测试 ≥70 dB |
| fp32 vs HF（全有效） | 测试通过（≥70 dB） | `test_fp32_parity_with_hf[True]` |
| fp16 重写 vs HF fp16 | 61.89 dB（reauthored）/ 61.90 dB（exact），max_abs 3.9e-3 | 测试 ≥55 dB |
| 运行时 vs torch fp16（preferred ANE） | **PSNR 62.37 dB**，max_abs 5.86e-3，无 NaN/Inf | `tiny_smoke_report.json.runtime_round_trip.compare` |
| CLS | cosine 1.0，max_abs 3.7e-4，L2 范数 1 | 测试 |
| padding 不变性 | 有效位置 max Δ = 0 | `test_padding_token_ids_do_not_change_valid_positions` |
| position 反例 | `[0,7,2,1,1] → [2,3,4,1,1]`，并断言不等于 `arange(0..)` / `arange(1..)` | `test_position_ids_follow_hf_cumsum_rule`（arange 方案另由 #10 `parity_tiny` 负例覆盖；position_ids 是显式图输入，图内不会生成 arange） |
| mask 布局 | `(1,S,1,1)`，仅 0/-40000，f16 | `test_mask_is_key_only_blocked_sdpa_layout` |
| BlockedSDPA mask 负例 | 传 `(1,1,1,S)` 会按 dim1 切空 | #8 报告 §2.1/§3；契约 #15 |
| Bidi q>576 + key-only | q=577 导出 `IndexError`（q≤576 正常） | #8 报告 §3、§8 |

运行时加载/执行耗时（0.37 s / 0.028 s，S=32）只作冒烟，不是性能结论。

注：`tiny_smoke.log` 中早期主模型阶段记录 62.296 dB，最终 `tiny_smoke_report.json` 为 62.3725 dB；两者是同一 tiny 变体的不同运行（重跑以记录 compute 字段），均 ≥40 dB，不构成不一致。报告数值以 JSON 为准。

最终成功运行（62.3725 dB）attempt=1、OOM 重试 0 次；`runtime.compute=neural_engine`，`cpu_fallback_after_ane_oom=false`（见 `tiny_smoke_report.json.runtime_round_trip.runtime`）。

### F32 I/O 告警的证据边界（17:58:05）

`tiny_smoke.log` 在 **2026-11-11 17:58:02–17:58:05、PID 86045、stage 2/3（fp16 主模型 asset + runtime round trip）** 记录了：

- `warning: ... "ane_validation_message"("Incompatible element type for ANE: expected fp16, ...") : failed: F32 I/Os not supported for this ANE architecture`
- `_ANECompiler : ANECCompile() FAILED ... "Compiler internal error: Couldn't do topological sort"`
- 关联的融合 op 源为 `_to_copy`，debug location 指向 `xlmr_encoder.py` L152 / L204 / L353（SelfAttention / EncoderLayer / Encoder 的调用栈）。

该告警与最终结果的关系和边界：

- 同一次运行最终仍以 **requested preferred-ANE specialization** 加载并执行（`compute=neural_engine`），产出 62.3725 dB、无 NaN/Inf。
- 最终资产本身是 fp16 图：decomp 303 个 Float16 值、storage_types 无 Float32（`tiny_smoke_report.json.runtime_round_trip`）。
- `cpu_fallback_after_ane_oom=false` **只表示没有显式切换到 CPU specialization**；它**不能证明没有 MPSGraph/分区回退，也不能证明逐 region ANE 驻留**。本次没有 Profiler/Instruments/powermetrics 的 region 级证据（#27 授权项）。
- 因此该告警是 #18 的必查项：需消除或量化（例如定位 `_to_copy` 具体来源、检查 ANECCompile 失败后被哪个分区承接）；若在完整资产复现，**不得声称 ANE-first**。

## dtype / 图结构（#31 复核项 6、7）

- decomp 图：raw 282 / decomp 308 节点，max rank **4**；无 `matmul` / `reshape` / `unflatten` / `tensor_split` / `einsum` 残留；图内 Float32 tensor 计数 **0**。
- cast 段（coreai-opt 可用）：fp32 export 311 节点 → cast 后 308 节点，仅 Float16/Int32/Int64。
- asset descriptor：输入 `input_ids/position_ids/attention_mask` 均 Int32 `(1×32)`；输出 Float16 `(1×64×1×32)`。
- asset storage_types：全图 `Float16/Int32/UInt32/UInt64`，**无 Float32**。
- LN 单图 asset 的 storage_types 有 1 条 Float32，但 `ln_mlir.txt` 显示 graph body 的 **f32 出现次数为 0**（eps 常量是 `tensor<f16>`）；该条目不在计算图内，不构成 f32 compute 回退证据。
- tiny 未融合 liveness（与 #8 相同口径：每个节点输出保持 live 到 last use 的上界）：
  - fp16 主图（S=32，raw 282 / decomp 308）：**0.1 MB**；
  - 分入口：`embed` 25 节点 0.0 MB、`layer_00` 284 节点 0.1 MB、`cls` 12 节点 0.0 MB；
  - fp32 decomp 0.2 MB、cast 后 0.1 MB。
  - **这不是 S=8192 整层 liveness**；后者按 Gate A 归 #18。tiny 数值小是因为 S=32/hidden=64，只证明图结构与统计口径。

## LayerNorm eps（#31 复核项 9）

`tiny_smoke_report.json.layer_norm_eps_sweep`（hidden 64 / S 32，非恒定 channel 输入）：

- eps fp16 bits `0x00a8`=168，值 1.001358e-5，subnormal。
- channel var=1e-4：vs fp32 eps=1e-5 max_abs 0.0120（PSNR 50.27 dB）；vs fp32 eps=0 max_abs 0.0890（26.48 dB）→ eps 生效，**无全局 FTZ**。
- channel var=1e-6：vs eps=1e-5 max_abs 0.0347（39.33 dB）；vs eps=0 1.2091（3.11 dB）；无 NaN → near-subnormal 精度边界。
- 运行时 compute = neural_engine（预先重试后成功；过程中一次 transient OOM 见日志）。
- 结论：`eps=1e-5 validated; no global FTZ; near-subnormal variance accuracy caveat`。

## 未完成 / 转下游

- 真实权重 feature variance 分布：按当前“不加载完整权重”要求 deferred 到 #19/裸 Terminal。
- 整层（S=8192）未融合 liveness/峰值：deferred 到 #18（本项只有 tiny asset 进程 RSS ~540 MB，不能当整层峰值）。
- AOT `coreai-build` 编译：本机无此工具；运行时为 OS runtime 特化。
- ANE 利用率/延迟：未跑 powermetrics/Instruments（#27 授权项）。
- 失败 op：本次转换/运行时无失败 op；负例是契约层（Bidi q>576 key-only、BlockedSDPA mask 布局）。
