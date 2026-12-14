# Qwen3-1.7B 分层与 Strata 风格块调度实验（2026-11-10）

## 范围与结论摘要

- 模型：本地 Qwen3-1.7B，28 层、hidden 2048、16 个 query heads、8 个 KV heads、head_dim 128。
- 切分：4 个 block，每块 7 层；每个 block 是独立 `.aimodel` 资产，权重直接从 safetensors 分片读取，导出时不常驻完整 1.7B HF 模型。
- 运行：Core AI Python runtime，`SpecializationOptions.cpu_only()`；**没有 ANE、没有 Strata 构建、没有 Swift/iOS 集成**。
- 已实现：块链、单块驻留、顺序流式、双缓冲预取、带 warmup 的预取。
- 关键结果：
  - 4 个块导出成功，每块约 705.2 MB，单块导出 12.5–24.1 秒，峰值 footprint 3.1–3.6 GB，0 swaps。
  - 256-token prefill：全驻留稳态约 **2.92 秒/次**；纯流式约 **11.8 秒**；warmup 预取流式约 **8.7 秒**。
  - `AIModel.load` 是惰性的：热缓存下加载约 0–0.02 秒，真正的首次执行/特化成本在第一次调用。
  - 仅预取 `load` 没有收益；预取必须包含一次 **warmup 执行**，才能把下一块的首次调用成本提前。
  - 没有公开 unload/unmap/residency API；删除引用后 RSS 仍约 2.2–2.5 GB，但物理 footprint 只有约 345 MB，主要是 clean file-backed pages。

## 1. 导出

命令：

```sh
cd deployment/qwen3-1.7b/strata_blocks
QLEN=256 .../venv/bin/python export_blocks.py --block 0   # 1..3 同理
```

每个 block 的参数量约 352.35M（最后一块含 final norm，352.354M）。FP16 资产约 705.2 MB。

| block | 层 | 资产字节 | 导出 wall | 导出最大 RSS | 导出峰值 footprint |
|---|---|---:|---:|---:|---:|
| 0 | 0–6 | 705,213,548 (q8) / 705,213,619 (q256) | 12.5 / 24.1 s | 2.87 / 2.33 GB | 3.59 / 3.09 GB |
| 1 | 7–13 | 705,213,544 / 705,213,614 | 20.9 / 21.0 s | 3.08 / 2.54 GB | 3.59 / 3.34 GB |
| 2 | 14–20 | 705,213,543 / 705,213,620 | 20.7 / 24.2 s | 2.82 / 3.12 GB | 3.33 / 3.34 GB |
| 3 | 21–27 | 705,219,518 / 705,219,591 | 19.4 / 23.7 s | 2.40 / 2.47 GB | 3.34 / 3.59 GB |

四个块合计约 2.82 GB；完整 1.7B FP16 权重约 3.44 GB，差额主要是未纳入 block 的 embedding 表（约 0.62 GB）。

导出日志：

- `logs/export-block{0..3}.log`（q8）
- `logs/export-q256-block{0..3}.log`（q256）

## 2. 块链运行

输入为真实 embedding：tokenizer 输出 8 个 token；q256 实验把同一段文本重复填充到 256 token。所有模式最终 hidden 的 SHA256 摘要一致：

- q8：`fa20b57822c12df8`
- q256：`0cf3d3254c0feab8`

### 2.1 q8（8-token prefill）

| 模式 | 每块 load | 每块 run | 总 wall | 最大 RSS | 峰值 footprint |
|---|---|---|---|---:|---:|---:|
| 冷缓存流式 | 3.84 / 4.25 / 4.06 / 4.12 s | 0.087 / 0.101 / 0.119 / 0.166 s | 18.7 s | 3.13 GB | 1.09 GB |
| 热缓存流式 | 0.02 / 0 / 0 / 0 s | 1.554 / 2.025 / 1.372 / 3.636 s | 10.3 s | 2.77 GB | 1.09 GB |
| 全驻留 3 轮 | 0–0.05 s | 首轮 1.4–3.7 s；后两轮 1.3–5.3 s | 9.10 / 13.02 / 8.51 s | 3.18 GB | 1.09 GB |
| 仅 load 预取 | 0 | 1.55–3.63 s | 10.9 s | 1.89 GB | 1.09 GB |

`仅 load 预取` 的 `prefetch wait` 全是 0.00 秒，说明 `AIModel.load` 在页缓存热时几乎立即返回，真正成本不在 load。

### 2.2 q256（256-token prefill）

| 模式 | load | 每块 run | 总 wall | 最大 RSS | 峰值 footprint |
|---|---|---|---:|---:|---:|
| 全驻留 pass0 | 5.09 / 5.77 / 4.69 / 4.68 s | 3.766 / 4.272 / 2.945 / 2.242 s | 13.71 s | 3.18 GB | 1.09 GB |
| 全驻留 pass1 | 已加载 | 1.639 / 0.738 / 0.128 / 0.104 s | 2.92 s | 3.18 GB | 1.09 GB |
| 顺序流式 | 0.02 / 0 / 0 / 0 s | 1.904 / 2.849 / 3.181 / 2.428 s | 11.8 s | 2.60 GB | 1.09 GB |
| warmup 预取流式 | 0 | 1.649 / 0.153 / 0.157 / 0.156 s | 8.7 s | 3.19 GB | 1.10 GB |

warmup 预取的等待时间：块 1 为 0.00 秒（在块 0 的 1.65 秒运行期间完成），块 2 为 3.60 秒，块 3 为 1.42 秒。也就是说，预取深度 1 只能隐藏当前块计算窗口内的那部分 warmup。

## 3. 与 Strata 思想的对应关系

**可移植的部分**

- 层切分与按块资产：已验证。每块 705 MB，可独立加载。
- 主机侧调度：当前块执行、下一块预取；块间通过 hidden states 串联。
- 预取必须包含执行，而不只是加载：warmup 后单块运行从 2–3 秒降到约 0.15 秒。
- 流式执行输出与全驻留完全一致，说明块链和状态传递正确。

**不能直接移植的部分**

- Core AI 没有权重 paging、unload、madvise 或驻留查询 API。删除 `AIModel` / `InferenceFunction` 后，RSS 仍保留 clean file mappings；OS 可回收，但 host 不能精确控制换入/换出。
- `AIModel.load` 惰性：热缓存下 load 近乎免费，真正的首次调用成本在第一次执行。Strata 那种“预读权重即可”的假设在这里不成立。
- 没有函数内 host callback，无法在 block 中间做细粒度调度。
- 当前是 CPU-only 路径；没有验证 ANE 特化下的 load/首次执行成本是否相同。

**成本判断（CPU-only，1.7B/ctx256）**

- 全驻留：2.92 秒 / 256 tokens（约 87 tokens/s prefill），RSS 约 2.83–3.18 GB。
- 顺序流式：11.8 秒，RSS 约 2.16–2.60 GB；用约 3–4 倍时间换约 0.4–0.6 GB RSS。
- warmup 预取流式：8.7 秒，RSS 约 2.44–3.19 GB；能改善流式，但仍慢于全驻留。
- 对每 token 都换块的解码场景，4 个块 × 每块首次执行 1–4 秒，等于数秒/token；**不可行**。只有把多个 token 批量放进同一个 block，或让块常驻，成本才可能摊薄。

## 4. 未执行项与限制

- 没有跑完整 1.7B 静态导出（`coreai.llm.export`）。本次只验证了分块导出。
- 没有做 1.7B 与 HF FP32/FP16 的完整数值 parity。块链在三种调度模式下摘要一致，且权重按严格 state dict 从官方 safetensors 载入；但这不等于与 HF 前向逐元素一致。
- 所有数字来自本机 CPU/Python runtime，受系统内存压力影响（实验时 asitop 约 4.7 GB、swap 已用约 3.6 GB）；run 时间有明显波动。
- 没有构建或运行 Strata，也没有接 ANE、Swift、llm-server 或 CLI。
- 导出资产共 8 份（q8/q256 各 4 份），约 5.64 GB，均未提交 Git。

## 5. 下一步候选

1. 改成 7 块 × 4 层，比较资产粒度、load/first-call 成本与 RSS 曲线。
2. 预取深度 2 或“每块批量处理 N 个 token”，测量 warmup 能否完全被当前块计算覆盖。
3. 释放内存后补 1.7B HF parity，再尝试完整 1.7B 静态导出。
4. 只对单个 block 做 ANE 特化，确认 ANE 路径下的首次执行/加载成本是否仍占主导。
5. 根据内存预算决定：1.7B/ctx256 优先全驻留；分块流式只在更大模型或更长上下文、且每块能摊薄大量 token 时再考虑。
