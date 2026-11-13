# 512 分块 vs 完整 8192：dense 表示差（2026-11-13）

- 分支：`bge-m3-fp16-experiments`
- 目的：把“分块策略造成的表示差”与“ANE/GPU fp16 数值误差”分开。
- 输入：`ref_exact8192.json` 的 8192 个真实 token（BOS…EOS，无 padding）。
- 全文 dense 参考：同一 HF-fp16 CPU 参考实现的 `dense`（已存在于 `ref_exact8192.json`）。
- 分块 dense：每块独立 forward（重置 position ids），各块 dense 归一化后取平均，再归一化。

## 1. 结果

### HF-fp16 CPU 参考（同模型、同 dtype、同运行时）

| 分块 | 分块数 | 全文 vs 分块均值 cosine | 角差 | 单块 vs 全文 cosine（min / max / mean） |
|---|---:|---:|---:|---:|
| **512 token** | 16（15×512 + 510） | **0.857972187** | 30.9° | 0.828619 / 0.850689 / 0.839876 |
| 1024 token | 8（7×1024 + 1022） | 0.894075704 | 26.6° | 0.876023 / 0.892954 / 0.881730 |

- 512 分块的 cosine distance 为 **0.142**；1024 分块为 **0.106**。
- 分块越大，越接近全文；但即使 1024 分块，仍远未达到 fp16 数值误差的量级。

### 对照：同一全文的 fp16 数值误差（不是分块误差）

| 运行 | 全文 dense vs HF-fp16 |
|---|---:|
| ANE（交付 Bidi） | 0.9981171 |
| GPU（同资产） | 0.9998974 |

- 分块造成的 0.142 差距约是 ANE fp16 误差（0.00188）的 **75 倍**，约是 GPU fp16 误差（0.000103）的 **1380 倍**。
- 结论：**分块聚合误差远大于 fp16/ANE 数值误差**；继续修 fp16 图不会改变分块表示差。

### Ollama 2048 上限 proxy（仅参考）

Ollama `bge-m3` 的 embedding 端点硬截断在 **2048 token**：3000 token 直接 HTTP 413；`num_ctx=8192`、自定义 Modelfile 均无效。故只能做 2048 上下文 proxy：

| 分块 | 分块数 | 全文（2046 content）vs 分块均值 | 单块 min / max / mean |
|---|---:|---:|---:|
| 512 token | 4 | 0.932274610 | 0.906347 / 0.929172 / 0.917329 |
| 1024 token | 2 | 0.968898034 | 0.945140 / 0.975957 / 0.960549 |

- 这不是 8192 结果，只说明趋势：上下文越长、块越小，均值向量偏离全文越大。
- Ollama 结果与 HF 结果不可直接横向比较（不同运行时、不同上下文长度）。

## 2. 解释

1. **full dense 是 8192 全局 CLS 池化**；16 个 512 块各有自己的 CLS，再平均。跨块 attention 完全不存在，所以不是同一个表示。
2. **这不是检索错误**。个人 KB 若以 chunk 为索引单元，检索直接用各块向量；不需要把块平均成全文向量。0.858 只回答“如果你强行用一个全文向量，块均值有多远”。
3. **如果必须整篇一个向量**：块均值会丢掉跨块关系；块越大越接近，但计算更贵。其他聚合（attention pooling、加权 mean、max-sim 检索）未测。
4. **sparse/ColBERT 未测**：Ollama 只输出 dense；HF 参考实验本轮也只比较 dense。BGE-M3 的 ColBERT 是多向量，分块后可拼接 token 向量，未必需要全文单向量。
5. **CPU vs GPU**：本实验用 HF-fp16 CPU 参考，目的是与已有全文参考完全同运行时；GPU 会再叠加自身数值差，但量级远小于 0.142 的分块差。

## 3. 证据

- `ref16x512_vs_full8192.json`（HF CPU fp16，16×512）
- `ref8x1024_vs_full8192.json`（HF CPU fp16，8×1024）
- `../ollama_chunk_vs_full/result_2048proxy.json`（Ollama 2048 proxy）
- 脚本：`../../ref_chunk_vs_full.py`、`../../ollama_chunk_vs_full.py`
- 全文参考：`../exact8192_gate/ref_exact8192.json`

## 4. 限制

- 仅 dense；无 sparse/ColBERT、无 nDCG/Recall。
- 全文 dense 与分块均值不是同一检索单元；不应把 cosine 0.858 解读为“检索准确率下降 14%”。
- Ollama 路径不能用于 8192；若要 GPU 版 8192 对比，需用 CoreAI GPU 资产逐块运行（16 次约 18 分钟，按 67 s/次估算）。
