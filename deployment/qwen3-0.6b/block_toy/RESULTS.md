# Qwen3-0.6B 双块 toy 原型结果（2026-11-10）

## 范围

- 目标：验证“每块资产/函数 + hidden states + KV state + host 调度”的可行性，不运行 ANE，不下载新模型。
- 模型：本地 Qwen/Qwen3-0.6B（`downloads/qwen3-0.6b/model`），28 层，切成两个 14 层 block。
- 代码：
  - `parity.py`：PyTorch 层切分与 HF 数值对照。
  - `e2_blocks.py`：用 coreai-torch 导出两个 entrypoint（`block0`/`block1`），并用 Python `coreai.runtime` 运行块链。
  - `e3_memory.py`：加载/运行/删除引用后的 RSS 测量。
- 未执行：ANE 特化、Instruments、Strata 构建/运行、模型下载。

## E1：PyTorch 层切分与 HF parity

FP32、q=8、ctx=256：

| 对照 | max_abs | mean_abs |
|---|---:|---:|
| block0 输出 vs HF `hidden_states[14]` | 0.0102539 | 1.197e-05 |
| block1（含 final norm） vs HF `hidden_states[-1]` | 0.000411987 | 2.77681e-05 |

结论：层切分、权重映射、RoPE、KV 行索引、块间 hidden 链在 FP32 下正确。FP16 PyTorch 与 HF FP16 的差异较大（mean 约 1.27/3.36），属数值精度/实现差异，不是结构错误；尚未做 FP16 vs FP32 参考的完整误差评估。

## E2：Core AI 导出与 Python runtime

导出产物：

- `qwen3_blocks.aimodel`：FP16，`main.mlirb` 842 MB，entrypoints `block0`/`block1`，state `key_cache`/`value_cache`，shape `[14,1,1024,1,256]`。
- `qwen3_blocks_fp32.aimodel`：FP32，`main.mlirb` 1.6 GB，用于结构对照。

Python runtime（`SpecializationOptions.cpu_only()`）运行结果：

| 资产 | 对照 | max_abs | mean_abs |
|---|---|---:|---:|
| FP32 | block0 runtime vs PyTorch | 0.000854492 | 5.20793e-06 |
| FP32 | block1 runtime vs PyTorch | 0.000247955 | 1.5038e-05 |
| FP16 | block0 runtime vs PyTorch FP16 | 44 | 1.26593 |
| FP16 | block1 runtime vs PyTorch FP16 | 50.3281 | 3.35951 |

结论：

- 导出、两个 entrypoint、state 绑定、块 0 输出喂块 1 的链路都成立。
- FP32 runtime 与 PyTorch 基本一致，说明导出路径没有结构性错误。
- FP16 runtime 与 PyTorch FP16 的差异需要进一步对照 FP32 参考，不能直接判定为可用或不可用。

## E3：释放/驻留门禁（含 RSS 与 footprint 修正）

FP16 资产、CPU-only：

```text
rss_start=38.8 MiB       footprint=26 MB
rss_after_load=42.8 MiB
rss_after_functions=48.9 MiB
rss_after_run=896.1 MiB  footprint=93 MB
rss_after_drop=886.0 MiB footprint=64 MB
```

删除所有输出、state、输入、`InferenceFunction` 和 `AIModel` 引用，执行 `gc.collect()` 与 `malloc_zone_pressure_relief` 后：

- **RSS 仍约 886 MB**，看起来“未释放”。
- **物理 footprint 只有约 64 MB**；`footprint` 明细显示 845 MB 是 **clean mapped file**，不是匿名 dirty 内存。
- 连续再加载 FP32 资产并运行后，footprint 峰值为 178 MB，删除引用后约 121 MB；RSS 约 2.39 GB，但大部分同样是 clean mapped file。

修正结论：

- **这不是硬性匿名内存泄漏**；高 RSS 主要来自未 unmap 的 clean 文件映射，OS 可以回收。
- 当前 runtime 仍**没有公开 unload/unmap、权重 paging 或驻留查询**；它能保证的是 clean file-backed mapping，而不是由 host 精确控制换入/换出。
- 因此“块流式”在**物理 footprint 上限**上仍有希望；真正未验证的是：
  1. 多个块资产连续加载后，page cache/虚拟映射是否会造成压力或抖动；
  2. 每 token 的缺页/SSD I/O 延迟是否可接受；
  3. 没有 host 预读/LRU，性能能否稳定。
- 这并不否定导出/块链结构；它把问题从“权重完全不释放”修正为“没有显式卸载/分页控制，性能与 page cache 行为未验证”。

## 下一步候选（未执行）

1. **Swift/进程隔离验证**：用 Swift `AIModel` 或每块独立进程测试权重是否在对象释放/进程退出后回收；进程隔离可回收，但 per-block 启停成本很可能不可接受。
2. **FP16 误差对照**：用 FP32 HF 参考比较 FP16 asset 的输出，确定精度门槛。
3. **模型适配**：优先尝试 1.7B/4B 量化、缩小上下文、常驻方案；需要新下载预算批准。
4. **换运行时/硬件**：如果目标是更大的 dense 模型，Core AI/ANE 当前没有权重分页/unload；MLX/llama.cpp 等运行时可能更合适，但不再是本项目的 ANE 主线。

## 证据边界

- 所有数字来自本机 CPU/Python runtime；不是 ANE 结果。
- 没有构建/运行 Strata；没有下载新模型。
- 没有提交这些文件；`block_toy/` 当前未跟踪，`.aimodel` 被 `.gitignore` 的 `*.aimodel` 规则忽略。
