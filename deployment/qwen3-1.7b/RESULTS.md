# Qwen3-1.7B 完整静态导出与运行结果（2026-11-10）

## 结论

完整 1.7B 静态 FP16 bundle 已成功导出并加载，但 **首次图执行失败**：

- `llm-server` 可以 `ready`，请求返回 role delta 后直接 `[DONE]`，没有正文。
- `llm-runner` 在第一个 decoder 图上报：
  `ndxRuntimeError("inferValue failed: ... Inference failed — request aborted (underlying=0x15)")`
- 清理特化缓存、释放磁盘到约 12 GiB 后仍复现，不是缓存损坏或磁盘不足。
- 失败发生在 `extend_256_16`（9 tokens）和 `extend_256_8`（1 token）两种图上，说明不是单一 batch 图的问题。

当前状态标记为 `runtime-failed`，`coreai list` 会显示；不建议作为日常聊天模型。

## 导出

命令（本地模型路径 + `--experimental`）：

```sh
deployment/qwen3-0.6b/venv/bin/coreai.llm.export \
  "$PWD/downloads/qwen3-large/qwen3-1.7b/model" \
  --platform iOS --compression none \
  --max-context-length 256 \
  --compute-precision float16 \
  --experimental \
  --output-dir "$PWD/deployment/qwen3-1.7b/models" \
  --output-name qwen3-1.7b-static-fp16-ctx256
```

结果：

| 项目 | 数值 |
|---|---:|
| 导出耗时 | 186.66 秒 |
| 最大 RSS | 4,703,289,344 bytes（4.70 GB） |
| 峰值 memory footprint | 10,395,280,216 bytes（10.40 GB） |
| swaps | 0 |
| bundle 大小 | 2.93 GiB |
| 函数数 | 10 |
| KV cache | `[28, 1, 1024, 1, 256]`，每份 14,680,064 bytes |

函数列表：

```text
extend_256_8 / extend_256_16 / extend_256_64
gather_embeddings_8 / _16 / _64
prompt_opt_256_8 / _16 / _64
load_embeddings
```

注意：模型 ID 是本地路径，导出器警告没有对应的 author/license/description 元数据；这不影响运行路径。

日志：`deployment/qwen3-1.7b/logs/export-full.log`

## 服务端表现

启动后 `/ready` 正常：

```json
{"status":"ready","busy":false,"cache":{"max_tokens":256,"used_tokens":0},
 "tool_calling":true,"model":"qwen3-1.7b","max_context_length":256}
```

但 `/v1/chat/completions` 的真实响应只有：

```text
data: {"choices":[{"delta":{"role":"assistant","content":null}}],...}

data: [DONE]
```

`/v1/stats` 显示 `total_requests=0`、`prefix_misses=2`，说明请求进入预处理但没有完成一次生成。

## Runner 复现

命令：

```sh
llm-runner --model deployment/qwen3-1.7b/models/qwen3-1.7b-static-fp16-ctx256 \
  --inference-engine-variant static-shape \
  --prompt "你好" --max-tokens 8 \
  --temperature 0 --sampling-strategy greedy \
  --warmup off --print-logits --verbose
```

关键日志：

```text
Graph: extend_256_16, batch=16, step=0, tokens=9
Error: ndxRuntimeError("inferValue failed: ... request aborted (underlying=0x15)")
```

无 chat template、1 个 token 时：

```text
Graph: extend_256_8, batch=8, step=0, tokens=1
Error: ... underlying=0x15
```

已排除：

- 不是磁盘不足：把 Qwen3-4B 移到外置盘后，数据卷约 12 GiB 可用，仍复现。
- 不是特化缓存损坏：`--clear-coreai-cache` 强制重新特化后仍复现。
- 不是 chat template：`--apply-chat-template false` 仍复现。
- 不是单一 batch 图：batch 8 和 16 都失败。

未排除：

- static-shape / ANE 图执行本身对该模型尺寸的限制；
- 完整 bundle 的 `extend` 图转换问题（CPU-only 完整资产尚未测试）；
- 1.7B 在 16 GiB M1 上的 ANE 编译/执行资源限制；
- 其他 export 选项（embedding FP16、4-bit/palettization、macOS 变体）未尝试。

## 磁盘处理

按用户选择，Qwen3-4B 已从项目内移到：

```text
/Volumes/ExternalCoreLibrary/CoreAI/downloads/qwen3-large/qwen3-4b
```

移动后 13/13 文件 SHA256 复核通过。项目内 `downloads/qwen3-large/SHA256SUMS.txt` 仍保留原哈希，可用于后续核对。

## 证据

- `deployment/qwen3-1.7b/logs/export-full.log`
- `deployment/qwen3-1.7b/logs/run-1.7b.log`
- `deployment/qwen3-0.6b/logs/cli-server.log`
- `deployment/qwen3-1.7b/logs/runner-1.7b.log`（磁盘满时的 warmup 失败）
- `deployment/qwen3-1.7b/logs/runner-1.7b-retry.log`
- `deployment/qwen3-1.7b/logs/runner-1.7b-clearcache.log`
- `deployment/qwen3-1.7b/logs/runner-1.7b-short.log`
- `deployment/qwen3-1.7b/logs/runner-1.7b-notemplate.log`

## 下一步

1. 用 CPU-only Python runtime 直接跑完整 1.7B 资产，区分“资产/转换错误”和“ANE 执行错误”。
2. 尝试 FP16 embedding 或更小上下文/更少函数的导出，确认是否与图规模有关。
3. 只对 7 层 block 做 ANE 特化，验证分块 ANE 是否可行；如果 block 也失败，1.7B ANE 路线需要重新评估。
4. 4B 暂不投入完整导出；当前 1.7B 都未通过首次执行。
