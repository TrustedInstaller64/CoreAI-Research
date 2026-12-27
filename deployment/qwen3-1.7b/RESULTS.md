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

---

## 2026-12-27 根因诊断更新（只读取证）

> 本节为 2026-12-27 补充的静态源码与本机系统框架只读诊断结论，不改动上方 2026-11-10 原始运行记录。完整证据链、系统错误码表、与 Qwen3-0.6B ctx2048/ctx32768 的横向对照及待实测验证清单见 [Qwen3-1.7B 失败根因诊断报告](../../docs/research/qwen3-1.7b-failure-diagnosis.md)。

### 关键定位摘要

1. **`underlying=0x15` 精确来源（`[系统框架与日志事实]`）**：错误由 `AppleNeuralEngine.framework` `-[_ANEProgramForEvaluation processRequest:model:qos:qIndex:modelStringID:options:returnValue:error:]` 调用 `ANEProgramProcessRequestDirect`（经 `ANEServices` → `H11ANEIn`）返回 `status=0x15`（`domain=com.apple.appleneuralengine, code=47: Inference failed — request aborted`），再由 `MetalPerformanceShadersGraph.framework`（`MPSGraph+CoreAI.swift` / `MPSGraphNDXRuntime`）包装为 `ndxRuntimeError("inferValue failed: ...")` 抛出。该状态码与 `0x01`/`code=35`（`no memory`）、`0x0f`/`code=3`（`timeout`）及 `0x21`/`code=33`（`Model size exceeds device limit`）明确区分。
2. **`Error: nilError` 为缓存受损后的次生故障（`[系统框架与日志事实]`）**：`nilError` 为 Swift `Foundation._GenericObjCError.nilError`（ObjC `NSError**` 方法返回失败却未填充 `*error`）。`runner-1.7b-retry.log`（19:52）发生在 `runner-1.7b.log`（19:48）磁盘满报 `LLVM ERROR: No space left on device` 后未清缓存之时；19:58 腾出 12 GiB 并 `--clear-coreai-cache` 重建缓存后，后续命中缓存的 `runner-1.7b-short.log` 与 `runner-1.7b-notemplate.log` 均稳定复现 `underlying=0x15` 而不再出现 `nilError`。
3. **`llm-server` 就绪却空响应且 `total_requests=0`（`[源码事实]`）**：`StaticShapeEngine.warmup` 仅加载函数句柄不跑推理，故 `/ready` 正常；`handleStreamingRequest` 先在 `prepareStreaming` 递增 `prefix_misses` 并写出 `delta.role="assistant"`，首个 `extend` 抛错跳过 `state.stats.record`（`total_requests=0`），`catch` 静默输出 `[DONE]` 且其 `print(...)` 写入重定向到文件的全缓冲 `stdout`（未 flush），导致 `cli-server.log` 未留下错误记录。
4. **两条待正交解耦的 1.7B 原发候选**：
   - **主候选 A（单图 FP16 体积超限，`[高置信推断]`）**：1.7B 28 层 FP16 decoder 权重达 **2.625 GiB（2,818.82 MB）**（0.6B 为 0.820 GiB），叠加 `extend` 图内 tied `lm_head` 反量化后的 **622.33 MB** FP16 embedding，整包 2.93 GiB 已越过 Apple 官方建议的 iOS `< 2 GB` 线（`guidance.md`）；本次使用本地路径加 `--compression none` 绕过了上游 `model_registry.py` 默认绑定的 `qwen3_1_7b_6bit.yaml`（6-bit palettization 可将 decoder 压回 **1.066 GB / 0.993 GiB**、整包压回 **1.378 GB / 1.283 GiB**）。
   - **独立源码缺陷候选 B（`[源码事实]` + 纯内存 MLIR 复现）**：上游 `coreai-models/python/src/coreai_models/models/ios/qwen3.py:189` 将 `config.hidden_size`（2048）而非 `n_kv_heads * head_dim`（1024）传入 `KVCacheHandler`，导致 56 处 `coreai.slice_update` 的 `end_indices[2]=2048` 越界 2×（0.6B 因 `hidden_size == kv_dim == 1024` 侥幸一致，`strata_blocks/blocks.py:65` 与 Apple `gemma4_text.py:536-540` 均已传入正确 `kv_dim`）。

### 可复现最小验证方案（待挂载 `/Volumes/ExternalCoreLibrary` 后顺序执行，当前未运行）

1. **CPU-only 对照**：对既有 `qwen3-1.7b-static-fp16-ctx256.aimodel` 用 `SpecializationOptions.cpu_only()` 跑单步 `extend_256_8`，隔离资产损坏与 ANE 执行失败。
2. **1 层 ANE A/B 探针（`--num-layers 1`）**：将权重压至 ~410 MB 但保留 `hidden_size=2048, kv_dim=1024`，直接正交判定 `qwen3.py:189` 越界切片与 2.625 GiB 规模上限孰为 `0x15` 主因。
3. **7 层单块 ANE 探针**：复用 `strata_blocks` `block0`（705.2 MB、正确 `kv_dim=1024`、无 tied `lm_head`）切至 ANE preference，确认 705 MB 级单块在 M1 `h13g` 是否可行。
4. **6-bit palettized 完整 1.7B iOS 导出**：使用 `qwen3_1_7b_6bit.yaml`（导出前需先将 `compression.py:366` 的 `num_workers=32` 受控下调以防 16 GiB 内存峰值），验证 `< 2 GB` 线内完整 1.7B 在 M1 ANE 上的执行结果。

详细命令与判据见 [Qwen3-1.7B 失败根因诊断报告第 6 节](../../docs/research/qwen3-1.7b-failure-diagnosis.md#6-待挂载外置盘后的最小单变量验证与修复方案)。
