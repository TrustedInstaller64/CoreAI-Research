# Qwen 系列模型 Core AI / ANE 失败根因诊断报告

- 日期：2026-12-27（Asia/Shanghai）
- 适用范围：本机 Apple M1（`MacBookPro17,1`，16 GiB 统一内存，`h13g` 16 核 ANE）、macOS 27.0.1（build `26A434`）、Xcode 27.2（build `27B52`）、`coreai-core 1.0.0b3`、`coreai-torch 0.4.3`、`coreai-opt 0.3.0`、上游固定基线 `coreai-models@7fd2063f` / `coreai-torch@7a18c005` / `coreai-optimization@b2f2009e`。
- 关联文档：[VALIDATION.md](../VALIDATION.md) · [EXPERIMENTS.md](../EXPERIMENTS.md) · [PROJECT_HANDOFF.md](../../PROJECT_HANDOFF.md) · [Qwen3-1.7B 运行结果](../../deployment/qwen3-1.7b/RESULTS.md) · [Qwen3-1.7B 分块实验](../../deployment/qwen3-1.7b/strata_blocks/RESULTS.md) · [Qwen3-0.6B ctx32768 首次记录](../../deployment/qwen3-0.6b/evidence/2026-11-10-ctx32768-embedfp16-exp01/result.md) · [Qwen3-0.6B ctx32768 重试成功记录](../../deployment/qwen3-0.6b/evidence/2026-11-10-ctx32768-embedfp16-exp01/retry-success-2026-11-10.md)
- 证据边界声明：本次诊断为**只读源码、系统框架符号/反射、历史日志及极小 1 层 64 维纯内存 MLIR 结构验证**；外置盘 `/Volumes/ExternalCoreLibrary` 未挂载，未联网下载，未修改上游或主工作区文件，未启动全量模型编译或推理。文中严格区分 **`[源码事实]`**、**`[系统框架与日志事实]`**、**`[交叉实验证据]`**、**`[高置信推断]`** 与 **`[待挂载外置盘实测项]`**。

---

## 0. 执行摘要

本报告系统性定位项目内 Qwen3 系列三条失败链路，将**原始根因**与**次生故障/症状掩盖**彻底拆解：

1. **Qwen3-1.7B 完整静态 FP16 ctx256 首次图执行报 `underlying=0x15`**：
   - **`[系统框架与日志事实]`** 错误链完整落于 `CoreAIRuntime/ODIE` → `MetalPerformanceShadersGraph`（`MPSGraph+CoreAI.swift` / `MPSGraphNDXRuntime`，抛出 `ndxRuntimeError`）→ `AppleNeuralEngine.framework`（`-[_ANEProgramForEvaluation processRequest:model:qos:qIndex:modelStringID:options:returnValue:error:]` 调用 `ANEProgramProcessRequestDirect`）→ `ANEServices.framework` / `H11ANEIn` 驱动。实机调用 `+[_ANEErrors inferenceErrorForStatus:0x15 method:...]` 证实：`status=0x15`（十进制 21）映射为 `domain=com.apple.appleneuralengine, code=47`（`Inference failed — request aborted`），与 `0x01`/`code=35`（`no memory`）、`0x0f`/`code=3`（`timeout`）、`0x1d`/`code=42`（`IOSurface smaller than the model expects`）、`0x21`/`code=33`（`Model size exceeds device limit`）分属不同状态码。
   - **`[高置信推断]`** 对比 Qwen3-0.6B（成功）与 Qwen3-1.7B（失败）的精确几何与权重结构，除两项外其余（28 层、16Q/8KV、`head_dim=128`、`kv_dim=1024`、`[28,1,1024,1,256]` KV 状态、151,936 词表、tied embeddings、10 个静态函数）完全一致；仅有的两项差异构成两个必须正交解耦的根因候选：
     - **主候选 A（单图 FP16 权重与中间张量规模越界，高置信）**：1.7B 28 层 FP16 decoder 权重达 **2,818.82 MB（2.625 GiB）**（0.6B 为 **880.93 MB / 0.820 GiB**，增长 3.20×），整包 **2.93 GiB**，且 `extend` 图内 tied `lm_head` 还会将 INT8 embedding 反量化为 **622.33 MB** FP16 张量；已超过 Apple 官方文档建议的 iOS `< 2 GB` 线（`guidance.md`），且未按上游 `model_registry.py` 默认 iOS 配方启用 6-bit palettization（可将 decoder 压回 **1,066.39 MB / 0.993 GiB**、整包压回 **1.378 GB / 1.283 GiB**）。同时本机自编无签名二进制不持有 `com.apple.ANELargeModelCompilerService.allow` 私有 entitlement。
     - **独立源码缺陷候选 B（上游 `qwen3.py:189` `KVCacheHandler` 越界切片参数，`[源码事实]` 已复现于 MLIR）**：`coreai-models/python/src/coreai_models/models/ios/qwen3.py:189` 将 `config.hidden_size`（而非 `n_kv_heads * head_dim`）传给 `KVCacheHandler`，导致 1.7B 导出的 56 处 `coreai.slice_update` 写入 `end_indices[2] = 2048`，超出 `key_cache`/`value_cache` 及 `update` 第 2 维 `1024` 两倍（0.6B 恰因 `hidden_size == kv_dim == 1024` 侥幸匹配；Apple 后续 `gemma4_text.py:536-540` 与本项目 `strata_blocks/blocks.py:65` 均已改为传 `kv_dim`）。虽 `coreai.slice_update` 规范声明应 clamp，但该路径在 `MPSGraph → ANEC (h13g)` 结合 5D `interleave=[1,1,8,1,1]` IOSurface 下是否真正安全 clamp 尚未被上游测试覆盖，需用 1 层最小探针正交排查。
2. **二次运行报 `Error: nilError`（次生故障，非 1.7B 原发根因）**：
   - **`[系统框架与日志事实]`** `nilError` 为 Swift `Foundation._GenericObjCError.nilError`：当底层 Objective-C `error:(NSError **)` API 返回失败（`NO`/`nil`）但未填充 `*error` 时由 Swift 运行时自动桥接生成（`MetalPerformanceShadersGraph` 二进制内甚至存在字面分支 `NDX inferValue: ANE evaluateWithModel failed without providing an error.`）。日志时间线证实：`runner-1.7b-retry.log`（19:52:57）紧随 19:48 磁盘满导致 `LLVM ERROR: No space left on device` 的半残缓存之后出现 `nilError`；19:58 释放 12 GiB 磁盘并用 `--clear-coreai-cache` 重建干净缓存后，后续未清缓存的重跑（`runner-1.7b-short.log`、`runner-1.7b-notemplate.log`）均稳定报 `underlying=0x15` 而不再报 `nilError`。
3. **`llm-server` 到达 `/ready`、返回空 delta 即 `[DONE]`、`total_requests=0` 且日志无报错**：
   - **`[源码事实]`** 由四处精确代码行为叠加造成：(1) `StaticShapeEngine.warmup` 只加载函数句柄不跑推理，故 `/ready` 放行；(2) `prepareStreaming` 在推理前递增 `prefix_misses`，`startStreamingDecode` 返回惰性流；(3) `handleStreamingRequest` 先发送 `delta.role="assistant"` 再跑图，首个 `extend` 抛异常跳过 `state.stats.record(...)`（`total_requests=0`）并被 `catch` 静默输出 `data: [DONE]`；(4) `catch` 使用无 `fflush` 的 `print(...)` 写往重定向到文件的全缓冲 `stdout`，进程 `SIGTERM` 退出时缓冲区丢失，导致 `cli-server.log` 未留下 `stream error:` 记录。
4. **横向对照（Qwen3-0.6B 长上下文）**：
   - **ctx2048 超时**：28 个静态函数（24 decoder procedures）被 `AIModel` 启动时一次性 eager 编译，超出 900s 等待预算，且停止用户进程不自动取消 root `ANECompilerService` 的 XPC 任务。
   - **ctx32768 前期磁盘耗尽**：52 个静态函数编译在大桶触发 `ANECCompile Code=22` 后回退至 `MPSGraph`，先在默认内部 `TMPDIR` 产生约 40 GiB 临时 scratch（即使 `coreai-cache` 已软链至外置盘，90 秒内仍将内部盘从 31.7 GiB 抽干至 203 MiB），并固化出 **39 GiB** `resources.bin`。将 `coreai-cache` 与 `TMPDIR` 双外置，或用 `export_reduced_buckets.py` 缩减至 15 个函数后均成功加载并完成短请求生成（长 32k prompt 尚未验证）。

---

## 1. 证据来源与时间线还原

### 1.1 本次核查的系统与只读证据源

- **`[系统框架与日志事实]` 本机硬件与 ANE 运行时属性**（2026-12-27 只读反射 `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework` `_ANEDeviceInfo`）：
  - `aneArchitectureType = "h13g"`、`aneSubType = "h13"`、`aneSubTypeVariant = "g"`、`numANECores = 16`、`numANEs = 1`、`aneBoardType = 64`、`hasANE = True`、`isVirtualMachine = False`、`buildVersion = "26A434"`。
- **`[系统框架与日志事实]` 历史系统日志窗口说明**：
  - 2026-12-27 查询 `/usr/bin/log show --start "2026-11-10 19:29:00" --end "2026-11-10 20:05:00"` 返回空结果，macOS unified log 滚动保留窗口已覆盖 47 天前的 2026-11-10 时段，未能回捞当日 `aned`/`ANECompilerService` 原始记录。
  - 项目内仍完整保留 2026-11-04 的 `deployment/qwen3-0.6b/evidence/ctx256-startup-system.log` 与 `startup-system.log`、2026-11-10 全部 8 份 1.7B 日志及 `ctx32768-debug-*` 监控日志，连同本机同版本系统框架（build `26A434`）只读符号/反射构成完整证据链。

### 1.2 2026-11-10 Qwen3-1.7B 完整运行时间线

`[系统框架与日志事实]` 基于 `deployment/qwen3-1.7b/logs/*` 与 `deployment/qwen3-0.6b/logs/cli-server.log` 的文件时间戳与日志内容还原：

| 时间（2026-11-10） | 日志文件 | 执行阶段与关键状态 | 观察到的报错 / 现象 |
| --- | --- | --- | --- |
| `19:29:45` – `19:32:50` | `deployment/qwen3-1.7b/logs/export-full.log` | `coreai.llm.export` 本地路径 + `--platform iOS --compression none --max-context-length 256 --compute-precision float16 --experimental` | 导出成功：186.66s，峰值 footprint 10.40 GB，0 swaps，bundle 2.93 GiB，10 functions |
| `19:39:38` – `19:39:49` | `deployment/qwen3-0.6b/logs/cli-server.log`、`deployment/qwen3-1.7b/logs/run-1.7b.log` | `llm-server` 完成首次特化并监听 `127.0.0.1:8766`，`/ready` 正常 | `/v1/chat/completions` 仅返回 `delta: {role: "assistant", content: null}` 后直接 `[DONE]`；`/v1/stats` 显示 `total_requests=0, prefix_misses=2`；日志无 `stream error:` |
| `19:48:15` | `deployment/qwen3-1.7b/logs/runner-1.7b.log` | `llm-runner`（`--warmup default`），模型加载完成，进入 `warmup` | **磁盘已满**：`LLVM ERROR: IO failure on output stream: No space left on device` |
| `19:49:11` | `deployment/qwen3-1.7b/logs/runner-1.7b-nowarmup.log` | `llm-runner --warmup off`，`extend_256_16`（9 tokens） | `ndxRuntimeError("inferValue failed: processRequest:... Inference failed — request aborted (underlying=0x15)")` |
| `19:52:57` | `deployment/qwen3-1.7b/logs/runner-1.7b-retry.log` | 未清缓存重跑同命令，`extend_256_16`（9 tokens） | `Error: nilError`（`ProfileSpan[LogitsInference]` 未关闭） |
| `19:58:29` | `deployment/qwen3-1.7b/logs/runner-1.7b-clearcache.log` | 移走 Qwen3-4B 腾出 ~12 GiB 磁盘 + `--clear-coreai-cache` 重建缓存，`extend_256_16`（9 tokens） | 重建缓存后复现 `underlying=0x15`（注：`Cleared specialization cache...` 因 stdout 缓冲延迟至进程退出时刷出，位于日志末尾） |
| `19:58:50` | `deployment/qwen3-1.7b/logs/runner-1.7b-short.log` | **未清缓存**（仅 21s 后），prompt `"hi"` 经模板仍为 9 tokens，`extend_256_16` | **命中干净缓存仍报 `underlying=0x15`（不再报 `nilError`）** |
| `19:59:11` | `deployment/qwen3-1.7b/logs/runner-1.7b-notemplate.log` | **未清缓存**（仅 21s 后），`--apply-chat-template false`，1 token，`extend_256_8` | 最小 batch 图 `extend_256_8` 同样报 `underlying=0x15` |

---

## 2. 报错链 A：`underlying=0x15` 的系统框架全栈剖析

### 2.1 从 Swift 引擎到 H11ANE 驱动的精确调用栈

`[源码事实]` + `[系统框架与日志事实]` 通过对比 `coreai-models/swift/Sources/` 源码与本机系统动态库（`CoreAIRuntime`、`ODIE`、`MetalPerformanceShadersGraph`、`AppleNeuralEngine`、`ANEServices`）的 Objective-C 方法列表、`__cstring` 与 `__swift5_reflstr` 符号，完整调用链如下：

```text
StaticShapeEngine.inference()                     [CoreAIStaticShapeEngine.swift:604]
  └─ runStaticStep(function:descriptor:inputs:states:) [StateHandler+Static.swift:462-470]
       └─ function.run(inputs:states:outputViews:)     [CoreAIRuntime.swiftinterface:101]
            └─ ODIE / CoreAIRuntime inferValue 调度     [ODIE.framework / CoreAIRuntime.framework]
                 └─ MPSGraph+CoreAI.swift               [MetalPerformanceShadersGraph.framework]
                      └─ -[MPSGraphNDXRuntime inferValue:outputs:entryFunctionName:error:]
                           └─ -[_ANEClient evaluateWithModel:options:request:qos:error:]
                                └─ -[_ANEProgramForEvaluation processRequest:model:qos:qIndex:modelStringID:options:returnValue:error:]
                                     └─ ANEProgramProcessRequestDirect()
                                          └─ ANEServicesProgramProcessRequestDirect() [ANEServices.framework]
                                               └─ H11ANEIn 内核驱动 / ANE 固件执行请求
                                                    └─ 返回状态 status = 0x15 (21)
```

各层抛错与包装证据（均经本机实证）：

1. **`AppleNeuralEngine.framework`**：
   - `_ANEProgramForEvaluation` 实例方法列表明确包含 `processRequest:model:qos:qIndex:modelStringID:options:returnValue:error:`。
   - 框架 `__cstring` 包含日志格式 `%@: ANEProgramProcessRequestDirect() Failed with status=0x%x : statusType=0x%x` 及错误描述模板 `%@: %@ (underlying=0x%lX)`。
   - 调用 `+[_ANEErrors inferenceErrorForStatus:0x15 method:@"processRequest:..."]` 构造 `NSError(domain: "com.apple.appleneuralengine", code: 47, NSLocalizedDescription: "...: Inference failed — request aborted (underlying=0x15)")`。
2. **`MetalPerformanceShadersGraph.framework`**：
   - `__cstring` 包含源路径 `MetalPerformanceShadersGraph/MPSGraph+CoreAI.swift` 与前缀字串 `inferValue failed: `。
   - `__swift5_reflstr` 包含精确 Swift 错误枚举名 `ndxRuntimeError`（紧邻 `invalidResourcesPath`、`aneInferenceError`、`missingExecutable`、`ndxExpectedButNotAvailable`）。
   - 该层捕获 `NSError` 并包装为 `ndxRuntimeError("inferValue failed: <localizedDescription>")`。
3. **`CoreAIRuntime` / `ODIE` → `StaticShapeEngine`**：
   - 向上抛出 `(loc: unknown, error: ndxRuntimeError(...))`。
   - `CoreAIStaticShapeEngine.swift:604` 抛出异常后直接跳出 `while` 循环，未能执行第 608 行 `logitsSpan.end()`，因而在所有失败的 `llm-runner` 日志中均伴随 `⚠️ PROFILING ERROR: ProfileSpan[LogitsInference] was not explicitly ended!`。

### 2.2 `AppleNeuralEngine` 推理状态码对照表（本机 `26A434` 实测）

`[系统框架与日志事实]` 在本机直接调用 `+[_ANEErrors inferenceErrorForStatus:method:]`（遍历 `0x00..0x30`）与 `+[_ANEErrors stringForCode:]`（遍历 `0..64`），得到官方完整映射（节选关键状态码）：

| 驱动 `status` | `com.apple.appleneuralengine` `code` | 框架官方 `localizedDescription` 语义 | 诊断含义（与 `0x15` 区分） |
| --- | ---: | --- | --- |
| `0x01` (1) | `35` | `Inference failed — no memory (transient; retry under lower memory pressure)` | 瞬时内存不足（对比本机 `0x15`，并非普通 OOM） |
| `0x02` (2) | `26` | `Bad argument error` | 顶层参数非法 |
| `0x05` (5) | `36` | `Inference failed — no ANE resources (transient; retry)` | ANE 资源暂不可用 |
| `0x0e` (14) | `23` | `Program not found: Program Inference error` | 未找到已加载程序句柄 |
| `0x0f` (15) | `3` | `Program Inference timeout: timed out` | 硬件/驱动明确超时 |
| `0x10` (16) | `37` | `Inference failed — ANE hardware failure` | ANE 硬件故障 |
| `0x11` (17) | `38` | `Inference failed — ANE firmware failure` | ANE 固件故障 |
| `0x13` (19) | `46` | `Inference failed — bad program image (model may be corrupt or incompatible)` | 程序镜像损坏或不兼容 |
| `0x14` (20) | `39` | `Inference failed — operation not permitted (check entitlements)` | 权限/entitlement 拒绝 |
| **`0x15` (21)** | **`47`** | **`Inference failed — request aborted (underlying=0x15)`** | **本次 1.7B 复现状态：内核/固件主动中止推理请求（对应 IOKit `kIOReturnAborted` 语义）** |
| `0x19` (25) | `40` | `Inference preempted by higher-priority request (transient; retry)` | 被高优先级任务抢占 |
| `0x1a` / `0x1b` | `41` | `Inference failed — shared intermediate buffer alloc/lock failure` | 中间共享缓冲分配/锁定失败 |
| `0x1d` (29) | `42` | `Inference failed — IOSurface smaller than the model expects` | IOSurface 尺寸不足 |
| `0x1f` (31) | `51` | `Inference failed — invalid argument or state` | 参数或状态非法 |
| `0x21` (33) | `33` | `Model size exceeds device limit` | 静态显式检出的设备模型体积超限 |

**关键辨析**：
- 模型在 `AIModel(contentsOf:options:)` 加载期和 `loadFunction` 阶段并未触发 `0x21`（`code=33`，`Model size exceeds device limit`）或 `code=53`（`Program load failed — no memory`），而是在**首次实际提交推理请求（`ANEProgramProcessRequestDirect`）后由底层驱动/固件主动中止返回 `0x15`（`code=47`）**。
- `runner-1.7b-clearcache.log`（19:58:29）→ `runner-1.7b-short.log`（19:58:50）→ `runner-1.7b-notemplate.log`（19:59:11）三次运行间隔仅 **21 秒**（包含进程启动、加载缓存图、执行 `load_embeddings` 与 `gather_embeddings`、再执行 `extend` 失败），说明 `0x15` 是在数秒内发生的**确定性执行中止**，而非偶发内存抖动或长时死锁。

---

## 3. 报错链 B：`Error: nilError` 与 `llm-server` 空响应的代码路径

### 3.1 `Error: nilError` 的精确来源与触发条件

- **`[系统框架与日志事实]`** `nilError` 位于 `Foundation.framework` 的 `Foundation._GenericObjCError.nilError`（本机 `__swift5_reflstr` 与 `__const` 已核实）。在 Swift 调用 Objective-C `... error:(NSError **)error` 桥接方法时，只要 ObjC 方法返回 `NO` 或 `nil` 表示失败、**但未向 `*error` 写入非空 `NSError`**，Swift 桥接层便抛出 `Foundation._GenericObjCError.nilError`，由 `ArgumentParser` 顶层错误打印输出为 `Error: nilError`。
- **`[系统框架与日志事实]`** `MetalPerformanceShadersGraph.framework` `__cstring` 在 `MPSGraphNDXRuntime` 邻域内甚至直接存在对应异常分支记录：`NDX inferValue: ANE evaluateWithModel failed without providing an error.`；同时 `MPSGraphExecutable` 与 `MPSGraphNDXRuntime` 提供多个 ObjC `error:` 桥接入口（如 `specializeWithDevice:shapedEntryPoints:compilationDescriptor:error:`、`initFromManifest:error:`、`prewire:outputs:entryFunctionName:error:`、`inferValue:outputs:entryFunctionName:error:`）。
- **`[系统框架与日志事实]` 项目内两处 `nilError` 均发生于特化缓存受损/中断之后**：
  1. **加载阶段 `nilError`**（`deployment/qwen3-0.6b/logs/cli-server.log:2-5`）：ctx32768 编译被中途强停后，重跑 ctx256 在 `AIModel(contentsOf:options:)` 阶段（`ProfileSpan[ModelLoad]` 未结束）立即报 `Error: nilError`；执行 `--clear-coreai-cache` 清除缓存并重新特化后恢复正常。
  2. **推理阶段 `nilError`**（`deployment/qwen3-1.7b/logs/runner-1.7b-retry.log:44-50`，19:52:57）：紧接 19:48 磁盘耗尽（`runner-1.7b.log`：`LLVM ERROR: IO failure on output stream: No space left on device`）和 19:49 首跑失败（`runner-1.7b-nowarmup.log`）之后、**未清缓存**重跑时，`AIModel` 加载与 `load_embeddings`/`gather_embeddings_16` 均通过，但在 `extend_256_16` 处（`ProfileSpan[LogitsInference]` 未结束）抛出 `Error: nilError`。
  3. **决定性对照**：19:58 腾出 ~12 GiB 磁盘并用 `--clear-coreai-cache` 重建干净缓存（`runner-1.7b-clearcache.log`）后，随后两次**同样未清缓存、命中热缓存**的重跑（`runner-1.7b-short.log`、`runner-1.7b-notemplate.log`）**全部稳定报 `underlying=0x15` 而不再报 `nilError`**。
- **结论**：`Error: nilError` 属于**磁盘满或编译中断污染特化缓存/运行时状态后，底层 ObjC API 返回失败却未填充 `NSError` 的次生桥接故障**，不是 Qwen3-1.7B 的独立原发根因。

### 3.2 `llm-server` 就绪却返回空 SSE、`total_requests=0` 且日志静默的四步源码链

`[源码事实]` 对照 `coreai-models/swift/Sources/` 与 `deployment/qwen3-0.6b/coreai_cli.py`，服务端表现由以下四个精确行为串联造成：

1. **启动期 `warmup` 不执行前向推理，故 `/ready` 放行**：
   - `LLMServerMain.swift:225` 启动阶段调用 `try await engine.warmup(queryLength: 1, sampling: samplingConfig)`。
   - `StaticShapeEngine.warmup`（`CoreAIStaticShapeEngine.swift:849-854`）仅遍历 `extendFunctionNames` 调用 `model.loadFunction(named: fnName)` 获取函数句柄并 `reset()`，**不执行任何一次 `function.run(...)`**。因此 1.7B 虽无法完成首次图执行，服务端仍正常通过 warmup 并开放 `/ready` 返回 `200 ready`。
2. **预检先记 `prefix_misses`，解码流惰性创建**：
   - `handleStreamingRequest`（`ChatHandler.swift:576-585`）先调用 `prepareStreaming`（`ChatHandler.swift:410`）→ `state.prepareForRequest(...)`（`ServerState.swift:256-292`），在任何图执行前便将 `prefixMisses += 1`（两次失败请求产生 `prefix_misses=2`）。
   - 随后 `startStreamingDecode`（`ChatHandler.swift:448`）→ `VanillaDecodingStrategy.decode`（`VanillaDecodingStrategy.swift:42`）→ `StaticShapeEngine.generate`（`CoreAIStaticShapeEngine.swift:499`）仅构造惰性 `GenerationSequence`/`Iterator`，尚未触发图计算，随即返回 HTTP `200 OK`（`Content-Type: text/event-stream`）。
3. **先写 role delta 再执行图，异常跳过统计并静默发 `[DONE]`**：
   - 进入 `ResponseBody` 闭包（`ChatHandler.swift:588-619`）后，第 605 行先无条件写入首帧 SSE：`try await writeDelta(.init(role: "assistant", content: nil))`。
   - 第 607 行 `runStreamingLoop` 进入 `for try await result in tokenStream` → `StaticShapeEngine.inference` → `runStaticStep` 在首个 `extend` 图抛出 `ndxRuntimeError(... underlying=0x15)`。
   - 异常直接跳过 `runStreamingLoop` 末尾（`ChatHandler.swift:554`）的 `state.stats.record(...)`，导致 `/v1/stats` 的 `total_requests` 始终为 **`0`**；并落入第 613–617 行 `catch` 块，吞掉异常后写出 `data: [DONE]\n\n` 并正常 `writer.finish(nil)`。
4. **`catch` 写全缓冲 `stdout` 导致 `cli-server.log` 丢失错误行**：
   - 正常请求摘要通过 `logSummary`（`ChatHandler.swift:718-720`）调用 `FileHandle.standardError.write(...)`（无缓冲 `stderr`），Hummingbird 日志同样写 `stderr`；但 `catch` 块（`ChatHandler.swift:614`）调用 Swift `print("\(ts()) [\(prepared.requestID)] stream error: \(error)")`（写向 **`stdout`** 且未调用 `fflush(stdout)`）。
   - `coreai_cli.py:456-464` 将子进程 `stdout`/`stderr` 重定向到普通文件 `logs/cli-server.log`（非 TTY），libc 对普通文件 `stdout` 采用全缓冲（4–8 KiB）。验证证据：`cli-server.log` 中同样缺失 `LLMServerMain.swift:234` 的 `" done in ..."` 与第 314 行的 `"Serving ..."`（均用 `print` 未 flush），而唯独第 178 行显式调用了 `fflush(stdout)` 的 `"⏳ Preparing AI asset..."` 落盘；当服务被 `SIGTERM` 停止时，`stdout` 缓冲区内的 `stream error:` 随之丢弃。

---

## 4. 第一性原理对照：Qwen3-0.6B vs Qwen3-1.7B

### 4.1 架构、张量与字节体积精确对比

`[源码事实]` + `[系统框架与日志事实]` 基于两模型参数结构、`size_estimation.md` 公式及历史实测产物核算：

| 对比项 | Qwen3-0.6B FP16 iOS（已成功） | Qwen3-1.7B FP16 iOS（失败 `0x15`） | Qwen3-1.7B 6-bit iOS 预设（理论核算，未实测） | 差异性质 |
| --- | ---: | ---: | ---: | --- |
| 层数 `num_hidden_layers` | 28 | 28 | 28 | 相同 |
| 注意力头 `H_q / H_kv / head_dim` | `16 / 8 / 128` | `16 / 8 / 128` | `16 / 8 / 128` | 相同 |
| `kv_dim = H_kv × head_dim` | **1,024** | **1,024** | **1,024** | 相同 |
| `hidden_size` | 1,024 | **2,048（2×）** | **2,048（2×）** | 变化 |
| `intermediate_size` | 3,072 | **6,144（2×）** | **6,144（2×）** | 变化 |
| `vocab_size` / `tie_word_embeddings` | `151,936 / true` | `151,936 / true` | `151,936 / true` | 相同 |
| 单份 KV cache 形状与字节（ctx256） | `[28,1,1024,1,256]`（14,680,064 B） | `[28,1,1024,1,256]`（14,680,064 B） | `[28,1,1024,1,256]`（14,680,064 B） | 完全相同 |
| 静态函数数（ctx256） | 10（6 decoder + 3 gather + 1 load） | 10（6 decoder + 3 gather + 1 load） | 10 | 相同 |
| 28 层 decoder 权重理论体积 | **880.93 MB（0.820 GiB）**（实测 ANEC 映射 `880,920,576 B`） | **2,818.82 MB（2.625 GiB，3.20×）** | **1,066.39 MB（0.993 GiB）**（索引 1,056.96 MB + LUT 9.18 MB + norm 0.25 MB） | **跨越 2 GiB 边界** |
| Embedding 表（INT8 输入 IOSurface） | 155.58 MB（148.38 MiB） | 311.16 MB（296.75 MiB，2×） | 311.16 MB（296.75 MiB） | 2× |
| `extend` 图内反量化后 FP16 embedding | 311.16 MB（296.75 MiB） | **622.33 MB（593.50 MiB，2×）** | 622.33 MB（593.50 MiB） | 2× |
| 权重合计 / 实测 `.aimodel` bundle | 1.037 GB / 实测 **1.05 GB（0.979 GiB）** | 3.130 GB / 实测 **2.93 GiB** | **1.378 GB（1.283 GiB）** / 待测 | **超/回落 `< 2 GB` 线** |
| `qwen3.py:189` `KVCacheHandler` `end[2]` vs `key_cache.shape[2]` | `1024` vs `1024`（**一致**） | **`2048` vs `1024`（2× 越界！）** | **`2048` vs `1024`（2× 越界！）** | **源码缺陷暴露** |

### 4.2 候选根因 A：单图权重/常量规模与 M1 `h13g` ANE 资源约束（主候选，`[高置信推断]`）

1. **`[源码事实]` Apple 官方明文体积与压缩约束**：
   - `coreai-models/skills/skills/working-with-coreai/references/guidance.md:37` 明确给出平台建议：**iOS 模型体积保持在 `2 GB` 以下**。
   - `coreai-models/python/src/coreai_models/model_registry.py:317-327` 中，`qwen3-1.7b` 的 iOS 预设默认绑定 `models/qwen3/qwen3_1_7b_6bit.yaml`（6-bit `per_grouped_channel, axis=0, group_size=8` palettization，跳过 embedding 沿用 INT8）。按 `size_estimation.md` 公式核算，6-bit palettization 将 28 层 decoder 权重从 **2.625 GiB** 压缩至 **0.993 GiB（1,066.39 MB）**，整包压回 **1.283 GiB（1.378 GB）**，重新落入 `< 2 GB` 安全区间并与成功的 Qwen3-0.6B FP16（decoder `0.820 GiB`）同量级。
   - `coreai-models/models/qwen3/README.md:99-103` 的官方评测表中，Qwen3-1.7B 的 iOS 条目仅列 6-bit palettized，未提供 iOS FP16 条目。
2. **`[源码事实]` 为何 2026-11-10 导出命令触发 `--experimental` 并绕过了 6-bit 预设**：
   - `coreai-models/python/src/coreai_models/llm/export.py:398-436`：`model` 参数含 `/` 时判定 `_is_hf_id=True`，随后用 `try_lookup_preset_by_hf_id(args.model, ...)` 查表。2026-11-10 导出传入了本地目录路径 `"$PWD/downloads/qwen3-large/qwen3-1.7b/model"` 而非 `"Qwen/Qwen3-1.7B"`，未命中注册表，因此 CLI 要求 `--experimental`（并提示 `"This model may not be suitable for iOS application due to its memory requirements."`）。
   - 同时显式传入 `--compression none` 使 `llm/export.py:420`（`if args.compression is None and preset.compression_config is not None:`）跳过了 6-bit palettization，最终导出了未压缩的 **2.93 GiB** FP16 完整静态图。
3. **`[系统框架与日志事实]` `ANECompiler` 与 `ANELargeModelCompilerService` 的系统约束线索**：
   - 本机 `AppleNeuralEngine.framework` 存在独立的大模型编译 XPC 服务 `com.apple.ANELargeModelCompilerService` 及私有权限 `com.apple.ANELargeModelCompilerService.allow`；本地自编译无签名/ad-hoc 的 `llm-runner`/`llm-server` 不具备该私有 entitlement。
   - 本机 `ANECompiler.framework` 内存在 `DRAMLimit`、`BSSLimit`、`max-kernel-section-size`、`max-segment-size`、`Max TD count exceeded`、`Enforced per-TD latency violation` 等硬件/编译限制；在 M1 初代 ANE（`h13g`）上，单张 `extend` 图同时承载 2.625 GiB FP16 Conv2d 权重与 622 MB 反量化 tied embedding 矩阵，高度可能触及 `h13g` 运行期硬件/DMA/内存封装上限并导致驱动返回 `0x15`（`request aborted`）。

### 4.3 候选根因 B：上游 `models/ios/qwen3.py:189` `KVCacheHandler` 越界切片参数（独立源码缺陷）

1. **`[源码事实]` 精确缺陷定位**：
   - `coreai-models/python/src/coreai_models/models/ios/qwen3.py:189`：
     ```python
     self.kv_cache = KVCacheHandler(config.num_hidden_layers, config.hidden_size)
     ```
   - `coreai-models/python/src/coreai_models/primitives/ios/cache.py:80-118` 中，`KVCacheHandler.__init__` 将第二个参数存为 `self._hidden_size`，并在 `gen_slice_args` 中将其填入 5D 切片上界 `end = [layer_idx+1, 1, self._hidden_size, 1, offset + num_token_updates]`，经 `mlir_ops.py:409` 直接下降为 `coreai.slice_update(x, begin, end, strides, update)`。
   - 然而 `KVCacheHandler.get_kv_cache_from_hf` 与 `BaseForCausalLMForiOS.export_static_shape_configs`（`base.py:1143-1226`）构造的 `key_cache`/`value_cache` 形状均为 `[n_layers, 1, n_kv_heads * head_dim, 1, cache_len]`，即第 2 维长度为 **`kv_dim = n_kv_heads * head_dim`**，而非 `config.hidden_size`！
   - 横向核查同目录其他 iOS 作者类：`qwen2.py:184`、`mistral.py:181`、`olmo2.py:179` 均存在同样写法；而 Apple 较新编写的 `gemma4_text.py:536-540` 已显式改为传入 `n_kv_heads * head_dim`（`global_channels` / `sliding_channels`）。本项目自写的 `deployment/qwen3-1.7b/strata_blocks/blocks.py:65` 同样正确传入了 `kv_dim(config)`（`1024`）。
2. **`[本机纯内存 MLIR 复现]`（0 磁盘写入，0 ANE 调用）**：
   - 2026-12-27 使用本地 venv 在纯内存中构造 1 层缩微同构 `Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=1, vocab_size=32, max_position_embeddings=256)` 经 `export_ios_model` 导出并检查 `prog._module`，实证 `@extend_256_16` 生成的 MLIR 片段为：
     ```mlir
     %13 = coreai.constant dense<64> : tensor<1xsi32>
     %107 = coreai.concat %31, %14, %14, %13, %14, %106 : ... -> tensor<5xsi32>
     %109 = coreai.slice_update %53 with %108 at (%105, %107, %40) :
         (tensor<1x1x32x1x256xf16>, tensor<1x1x32x1x16xf16>, tensor<5xsi32>, tensor<5xsi32>, tensor<5xsi32>)
         to tensor<1x1x32x1x256xf16>
     ```
   - 证实 `end_indices[2]` 在真实导出 `.aimodel` 中未被前端修正：对 Qwen3-1.7B，全部 28 层 × K/V 共 **56 处** `coreai.slice_update` 均携带 `end_indices[2] = 2048`，而目标缓存与 `update` 张量第 2 维为 `1024`。
3. **为何上游测试与 0.6B 均未暴露**：
   - Qwen3-0.6B 上 `hidden_size = 1024` 恰好等于 `kv_dim = 8 × 128 = 1024`，零越界。
   - PyTorch 切片 `x[:, :, 0:2048, :, :]` 自动 clamp 至 `1024`，故 PyTorch 评测（`models/qwen3/README.md` 全部 WikiText-2 PPL）与 eager 单测（`test_qwen3.py:105-219`、`test_ios_models.py`）全绿。
   - 上游 `test_qwen3.py` 中实际跑 Core AI 运行时的 `TestQwen3iOSAttention` / `TestQwen3iOSTransformerBlock` 均传 `cache=None`，而 `TestQwen3iOSForCausalLM`（`test_qwen3.py:557`）明确设 `_test_kv_cache = False`。
4. **归因边界（不越界下结论）**：
   - `coreai.slice_update` 方言规范（`coreai/_compiler/dialects/_coreai_ops_gen.py:7989-7995`）声明正步长下 `end` 应 clamp 到 `[0, N]`；但 `MPSGraph` 下降至 `ANECompiler`（`h13g`）并叠加 `HardwareConstraints(IOSurface, interleave=[1,1,8,1,1])` 时，该越界常量是否严格 clamp 抑或触发 ANE DMA/执行中止（`0x15`），**当前无法仅凭静态文档定性，必须通过下文 1 层最小 A/B 探针实测解耦**。

### 4.4 `strata_blocks` 交叉证据的排除边界

`[交叉实验证据]` `deployment/qwen3-1.7b/strata_blocks/` 将 Qwen3-1.7B 拆分为 4 个独立 7 层 `.aimodel` 块（每块约 705.2 MB），在 `SpecializationOptions.cpu_only()` 下跑通 q8 与 q256 块链且三种调度输出摘要一致（`fa20b57822c12df8` / `0cf3d3254c0feab8`）。结合 2026-11-10 当日其他运行记录：

- **已排除**：
  - 磁盘空间不足（释放至 ~12 GiB 后仍复现 `0x15`）；
  - 特化缓存损坏（`--clear-coreai-cache` 后仍复现 `0x15`）；
  - chat template / 输入长度（`--apply-chat-template false` 仅 1 token 仍复现）；
  - 单一 batch 形状（`extend_256_16` 与 `extend_256_8` 均复现）；
  - `load_embeddings` 与 `gather_embeddings`（日志证实两阶段均正常完成，失败稳定发生在 `extend` 首步）；
  - Qwen3-1.7B 28 层 transformer 权重与 `Qwen3Model` 基本算子在 CPU 路径下的导出/前向可行性（`strata_blocks` 已验证）。
- **尚未被 `strata_blocks` 排除（因同时改变了 4 个变量）**：
  - `strata_blocks` 同时将 **(1) 计算后端从 ANE 改为 `cpu_only`**、**(2) 单图权重从 2.82 GB 降至 705 MB**、**(3) 移除了 tied `lm_head` 622 MB 反量化与 vocab 投影**、**(4) 将 `KVCacheHandler` 第二参数改为了正确的 `kv_dim=1024`**。因此仍需单变量实验把候选 A（规模/ANE）与候选 B（`end[2]=2048` 切片越界）彻底分离。

---

## 5. 横向梳理：Qwen3 系列全部失败模式对照

`[系统框架与日志事实]` + `[交叉实验证据]` 将项目内 Qwen3-0.6B 与 Qwen3-1.7B 的全部历史失败与恢复结果并排归纳：

| 实验 / 模型 | 失败阶段与现象 | 实证根因 | 解决 / 验证状态 |
| --- | --- | --- | --- |
| **Qwen3-0.6B ctx2048**（2026-11-04） | 导出成功（1.06 GB，28 函数）；首次加载 900s 超时且杀 `llm-server` 后 `ANECompilerService` 仍持续占 CPU | `BaseForCausalLMForiOS.export_static_shape_configs` 生成 4 context 桶 × 3 qlen × 2 = **24 个 decoder procedures**（`startup-system.log` 实证），静态加载时一次性 eager 编译超出 900s 预算；用户态进程退出不自动取消系统 root XPC 编译任务 | 缩减为 ctx256（10 函数 / 6 decoder）后 206s 加载成功，用户 asitop 观察确认 ANE 参与；ctx2048 未证明永久不可用 |
| **Qwen3-0.6B ctx32768 + FP16 emb**（2026-11-10 首轮 10:39） | 导出成功（1.24 GB，52 函数）；5 分 36 秒时 RSS 8.96 GiB、swap 4.24 GiB 触发保护中止；随后 ctx256 报 `Error: nilError` | 8 context 桶（`256..32768`）× 3 qlen × 2 = **48 个 decoder procedures** 同步编译带来极高内存压力；中途强停留下残缺特化缓存诱发后续 `nilError` | ctx256 用 `--clear-coreai-cache` 恢复（212.6s） |
| **Qwen3-0.6B ctx32768 + FP16 emb**（2026-11-10 中期 `210758` / `212343`） | 即便将 `~/Library/Caches/coreai-cache` 软链至外置盘，t=260s–350s 内内部盘剩余仍从 31.7 GiB 骤降至 203 MiB 触发保护停止 | 日志出现 6 条 `ANECRegionCallCanonicalization` 告警（`failed: ANE regionCall op not found`，非致命）及大桶 `ANECCompile Code=22`（`MLIR MPS to ANEC conversion failed`），编译回退 `MPSGraph` 承载；52 函数生成约 40 GiB 临时 scratch（写入默认内部 `TMPDIR`，最终固化为 **39 GiB** `resources.bin`，另在 `/var/folders/.../com.apple.MetalPerformanceShadersGraph` 留 6.5 GiB） | 外置 `coreai-cache` + 外置 `TMPDIR` 后 52 函数 2224s（37 min）就绪并完成短请求；用 `export_reduced_buckets.py` 缩至 3 桶 15 函数（`buckets3`）约 8 分钟就绪并完成短请求（32k 长 prompt 仍未测） |
| **Qwen3-1.7B 完整静态 FP16 ctx256**（2026-11-10） | 导出成功（2.93 GiB，10 函数）；`/ready` 通过但首次 `extend` 报 `underlying=0x15`；磁盘满后未清缓存重试报 `nilError`；`llm-server` 返回空 delta 直接 `[DONE]` | (1) `H11ANEIn` 驱动返回 `status=0x15`（`code=47: request aborted`），主候选为单图 2.625 GiB FP16 decoder + 622 MB 反量化 tied embedding 越过 iOS `< 2 GB` / M1 `h13g` 限制，叠加 `qwen3.py:189` `KVCacheHandler` `end[2]=2048` 越界切片隐患；(2) `nilError` 为磁盘满污染缓存后的 ObjC 空错误桥接；(3) `llm-server` 静默吞错且 stdout 未 flush | 当前标记 `runtime-failed`；需按第 6 节挂载外置盘后执行单变量最小实验定锤 |
| **Qwen3-1.7B `strata_blocks` 4×7 层**（2026-11-10） | 4 块各 705.2 MB，CPU-only 全驻留/流式均跑通，输出 SHA256 一致 | CPU-only、单块 705 MB、无 tied `lm_head`、且传入正确 `kv_dim=1024` | CPU-only 块链可行；ANE 单块尚未验证 |

---

## 6. 待挂载外置盘后的最小单变量验证与修复方案

> **`[待挂载外置盘实测项]`** 以下所有命令在本次只读诊断中**均未执行**。执行前需满足：(1) 挂载 `/Volumes/ExternalCoreLibrary` 并确认 `~/Library/Caches/coreai-cache` 与 `TMPDIR` 空间充足；(2) 依据 [EXPERIMENTS.md](../EXPERIMENTS.md) 保持单任务顺序执行、保留现有 `qwen3-0.6b-static-fp16-ctx256` 成品不被覆盖；(3) 不引入任何新增网络下载（`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`）。

### 实验 1：完整 1.7B 既有资产 CPU-only 单图对照（区分“资产/图转换损坏”与“ANE 执行失败”）

- **目的**：直接对现有 `qwen3-1.7b-static-fp16-ctx256.aimodel` 用 `SpecializationOptions.cpu_only()` 执行一次 `extend_256_8`，验证现有资产本身是否能完成前向输出（同时顺带观察 CPU 路径是否接受 `end[2]=2048` 切片）。
- **最小验证命令**（工作目录：项目根目录，约需数 GB RAM，不触发 ANE 编译）：

```sh
deployment/qwen3-0.6b/venv/bin/python - <<'PY'
import asyncio, numpy as np
from pathlib import Path
from coreai.runtime import AIModel, NDArray, SpecializationOptions

asset = Path("/Volumes/ExternalCoreLibrary/CoreAI/models/qwen3-1.7b-static-fp16-ctx256/qwen3-1.7b-static-fp16-ctx256.aimodel")
# 若模型仍在项目内 deployment/qwen3-1.7b/models/ 下，请替换为实际路径

async def main():
    model = await AIModel.load(asset, specialization_options=SpecializationOptions.cpu_only())
    load_emb = model.load_function("load_embeddings")
    emb = (await load_emb({}))["embedding_table"]
    gather = model.load_function("gather_embeddings_8")
    ids = NDArray(np.array([[6023, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int32))
    hidden = (await gather({"in_new_token_ids": ids, "embedding_table": emb}))["gathered_embeddings"]
    ext = model.load_function("extend_256_8")
    state = {
        k: NDArray(np.zeros(tuple(int(x) for x in ext.desc.state_descriptor(k).shape), dtype=np.float16))
        for k in ext.desc.state_names
    }
    mask = np.full((1, 256, 1, 8), -40000.0, dtype=np.float16)
    mask[:, 0, :, 0] = 0.0
    out = await ext({
        "transformer_input": hidden,
        "position_ids": NDArray(np.arange(8, dtype=np.uint16)[None, :]),
        "in_step": NDArray(np.array([0], dtype=np.int32)),
        "causal_mask": NDArray(mask),
        "embedding_table": emb,
    }, state=state)
    logits = out["out_logits"].numpy()
    print("CPU-only extend_256_8 OK:", logits.shape, "finite:", np.isfinite(logits).all(), "top1:", int(logits[0, 0, 0].argmax()))

asyncio.run(main())
PY
```

- **判据**：若 CPU-only 成功输出有限 logits，即可确定 `0x15` 为 ANE/MPSGraph NDX 路径特有故障；若 CPU-only 也报切片/形状错误，则直接坐实 `qwen3.py:189` `end[2]=2048` 越界缺陷。

### 实验 2：`--num-layers 1` 最小 ANE A/B 探针（10 秒内正交解耦候选 A 与候选 B）

- **目的**：把 28 层缩为 **1 层**（decoder FP16 仅 ~100 MB + INT8 emb 311 MB，总包 ~410 MB，彻底排除 2 GiB 规模上限），但**原样保留 `hidden_size=2048`、`kv_dim=1024`、`end[2]=2048` 与 tied `lm_head`**。
- **组 A（未改 `qwen3.py`，保留 `end[2]=2048`）**：

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
deployment/qwen3-0.6b/venv/bin/coreai.llm.export \
  "/Volumes/ExternalCoreLibrary/CoreAI/downloads/qwen3-large/qwen3-1.7b/model" \
  --platform iOS --compression none --max-context-length 256 \
  --compute-precision float16 --num-layers 1 --experimental \
  --output-dir "$PWD/deployment/qwen3-1.7b/models" \
  --output-name qwen3-1.7b-1layer-fp16-ctx256-probeA

deployment/qwen3-0.6b/cache/swift-build/out/Products/Release/llm-runner \
  --model "$PWD/deployment/qwen3-1.7b/models/qwen3-1.7b-1layer-fp16-ctx256-probeA" \
  --inference-engine-variant static-shape --prompt "hi" --apply-chat-template false \
  --max-tokens 2 --temperature 0 --sampling-strategy greedy --warmup off --verbose
```

- **判据**：
  - 若组 A 在 1 层（~410 MB）下仍报 `underlying=0x15` → **直接锁定图结构故障**（立即在隔离副本将 `qwen3.py:189` 改为 `KVCacheHandler(config.num_hidden_layers, config.num_key_value_heads * head_dim)` 重跑组 B 验证，并检查 622 MB tied `lm_head` 反量化）；
  - 若组 A 成功跑通 ANE → **直接排除 `qwen3.py:189` 与 tied `lm_head` 导致 `0x15`**，将 28 层 `0x15` 归因锁定在**规模超限（2.625 GiB FP16 decoder）**，进入实验 3 与实验 4。

### 实验 3：7 层 `strata_blocks` 单块 ANE 探针（验证 705 MB 中等规模能否在 M1 ANE 上执行）

- **目的**：复用已有 `strata_blocks` 单块资产（7 层，705.2 MB，无 tied `lm_head`，且已传正确 `kv_dim=1024`），在启用 `USE_OS_COREAI=1` 下将 `SpecializationOptions.cpu_only()` 切换为 `SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())`，确认 705 MB 级 1.7B 子块在 M1 `h13g` ANE 上是否通过编译与执行。
- **最小验证命令**：

```sh
USE_OS_COREAI=1 deployment/qwen3-0.6b/venv/bin/python - <<'PY'
import asyncio, time, numpy as np
from pathlib import Path
from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

asset = Path("deployment/qwen3-1.7b/strata_blocks/models/qwen3_1.7b_block0_fp16_ctx256_q8.aimodel")
# 若资产位于外置盘，请替换为挂载后的实际 .aimodel 路径

async def main():
    assert SpecializationOptions.is_supported(), "需要 USE_OS_COREAI=1 启用系统 Core AI delegate"
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    t0 = time.time()
    m = await AIModel.load(asset, specialization_options=opts)
    fn = m.load_function("block0")
    print(f"loaded in {time.time()-t0:.2f}s")
    state = {
        k: NDArray(np.zeros(tuple(int(x) for x in fn.desc.state_descriptor(k).shape), dtype=np.float16))
        for k in fn.desc.state_names
    }
    mask = np.full((1, 256, 1, 8), -40000.0, dtype=np.float16)
    for i in range(8):
        mask[:, : i + 1, :, i] = 0.0
    t1 = time.time()
    out = await fn({
        "transformer_input": NDArray(np.zeros((1, 8, 1, 2048), dtype=np.float16)),
        "position_ids": NDArray(np.arange(8, dtype=np.int32)[None, :]),
        "in_step": NDArray(np.zeros((1,), dtype=np.int32)),
        "causal_mask": NDArray(mask),
    }, state=state)
    y = out["hidden_states"].numpy()
    print(f"ANE block0 OK in {time.time()-t1:.3f}s shape={y.shape} finite={np.isfinite(y).all()}")

asyncio.run(main())
PY
```

### 实验 4：遵循上游 iOS 预设的 6-bit Palettized 完整 1.7B 导出（将权重压回 1.38 GB `< 2 GB`）

- **目的**：按 `coreai-models/models/qwen3/qwen3_1_7b_6bit.yaml` 将 28 层 decoder 压回 ~1.07 GB（整包 ~1.38 GB），验证 1.7B 完整模型在 `< 2 GB` 线内能否于 M1 ANE 正常推理。
- **前置资源注意（`[源码事实]`）**：`coreai-models/python/src/coreai_models/export/compression.py:366` 在 `palettize_pytorch_model` 中硬编码了 `palettizer.prepare(example_inputs=example_inputs, num_workers=32)`，在 16 GiB M1 上 32 并发 K-means 聚类可能引发严重内存峰值与换页；正式跑 6-bit palettization 前，**必须先确认或受控下调 `num_workers`（如 2–4）**（且注意 venv 中的 `coreai-models` 为非 editable 安装，改源码后需同步安装包或隔离复现）。同时建议先经实验 2 确认是否需要一并修正 `qwen3.py:189` 的 `KVCacheHandler(..., kv_dim)`。
- **最小验证命令**（需确保 `qwen3_1_7b_6bit.yaml` 路径存在、已处理 `num_workers`、且外置盘已挂载）：

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
nice -n 10 deployment/qwen3-0.6b/venv/bin/coreai.llm.export \
  "/Volumes/ExternalCoreLibrary/CoreAI/downloads/qwen3-large/qwen3-1.7b/model" \
  --platform iOS \
  --compression-config "$PWD/coreai-models/models/qwen3/qwen3_1_7b_6bit.yaml" \
  --max-context-length 256 \
  --compute-precision float16 \
  --experimental \
  --output-dir "$PWD/deployment/qwen3-1.7b/models" \
  --output-name qwen3-1.7b-static-pal6-ctx256

deployment/qwen3-0.6b/cache/swift-build/out/Products/Release/llm-runner \
  --model "$PWD/deployment/qwen3-1.7b/models/qwen3-1.7b-static-pal6-ctx256" \
  --inference-engine-variant static-shape --prompt "你好" \
  --max-tokens 8 --temperature 0 --sampling-strategy greedy --warmup off --verbose
```

### 附：工程侧可顺带修补的两项观测性缺陷（非当前任务范围，留作后续参考）

1. **`ChatHandler.swift:614`**：将 `print("\(ts()) [\(prepared.requestID)] stream error: \(error)")` 改为写 `stderr`（`logSummary(...)`），避免在非 TTY 重定向日志中因 `stdout` 全缓冲丢失流式推理异常，并可按需在未输出内容前返回错误事件。
2. **`models/ios/qwen3.py:189`**（及同族 `qwen2.py:184`、`mistral.py:181`、`olmo2.py:179`）：将 `KVCacheHandler(config.num_hidden_layers, config.hidden_size)` 修正为 `KVCacheHandler(config.num_hidden_layers, config.num_key_value_heads * head_dim)`，与 `gemma4_text.py:536-540` 及 KV cache 实际形状对齐。
