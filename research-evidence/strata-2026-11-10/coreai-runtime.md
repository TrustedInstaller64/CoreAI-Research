# Core AI 运行时与 ANE 接入面分析

日期：2026-11-10（Asia/Shanghai）  
任务：T5 / `coreai-runtime-analyst`；下游：integration-architect  
范围：Core AI 公开运行时 API、静态/动态 LLM 引擎、ANE 偏好、自定义 Metal kernel，以及这些能力对“外部主机调度器 + 分块 hidden states”方案的约束。模型与导出侧细节见同目录 [coreai-model.md](coreai-model.md)。

## 0. 结论摘要

1. **运行时 API 足够表达“外部传 hidden states、每块自带状态”的图**：`AIModel` 可按函数加载，`InferenceFunction.run(inputs:states:outputViews:)` 接受任意命名张量与命名状态，`NDArray` 可按 descriptor 分配或用 MTLBuffer/IOSurface 零拷贝包裹。现有静态 Qwen 图中的 `transformer_input` 就是 hidden-state 形状的输入，说明这条接口模式不是纸上假设。
2. **但没有现成引擎能驱动这种分块图**：官方文本 LLM 引擎是 single-asset、token-ID 入、`out_logits` 出的固定契约；`StaticShapeEngine` 硬编码 `key_cache`/`value_cache`/`load_embeddings`/`extend_*` 名称，未知输入会在加载时被 coverage check 拒绝。要接 Strata 式调度，必须新写导出契约和 runner。
3. **ANE 只能“偏好”，不能锁定**：公开 `SpecializationOptions` 没有 ANE-only 或 CPU+ANE/no-GPU；ANE-preferred 的 allowed 集合仍是 CPU/GPU/ANE。可以检查编译后的每算子落点（`ComputePlan`/Instruments），不能靠配置保证全图在 ANE。
4. **没有公开的卸载/权重分页 API**：`AIModel`/`InferenceFunction` 没有 `unload`；释放只能靠丢引用，`AIModelCache` 只清磁盘特化缓存。官方 `ModelResources` 只是整引擎引用计数延迟释放，不是逐层权重换出，也没有“释放后 RSS 必降”的证据。
5. **静态路径的 KV/bucket/tokenizer 都是固定导出契约**：cache 长度从 256 倍增，query 长度固定 8/16/64；一个函数对 `(cache_len, q_len)`；静态引擎单序列，状态契约以 KV 对为必需，额外 fixed state 虽可绑定，但通用 recurrent state 的 rewind/prefix reuse 未实现；tokenizer 是 bundle sidecar，不在 `.aimodel` 内。
6. **自定义 Metal kernel 是 GPU-only 扩展**：`TorchMetalKernel` 发射 `coreai.metal4_kernel`，没有对应的公开 ANE kernel 接口。把 Metal kernel 放进 ANE 目标的图里会把该段拉到 GPU，不能当作 ANE 扩展。
7. **Strata 的可复用部分主要是设计，不是代码**：专家槽位/LRU/F_NOCACHE 预读/Window 几何/26 状态 checkpoint 都绑定其 Metal + 特定 MoE 结构；可真正接入 Core AI 的是“主机调度器 + 每块独立资产/函数 + 命名 hidden states + 自有引用计数”的原型，需新增导出器并验证状态连续、数值一致、释放后真实驻留下降。

## 1. 证据等级与固定版本

本文使用三类标记：

- **【源码】**：固定提交的库源码、公开 Swift SDK 接口或固定文档中的声明。能证明“该版本存在此路径/接口”，不证明本机已运行。
- **【本机】**：本项目已有、可追溯的本机运行或用户观察；本文没有新增推理、导出、编译、Instruments 或下载。
- **【未验证】**：基于接口的工程推断，或尚未在本机/该组合上取得证据。

固定点：

| 项目 | 版本/提交 | 说明 |
| --- | --- | --- |
| coreai-models | `7fd2063f3ceeba2df21f22eb844e920673aaa1fa` | Swift/Python 源码 |
| coreai-torch | `7a18c005deb3e791ac35f201a3d955b77034e947` | converter/自定义 kernel |
| Strata | `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`（2026-11-09） | 本机浅克隆 HEAD；见 [clone-record.json](clone-record.json) |
| 旧 Strata 研究提交 | `5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d` | **不在当前浅克隆中**；旧报告的行号不能直接套到本报告 |
| 本机 SDK | Xcode 27.2，macOS SDK 27.2 | Swift interface 位于 Xcode.app 内 |
| 本机系统 | macOS 27.0.1，M1，16 GiB | 见 [PROJECT_HANDOFF.md](../../PROJECT_HANDOFF.md) 第 3 节 |

SDK interface 缩写（完整前缀 `=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk`）：

- `RuntimeIF` = `System/Library/SubFrameworks/CoreAIRuntime.framework/Versions/A/Modules/CoreAIRuntime.swiftmodule/arm64e-apple-macos.swiftinterface`
- `DelegatesIF` = `System/Library/SubFrameworks/CoreAIDelegates.framework/Versions/A/Modules/CoreAIDelegates.swiftmodule/arm64e-apple-macos.swiftinterface`

## 2. Q1：Core AI 能提供什么、不能提供什么

### 2.1 `AIModel`

**能提供【源码】**：

- 从 `.aimodel` 资产加载并特化：`init(contentsOf:options:)`、`static specialize(contentsOf:options:cache:cachePolicy:)`（`DelegatesIF:21-26`）。
- 只读函数表：`functionNames`、`functionDescriptor(for:)`（`RuntimeIF:15-20`）。
- 按名称加载函数：`loadFunction(named:) -> InferenceFunction?`（`DelegatesIF:120-123`）。
- 特化缓存查询/删除：`AIModelCache.default.model(for:options:)`、`deleteEntry(s)`、`Policy`（含 `storagePressure` / `sourceAssetChangedOrDeleted` 清理条件）（`DelegatesIF:28-72`）。
- 结构探测不触发特化：`AIModelAsset.summary()` 读取函数表（`coreai-models/swift/Sources/CoreAIShared/Runtime/ModelStructure.swift:233-249`）。
- 设备架构名：`AIModel.deviceArchitectureName`（`DelegatesIF:109-113`）。

**不能提供【源码】**：

- 没有 `unload`/`release`/内存压力回调。释放只能丢引用；`AIModelCache` 是磁盘特化缓存，不是内存驻留控制。
- 没有查询“该资产当前占多少 wired/RSS”的接口，也没有按函数/按层查询权重字节数的接口。
- 没有逐层/部分资产加载：`loadFunction` 是同一资产内的函数句柄；资产本身仍整体特化。
- 没有执行设备查询或绑定接口；`SpecializationOptions` 只有偏好。
- 没有 tokenizer/chat template；tokenizer 是 bundle 外部 sidecar。

一个重要细节：**`AIModel` 本身较轻，权重和中间缓冲在 `loadFunction` 时才物化**。固定源码的注释明确写道，只读函数表不会物化权重，`loadFunction` 会为函数创建整份权重驻留副本并持有到 actor 生命周期结束（`coreai-models/swift/Sources/CoreAIDiffusionPipeline/Components/CoreAIDiffusionModelFunction.swift:51-65`）；既往可行性报告也记录了同一区分（`CoreAI-LLM-Bonsai2-Feasibility.md:46`）。这给“逐块加载”留下空间，但**没有公开的逐函数卸载/驻留查询**，见第 3 节。

### 2.2 `InferenceFunction`

**能提供【源码】**：

- 读取描述符：`descriptor`（`RuntimeIF:51-53`）；描述符给出 `inputNames`、`stateNames`、`outputNames` 及各自 `Descriptor`（`RuntimeIF:105-127`）。
- 命名输入/状态/输出视图执行：`run(inputs:states:outputViews:) async throws -> Outputs`（`RuntimeIF:96-103`）。
- 输入可用 `[String: NDArray]` 或 `Inputs`（borrowing、非逃逸）构造（`RuntimeIF:272-311`）。
- 状态通过 `MutableViews` 插入，输出通过 `MutableViews` 绑定（`RuntimeIF:510-550`）。
- GPU 异步编码：`encode(inputs:states:outputViews:to: ComputeStream)`，返回 `AsyncValue`；`AsyncValue.ndArray`/`pixelBuffer` 是 async throws 读取（`RuntimeIF:21-38`、`:92-94`）；`ComputeStream.currentWorkCompleted()` 可等待完成（`RuntimeIF:41-49`）。
- 输入/输出值可以是 `NDArray`、`CVReadOnlyPixelBuffer`/`CVMutablePixelBuffer`、Metal buffer（`RuntimeIF:21-38`、`:54-69`）。

**不能提供【源码/未验证】**：

- 没有 `unloadResources()`；`InferenceFunction` 没有显式释放方法。
- 没有公开的并发契约说明同一函数/同一资产可被多个任务并行 `run`。项目内引擎都用 `GenerationToken`/`Mutex` 串行化，服务端单 engine 串行请求（`CoreAIStaticShapeEngine.swift:100-103`、`:787-794`；`ServerState.swift:120-121`）。
- 视图是非逃逸/非 Copyable 的；把状态视图跨越 `await` 需要项目自己用 `_unsafeEscapeMutableViews` 解除生命周期依赖（`Handlers/StateHandler.swift:52-63`）。这是工程契约，不是编译器自动保证。
- 没有“execution device”字段；实际落点只能编译后检查（第 5 节）。

### 2.3 `NDArray`

**能提供【源码】**：

- 按描述符或 shape 分配：`NDArray(descriptor:)`、`NDArray(shape:scalarType:)`、带 strides/interleave 的构造（`RuntimeIF:553-615`）。
- 类型化视图与切片：`view(as:)`、`mutableView(as:)`、`rawView()`、`mutableRawView()`、`slice(at:)`、`mutatingSlice(at:)`（`RuntimeIF:553-615`、`:1282-1352`）。
- 布局描述：`scalarType`、`shape`、`rank`、`hasDynamicShape`、`interleaveLayout`、`preferredStrides`、`minimumByteCount`、`resolvingDynamicDimensions(_:)`（`RuntimeIF:1186-1209`）。
- 标量类型覆盖面广：bool、int2…int128、uint1…uint128、fp8、fp16/32/64、bf16、复数（`RuntimeIF:1361-1396`）。
- 可用 Metal buffer / IOSurface 包裹，做跨组件零拷贝；这些初始化器标记为 `@unsafe`，生命周期由调用方负责（`RuntimeIF:745-771`、`:1020-1051`）。

**不能提供【源码/未验证】**：

- 检查到的接口是数组/视图层，没有高层算子、自动 dtype 转换或广播；读写类型由调用方按 descriptor 指定。
- 没有引用计数/驻留/驱逐语义；`NDArray` 只是存储视图。谁持有、何时释放由 Swift 对象生命周期决定。
- 跨进程或跨资产共享没有专门协议；只能靠 MTLBuffer/IOSurface 等共享存储，并自行同步。

### 2.4 静态 shape 引擎（`StaticShapeEngine`）

**能提供【源码】**：

- 选择 ANE 偏好：`ModelStructure.chunkedStatic` 的 `specializationOptions` 是 `.neuralEngine`（`ModelStructure.swift:70-97`）；`PreparedModel.prepare` 先探测结构再特化（`:209-229`）。
- 解析资产内的静态梯子：`extend_<ctx>_<qlen>`（decode）与 `prompt_opt_<ctx>_<qlen>`（prefill），`gather_embeddings_<qlen>`、`load_embeddings`（`CoreAIStaticShapeEngine.swift:150-184`）。
- 每步选梯：最小的 `queryLength >= tokens` 且 `contextLength > currentPosition`（`:476-496`）。
- CPU 侧输入准备：position_ids、causal mask、step 标量（`InputHandler+StaticBucket.swift:125-218`）；预计算 RoPE/滑窗/PLE 等可选 handler（`CoreAIStaticShapeEngine.swift:212-294`）。
- 状态管理：固定状态与按 bucket 变化的状态分类；bucket 切换时重建并复制前缀；sliding ring 回滚判定（`StateHandler+Static.swift:77-184`、`:217-277`、`:284-301`）。
- CPU logits 提取与采样：`supportsLogits = true`，`samplingConfig.fallbackSampler`（`CoreAIStaticShapeEngine.swift:23`、`:620-663`）。
- 隐式前缀缓存：token history 匹配 + rewind（`:536-564`、`:827-852`）。
- 单序列生成迭代器；`cancel`/`reset(to:)`/`warmup`（`:787-859`、`:868-1010`）。

**不能提供【源码】**：

- 不是通用图执行器：I/O 名称硬编码（`out_logits`、`key_cache`、`value_cache`、`in_new_token_ids`、`out_transformer_input`，`:27-32`）；除 `embedding_table`/`transformer_input` 外的声明输入必须由 handler 覆盖，否则加载失败（`:296-307`）。
- 状态契约只接受 0 个或至少 2 个 state；≥2 时必须包含 `key_cache` 和 `value_cache`（`:380-402`）。恰好 1 个状态会拒绝。
- 单序列、无多会话/批：`LanguageConfig.maxBatchSize` 默认 1（`Bundle/LanguageConfig.swift:96-97`、`:146`）；静态导出 shape 的 batch 固定 1（`models/base.py:1220-1237`）。
- 通用 recurrent state 未处理：`StaticStateSet.canTruncate` 只检查 sliding ring（`StateHandler+Static.swift:320-322`），而 `StaticShapeEngine` 没有覆写 `hasRecurrentState`，协议默认 false（`InferenceEngines/InferenceEngine.swift:300-302`）；`reset(to:)` 只 rewind KV/history（`CoreAIStaticShapeEngine.swift:799-852`）。若图里还有 conv/linear-attention 固定状态，前缀复用语义没有被覆盖。
- 不支持 hidden-state 入口：`transformer_input` 只能由内部 `gather_embeddings` 产生（`:719-736`），不能由外部调度器直接传。
- 不能保证 ANE：只设置偏好；编译器仍可分图/回退。

### 2.5 动态引擎（sequential / pipelined）

**能提供【源码】**：

- 单 `main` 图契约：`input_ids` + `position_ids`，输出 logits，2–4 个状态（`CoreAISequentialEngine.swift:21-32`）。
- 动态 KV：从 256 起按 2× 增长，或 fixed/growing 策略（`Handlers/StateHandler+NDArray.swift:80-172`；`InferenceEngine.swift:458-499`）。
- prefill 分块：`PrefillStrategy`，可选独立 prefill graph（`CoreAISequentialEngine.swift:10-17`、`:44-52`、`:239-285`）。
- 批处理：sequential 引擎在有 `attn_mask` 且 batch 容量 >1 时支持（`:86-112`）；server 只把这个 batch scheduler 接到 sequential（`Tools/llm-server/LLMServerMain.swift:265-290`）。
- GPU pipelined：`encode` + Metal buffer 轮转，最多 3 级流水（`CoreAIPipelinedEngine.swift:25-45`）；pipelined 引擎拒绝 logits 请求（`InferenceEngine.swift:44-52`、`CoreAIPipelinedEngine.swift:115-121`）。

**不能提供【源码】**：

- `ModelStructure.dynamic` 默认 `preferredComputeUnitKind: .gpu`，并打开 `expectFrequentReshapes`（`ModelStructure.swift:85-97`）。动态图不是 ANE 路径的默认选择。
- 动态引擎不是 hidden-state 分块执行器；它执行一个 token→logits 图。
- pipelined 不适合需要逐步 logits/约束解码的块调度；sequential 是 CPU 同步执行。

### 2.6 `SpecializationOptions` / ANE preference

**能提供【源码/本机】**：

- `.default`、`.cpuOnly`、`init(preferredComputeUnitKind:)`；只读 `allowedComputeUnitKinds`/`preferredComputeUnitKind`；`expectFrequentReshapes`（`DelegatesIF:74-107`）。
- `ComputeUnitKind.availableKinds`（`DelegatesIF:84-89`）。
- 2026-10-30 本机探针：`available=["cpu","gpu","neuralEngine"]`；ANE-preferred 的 allowed 仍是三者；`cpuOnly.allowed=["cpu"]`（`research-evidence/ane-options-probe-output.txt`）。【本机】

**不能提供【源码】**：

- 没有 ANE-only，也没有“CPU+ANE 但排除 GPU”的 allowed 集合设置入口；`allowedComputeUnitKinds` 只读。
- 没有逐算子绑定、编译线程数、分图策略控制。
- preference 不是验收证据；Apple 文档与既往研究都说明不兼容算子仍可回退（`CoreAI-ANE-Feasibility.md:22-37`）。【源码】

### 2.7 Q1 汇总表

| 能力 | 能提供 | 关键不能提供 | 证据 |
| --- | --- | --- | --- |
| `AIModel` | 加载/特化、函数表、按名加载函数、磁盘特化缓存 | unload、驻留查询、逐层权重、设备查询 | `RuntimeIF:15-20`；`DelegatesIF:21-43,109-123` |
| `InferenceFunction` | 命名张量/状态/输出执行、GPU async encode | 通用卸载、并发契约、execution device | `RuntimeIF:21-127,272-311,510-550` |
| `NDArray` | 类型化视图、slice、interleave、MTLBuffer/IOSurface | 高层算子、自动转换、驻留管理 | `RuntimeIF:553-615,745-771,1186-1209,1361-1396` |
| 静态引擎 | ANE 偏好、固定梯子、CPU 准备/采样、KV bucket、前缀缓存 | hidden-state 入口、通用 recurrent、多序列、任意 I/O 名 | `CoreAIStaticShapeEngine.swift:27-32,296-307,380-402,476-496,799-859` |
| 动态引擎 | 单 main 图、growing KV、prefill 分块、GPU 流水/CPU 批 | ANE 默认、hidden-state 分块、pipelined logits | `CoreAISequentialEngine.swift:21-112`；`CoreAIPipelinedEngine.swift:37-45` |
| Specialization | 偏好、cpuOnly、reshape 提示 | ANE-only / no-GPU / 逐算子控制 | `DelegatesIF:74-107`；探针输出 |

## 3. Q2：外部主机调度器需要哪些 API/生命周期保证

### 3.1 目标形态

假设调度器把模型切成若干块，每块是独立的 Core AI 图或同一资产内的函数：

```text
host tokenizer → block0(hidden, states) → block1(hidden, states) → ... → head → logits
                     ↑ 预读下一块权重        ↑ 每块状态（KV/conv/recurrent）
```

它需要四类能力：**传 hidden states、管理每块状态、卸载/驻留控制、预读/异步重叠**。

### 3.2 运行时已具备的接口

| 需求 | 已有接口 | 说明 |
| --- | --- | --- |
| 传入 hidden states | `InferenceFunction.run(inputs:...)`，输入是命名 `NDArray` | 名称由导出决定；现有静态图的 `transformer_input` 就是 `[1,q,1,hidden]` 的 hidden-state 输入（`models/base.py:1098-1104`；`CoreAIStaticShapeEngine.swift:719-736`） |
| 获取输入/状态/输出布局 | `InferenceFunctionDescriptor` + `NDArrayDescriptor` | `inputNames/stateNames/outputNames`、`shape`、`scalarType`、`preferredStrides`、`minimumByteCount`、`interleaveLayout`（`RuntimeIF:105-127,1186-1209`） |
| 分配每块状态 | `NDArray(descriptor:)` 或按 shape 分配 | 可用 descriptor 精确匹配 `minimumByteCount`/strides |
| 绑定状态 | `MutableViews.insert(_:for:)` | `runStaticStep` 给出完整模式（`StateHandler+Static.swift:457-470`） |
| 零拷贝传递 | `NDArray` 包裹 MTLBuffer/IOSurface | 初始化器是 `@unsafe`，调用方负责生命周期与同步（`RuntimeIF:745-771,1020-1051`） |
| GPU 异步重叠 | `encode(...to: ComputeStream)` + `AsyncValue` + `currentWorkCompleted()` | 可把编码与主机 I/O 重叠；这是 GPU 路径（`RuntimeIF:21-49,92-94`） |
| 单资产多函数 | `AIModel.functionNames` + `loadFunction` | 一个 `AIProgram` 可包含多个 entrypoint（`converter.py:224-282,1056-1129`） |
| 每函数延迟物化 | `loadFunction` | 只读函数表不物化权重；`loadFunction` 才创建权重驻留副本（`CoreAIDiffusionModelFunction.swift:51-65`） |
| 磁盘特化缓存 | `AIModelCache` | 避免每次重新特化；可删条目；有 purge 条件（`DelegatesIF:28-72`） |

**关键可行性证据**：静态 Qwen 图已经采用“隐藏态形状输入 + 外部准备”的结构。`BaseForCausalLMForiOS.export_input_names()` 把 `transformer_input` 列为 `extend` 图输入（`coreai-models/python/src/coreai_models/models/base.py:1091-1104`），Swift 引擎把 `gather_embeddings` 的输出填进该输入（`CoreAIStaticShapeEngine.swift:719-736`）。因此，把 `transformer_input` 换成由上一块产出的 hidden states，在运行时 API 层没有障碍；障碍在导出契约与 runner 契约。

### 3.3 缺口与必须自建的保证

| 保证 | 现状 | 需要做什么 |
| --- | --- | --- |
| G1. hidden-state 图契约 | 运行时支持命名输入；官方 LLM 引擎不支持外部 hidden states | 新导出器：每块 `hidden_in [B,S,H] → hidden_out [B,S,H]`，固定 shape、明确 dtype/layout；不能复用 `StaticShapeEngine` 的 token 入口 |
| G2. 每块状态 | 运行时支持任意命名 state；静态引擎以 KV 对为必需，额外 fixed state 可绑定但 rewind 未覆盖 | 每块声明自己的 state names/shapes；调度器按 descriptor 分配；对 conv/recurrent 状态实现 reset/checkpoint/restore |
| G3. 状态生命周期 | `MutableViews` 非逃逸；源码用 `_unsafeEscapeMutableViews` 跨 `await`（`StateHandler.swift:52-63`） | 调度器必须保证绑定期间数组唯一持有、不被 COW、不被提前释放；最好封装成 class 并在 run 返回前不释放 |
| G4. 卸载/引用计数 | 无公开 unload；`ModelResources` 是整引擎借用计数延迟释放（`ModelResources.swift:80-121`） | 自建 block pool：`loaded/loading/borrowCount/unloadPending`；最后一个 borrow 结束后丢引用；同时验证 RSS/footprint |
| G5. 预读 | 无权重 I/O API；但可提前 `AIModel(contentsOf:)`/`loadFunction` 下一块 | 独立 I/O/编译队列；限制并发特化（ANE 编译会叠加，见 handoff 第 7 节）；缓存下一块句柄 |
| G6. 并发 | `AIModel` 是 Sendable；文档只承诺读访问线程安全（`ModelStructure.swift:114-116`） | 不假设同一函数可并发 run；每块/每资产串行或使用独立句柄；用 ComputeStream 同步 |
| G7. 设备落点 | 只有偏好；无运行时设备查询 | 每个块编译后用 `ComputePlan`/Instruments 检查；不能只凭 preference 宣称 ANE |
| G8. 物理释放 | 无证据表明丢引用后 wired/RSS 立即下降 | 需要独立实验：加载块 → 运行 → 丢引用 → 测 physical footprint/RSS、wired、compressor/swap；区分系统特化缓存 |
| G9. 数值连续性 | 无现成块级 runner | 用同一参考实现对照 hidden states/状态逐块误差；验证 prefix/rewind/多轮 |

### 3.4 对 integration-architect 的最低建议

如果要做最小原型，建议先证明三件事，而不是先拼完整模型：

1. **接口证明**：导出一个两层 toy 模型，第一层 `hidden_in→hidden_out` + 一个 KV state，第二层同样；主机依次 `AIModel.loadFunction/run`，与单图整模型输出对照。
2. **生命周期证明**：两次加载/释放同一块，记录 `physical footprint`/RSS；证明释放后确实下降，且下次加载命中 `AIModelCache` 不需要重新特化（或明确记录重新特化耗时）。
3. **ANE 证明**：用 `ComputePlan` 或 Instruments 检查每块的算子落点；若 hidden-state 边界导致大量 CPU/GPU 搬运，记录并评估是否值得。

在这三项通过前，“Strata 式 SSD 分块 + ANE”仍是候选方案，不是可承诺的路线。

## 4. Q3：single-asset、unload、KV/bucket、tokenizer 的具体限制

### 4.1 single-asset 引擎

- 文本 LLM 的 bundle 路径只取 `assets.main` 一个 Core AI 资产并创建一个 engine（`EngineFactory.swift:91-129`）。`LanguageModelBundle` 只暴露一个 `modelAssetPath`（`Bundle/LanguageModelBundle.swift:20-54`）。
- 只有 VLM 会加载多个资产（vision/embedding/main），且注释说明“一次准备一个，保持特化稳定”（`EngineFactory.swift:99-112`、`:187-212`）。这不是通用的逐层/逐块多资产管理。
- `ModelBundle.assets` 本身是 role→filename 字典，schema 可以放多个资产（`CoreAIShared/Bundle/ModelBundle.swift:31-82`）；`PreparedModel.modelAssetURLs(at:)` 也能扫描目录内所有有效资产（`ModelStructure.swift:137-151`）。但官方 LLM 工厂不会遍历它们做执行。
- 结论：**schema/运行时可以放多个资产，官方 engine 不提供多资产编排**。外部调度器可以直接读 `ModelBundle.assets` 并自行加载，而不是走 `EngineFactory`。

### 4.2 unload / 驻留

- 公开 `AIModel`/`InferenceFunction` 没有 unload。`CoreAILanguageModel.unload()` 只是 `resources.unloadResources()`（`LanguageModel/CoreAILanguageModel.swift:202-208`）。
- `ModelResources` 的语义是整 engine：`loaded` 置 nil、取消 in-flight load、借用计数归零后 teardown（`ModelResources.swift:100-122`）。不是逐层释放。
- 服务端从不卸载模型；`ServerState` 持有 single engine（`ServerState.swift:120-121`），启动时 `warmup` 后常驻（`LLMServerMain.swift:233`）。
- `AIModelCache.deleteEntries` 只删磁盘特化缓存（`ModelStructure.swift:153-168`）；不释放当前内存中的 `AIModel`。
- **进程退出/停止后端不等于系统 ANE 编译停止**；本机已出现过后端退出后 `ANECompilerService` 继续（`PROJECT_HANDOFF.md:247`、`:427`）。外部调度器若反复加载/卸载块，必须把“应用进程生命周期”和“系统编译任务”分开管理。
- **【未验证】** 丢引用后 RSS/wired 是否立即下降。没有任何本机数据；不能把 “对象 deinit” 写成 “内存已归还”。

### 4.3 KV / bucket

导出侧固定梯子（源码事实）：

- 最小 cache 长度 256，之后倍增到 `max_context_length`；query 长度固定 `(8,16,64)`（`coreai-models/python/src/coreai_models/models/base.py:1069-1079`、`:1204-1247`）。
- 每个 `(cache_len, q_len)` 生成一个 `extend_*` 和一个 `prompt_opt_*`，再各加 `gather_embeddings_8/16/64` 和 `load_embeddings`。ctx256 时是 10 个函数；ctx2048 时是 28 个（`PROJECT_HANDOFF.md:198`、`:407`）。
- cache 物理布局：`[num_layers, 1, num_kv_heads*head_dim, 1, cache_len]`，embedding 维 interleave 8，使用 IOSurface；对齐因子 `interleave * max_context_length`（`models/base.py:1224-1237`、`:1259-1273`）。
- 最小 256 意味着 ctx<256 的静态导出在标准配方下不会生成 transformer 特化（while 循环从 256 开始）；这是源码推断的边界【未验证】。

运行时限制（源码事实）：

- 选梯要求 `contextLength > currentPosition`（严格大于），且 `queryLength >= numInputTokens`（`CoreAIStaticShapeEngine.swift:476-496`）。生成迭代器把上限压到 `maxContextLength - input.count`（`:934-941`）；server 又检查 `promptTokens < maxContextLength`（`ChatHandler.swift:219-225`）。
- 最大 bucket 与 config 不一致只打印警告，不修正（`CoreAIStaticShapeEngine.swift:196-200`）。若 config 不是 256 的 2 的幂倍，server 可能放行一个 prompt，但引擎找不到 `contextLength > currentPosition` 的图【源码推断，未验证具体组合】。
- bucket 切换才重建状态并复制已写前缀：`copyLength = min(writtenTokenCount, currentBucket, newBucket)`（`StateHandler+Static.swift:217-242`）；同 bucket 不复制。KV 不是每 token 复制整块。
- fixed state 按最大上下文分配，bind 时 slice 到当前函数声明 shape（`StateHandler+Static.swift:37-50`、`:77-90`）。这会为“不随 bucket 变化”的状态保留最大内存。
- 状态契约只接受 0 或 ≥2 个 state；≥2 必须有 `key_cache`/`value_cache`（`CoreAIStaticShapeEngine.swift:380-402`）。单个 hidden/conv state 的块不能直接用该引擎。
- `StaticStateSet.canTruncate` 只看 sliding ring（`:320-322`）；通用 recurrent/conv 固定状态的 partial rewind 没有实现。静态引擎 `hasRecurrentState` 默认 false（`InferenceEngine.swift:300-302`），会让 server 误以为可以前缀复用（`ServerState.swift:274-282` 只在 true 时跳过）。
- 静态引擎单序列：`maxBatchSize` 默认 1（`LanguageConfig.swift:96-97,146`），导出 batch 固定 1（`base.py:1220-1237`）；server 的 batch scheduler 只接 sequential（`LLMServerMain.swift:265-290`）。
- `position_ids` 为 UInt16，最大 65535（`InputHandler+StaticBucket.swift:166-175`）；更长上下文必须导出预计算 RoPE 行。
- `warmup` 会加载所有 `extend_*`/`prompt_opt_*` 函数（`CoreAIStaticShapeEngine.swift:854-859`），`load_embeddings` 在 init 就执行（`:404-427`）。这会放大函数数量带来的加载/特化成本；ctx2048 的 28 函数首次加载曾超时（`PROJECT_HANDOFF.md:393-417`）。
- 当前 ctx256 的每个 K/V 缓冲区为 14,680,064 bytes，两者共 29,360,128 bytes（`PROJECT_HANDOFF.md:200`）【本机已有日志】。这只是静态 KV 缓冲，不含权重、embedding、编译器和其他中间张量。

### 4.4 tokenizer

- tokenizer 不在 `.aimodel` 内，是 bundle 的 sidecar：`tokenizer/tokenizer.json` 存在则用 `AutoTokenizer.from(modelFolder:)`；否则用 `AutoTokenizer.from(pretrained:)`（可能联网）（`LanguageModelBundle.swift:86-102`）。
- `LanguageConfig` 只存 tokenizer 名称、vocab、context、是否 embedded、function map、states、overrides（`LanguageConfig.swift:91-122`）。vocab 必须与图一致（`CoreAIStaticShapeEngine.swift:281-285` PLE 检查同理）。
- chat template 由 tokenizer 的 `applyChatTemplate` 完成；失败时 server 退化成 `"role: content"` 拼接再 encode（`ChatHandler.swift:736-748`）。这不是完整模板，质量可能下降。
- 额外 stop token 通过解析 `tokenizer_config.json`/`tokenizer.json` 的 `additional_special_tokens`、`eos_token`、`added_tokens` 等 best-effort 获得（`LanguageConfig.swift:187-314`）。
- 结论：外部调度器必须自己持有 tokenizer sidecar 并做 chat template/token 化；不能从 `AIModel` 内取 tokenizer。

### 4.5 其他运行时限制

- 没有 AOT：本机 `xcrun coreai-build` 不存在，当前成功的是设备上 `AIModel` 特化路径（`PROJECT_HANDOFF.md:389`）。
- 特化缓存只对同一资产+同一 options 命中（`ModelStructure.swift:170-196`）；外部调度器改变 shape/options 会重新特化。
- `ComputePlan` 检查会加载并特化模型（`compute_plan.py:338-360`），不是零成本静态检查。
- Metal 后端/pipelined 路径使用 MTLBuffer；静态 ANE 路径的 NDArray 分配器由运行时决定；不要假设两者内存语义相同。

## 5. Q4：自定义 Metal kernel 与 ANE 的边界

### 5.1 Metal kernel 是 GPU 扩展

- `TorchMetalKernel` 继承 `coreai.authoring.CustomMetalKernel`，注册 `coreai_metal_kernels::<name>` torch custom op，供 `torch.export` 跟踪（`coreai-torch/coreai_torch/_torch_metal_kernel.py:43-54`、`:250-310`）。
- 它只接受 `torch.Tensor`、`int`、`float`、`bool` 输入；返回 `Tensor`/`Tensor` 列表/元组；不支持 `*args/**kwargs`（`:174-214`）。
- 线程调度是 Metal 的 `threadsPerGrid`/`threadsPerThreadGroup` 3 元组；标量值被烘焙进 MSL 源码（`:332-407`、`:413-445`）。
- converter 通过 `register_custom_kernels` 把每个 kernel 变成 `register_torch_lowering` handler，最终发射 `coreai.metal4_kernel`（`coreai_torch/converter.py:1214-1258`）。
- 因此：它明确是 **Metal 4 / GPU** 的执行单元。没有证据表明 `metal4_kernel` 能落到 ANE；把它放进目标图会把该段拉到 GPU。

### 5.2 没有公开的 ANE 自定义 kernel

- 检查到的公开 SDK（`CoreAIRuntime`/`CoreAIDelegates`）没有 `CustomANEKernel`、ANE 线程模型、ANE 内存布局或逐算子绑定接口。
- `coreai.authoring` 中检查到的是 `CustomMetalKernel`；`coreai-torch` 的自定义 lowering 是通用 IR 发射，不是 ANE kernel 接口。
- ANE 兼容性由模型作者规则约束（固定源码文档，非 API）：rank≤5、fp16/int8/int16、全静态 shape、最后一维 64B 对齐、BC1S 布局、压缩表示（`coreai-models/skills/skills/model-authoring/references/neural_engine_rules.md:5-12`、`:17-57`、`:243-250`）。
- 不支持的算子会导致编译器分图并在设备间搬运；这是官方文档/既往研究的结论（`CoreAI-ANE-Feasibility.md:22-26`、`:56-66`）。

### 5.3 composite ops 的定位

- `coreai-torch/composite_ops/`（`_rms_norm.py`、`_rope.py`、`_sdpa.py`、`_gather_mm.py`、`_gated_delta_update.py`）是 torch 自定义算子 + Core AI IR lowering，不是设备专用 kernel。它们能否落到 ANE 由编译器决定。
- `_custom_to_core.py` 处理量化/稀疏等自定义 op 的 IR lowering（`coreai-torch/coreai_torch/_custom_to_core.py:1-20`），同样不是 ANE 绑定。
- `GatedDeltaUpdate` 显式转 FP32 并包含 `while_loop`（`coreai-torch/coreai_torch/composite_ops/_gated_delta_update.py:42`、`:98`）；这增加 ANE 落点风险，但不是“永远不能上 ANE”的证明（`CoreAI-ANE-Feasibility.md:79-83`）。

### 5.4 可以检查、不能强制

- `coreai-torch` 的 `ComputePlan.from_program(program, specialization_options)` 会保存资产、加载特化、解析 debug info，逐算子给出 `CPU/GPU/NEURAL_ENGINE/UNKNOWN` 与 ANE validation message（`coreai-torch/coreai_torch/debugging/compute_plan.py:149-187`、`:310-360`、`:450-540`）。
- 这需要导出时包含 debug info，且会触发一次特化；不是运行时零成本查询。`ComputePlan` 能告诉你“编译计划认为在哪”，仍不等于完整运行时的算子级占比。
- Instruments 的 Core AI/Neural Engine 轨道是运行期证据；活动时长比不是 FLOPs 占比（`CoreAI-ANE-Feasibility.md:95-104`）。

### 5.5 对 ANE 目标的实践规则

1. **不要把 Metal kernel 放进 ANE 目标块**；如果某算子只能用 Metal 写，就把该段显式做成 GPU（或 CPU）子模型并记录跨界搬运。
2. **静态化**：每个块固定 shape，避免 `expectFrequentReshapes` 的 dynamic 路径。
3. **对齐**：最后一维 ≥64B 且 2 的幂；注意导出布局（BC1S/interleave）与 Swift NDArray descriptor 一致。
4. **FP16/int8/int16**：FP32 状态更新存在回退风险；必须用真实特化/Instrument 证据判断。
5. **分块边界**要尽量减少跨设备 hidden-state 搬运；如果每层都传 hidden states 到主机，ANE 利用率可能被同步/拷贝吞噬【未验证，需实测】。

## 6. Q5：Strata 机制中哪些只能作概念、哪些可能真正接入

Strata 当前克隆提交 `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`。旧报告使用的 `5e8a4cca...` 不在浅克隆中；以下行号对应当前克隆。Strata 的模型几何/容量细节见 [coreai-model.md](coreai-model.md) 第 2 节。

### 6.1 Strata 机制快照（源码事实）

- **Metal engine + Window**：`Window` 类在 `Strata/metal/src/engine/window.cpp:238`；`Window::init` 检查 `Qwen3.8-Flash-Next` 几何，不匹配直接返回 `"metal window: the geometry differs from Qwen3.8-Flash-Next's"`（`window.cpp:693-706`）。
- **dense 常驻 + expert streaming**：dense 权重读入一个常驻 shared buffer；routed experts 放在 slot arena，用 `F_NOCACHE pread` 直接从 GGUF 读，无 staging copy、无 page cache（`Strata/metal/src/engine/stream.h:1-16`）。
- **LRU + prefetch**：每个 size class 一个 LRU；命中的 expert pin 住，缺失的读入 victim；下一层 router 预测的 expert 在 I/O 线程预读（`stream.h:7-13`、`:120-122`；`stream.cpp:64`、`:652-716`）。
- **主机/GPU 按层握手**：decode window 是一条 command buffer 的 48 段；每层 router 后 GPU 发 shared event 等主机补 expert，再继续（`stream.h:9-13`）。
- **mmap**：shard 1 用 mmap 打开（`window.cpp:5`；`Strata/metal/src/gguf_lite.cpp:67`）。
- **循环状态 checkpoint**：`checkpoint_save`/`checkpoint_restore` 复制 GDN state、history、PLE history、tail/dead ring 等（`window.cpp:2246-2317`）；`commit` 把保留前缀折进 GDN 状态并重写 KV/indexer（`window.cpp:2319-2324`）。
- **无 Core AI/ANE 引用**：对 `metal/src` 的 `CoreAI/coreai/ANE/neuralEngine` 检索无命中【本机只读检查】。Strata 的 macOS 路径是 Metal，不是 Core AI。

### 6.2 映射矩阵

| Strata 机制 | 能否用于 Core AI/ANE | 判断 | 需要的改造/证据 |
| --- | --- | --- | --- |
| Metal kernels（`metal/kernels/*.metal`，`gguf`/MoE 专用） | 否 | **仅概念参考** | Core AI 没有 ANE kernel API；Metal kernel 只能 GPU。且 Strata kernel 绑定其 GGUF/量化布局 |
| expert slot arena + LRU + `F_NOCACHE` pread | 否，代码不能直接接 | **仅概念参考** | Core AI 无权重 paging API；Bonsai2 dense 没有 routed experts；若做稠密块，需自己设计 block 驻留与 I/O，收益模型不同 |
| dense 常驻 + 热 expert 常驻 | 部分概念 | **仅概念参考** | 可用于“常驻块 + 冷块换入”的预算设计；但 Core AI 一个 `AIModel` 没有“部分常驻”语义 |
| 按层 GPU/主机握手（shared event） | 否 | **仅概念参考** | 静态 ANE 图没有逐层回调；`ComputeStream` 只提供编码/完成，不提供层边界回传 |
| Window 几何检查 / Qwen3.8-Flash-Next 专用 | 否 | **不可行** | 换模型需重写 kernel、tensor mapping、执行图；删检查不等于适配 |
| mmap GGUF / NoCopy MTLBuffer | 部分 | **可借鉴，非直接复用** | Core AI 读 `.aimodel`，不是 GGUF；但 PLE 已用 mmap sidecar（`PerLayerEmbeddings.swift:6-70`），可作为“辅助张量按需读”的先例 |
| GDN/conv/recurrent 状态 checkpoint | 部分 | **概念可接入，代码不可** | Core AI 动态引擎有 `StateKind.fixed`/`slidingCache` 分类（`StateHandlerFactory.swift:11-24`），但静态引擎没有通用 recurrent reset/rewind；需要自建状态序列化（NDArray raw bytes） |
| 外部 block scheduler：hidden states + 每块状态 | 是，需新增 | **可能真正接入（原型级）** | 用 `AIModel` 每块/每函数 + `InferenceFunction.run` + `NDArray` 状态；需新导出器、runner、卸载/预读验证 |
| LRU/引用计数管理已加载块 | 是，主机侧 | **可能真正接入（主机侧）** | Core AI 无 unload；自建 block pool + 丢引用；需 RSS 证据 |
| prefetch 下一块 + 计算重叠 | 是，主机侧 | **可能真正接入（主机侧）** | 提前 `AIModel(contentsOf:)`/`loadFunction`；但特化会占 CPU/ANE 编译器，需限流 |
| conversation checkpoint | 部分 | **概念可借鉴** | Core AI 无 checkpoint API；可用 NDArray raw view 自行序列化每块状态，但无现成 runner |

### 6.3 哪些“可能真正接入”以及前置条件

**可能接入的最小闭环**（不是 Strata 代码，而是其设计思想）：

1. **导出**：把模型切成 N 个静态块，每块一个 entrypoint（或每块一个 `.aimodel`）：
   - 输入：`hidden_in`、该块的 states、位置/mask（若需要）；
   - 输出：`hidden_out`、更新后的 states；
   - 固定 shape、FP16/int8、最后一维对齐。
   一个 `AIProgram` 可以包含多个 entrypoint（`converter.py:224-282`、`:1056-1129`），因此“一个资产多块函数”在导出侧可行；但 `AIModel.loadFunction` 的权重物化/释放语义需要实测。
2. **主机 runner**：
   - 读 `metadata.json` 的 `assets`/`auxiliary_assets`（`ModelBundle.swift:31-82`），自行加载每块；
   - 用 `functionDescriptor` 分配 hidden/state NDArray；
   - 依次 `run`；用 `NDArray` raw view 保存/恢复状态（参考 `checkpoint` 思路）；
   - 维护 block pool 的 `loaded/borrow/unload` 状态（参考 `ModelResources.swift:13-122`）。
3. **验证门槛**：
   - 输出与单图参考一致（逐块误差标准先定）；
   - 异步执行期间状态数组不被释放/COW；
   - 丢引用后 physical footprint/RSS 真降；
   - 每块 ANE 落点有 `ComputePlan`/Instruments 证据；
   - 预读与计算重叠不造成 ANE 编译堆积。

**不能接入/不应承诺**：

- 直接链接 Strata 的 C++/Metal 引擎到 Core AI 进程；
- 用 `SpecializationOptions` 强制 ANE-only；
- 用自定义 Metal kernel 实现“ANE 算子”；
- 在现有 `StaticShapeEngine` 上直接喂 hidden states（会被 coverage check 拒绝，或只能走 token 入口）；
- 把“Bonsai2 在 MLX/llama.cpp 能跑”当作 Core AI/ANE 证据。

## 7. 未验证项与建议的最小实验

【未验证】以下都没有本机证据，本文不据此下结论：

1. 任何 hidden-state 分块模型导出、加载、运行；只有 `transformer_input` 的现有 token 路径作为接口先例。
2. 丢引用/`ModelResources.unloadResources()` 后 RSS/wired/footprint 是否下降。
3. 同一 `.aimodel` 内多个 block function 的权重是否共享、`loadFunction` 是否重复物化、释放一个函数是否影响其他函数。
4. 多资产并发特化对 ANE 编译器/CPU 的影响。
5. 静态引擎在额外 conv/recurrent 状态下的 prefix reuse/rewind 正确性（代码未覆盖）。
6. 任何 Strata 代码在 Core AI 下的运行；Strata 当前克隆只在只读层面检查。
7. `ComputePlan` 对本机块的 ANE 落点结论（需要导出 debug info 并实际特化）。

建议下一步（按资源与用户授权，不自动执行）：

- **E1（最小接口）**：两层 toy 块，hidden_in/out + 一个 KV state；与整图输出对照。只需小模型/合成张量，不下载大权重。
- **E2（生命周期）**：同一块加载→run→丢引用→再加载；记录 footprint/RSS、特化缓存命中、耗时。
- **E3（设备落点）**：对 E1 的块导出 debug info，跑 `ComputePlan`；必要时用 Instruments 复核。
- **E4（状态）**：给一个块加固定 recurrent state，验证 reset/checkpoint/restore 与多轮一致性；若静态引擎覆盖不了，确认必须自写 runner。
- **E5（Strata 概念）**：用合成 block 文件模拟 LRU/prefetch，只验证主机调度与 I/O 重叠，不接 Strata kernel。

## 8. 关键文件索引

| 主题 | 文件 |
| --- | --- |
| 公开运行时接口 | `…/CoreAIRuntime.framework/.../arm64e-apple-macos.swiftinterface`；`…/CoreAIDelegates.framework/.../arm64e-apple-macos.swiftinterface` |
| 结构探测/ANE 偏好 | `coreai-models/swift/Sources/CoreAIShared/Runtime/ModelStructure.swift` |
| 引擎工厂/变体 | `coreai-models/swift/Sources/CoreAILanguageModels/InferenceEngines/EngineFactory.swift` |
| 静态引擎 | `coreai-models/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAIStaticShapeEngine.swift` |
| 静态状态/KV bucket | `coreai-models/swift/Sources/CoreAILanguageModels/Handlers/StateHandler+Static.swift` |
| 静态输入准备 | `coreai-models/swift/Sources/CoreAILanguageModels/Handlers/InputHandler+StaticBucket.swift` |
| 动态状态/growing KV | `coreai-models/swift/Sources/CoreAILanguageModels/Handlers/StateHandler+NDArray.swift`、`StateHandlerFactory.swift` |
| 引擎协议/生命周期 | `coreai-models/swift/Sources/CoreAILanguageModels/InferenceEngines/InferenceEngine.swift` |
| 整引擎卸载 | `coreai-models/swift/Sources/CoreAILanguageModels/LanguageModel/ModelResources.swift` |
| bundle/tokenizer | `coreai-models/swift/Sources/CoreAILanguageModels/Bundle/LanguageModelBundle.swift`、`LanguageConfig.swift`、`coreai-models/swift/Sources/CoreAIShared/Bundle/ModelBundle.swift` |
| server 生命周期 | `coreai-models/swift/Sources/Tools/llm-server/ServerState.swift`、`LLMServerMain.swift`、`ChatHandler.swift` |
| 静态导出梯子 | `coreai-models/python/src/coreai_models/models/base.py`、`export/ios.py` |
| 转换/多 entrypoint | `coreai-torch/coreai_torch/converter.py` |
| 自定义 Metal kernel | `coreai-torch/coreai_torch/_torch_metal_kernel.py` |
| 计算落点检查 | `coreai-torch/coreai_torch/debugging/compute_plan.py` |
| ANE 作者规则 | `coreai-models/skills/skills/model-authoring/references/neural_engine_rules.md` |
| Strata streaming | `Strata/metal/src/engine/stream.h`、`stream.cpp` |
| Strata Window/状态 | `Strata/metal/src/engine/window.cpp` |
| 项目基线 | `PROJECT_HANDOFF.md`、`CoreAI-ANE-Feasibility.md`、`docs/VALIDATION.md` |

## 9. 交付边界

本次完成：只读源码/SDK/文档核对；读取本机 Strata 克隆（`504b1433...`）；写入本文。  
未执行：模型加载/推理/导出/编译、Instruments、`ComputePlan`、Strata 构建或运行、下载、服务启停。  
因此：**“运行时 API 可以表达 hidden-state 分块”是源码事实；“在本机 ANE 上跑通分块 + 卸载后内存下降”仍未验证。**
