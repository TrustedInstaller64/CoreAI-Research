# Core AI：以 ANE 为主要计算设备的 LLM 可行性

> **2026-11-04 交接说明：**本报告保留 2026-10-30 的研究与验证方案。后续已完成完整 Qwen3-0.6B 的静态导出、构建和对话，用户自行用 asitop 确认 ANE 参与。当前成功配置为 256 tokens／10 个函数、FP16 计算及默认 INT8 embedding；不是下文早期的 2048 上下文／混合压缩示例。用户已取消本轮跑分与 Instruments，以下测量计划不再是自动执行事项。未取得算子级 trace，不能声称全 ANE 或无 GPU 回退。当前部署、两次编译经过和迁移说明见 [完整项目交接](PROJECT_HANDOFF.md)。Xcode 已从当时的 27.1 变为 27.2，系统仍为 macOS 27.0.1。

核查日期：2026-10-30。目标为：必须通过 Core AI 实际使用 ANE；尽量让模型张量计算在 ANE 上执行，保留 CPU/GPU 供开发和日常使用。允许必要的 CPU 调度与少量回退。本文补充并调整此前以模型容量为重点的 [Bonsai2 可行性报告](CoreAI-LLM-Bonsai2-Feasibility.md)。

## 结论

**推荐先建立官方 Qwen3 静态图 → Core AI → ANE 的实测基线，再决定是否将 Bonsai2 移植到这条路径。** 苹果提供了针对 ANE 的 LLM 作者实现和 Swift 运行路径，但本次尚未执行模型，不能保证某个模型在 M1 上全部落到 ANE。

当前公开 API 只能表达 ANE 偏好，没有 ANE-only 或 CPU+ANE/no-GPU 开关。“必须使用 ANE”应作为模型、导出配置、系统版本和硬件组合的验收条件。单纯设置 preference、显示 NeuralEngine 标签或发现设备有 ANE 均不够。

| 目标 | 当前判断 |
| --- | --- |
| Core AI 调度兼容模型到 ANE | 官方支持；本机 API 能枚举到 ANE，但本次未运行模型 |
| 主体张量计算在 ANE，CPU 做分词、采样、调度 | 有官方实现可作为起点，需实测计算位置和占用 |
| 通过一个选项强制任意模型全部落到 ANE | 当前检查的公共 API 不支持 |
| 通过 Core AI 明确禁止模型使用 GPU | 当前检查的公共 API 不支持；只能通过图优化和实测评估是否有 GPU 回退 |
| 现有 Bonsai2 直接切换到全 ANE | 缺少现成实现，需处理架构、精度、压缩和状态问题 |
| ANE 推理对开发任务完全无影响 | 不能据此保证；统一内存、带宽、功耗及散热仍会影响并行工作 |

## 1. 设备偏好与实际执行不同

[官方 preferredComputeUnitKind 文档](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind)说明，特化过程尽量使用指定计算单元；不兼容的算子或经过融合、变换的算子组合仍可回退。单个算子看起来兼容，不代表组合后的执行图兼容。

本机 Xcode 27.1 SDK 的 SpecializationOptions 公开接口只有 default、cpuOnly、init(preferredComputeUnitKind:) 等入口；allowedComputeUnitKinds 是只读属性，不能赋值为只包含 neuralEngine 的集合。参见 `SDK:90 (/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/SubFrameworks/CoreAIDelegates.framework/Versions/A/Modules/CoreAIDelegates.swiftmodule/arm64e-apple-macos.swiftinterface:90)`、[官方 allowedComputeUnitKinds 文档](https://developer.apple.com/documentation/coreai/specializationoptions/allowedcomputeunitkinds)。

2026-10-30 在当前 macOS 27.0.1 / Xcode 27.1 实际运行 [探针](research-evidence/ane-options-probe.swift)，得到：

    available=["cpu", "gpu", "neuralEngine"]
    ANE-preferred.allowed=["cpu", "gpu", "neuralEngine"]
    ANE-preferred.preferred=Optional(CoreAIDelegates.ComputeUnitKind.neuralEngine)
    cpuOnly.allowed=["cpu"]

[原始输出](research-evidence/ane-options-probe-output.txt)。这只证明选项的语义和设备枚举，**没有证明任何模型已经在 ANE 上执行**。[Apple 工程师回复](https://developer.apple.com/forums/thread/831967)也说明 preference 不会排除其他计算单元；回复中的 seed 1 分析工具限制不能直接当作当前全部版本的限制。

Core ML 的 cpuAndNeuralEngine 可以明确排除 GPU，但它是另一个框架的接口，不能移植成 Core AI 的配置，也不能保证所有计算都在 ANE。用户要求 Core AI，因此本文保留 Core AI 为主线。[Core ML 官方说明](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine)

## 2. 应从哪个官方实现开始

coreai-models 有两条不同的运行路线：[ModelStructure.swift:85](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAIShared/Runtime/ModelStructure.swift#L85) 中，chunkedStatic 默认偏好 ANE；dynamic 默认偏好 GPU，并开启 expectFrequentReshapes。只改这里的偏好，不能自动完成图的适配。

Qwen3 同时登记了 macOS 动态实现和 iOS 静态实现，而 Qwen3.5/3.8 所用的 qwen3_5 登记项只有 macOS 实现。[registry.py:190](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/registry.py#L190)

这里的 iOS 变体是项目对 ANE 优化路径的命名。检查的导出代码设置静态形状与缓冲区布局，随后统一保存 .aimodel，未发现 iOS-only 平台锁；Swift 包和 Mac runner 有按模型结构选择 staticShape 的加载路径。因此它值得在 Mac 上试验，不应因名称含 iOS 就排除。但系统编译器仍需针对 M1 成功特化，源码路径不能代替实测。[ios.py:119](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/ios.py#L119)、[pipeline.py:535](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/pipeline.py#L535)、[EngineFactory.swift:294](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/EngineFactory.swift#L294)

建议候选顺序：Qwen3-0.6B 验证端到端路径；成功后比较 1.7B、4B；8B 再根据内存和实际开发干扰决定。0.6B 是验证工具，不代表足以满足最终的代码能力。官方列有这些型号及静态变体压缩配方，但没有由此给出本机 ANE 性能承诺。[Qwen3 模型说明](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/qwen3/README.md#L5)

导出入口示例，供后续实测使用；本次未执行，运行会涉及依赖和模型权重：

    cd /Users/TrustedInstaller/Documents/CoreAI/coreai-models
    uv run coreai.llm.export qwen3-0.6b --platform iOS --max-context-length 2048 --output-dir /Users/TrustedInstaller/Documents/CoreAI/exports

短名 qwen3-0.6b 的 iOS preset 使用项目登记的混合压缩配方。[models/README.md:112](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/README.md#L112)。之后将实际生成的 bundle 交给 llm-runner；它按静态图结构选择引擎。此命令不是 GPU 禁用开关。

## 3. 全 ANE 应限定为模型张量计算

官方 ANE 作者规则推荐静态形状、适当的张量布局、FP16 浮点计算及原生支持的压缩表示；不支持的运算会导致分图和跨计算单元传递。规则是模型作者指导，具体图的设备落点仍由编译器决定。[ANE 规则:5](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/skills/skills/model-authoring/references/neural_engine_rules.md#L5)、[压缩规则:243](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/skills/skills/model-authoring/references/neural_engine_rules.md#L243)

即使 transformer 主体全部在 ANE，现有 Swift 静态引擎仍有 CPU 工作：

- 输入 token、位置和 causal mask 准备。[InputHandler+StaticBucket.swift:159](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Handlers/InputHandler+StaticBucket.swift#L159)
- 提取 logits、采样、输出文字以及调用调度；代码明确标注 cpu-fallback sampler。[CoreAIStaticShapeEngine.swift:623](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAIStaticShapeEngine.swift#L623)
- context bucket 扩容时分配、清零并复制已生成的 KV 前缀；同 bucket 正常执行不等于每 token 复制整个 KV。[StateHandler+Static.swift:217](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Handlers/StateHandler+Static.swift#L217)

因此合理目标是模型重计算留在 ANE，CPU 占用足够低且不长期占满核心，GPU 没有明显的模型计算负载。不能承诺应用 CPU 使用率为零，也不能在测量前把这些 CPU 工作统称为可以忽略。

## 4. Bonsai2 的具体难点

Bonsai2 27B 不是仅把普通 Qwen 权重变小：已取得的官方配置包含 prism_hadamard_qwen35、64 层混合结构、Hadamard 及 ternary 权重表示。架构和文件格式的完整依据见 [此前报告](CoreAI-LLM-Bonsai2-Feasibility.md) 与 [配置快照](research-evidence/bonsai2-27b-config.json)。

| 难点 | 已核实的依据 | 对 ANE 方案的影响 |
| --- | --- | --- |
| 无现成静态混合 decoder | qwen3_5 只有 macOS 实现；官方表列 macOS 27.2+、iOS No | 需要单独增加静态图和运行契约，不能只选 iOS 参数 |
| GatedDeltaNet 数值与循环 | GatedDeltaUpdate 源码显式转 FP32，执行 while_loop | 全 ANE 需要验证该组合的实际落点；改 FP16 还需证明长序列状态不失真 |
| 特殊压缩与 Hadamard | 当前 Bonsai checkpoint 不是普通 Qwen FP16/INT4 参数布局 | 需要保留相同数学意义的导入、旋转及压缩表示；2-bit 支持不等于格式直接兼容 |
| 循环状态生命周期 | 静态引擎现有 rewind 判断面向 KV/滑动窗口 | 需补齐 recurrent state 的重置、复用和回滚，避免多轮对话或前缀复用出错 |

证据：[Qwen3.5 版本表:20](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/qwen3_5/README.md#L20)、[GatedDeltaNet 调用:242](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/macos/qwen3_5.py#L242)、[GatedDeltaUpdate FP32:42](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/coreai_torch/composite_ops/_gated_delta_update.py#L42)、[循环:98](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/coreai_torch/composite_ops/_gated_delta_update.py#L98)、[状态 rewind:317](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Handlers/StateHandler+Static.swift#L317)。

这些是适配风险的直接依据，**不是证明所有未来编译器都无法将 GatedDeltaNet 放上 ANE**。Composite op 可能被融合或特殊实现，必须检查编译后实际执行。也不能无验证地删除 FP32 转换；源实现明确将其用于 delta 更新。

可研究的折中是让大矩阵投影/MLP 在 ANE，难以迁移的状态更新由 CPU 处理；但这需要自行分块和组织调用，不能保证剩余 CPU 工作很轻。若自动回退到 GPU 并产生持续负载，就没有达到释放 GPU 的目标。CPU-only 子模型可以明确放 CPU，但不解决其他子模型的 ANE 强制保证。

## 5. 暂缓 AirLLM/Strata 与 SSD 分层

此前建议 Bonsai2 官方 MLX/llama.cpp 路径作为正确性和内存基线。加入“必须 Core AI + ANE”约束后，它们只能作参考运行时，不再是最终部署方案。

Strata 的 Metal 实现及 AirLLM 的 Mac MLX 路径不能提供 Core AI/ANE 后端。SSD 换入解决的是容量问题，不解决算子驻留，并可能额外占用 CPU、内存带宽和存储 I/O。对于开发机，让 27B 勉强运行与让开发不受明显干扰是不同的验收目标。[兼容性依据](CoreAI-LLM-Bonsai2-Feasibility.md)

ANE 使用的模型权重与状态也需要系统内存；Apple silicon 的统一内存不是独立增加一块 ANE 显存。[Apple M1 架构说明](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/)。苹果仓库建议 Mac 为系统和其他程序留下至少 6 GB RAM；这是一般建议，不是为 Xcode、IDE 和浏览器并行工作给出的充分保证。[guidance.md:38](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/skills/skills/working-with-coreai/references/guidance.md#L38)

## 6. 必须留下什么实测证据

[Apple Instruments 指南](https://developer.apple.com/documentation/coreai/analyzing-model-runtime-performance-with-instruments)提供 Core AI、Neural Engine、GPU、Time Profiler 联合轨道。本机已成功列出 Core AI 模板。建议保存以下证据：

1. 区分首次特化/加载、prefill 和稳定 decode。冷启动 CPU 峰值单独报告。
2. 将模型函数的推理事件与 ANE 轨道对齐；prefill 与持续生成阶段分别确认确实使用 ANE。只在启动时出现 ANE 活动不算通过。
3. 检查应用相关的 GPU 计算及 CPU 调用栈，区分模型计算、分词、采样、准备和系统其他进程。不能用系统 GPU 百分比低来代替 ANE 证据。
4. 测短/长 prompt、不同 context bucket、多轮对话；记录首 token 延迟、生成速度、CPU 时间、GPU 活动、峰值内存、压缩和 swap。
5. 对比无推理与有推理时同一开发任务的耗时及界面响应，评估实际资源竞争。用户主要目标是开发体验，不能只看模型 tokens/s。
6. 保存 .trace 和硬件、OS、模型、导出压缩配方及提交号。变更系统、导出或形状后重新核验。

轨道活动时长比不等于计算量或 FLOPs 占比；记录可观察到的 ANE 执行和回退，不虚构“99% ANE”之类的数字。即使某个实测组合未出现模型 GPU 计算，也不是 API 保证所有输入及后续系统版本绝不会回退。

## 7. 推荐实施顺序与停止条件

第一步用 Qwen3-0.6B 静态图、短上下文建立可重复的 ANE trace，并确认 CPU/GPU 开销。若连此路径的主体都未落到 ANE，先定位导出/编译/设备原因，不扩大模型。

第二步比较 1.7B/4B 的回答质量、开发并行性能及内存，再考虑 8B。当前检查机器是 M1 / 16 GiB；配置来自 10 月 28 日硬件查询，10 月 30 日重查 OS/Xcode 仍为 27.0.1/27.1。最终部署设备若不同，应重新测量。

第三步才做 Bonsai2 移植，先验证单个 Hadamard+压缩投影和单个 GatedDeltaNet block，比较参考输出及多步状态误差，确认 ANE 落点，再扩展完整模型。若关键状态计算必须持续占用 GPU，或 CPU 剩余计算明显干扰开发，保留已验证的小模型方案。

最后，在 ANE 计算路径正确且确有容量不足时，再评估 SSD 分层。对本需求，优先级是实际 ANE 执行、开发干扰、模型质量/容量，而不是先追求最大参数量。

## 已完成与未验证

已完成：官方文档核查、固定版本源码审查、公共 SDK 接口核查、本机设备选项探针、Instruments 模板枚举。没有修改三个上游仓库源码。

未完成：模型权重下载、模型导出/编译、真实 LLM 推理、ANE trace、Bonsai2 精度验证和并行开发性能测试。本文给出可实施的研究路径，不能作为“已让 Bonsai2 在 ANE 推理成功”的证据。

源码快照沿用：coreai-models 7fd2063f3ceeba2df21f22eb844e920673aaa1fa；coreai-torch 7a18c005deb3e791ac35f201a3d955b77034e947；coreai-optimization b2f2009ee48449cfa5bbe9e6143609077d03015b。本次未重新拉取分支，结论对应这些提交与本机 Xcode 27.1。
