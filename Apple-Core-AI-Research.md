# Apple Core AI 技术与官方开源项目研究

> **2026-11-04 交接说明：**本文保留 2026-10-28 的官方文档和固定源码研究快照。随后已完成 Qwen3-0.6B 下载、离线安装、静态图导出、Swift 构建及本地对话；用户通过 asitop 确认 ANE 参与。当前默认配置是 256 tokens 上下文、FP16 计算（embedding 保留默认 INT8），尚未证明全 ANE。本文“没有安装／运行”等表述仅描述原研究阶段。当前状态、复现和迁移方法见 [完整项目交接](PROJECT_HANDOFF.md)。

核查日期：2026 年 10 月 28 日。

**Core AI 确实是 Apple 在 WWDC26 推出的新端侧 AI 框架和配套工具链。** 它与 Core ML 同属“把模型部署到 Apple 设备中运行”的技术，但采用新的模型格式、Swift API 和 Python 工具链，重点面向现代神经网络及生成式 AI。它本身不是某一个大语言模型。[官方入口](https://developer.apple.com/core-ai/)、[Core AI 文档](https://developer.apple.com/documentation/coreai/)、[WWDC26 Meet Core AI](https://developer.apple.com/videos/play/wwdc2026/324/)

本次范围为官方文档、WWDC26 讲解，以及三个 Apple 仓库的 README、关键实现、依赖与版本信息。以下为静态研究；没有安装依赖、下载模型权重、运行转换、编译应用或测量真机性能。

**与 Core ML 的关系**

| 维度 | Core ML | Core AI |
| --- | --- | --- |
| 当前定位 | 保留既有模型部署能力；官方仍推荐传统机器学习、决策树和表格类任务使用 | Apple 推荐新的神经网络、现代模型架构及生成式 AI 部署使用 |
| 资产与 API | Core ML 模型资产与 MLModel 等接口 | .aimodel；可提前编译为 .aimodelc；AIModel、InferenceFunction、NDArray 等接口 |
| Python 配套 | coremltools：转换、优化和验证 Core ML 模型 | coreai-torch：转换和扩展；coreai-opt：压缩优化；coreai-models：模型配方与集成 |
| 加速硬件 | CPU、GPU、Neural Engine | CPU、GPU、Neural Engine；具体落点取决于模型、算子及设备 |
| 既有应用 | Apple 明确仍支持，不要求立即停止使用 | 可根据目标系统版本与功能需要逐步引入 |

定位依据：[Core ML 文档](https://developer.apple.com/documentation/coreml/)、[Core AI 文档](https://developer.apple.com/documentation/coreai/)。迁移依据：[WWDC26 官方迁移问答，46:58 起](https://developer.apple.com/videos/play/wwdc2026/8016/?time=2818)、[官方选型问答，4:13 起](https://developer.apple.com/videos/play/wwdc2026/8121/?time=253)。旧工具依据：[coremltools README](https://github.com/apple/coremltools/blob/main/README.md)。

不能将区别概括成“Core ML 不支持生成式 AI 或状态缓存”：Apple 在 WWDC24 就已介绍 Core ML 的生成式模型管线、MLTensor 和 stateful model 支持。Core AI 的重点是新的接口和工具链设计，以及 Apple 对新模型部署的投入方向。[WWDC24 Core ML](https://developer.apple.com/videos/play/wwdc2024/10161/)

现有 Core ML 项目不必为了名称变化立即重写。需要兼容旧系统时，可以保留 Core ML 路径；采用 Core AI 时，应验证重新导出、模型输出与应用调用链。当前查到的主线从 PyTorch 导出，不能假定已有 .mlmodel 或 .mlpackage 可直接交给 AIModel 加载。[官方迁移问答](https://developer.apple.com/videos/play/wwdc2026/8016/?time=2818)、[AIModel 加载接口](https://developer.apple.com/documentation/coreai/aimodel/init(contentsof:options:))

**最直接相关的三个官方开源项目**

| 仓库 | 负责什么 | 最值得阅读的内容 |
| --- | --- | --- |
| [apple/coreai-torch](https://github.com/apple/coreai-torch) | 把 PyTorch 模型转换为 Core AI 表示；提供复合运算和自定义 Metal 扩展 | TorchConverter、算子 lowering、quickstart、debugging/compute_plan.py |
| [apple/coreai-optimization](https://github.com/apple/coreai-optimization) | 量化、码本压缩 palettization、剪枝；训练后优化与部分训练感知流程 | Quantizer、KMeansPalettizer、MagnitudePruner、finalize 后端实现 |
| [apple/coreai-models](https://github.com/apple/coreai-models) | 常见模型的导出配方、可复用 Python 模块、Swift 推理封装和 agent skills | 模型注册表、export/pipeline.py、Swift CoreAILanguageModel、各模型 README |

它们均由 Apple 官方账户维护，且由 [Apple Core AI 入口](https://developer.apple.com/core-ai/)直接链接。

**模型从 Python 到应用的流程**

```text
PyTorch 模型与权重
    ↓ 可选：coreai-opt 量化、码本压缩或剪枝
torch.export + coreai-torch 转换
    ↓
.aimodel 资产，以及模型需要的 tokenizer / metadata 等资源
    ↓ 可选：coreai-build 提前编译为 .aimodelc
Core AI 设备特化、缓存与函数加载
    ↓
Swift 应用内推理
```

这个顺序依据优化库的集成指南：先对 PyTorch 模型 prepare / 校准或训练 / finalize，再交给 coreai-torch。源码中的 finalize 还保留 Core ML 后端，但并非所有压缩配置都可导出到 Core ML。[集成指南](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/docs/src/introduction/integration_coreai.md)、[Quantizer.finalize](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/quantization/quantizer.py#L465)

**coreai-torch 的源码发现**

TorchConverter 的输入包括 torch.export.ExportedProgram，转换实现把 PyTorch FX/ATen 图映射到 Core AI IR，返回 AIProgram，再保存为 .aimodel。该库直接依赖独立的 coreai-core 包及其 authoring/compiler 接口；它是转换与扩展层，并非完整系统运行时源码。[转换实现](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/coreai_torch/converter.py#L1056)、[依赖声明](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/pyproject.toml#L14)

自定义 Metal 路径实际生成 coreai.metal4_kernel，属于 GPU 扩展；不能把它理解成允许任意编写 ANE 内核。相关 authoring API 在教程中标为 experimental。[实现](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/coreai_torch/converter.py#L1214)、[Metal 教程](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/docs/guides/custom-metal-kernels.ipynb)

可转换的图也未必能在每个硬件后端运行。当前测试配置明确将 cond / while_loop 控制流用例从 CPU、GPU、ANE runtime 测试中跳过，默认测试使用 bundled interpreter。这是源码声明的支持边界，本次未作实机复现。[测试后端选择及跳过规则](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/tests/conftest.py#L37)

**coreai-optimization 的源码发现**

Quantizer 提供训练后量化 PTQ、量化感知训练 QAT，以及 graph/eager 两种路径。finalize 根据后端生成不同表示：CoreAI 使用对应的 PyTorch custom ops；CoreML 使用压缩元数据。源码明确列出 CoreAI、CoreML、Torch 三个后端。[Quantizer](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/quantization/quantizer.py#L48)、[后端定义](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/common.py)

KMeansPalettizer 用码本和索引表示权重；MagnitudePruner 提供稀疏化及微调流程。压缩通常需要评估精度与设备收益，不能把模型文件缩小直接等同于推理同比加速。官方剪枝说明也明确，未经微调的剪枝常会损失精度。[码本压缩](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/docs/src/palettization/overview.md)、[剪枝说明](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/docs/src/pruning/overview.md)

该库保留 Core ML 兼容路径，但 FP4/FP8 等配置不能无条件沿用到 Core ML；具体支持还受后端及系统版本约束。[Core AI 与 Core ML 导出差异](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/docs/src/introduction/integration_coreai.md)

**coreai-models 的源码发现**

这是接近应用开发的一层。实际注册表和配方涵盖 Qwen3 等语言模型、视觉模型及扩散模型；目录还包含 Whisper、Parakeet 等音频模型。例子是受支持配方，并不代表任意 Hugging Face 模型都能转换，也不代表所有模型都适合 iPhone 内存。[实际注册表](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/model_registry.py)、[模型目录说明](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/README.md)、[Parakeet 配方](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/parakeet/export.py)

源码中的流程确实会获取源模型权重、导出 .aimodel，并打包 tokenizer 与 metadata。仓库交付重点是配方和代码；本次查看的 1.0.0 release 没有附模型二进制资产。[源权重下载](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/_hf.py#L15)、[资产导出](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/pipeline.py#L550)、[资源打包](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/bundle.py#L21)、[1.0.0 release](https://github.com/apple/coreai-models/releases/tag/1.0.0)

Swift 的 CoreAILanguageModel 确实实现 Foundation Models 的 LanguageModel 协议，可以把开发者提供的模型接入 LanguageModelSession。因此，2026 年不能再将 Foundation Models 简单描述成“只能使用系统自带的 Apple 模型”。[公开类型实现](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/LanguageModel/CoreAILanguageModel.swift#L32)、[Apple 集成教程](https://developer.apple.com/documentation/foundationmodels/running-a-core-ai-model-in-a-foundation-models-session)

端侧推理也需要准备完整资源。例如 LanguageModelBundle 优先使用本地 tokenizer；缺失时有通过 Hugging Face 获取的后备路径。要实现首次启动也离线，应连同 tokenizer 等资源一起打包。[Tokenizer 加载实现](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Bundle/LanguageModelBundle.swift#L85)

**系统条件与开源边界**

- 官方模型仓库的应用集成基线为 macOS/iOS 27.0+、Xcode 27.0+。当前 main 的部分 FP4/FP8 配方注明需要 macOS 27.2+，不能把每项新功能都归入 27.0 基线。[README](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/README.md)、[模型条件说明](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/README.md)
- AOT 提前编译另有限制：官方限定支持 Apple Intelligence 的设备，且不支持 tvOS/watchOS 的 AOT。这个条件不能直接扩大成整个 Core AI 框架的最低硬件要求。提前编译后仍需部分设备特化，并非完全消除首次加载工作。[AOT 文档](https://developer.apple.com/documentation/coreai/compiling-core-ai-models-ahead-of-time)
- 三个仓库代码均为 BSD-3-Clause。公开这些工具代码不能证明系统框架、底层编译器和所有运行时实现已经完整开源。[torch LICENSE](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/LICENSE)、[optimization LICENSE](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/LICENSE)、[models LICENSE](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/LICENSE)
- 模型权重许可与仓库代码许可分开。导出元数据保留了不同源模型的许可信息，不能把所有模型权重都视为 BSD 授权。[模型元数据](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/metadata.py)
- coreai-core 是独立发布的 Python 依赖；本次核实的 1.0.0b3 为预发布包，提供 Python 3.11–3.14 的 macOS ARM64 和 Linux x86_64 wheels。wheel 的 macOS 26 安装标签不等于系统 Core AI runtime 可在 macOS 26 使用。[该版本 PyPI 页面](https://pypi.org/project/coreai-core/1.0.0b3/)

**与 MLX 的区别及阅读顺序**

MLX 同样来自 Apple，但定位是机器学习数组计算与研究框架，包含自动微分、动态图及训练相关能力，其 README 列出的执行设备为 CPU/GPU。Core AI 侧重将准备好的模型部署到 Apple 应用，并提供 CPU/GPU/ANE 的系统推理路径。两者有交集，不能简单互相替代。[MLX README](https://github.com/ml-explore/mlx/blob/main/README.md)、[Apple 选型问答](https://developer.apple.com/videos/play/wwdc2026/8121/?time=253)

如果目标是先理解应用如何接入，建议从 coreai-models 的一个小模型配方及 Swift 调用开始，再追踪 coreai-torch 的转换实现，最后研究 coreai-optimization 的压缩策略。若已有 Core ML 应用，先选择一个真实模型做对照验证，记录输出差异、首次加载时间、稳定推理延迟、内存与实际计算设备，再决定迁移范围。这里是基于上述架构的工程建议，不是已完成的性能实验。

仓库还随附 working-with-coreai、model-authoring、model-compression-exploration 等 agent skills，可作为后续研究入口；本次未安装这些扩展。[Skills 说明](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/README.md#agent-skills)

**本次源码快照**

| 仓库 | 核查的 main 提交 | 版本信息 |
| --- | --- | --- |
| coreai-torch | 7a18c005deb3e791ac35f201a3d955b77034e947 | 源码 0.4.3；v0.4.3 release |
| coreai-optimization | b2f2009ee48449cfa5bbe9e6143609077d03015b | main 为 0.3.1.dev0；源码声明最近发布 0.3.0 |
| coreai-models | 7fd2063f3ceeba2df21f22eb844e920673aaa1fa | 有 1.0.0 正式 release；本次源码分析基于 main |

版本依据：[torch release](https://github.com/apple/coreai-torch/releases/tag/v0.4.3)、[optimization 版本文件](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/_about.py)、[models release](https://github.com/apple/coreai-models/releases/tag/1.0.0)。main 可能领先 release，仓库版本、Python 包版本和系统框架版本也不等同。

