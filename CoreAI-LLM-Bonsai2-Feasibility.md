# Core AI 本地 LLM 与 Bonsai2 部署可行性研究

> **2026-11-04 交接说明：**本文保留 10 月研究时的固定源码与模型元数据结论。Qwen3-0.6B 现已完成本地部署和用户对话，用户观察确认 ANE 参与；Bonsai2、Strata/AirLLM 的 Core AI 后端及 SSD 分层仍未实现，也未下载 Bonsai2 权重。下文“没有下载／安装／运行”属于原研究阶段，不是当前项目总体状态。MLX/llama.cpp 仅作参考后端，最终目标仍是 Core AI + ANE。当前部署与后续边界见 [完整项目交接](PROJECT_HANDOFF.md)。

核查日期：2026 年 10 月 28 日。Strata 明确指用户提供的 [Niko1221/Strata](https://github.com/Niko1221/Strata)。

2026-10-30 补充：用户明确要求 Core AI 实际使用 ANE，并优先降低 CPU/GPU 占用。此约束下的方案选择以 [ANE 专项报告](CoreAI-ANE-Feasibility.md) 为准；下文的 MLX/llama.cpp 建议仅保留为正确性与内存参考基线。

**结论：Core AI 具备本地 LLM 部署能力；Bonsai2 27B 接入 Core AI 以及 SSD 分层推理，目前都需要适配工程。不能通过 AirLLM 或 Strata 的配置将这几项能力直接组合起来。** 对本次检查的 M1、16 GiB 机器，Bonsai2 已发布的低比特运行路径值得先验证，未必需要先开发 SSD 分层加载。

这里的“增加模型参数量”应理解为提高设备能够承载的模型规模：压缩和卸载改变存储与驻留方式，并不增加已有模型本身的参数。

**已完成的本地检查**

三个 Apple 官方项目均已浅克隆到当前目录，检查结束时源码工作区干净：

| 项目 | 本地位置 | 固定提交 |
| --- | --- | --- |
| coreai-torch | `coreai-torch/` | 7a18c005deb3e791ac35f201a3d955b77034e947 |
| coreai-optimization | `coreai-optimization/` | b2f2009ee48449cfa5bbe9e6143609077d03015b |
| coreai-models | `coreai-models/` | 7fd2063f3ceeba2df21f22eb844e920673aaa1fa |

本机实测环境为 Apple M1、17,179,869,184 bytes 内存（16 GiB）、macOS 27.0.1、Xcode 27.1、Swift 6.4。Swift 导入 CoreAI 并读取 AIModel.deviceArchitectureName 成功，返回 h13g；可用计算单元查询返回 CPU、GPU、Neural Engine。这验证了框架基础调用，没有验证某个 LLM 或其 ANE 执行。

只读 Metal 查询返回建议最大工作集 12,713,115,648 bytes，约 11.84 GiB。它是 GPU 的建议值，不是整个应用可无条件使用的 RAM，也不是不可突破的固定硬上限。受限进程最初未枚举到 Metal 设备，解除该查询的沙箱限制后正常返回 Apple M1。[本机与克隆证据](research-evidence/environment-and-repositories.json)

本次没有下载模型权重、安装 Python 依赖、转换 Bonsai2、运行大模型或测量 tokens/s。模型大小来自官方文件元数据；KV 预算是依据配置计算。

**方案可行性分级**

| 路径 | 当前判断 | 依据与缺口 |
| --- | --- | --- |
| 官方已支持模型 → Core AI → Swift LLM | 有现成实现 | 模型仍须满足自己的系统版本、算子和资源条件 |
| Bonsai2 → 官方 MLX／匹配的 llama.cpp | 有官方运行路径，适合作为基线 | 本机峰值内存、上下文长度和速度尚需实测 |
| Bonsai2 → 当前 Strata Mac | 不能直接配置使用 | 模型架构、层数、维度和专家结构不匹配 |
| Bonsai2 → 当前 AirLLM Mac | 正常入口不支持 | macOS 路径限定 Llama/Mistral 风格 decoder，权重链路也不匹配 |
| Bonsai2 → Core AI | 有值得研究的基础，但尚无现成配方 | 需要架构注册、Hadamard、低比特权重与状态适配；相关官方 Qwen 路径要求 macOS 27.2+ |
| Core AI + SSD 逐层推理 | 可设计原型，尚非已验证能力 | 需要自建分块导出与调度器，验证加载、释放、内存峰值及 SSD 开销 |

下文分别给出源码依据，不能将“可设计”理解为已运行成功。

**Core AI 已有能力及其与 SSD 分层的区别**

标准 Swift LLM 工厂明确构造 single-asset LLM，加载 main 以及可选的 prefill 推理函数。ModelResources 持有整个 inference engine，unload 将整个 engine 释放；生成过程中请求卸载，会等借用结束。它没有在这些路径中实现 transformer 层级的 SSD 预读和淘汰。[EngineFactory.swift:125](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/EngineFactory.swift#L125)、[函数加载:238](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAISequentialEngine.swift#L238)、[生命周期:77](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/LanguageModel/ModelResources.swift#L77)

官方 API 也区分了两种资源：AIModel 本身较轻，权重和中间缓冲属于加载出来的 InferenceFunction。不能把“创建 AIModel 很轻”推导成“大模型推理时不用驻留权重”。在本次检查的 Xcode 27.1 公共接口和官方 LLM runner 中，没有发现可以直接开启 AirLLM/Strata 式权重分页的配置。[AIModel 文档](https://developer.apple.com/documentation/coreai/aimodel)、[InferenceFunction 文档](https://developer.apple.com/documentation/coreai/inferencefunction)

容易误判的几个源码功能：

| 发现的功能 | 实际作用 | 不能据此得出的结论 |
| --- | --- | --- |
| Python from_hf_memory_efficient、每层 mmap | 降低加载和导出过程的峰值内存 | Swift 生成每个 token 时已经逐层换入权重 |
| coreai-opt.finalize(mmap_dir=...) | 将待导出权重写入 safetensors 并映射 | 导出后的系统运行时自动沿用该磁盘调度 |
| chunked prefill | 把输入 prompt 按 token 分块执行 | 将权重分层卸载 |
| GPU token pipeline | 重叠编码、GPU 执行和采样等工作 | 重叠 SSD 权重读取与层执行 |
| whole-model unload | 释放整个 engine 的生命周期资源 | 保留同一生成过程并逐层淘汰 |

对应源码：[逐层加载:815](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/base.py#L815)、[导出调用:336](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/pipeline.py#L336)、[finalize:465](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/quantization/quantizer.py#L465)、[ChunkedPrefill.swift:8](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/ChunkedPrefill.swift#L8)、[GPU pipeline:35](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAIPipelinedEngine.swift#L35)。

确实存在一项运行时按需读取的特例：Gemma 类 PLE embedding table 使用独立 safetensors 和 mmap，按 token 取行送给模型。这是可借鉴的实现，但不是任意稠密层的权重调度器。[PerLayerEmbeddings.swift:9](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Assets/PerLayerEmbeddings.swift#L9)、[取行实现:62](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Assets/PerLayerEmbeddings.swift#L62)

此外，当前 optimization 的 finalize 已支持 graph/eager 两种模式的 mmap；coreai-models 中仍有 eager-only 的旧注释。判断能力应看实际实现，不能只读注释。[当前 finalize 文档:491](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/quantization/quantizer.py#L491)

**Bonsai2 27B 的关键架构**

本报告以旗舰 Ternary Bonsai 2 27B 为重点。官方称其基于 Qwen3.8-27B，而配置的加载器标识是 prism_hadamard_qwen35 / qwen3_5_text。前者是模型来源名称，后者决定代码如何构造运算图。2B、4B、9B 小型号另有不同尺寸，不能直接套用 27B 的预算。[发布说明](https://prismml.com/news/prismml-launches-bonsai-2-27b)、[固定版本配置](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/config.json)

27B 是稠密模型，混合的是注意力类型：64 层中有 48 个 linear-attention 层、16 个 full-attention 层；hidden size 5120、FFN intermediate size 17408；没有可供 Strata 分页的 MoE 专家。官方运行时代码也明确限定 dense qwen35。[配置快照](research-evidence/bonsai2-27b-config.json)、[官方运行时](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/runtime/runtime.py)

它的低比特实现包含三值权重、group-128 的 scale，以及 block-1024 Hadamard/sign 变换。线性层需要对激活执行匹配变换，embedding 有逆变换；MLX 用 packed 2-bit 矩阵乘。直接把这些张量当普通 Qwen 权重读取，即使尺寸匹配，也不代表数值正确。[官方 runtime.py](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/runtime/runtime.py)、[codec.py](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/runtime/codec.py)

**为什么不能直接套用 Strata**

当前 Strata Mac 引擎直接使用 Metal，实现专家槽位、LRU、pread/F_NOCACHE 和 CPU/GPU 同步；非专家权重保持常驻。其内存收益主要来自按路由加载部分专家，不是通用稠密 transformer 层换入。[stream.h](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/src/engine/stream.h#L1)、[非专家常驻](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/src/engine/stream.cpp#L178)

| 属性 | Strata 当前 Mac 主路径 | Bonsai2 27B |
| --- | --- | --- |
| 层数 | 48 | 64 |
| hidden size | 2560 | 5120 |
| FFN 中间维度 | 640，对应其专家图 | 17408，稠密 FFN |
| 专家 | 512，top-10 | 无 MoE 专家 |
| 主要卸载对象 | routed experts | 若开发卸载，需另做稠密层／分块权重 |

这些条件不是仅写在说明中：Window::init 对维度、专家数和层数检查，不匹配就返回 “geometry differs from Qwen3.8-Flash-Next's”。删除检查也不够，kernel、tensor mapping 和执行图都依赖这些结构。[固定参数](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/src/engine/window.cpp#L55)、[初始化拒绝条件](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/src/engine/window.cpp#L435)

因此，可借鉴 Strata 的 I/O、缓存和同步设计；要使 Bonsai2 真正运行，需要新增模型图、权重解释、Hadamard 处理、混合注意力状态和稠密层调度。如果再换成 Core AI 后端，还需重做执行接口与资源生命周期，工程量明显高于改配置。[Metal 构建依赖](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/CMakeLists.txt#L33)

**AirLLM 的 Mac 路径也不能直接替代**

当前 AutoModel 的 macOS 分支只接受 LlamaForCausalLM/MistralForCausalLM，进入手写 MLX decoder；不是通用的 Transformers/Core AI backend。它逐层加载并执行，默认 Mac persister 将正常浮点权重存为 FP16 NPZ。不能假定能正确读取 Bonsai2 的 GGUF 或 packed-2bit 检查点，并保留其低内存优势。[架构入口](https://github.com/lyogavin/airllm/blob/90affd382035287158589ce235414e0dc34201ce/air_llm/airllm/auto_model.py#L29)、[Mac 分支](https://github.com/lyogavin/airllm/blob/90affd382035287158589ce235414e0dc34201ce/air_llm/airllm/auto_model.py#L63)、[Mac 存储路径](https://github.com/lyogavin/airllm/blob/90affd382035287158589ce235414e0dc34201ce/air_llm/airllm/persist/mlx_model_persister.py#L77)

其公共 4/8bit compression 路径直接调用 CUDA，也不能当作 Apple Silicon 的现成压缩配置。Linux 支持更多模型的代码不等于 Mac 的正常入口也支持。[compression 实现](https://github.com/lyogavin/airllm/blob/90affd382035287158589ce235414e0dc34201ce/air_llm/airllm/utils.py#L486)

**Bonsai2 通过 Core AI 的具体缺口**

1. **系统版本。** Apple 的 Qwen3.5/3.6/3.8 配方明确要求 macOS 27.2+，本机 27.0.1 不满足；框架能导入不能解除这个模型路径条件。[支持表:18](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/qwen3_5/README.md#L18)
2. **模型注册及权重解释。** Apple registry 有 qwen3_5/qwen3_5_moe，没有 prism_hadamard_qwen35；未知类型直接报错。添加名称映射只能解决入口，不能补齐 Hadamard 或低比特解释。[registry:197](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/registry.py#L197)、[未知类型处理:230](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/registry.py#L230)
3. **保留压缩优势。** Core AI 优化库本身支持 2-bit LUT palettization，提供了值得探索的表示方式，但仍需匹配 Bonsai 的分组 scale、旋转和权重布局，验证数值与后端效率。不能直接重跑普通 4-bit Qwen 配方就称作保真 Bonsai 适配。[PalettizationSpec:32](https://github.com/apple/coreai-optimization/blob/b2f2009ee48449cfa5bbe9e6143609077d03015b/src/coreai_opt/palettization/spec/spec.py#L32)
4. **状态与分块。** 当前 hybrid 模型有 KV、conv、recurrent 四类状态，且禁止普通 --num-layers 截断；该参数本身也不是导出完整分片的功能。[模型说明:5](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/qwen3_5/README.md#L5)、[限制:357](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/macos/qwen3_5.py#L357)
5. **专用调度器。** 如果要做 SSD streaming，可尝试将 embedding、若干 decoder blocks、head 分为独立 Core AI 模块，主机传递 hidden states 并保存每块状态。但现成 LLM runner 的输入合约是 token IDs/positions 等，需要另写 runner、预读、驻留与回收策略，验证异步执行结束前资源保活及实际内存释放。[现有合约:145](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAISequentialEngine.swift#L145)

第 3、5 项属于工程候选方案，尚未证明能保持原模型精度、压缩大小或获得合理速度。将权重完全解压再折回普通浮点矩阵也是一种研究方向，但约 50 GiB 级浮点权重会削弱本次追求的内存优势。现有 F16 GGUF 也不等于可以直接 torch.export 的 PyTorch state_dict。[官方 GGUF 文件清单](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/b072e1d3b35a0a630cece372c2127528e0994386)

**16 GiB 参考机的容量预算**

根据官方 Hugging Face 元数据，而非模型营销标题：

| 文件 | 大小 GiB | 比较时需注意 |
| --- | ---: | --- |
| 27B PTQ1_0 GGUF | 5.538 | 语言模型，需匹配的 PrismML 运行时 |
| 27B PQ2_0 GGUF | 6.711 | 语言模型，需匹配的 PrismML 运行时 |
| 27B MLX model.safetensors | 8.005 | 含视觉塔 |
| Q8_0 视觉 mmproj | 0.586 | GGUF 视觉路径另加 |
| F16 GGUF | 50.113 | 不适合在本机作为全量驻留基线 |

[GGUF 元数据快照](research-evidence/bonsai2-27b-gguf-metadata.json)、[MLX 元数据快照](research-evidence/bonsai2-27b-mlx-metadata.json)。GB 和 GiB 不相同，上表均除以 2^30。文件大小不等于进程峰值内存，GGUF 语言权重和含视觉的 MLX 文件也不是完全相同的比较范围。

依据 27B 配置，batch=1、FP16/BF16 KV、16 个 full-attention 层：

```text
KV bytes/token = 16 层 × 2(K,V) × 4 KV heads × 256 head_dim × 2 bytes
               = 65,536 bytes = 64 KiB
```

| 已缓存 token 数 | 仅完整注意力 KV |
| ---: | ---: |
| 4,096 | 0.25 GiB |
| 8,192 | 0.50 GiB |
| 16,384 | 1.00 GiB |
| 32,768 | 2.00 GiB |
| 131,072 | 8.00 GiB |
| 262,144 | 16.00 GiB |

这些是计算值，不是实测。线性注意力 recurrent state 按配置估算另约 144 MiB/单序列，还要计入 conv state、prefill workspace、logits、视觉、分配器、加载/编译副本以及 macOS 和其他应用。KV 量化、batch、实际后端布局会改变预算。[配置依据](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/config.json)

例如，MLX 文件体积加 16K FP16 KV 约 9.005 GiB，尚未加入上述其他占用。因此 8K/16K 是值得验证的起点，不能承诺一定稳定，也不能把模型宣称的 262K 上下文当成这台机器可用的上下文。官方 Demo 对 12–23 GiB 机器采用 16K 默认值，仍需要实际峰值验证。[Demo 内存默认策略](https://github.com/PrismML-Eng/Bonsai-demo/blob/2e8c297a34de05161afec63a5e44a1db9cec3c41/scripts/common.sh#L261)

CPU/GPU/Neural Engine 并不会额外产生另一份物理内存。M1 的统一内存由芯片内组件共享，不能把 CPU RAM 和“显存”相加计算可容纳参数量。[Apple M1 内存架构](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/)

**SSD 分层的速度约束**

对单路稠密模型 decode，假设每个 token 必须重新从 SSD 读取 W_cold 字节，有效读取带宽为 B，则仅 I/O 的时间下界约为 W_cold / B，吞吐上界约 B / W_cold。

纯算术示例：每 token 读 6 GB、有效带宽 3 GB/s，仅读取就需约 2 秒/token，约 0.5 token/s 上限，尚未加入计算及调度。这里的 3 GB/s 是示例假设，未测本机 SSD；缓存命中、批量、推测解码会改变摊销。预取可以隐藏部分等待，不能消除总字节量。MoE 则可能只需读取路由选中的一部分专家，这正是 Strata 策略不能直接类比到稠密 Bonsai2 的原因。

**建议的实施顺序**

1. **先建立官方运行基线。** 若优先验证 27B，可选匹配 PrismML 的 PQ2_0/PTQ1_0 llama.cpp 路径，或官方 Demo 当前使用的 native mlx-vlm 0.7.8。先做文本、batch=1、8K/16K 上下文，记录首次加载、prefill、decode、phys_footprint、内存压力与 swap，再决定是否需要分层。普通 mlx-lm 加载器不能据此视为兼容。[当前 Demo](https://github.com/PrismML-Eng/Bonsai-demo/blob/2e8c297a34de05161afec63a5e44a1db9cec3c41/README.md#L168)
2. **将 Core AI 适配作为独立验证项。** 在满足模型所需系统版本的环境上，先验证单个 Hadamard 量化线性层，再验证 full-attention、GatedDeltaNet block 的状态和输出，最后再做全模型。必须与官方后端对照数值和生成结果。
3. **只有常驻方案确实超出预算，再开发 SSD block runner。** 先限制为两块或少量块，验证释放后真实内存下降、状态连续、预读重叠与 SSD 读取量，再扩大到全模型。
4. **以 Strata 为基础移植需有明确理由。** 它的缓存/I/O代码可供参考，但 Bonsai2 的 dense hybrid 图和 Core AI 后端都是新增工作。若目标只是让 Bonsai2 在本机实用运行，官方现成后端的起点更直接。

当前主 27B GGUF 仓库没有 Q2_0 文件，只有 F16/PQ2_0/PTQ1_0 等；不能把“新版 upstream llama.cpp 支持 Q2_0”写成可下载任意 27B Q2_0 链接。较小的 Bonsai2 型号有不同的文件供应情况。HF 模型卡与 Demo 的后端指引也有更新差异，本次以较新的 Demo 与具体文件清单为依据。[格式说明](https://github.com/PrismML-Eng/Bonsai-demo/blob/2e8c297a34de05161afec63a5e44a1db9cec3c41/MODEL-FORMATS.md#L36)、[27B 文件清单](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/b072e1d3b35a0a630cece372c2127528e0994386)

**证据范围**

已确认：三个仓库完成克隆且未改源码；本机框架基础调用成功；官方和第三方关键加载/计算/卸载路径已阅读；模型文件元数据与 KV 算术已复核。

仍待验证：Bonsai2 在本机的实际运行峰值和速度；Core AI 对其 Hadamard/压缩表示的精度与效率；自定义分块资产能否有效限制物理驻留；SSD 流式路径的可接受吞吐。没有把外部 M4/M5 成绩当成本机 M1 成绩。

外部源码快照：Strata 5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d；AirLLM 90affd382035287158589ce235414e0dc34201ce；Bonsai-demo 2e8c297a34de05161afec63a5e44a1db9cec3c41。它们通过连接器查看，未额外克隆。所有版本及本机结果保存在 [证据清单](research-evidence/environment-and-repositories.json)。

