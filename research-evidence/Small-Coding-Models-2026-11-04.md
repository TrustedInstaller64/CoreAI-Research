# M1 / 16 GiB：Core AI + ANE 小型编码模型候选

研究日期：2026-11-04。**基于官方模型卡、报告及本地固定源码推理，未进行任何新模型下载、转换、推理、安装或性能测试。** 本文讨论让本地模型通过 HTTP server 提供编码能力；并不把通过 API 接入 Claude Code 等同于达到 Claude 的能力。

Apple 源码固定于 `coreai-models` commit `7fd2063f3ceeba2df21f22eb844e920673aaa1fa`。这里的“静态路径”指 Apple 源码命名的 `iOS` author/export variant；它与 macOS 动态 variant 不同，不意味着运行主机必须是 iOS。“已有作者/配方”也不等于本机已验证 ANE placement。

## 结论与排序

**按用户明确的编码能力优先要求，新适配目标优先 Qwen2.5-Coder-7B-Instruct；Coder-3B 仅作资源不足时的退路，不作为替代强 Coding Agent 的主推荐。** 两者的 `qwen2` 架构与 Apple 静态作者有很强的结构对应关系，但均没有现成 Coder preset，不能称已支持。它们更可能承担明确输入、少量文件、可运行测试的函数实现、简单 bug 修复和测试草稿；对大仓库自主定位、连续多轮工具调用、复杂跨文件重构没有本机证据。

**ANE 工程推进顺序**：已有 Qwen3-0.6B 只作链路/trace 基线 → Qwen3-1.7B / 原版 Qwen3-4B 现成静态配方 → Qwen2.5-Coder-3B 短 context 适配 → Qwen3-4B-Instruct-2507 换 checkpoint 及量化校准 → Qwen2.5-Coder-7B → Phi-4-mini 静态作者新工程。这个顺序衡量工程风险，不是 coding 能力。

**用途与资源分别排序（尚待实测）**：Coder-7B 为质量优先的适配候选；Coder-3B 为资源退路；Qwen3-4B-Instruct-2507 为通用/工具调用对照；原版 Qwen3-4B 为现成 Core AI 对照；Qwen3-1.7B 为低负担回退；Phi-4-mini 为远期比较。不能由跨报告分数推出前三者确定的能力胜负。本文的工程推进顺序也不代表用户必须逐一下载或测试。

## 六个具体候选

另有一个**优先减少 Core AI 适配工作量**的备选：原版 **Qwen3-8B**。本地固定源码已有 `qwen3-8b` iOS 静态 preset 与 `qwen3_8b_mixed_4bit_8bit.yaml`；模型说明列该配方约 4.90 BPW（含默认 embedding 处理）。因此它的官方静态配方完备程度高于 Coder-7B，但不是已验证的本机 ANE 成品，也没有据此证明其编码能力优于 Coder-7B。整体驻留先按约 6–9 GiB 作规划假设，不能视为峰值保证。来源：[固定提交模型说明](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/qwen3/README.md)、本地 `model_registry.py:468-478`。

最终建议区分两种优先级：**编码专用优先：Coder-7B；官方 Core AI 静态配方优先：Qwen3-8B。** 3B/4B 仅保留作资源退路或对照，不要求用户先逐个试它们。

| 候选 | 官方定位与边界 | Core AI / ANE 路径判断 | 此机建议角色 |
|---|---|---|---|
| **Qwen2.5-Coder-3B-Instruct** | 3.09B，代码专用，36 层，16 Q / 2 KV，32K；Qwen Research License | `qwen2` 静态作者有望复用，需新增配方及量化校准；没有已验证 bundle | 4K 起步，必要时 8K；代码补充、测试草稿、小范围修复主候选 |
| **Qwen2.5-Coder-7B-Instruct** | 7.61B，代码专用，28 层，28 Q / 4 KV；Apache 2.0 | 同作者，但 untied lm_head、内存、量化质量需单独检查 | 4K/8K、单请求，适合较难的小任务；日常并存余量比 3B 小 |
| **Qwen3-4B-Instruct-2507** | 4.0B，非 thinking 通用模型，36 层，32 Q / 8 KV；原生 256K；Apache 2.0 | `qwen3` 静态结构有望复用，但现成 preset 指向原版 4B，不能冒充 2507 已校准配方 | 4K/8K 通用编码与工具格式对照，不追求 256K |
| **Qwen3-4B（原版）** | 4.0B，thinking / non-thinking；32K 原生、YaRN 可扩；Apache 2.0 | 有静态混合 4/8bit YAML，工程起点成熟 | 验证现成 4B ANE 路径，适当关闭 thinking 或限制输出预算 |
| **Qwen3-1.7B** | 1.7B，28 层，16 Q / 8 KV，32K；100+ 自然语言/方言的系列声明 | 有静态 6bit YAML | 低负担助手/回退；不据系列宣传断言它能自主做复杂编码 |
| **Phi-4-mini-instruct** | 3.8B，128K，MIT；面向多语言与数学/逻辑，模型卡列 24 种语言 | Apple `phi3` 仅 macOS author，无静态 author；其 partial RoPE / LongRoPE 等需新适配 | 次级参考，当前不应抢在 qwen2/qwen3 静态路径前面 |

表中参数及定位来自 [Coder-3B 模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)、[Coder-7B 模型卡](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)、[Qwen3-4B-Instruct-2507 模型卡](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[原版 Qwen3-4B 模型卡](https://huggingface.co/Qwen/Qwen3-4B)、[Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)、[Phi-4-mini 模型卡](https://huggingface.co/microsoft/Phi-4-mini-instruct)。语言覆盖不是每种编程语言同等可靠的承诺。原版 Qwen3 的“100+”是自然语言/方言；不能和 MultiPL-E 的编程语言数混用。

## 编码证据：什么可以比较，什么不可以

下面是 **同一 Qwen2.5-Coder 技术报告 v3** 的原始 Instruct 模型评测，**不是本文建议的 Core AI 4bit 量化成绩**。

| 模型 | HumanEval | HumanEval+ | BigCodeBench Instruct Full | 报告 LiveCodeBench Pass@1 | 旧 Aider Pass@1 / Pass@2 |
|---|---:|---:|---:|---:|---:|
| Coder-3B-Instruct | 84.1 | 80.5 | 35.8 | 10.8 | 33.8 / 39.1 |
| Coder-7B-Instruct | 88.4 | 84.1 | 41.0 | 18.2 | 55.6 / 68.4 |

[Qwen2.5-Coder 报告 Table 16、19](https://arxiv.org/html/2409.12186v3)。旧 Aider 使用 133 道 Python Exercism 题、whole edit format；Table 19 的 7B Pass@1 为 55.6，正文另写 51.9，存在内部不一致，本文明确按表引用。MultiPL-E 同表列 Python / Java / C++ / C# / TS / JS / PHP / Bash，能支持“多语言编码候选”的判断；不构成 Swift/Xcode 项目能力验收。官方发布博客另有 2024.07–2024.11 LiveCodeBench 口径，不能默认与技术报告的列或后来 v6 相同。[官方博客](https://qwenlm.github.io/blog/qwen2.5-coder-family/)

Qwen3-4B-Instruct-2507 的模型卡同表给出 **LiveCodeBench v6（2025.02–2025.05）35.1、MultiPL-E 76.8、Aider-Polyglot 12.9**。原版 4B 的 non-thinking 同表为 26.4 / 66.6 / 13.8：可见新 checkpoint 的函数/竞赛题提升并不自动意味着改文件能力全面提升。[官方模型卡 Performance](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507#performance)

Phi 模型卡提供内部统一评测平台与任务说明，但其比较对象中的 Qwen2.5-3B/7B 是通用 Instruct，不是 Coder。不能据此说 Phi 胜过 Coder。本文不把它列为已证明更强的编码选择。[Phi 官方模型卡](https://huggingface.co/microsoft/Phi-4-mini-instruct)

**HumanEval/MBPP 衡量短函数生成；BigCodeBench 涉及库调用；LiveCodeBench 依版本/日期窗口改变；旧 Aider、Aider-Polyglot、SWE-bench 是不同任务。** 这些公开分数没有证明在 Claude Code 的 system prompt、tool schema、长会话及仓库环境下能稳定完成自主工程任务。应把本地 server 先定位为较窄编码任务的辅助模型。

## 为什么 Coder-3B/7B 值得尝试静态 qwen2 作者

官方 [3B config](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/config.json) 与 [7B config](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json) 均为 `Qwen2ForCausalLM` / `model_type=qwen2`，SwiGLU，QKV bias，`rope_theta=1000000`，`use_sliding_window=false`。虽然都有 `sliding_window` 数值，**开关为 false，不应误报它们必须实现滑窗 attention**。

本地源码证据：

- `python/src/coreai_models/models/registry.py:183-192`：qwen2 / qwen3 注册 macOS 与 iOS author；phi3 只有 macOS。
- `models/ios/qwen2.py:29-43`：从 config 读取层宽、GQA heads / head_dim、QKV bias；`110-173` 使用 RMSNorm、通用 MLP 与配置层数。
- `models/ios/qwen2.py:175-195`：支持 tied/untied lm_head；从 config 解析 RoPE theta。3B tied、7B untied 都有相应分支。
- `models/ios/qwen2.py:260-334`：按 HF `model.layers.*.self_attn.*`、`mlp.*` key 做 Conv2d reshape；embedding 独立量化并迁移；untied lm_head 单独映射。官方 Coder 配置与标准 Qwen2 命名相符，但未读取其权重 key、未执行 strict load，因此这里只能判“有望复用”。
- `primitives/ios/rope.py:117-145`：当前静态 RoPECache 只按 theta 生成普通旋转表，没有 YaRN/LongRoPE scaling 的实现。Coder-7B 原始 config 是 32768，其模型卡的 128K 需要额外 YaRN 配置；**本文仅建议 4K/8K，不声称这条静态路径已有 128K 能力**。
- `models/ios/qwen2.py:100-106` 和 `qwen3.py:105-111`：attention 接收外部 causal mask，没有 per-layer sliding window 分支。对当前两份 Coder config（滑窗关闭）没有发现直接冲突；未来启用滑窗的变体需另判。
- `model_registry.py:435-476`：静态 preset 有通用 Qwen2.5-1.5B 与 Qwen3 1.7/4/8B，未登记 Coder。不能把 `qwen2` author 可选择误写成所有 Coder checkpoint 都经过官方验收。

Qwen3-4B-Instruct-2507 的 [config](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json) 仍为 qwen3，GQA、QK RMSNorm 对应静态 `qwen3.py:29-85`；theta 改为 5e6、max positions 262144、无 rope_scaling。结构复用希望很大，但短 context、chat template、量化敏感层仍需独立验证，原版 4B 的 4/8bit 校准不能无条件继承。

Phi-4-mini 的 [config](https://huggingface.co/microsoft/Phi-4-mini-instruct/raw/main/config.json) 包含 `partial_rotary_factor=0.75`、LongRoPE factors、200064 vocab，不能只因 `model_type=phi3` 就当成静态 Qwen/Llama 模型直接替换。

## 精度与 M1 / 16 GiB 预算

**量化位数不等于计算 dtype，也不等于算法相同。** Apple 静态 Qwen3 的 YAML 是 k-means palettization：1.7B 用 6bit；4B 默认 grouped 4bit、选定五层中的 attention/MLP 权重用 8bit，embedding 模块另处理。GGUF Q4_K_M、MLX 4bit、AWQ/GPTQ 的质量/内存结果不能直接套到这套配方。

本地：`models/qwen3/qwen3_1_7b_6bit.yaml`、`models/qwen3/qwen3_4b_mixed_4bit_8bit.yaml`；embedding 在 `models/ios/qwen2.py:298-313` 默认转 int8。Coder 的首轮可以设计 4bit 主体 + embedding8bit / 敏感层提位，但**这只是待校准方案，尚无此机量化精度损失结果**。若 3B 4bit 损失较大，先给 3B 提至 6bit也可能比直接上 7B 更合适。

FP16 KV（batch=1）理论值：`2 × layers × KV_heads × head_dim × tokens × 2 bytes`。静态源码 `primitives/ios/cache.py:17-56` 的张量形状支持这一计算；本表不假设 KV int8，也不包括 mask、临时 attention buffers、logits、specialization/runtime 复制。

| 模型 | 低位权重裸理论下界 | FP16 KV @4K / @8K | 服务驻留规划包络（非测量） |
|---|---:|---:|---:|
| Coder-3B，按全4bit算下界 | 1.44 GiB | 144 / 288 MiB | 约 4–6 GiB |
| Coder-7B，按全4bit算下界 | 3.54 GiB | 224 / 448 MiB | 约 6–8 GiB，余量紧时更高 |
| Qwen3-4B，按全4bit算下界 | 1.86 GiB | 576 / 1152 MiB | 约 4–6 GiB，混合8bit额外增加 |
| Qwen3-1.7B，按全6bit算下界 | 1.19 GiB | 448 / 896 MiB | 约 2.5–4 GiB |
| Phi-4-mini，按全4bit算下界 | 1.77 GiB | 512 / 1024 MiB | 未给当前静态路径包络 |

包络是决策预留，并非根据实际 RSS 拟合，可能低估 runtime。权重裸下界没有 embedding 提位、codebooks/scales、padding、未量化参数和 staging；**不能以 1.44 GiB 文件推断进程只用 1.44 GiB**。Qwen3-1.7B 的 KV 比 Coder-3B 大，是因为前者 KV heads 更多，不是算错参数量。

静态默认 context 为 **4096**（`_constants.py:47`）；export 会覆盖 config 的 `max_position_embeddings`（`export/pipeline.py:271-292`），因此可以先控制实际 cache，而非保留模型卡的长窗口。服务建议先单并发、4K 总窗口，输出 512–1024 tokens；确认资源和任务需要再增到 8K。system prompt、工具 schema、历史消息、文件内容及输出共同消耗窗口，接 Claude Code 时“4K”可能很快不够，不能隐式截断后仍声称完整看过仓库。

对于 16 GiB 统一内存，先给 macOS、编辑器/浏览器、Claude Code、MCP 留约 8–10 GiB 是规划假设。若应用当前已经吃满该余量，连 3B 也不应承诺流畅共存。ANE 能减少 GPU/CPU 算力占用，不会使权重和 cache 不占统一内存；prefill 及 CPU 采样/调度仍需资源。是否实际走 ANE、decode 速度、prefill 延迟、memory pressure 都必须未来本机 trace 和运行验证。

## 当前不推进的方向

Qwen3.5 等 hybrid 模型不是简单小版本替换；依当前环境决策，qwen3_5 仅 macOS 动态路径且 OS27.2 要求高于本机27.0.1，因此不列当前 ANE 先行目标。MoE 模型按“激活3B”命名不意味着只装3B权重，不能拿 Qwen3-Coder-Next 等大总参数模型代替上述小模型。

MLX-LM 和 llama.cpp 可作独立 CPU/GPU 对照：Qwen3 模型卡列出 MLX-LM / llama.cpp 本地支持；[llama.cpp](https://github.com/ggml-org/llama.cpp) 是另一推理栈。它们的 Metal 路径不构成 Core AI / ANE 证明。本文没有为它们安装或运行任何内容。

后续如获准做实验，最小验收是：先确认 Coder-3B 短context strict-load/float parity，再比较量化后的实际代码任务，最后通过同一 server 请求 trace 验证 ANE placement、预填充/解码延迟和开发并存内存。API格式能接入与模型是否胜任 agent 任务分开验收。本轮仅完成调查证据，不执行这些实验。
