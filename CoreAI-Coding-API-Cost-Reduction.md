# Core AI / ANE 如何帮助 Coding Agent 降低 API 费用

研究日期：2026-11-04。补充 [项目交接](PROJECT_HANDOFF.md)。本次只查阅源码与官方资料，没有下载新模型、修改运行配置、导出、推理或调用收费 API。

## 1. 目标修正

用户需要可用的 Coding Agent，并非只要求模型能够装进 16 GiB RAM。此前 4B 建议是容量规划，不能当成复杂编码任务的能力推荐。参数量本身也不足以判定每个模型的实际能力。

本阶段建议保持强模型承担跨文件推理、方案选择、代码修改及复杂错误定位；本地 ANE 模型承担受限的判分、检索或上下文整理。Core AI 不会改变供应商每 token 的单价；潜在收益来自减少计费输入、减少不必要的远程调用，并降低无效重试。

用户随后确认主要使用 **Claude Code + DeepSeek API**，主力 Flash、Pro 用于分析；大型开源项目的持续费用是主要压力。第 2–7 节保留通用方案，第 8 节针对这个实际组合更新优先级，第 9 节记录用户两账号各自的用量。当前会话端点和细分扣款构成尚未确认，不宣称已经完成账单诊断。

## 2. 优先路线

| 路线 | Core AI / ANE 的实际角色 | 价值与边界 | 优先级 |
| --- | --- | --- | --- |
| 代码检索与排序 | 编码器生成代码片段向量，或判定候选片段相关性 | 让远程模型少读无关文件；需要保留调用链、类型与配置上下文 | 最高 |
| 工具结果筛选 | 可选的片段判分；解析、去重、分页先用普通代码 | 减少日志、JSON、搜索结果的重复输入；很多收益无需模型 | 最高 |
| 文本抽取式压缩 | 类 LLMLingua-2 token classifier | 优先文档和冗长解释；不能把自然语言压缩效果外推到源码 | 第二阶段 |
| 简单任务分流 | 本地分类或受限执行，困难任务升级强模型 | 要计入误分流、重试与验证成本；不能把通用 4B 当主力 Coding Agent | 后续 |
| 本地生成草稿、远端投机验证 | 需要目标推理服务的协议支持 | 不能假设普通生成 API 支持本地草稿验证，也不能保证降低其计费 | 暂不作为主线 |

上述优先级属于工程判断，不是已经测得的节省排名。若现用 Agent 已提供同等的检索、工具延迟加载或缓存能力，先确认其实际行为，避免重复建设。

## 3. 推荐结构

```text
Coding Agent 的检索／读取工具
  → 本地代码索引：符号、文件路径、调用关系、文本检索
  → Core AI / ANE：候选代码向量或相关性判分
  → 返回有路径／行号的原始代码片段与按需展开入口
  → 强模型 API：分析、决策和代码修改
```

关键是让强模型看到高相关的原始代码，而非依赖小模型转述代码逻辑。新读取到的内容可以筛选；已形成稳定缓存的历史不应每轮重新改写。代码、diff、精确错误信息及类型声明应有原文保留策略。

检索索引还占用内存和磁盘；模型权重小不代表整个服务零开销。优先一个 encoder，按文件 hash 增量更新，先使用词法与符号检索，只有必要候选进入神经判分。

## 4. 可研究的模型与官方源码基础

### 4.1 Apple RoBERTa 示例：转换入口，不是现成检索服务

固定 Apple 提交仍为 7fd2063f3ceeba2df21f22eb844e920673aaa1fa。

[官方 RoBERTa 示例](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/roberta/README.md)列出 roberta-base 125M，支持 float16 等精度。[export.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/models/roberta/export.py)将 RobertaModel 转为 .aimodel，输出 last_hidden_state。

本次核查到的重要限制：

- 默认静态输入是示例句子约 8 tokens，不是已经准备好的 512-token 检索 encoder。
- dynamic 分支允许更长序列，但动态导出不是 ANE 落点保证。
- 当前示例仅传 input_ids，未实现实际索引所需的 padding/attention-mask 契约。
- 没有训练好的代码检索 pooling、相关性判分头或压缩分类头。
- 脚本自己的依赖声明使用 transformers 4.57.3，当前 Qwen venv 则为 5.12.1；不能未经检查直接照搬。

因此可复用转换结构，但需要合适 checkpoint、静态长度/padding、mask、输出头或 pooling、数值对照及 ANE 实机验收。不能声称 Apple 已提供完整的 LLMLingua/代码检索 ANE 实现。

### 4.2 代码检索候选：Jina code encoder

[Jina 官方模型卡](https://huggingface.co/jinaai/jina-embeddings-v2-base-code)列出 jina-embeddings-v2-base-code 为 161M 参数，针对英文与代码检索，采用带 ALiBi 的 JinaBert，并要求匹配的 mean pooling。

161M 参数按 FP16 存储的纯算术约 0.30 GiB，不含执行中间张量、索引和框架。它说明代码检索不一定需要多 B 生成模型，但没有证明本机速度、中文查询效果或 ANE 兼容性。

需要检查 ALiBi、attention、mask、pooling 的导出与 ANE 落点；先做短代码块，不把其长序列声明当作低内存承诺。该候选不是 Apple 配方中已经验证过的可直接替换模型，也不是最终选型。

### 4.3 文本压缩候选：LLMLingua-2

[论文](https://arxiv.org/abs/2403.12968)将提示压缩实现为 encoder token classification。[Microsoft 模型卡](https://huggingface.co/microsoft/llmlingua-2-xlm-roberta-large-meetingbank)说明该 checkpoint 是基于会议文本的 XLM-RoBERTa-large token classifier。

这是判定哪些文本 token 保留的模型，不需要自身具备强代码生成能力。但该训练背景没有证明它可以安全删除源码 token；不能把会议文本效果视作 Coding Agent 成功率。

Core AI 适配需保留 tokenizer 对齐、分类头、静态形状/mask，以及主机端 chunking、保留策略和重组。Apple 的 RobertaModel 示例不能直接通过更换 checkpoint 就完整实现 XLM-RoBERTa token classifier。

第一阶段适合冗长文档、重复的说明或可恢复文本；源码、patch、错误码、路径、符号名、数值和工具协议应有明确的原文保留机制。更稳妥的是先选择完整段落／代码块，再考虑 token 级压缩。

## 5. 与缓存和客户端集成的关系

[Anthropic prompt caching 文档](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)明确按提示前缀复用缓存。由此推导：每轮重写早期历史可能破坏可复用前缀，使压缩收益被新增输入／缓存写入费用抵消。具体供应商、模型的价格与策略应另核对，不能一概按某个折扣计算。

建议冻结稳定 system/tools/历史，缓存一次生成的压缩结果，只处理新增且允许改变的内容；同一原文和配置使用相同结果。改写前必须知道客户端的 tool-call、tool-result、缓存和历史管理契约。

一个提供 embedding/rerank/compress 的本地服务，不能仅靠把模型 API Base URL 指过去就自动加入所有 Agent 的调用流程。可选接入点包括明确支持的插件、检索 MCP、自定义工具、hook，或理解供应商协议的本地代理。MCP 检索能力也必须被 Agent 实际使用，才会减少输入；仅安装 MCP 不产生节省。

[Anthropic 的 MCP 工程文章](https://www.anthropic.com/research/code-execution-with-mcp)讨论了工具定义与中间结果造成的上下文开销，以及按需加载／本地处理后仅返回必要结果的方式。这为工具层优化提供依据，不意味着每个客户端都存在同样程度的浪费。

## 6. 什么才算省钱

不能用“压缩前后 token 数”代替真实账单。应比较同一编码任务完成的总成本：

```text
API 成本 = 未缓存输入费用 + 缓存写费用 + 缓存读费用 + 输出费用
任务总成本 = 各轮 API 成本之和（包含重试、纠错和升级）
```

还应记录任务成功率、测试通过、总耗时、关键代码/错误信息召回率、本地内存和对开发的影响。分类错导致多轮修复时，小模型可能增费。

纯算术例子：若可优化的输入仅占原账单 30%，即使其费用减半，总账单也只减少 15%；这是示例，不是本项目节省预测。固定订阅通常也不会因少发一些 tokens 自动降低月费，可能改善额度或延迟，需看产品规则。

目前没有本机编码任务 A/B 结果，没有收费 API 对比账单，没有“节省 50%/80%”承诺。

## 7. 最小下一步

先确定 Agent、供应商和 token/订阅计费方式，查明是否有可用接入点，并查看其输入、缓存、输出与重试构成。然后选一个明确的痛点：

1. 若大量费用来自探索代码，优先符号/词法索引 + 一个 Core AI encoder，提供原文片段检索。
2. 若来自工具输出，优先本地解析、去重、查询和按需展开；必要时再用 encoder 筛选。
3. 若来自长篇文档/历史，再研究 cache-aware 的文本压缩。
4. 若主要来自强模型推理输出或失败重试，仅压输入的收益可能有限，应调整任务拆分与供应商/模型路由。

当前 Qwen3-0.6B / 256-context 聊天服务仅验证了 Core AI 与 ANE 路径，不能直接当长代码压缩器。

本轮未开始上述开发或任何大负荷任务。新模型文件仍受原累计下载上限约束，不能默认已有 3 GB 全额余量。

## 8. 针对 Claude Code + DeepSeek 的更新

### 8.1 先核对扣款与型号，之后才投入 ANE 适配

本轮仅按 allowlist 读取本机全局配置，见 [无凭据配置快照](research-evidence/ClaudeCode-Cost-Config-Snapshot-2026-11-04.json)：

- settings.json 的 model 和 ANTHROPIC_MODEL 都是 claude-opus-5-5；Haiku/Sonnet/Opus 环境映射分别仍是相应 Claude 别名。
- 配置文件 env 未提供 BASE_URL，因此无法由此确定当前端点。启动器、进程环境、项目配置和会话选择可能覆盖全局值。
- 全局配置了 6 个 MCP server；数量不等于实际启用数或每次发送完整 schema 的数量。
- 本地记录的 onboarding version 是 2.1.293，未调用 CLI 验证其当前版本。
- 没有读取或复制 API key，没有读取进程环境或用户对话正文，没有修改设置。

[DeepSeek Anthropic 兼容文档](https://api-docs.deepseek.com/guides/anthropic_api/)明确：直连其官方兼容端点时，claude-opus* 映射到 deepseek-v4-pro；claude-sonnet*/claude-haiku* 映射到 deepseek-flash。本机配置最初被视为可能使用 Pro 的线索，但用户随后明确主力实际为 Flash、Pro 用于分析；**不能用全局配置否定用户实际使用，或继续把切换主力到 Flash 当作主要省钱方案**。第三方转发需按其实际映射和账单核查。

[Claude Code 成本文档](https://code.claude.com/docs/en/costs)说明界面金额由本地 token 计价估算，权威金额以服务商账单为准。若传的是 Claude 别名，不能把 Claude 价估算直接当成 DeepSeek 扣款。也不能把 --max-budget-usd 的本地美元估算当成 DeepSeek 余额硬限制。

用户已提供两个账号各自的实际开支与 token 用量，见第 9 节；费用问题不再以“可能只是客户端估价”作为主假设。仍缺按请求/模型/缓存/输出拆分的账单证据。

### 8.2 当前 DeepSeek 人民币价格与低成本选项

2026-11-04 查询 [DeepSeek 中文官方价格页](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，单位均为**元／百万 tokens**：

| 模型 | 空闲：缓存命中输入 | 空闲：未命中输入 | 空闲：输出 | 高峰 |
| --- | ---: | ---: | ---: | --- |
| deepseek-flash | 0.02 | 1 | 4 | 上述各项 ×2 |
| deepseek-v4-pro | 0.15 | 4.5 | 13.5 | 上述各项 ×2 |

价格页对应 Flash 版本 V4.1-Flash-1017、Pro 版本 V4-Pro-0813。北京时间工作日（不含中国法定节假日）9–12、14–18 为高峰，其他时段为半价空闲价。币种按中文页人民币价格，不通过即时汇率换算美元页。

因此非紧急批量审查或整理可安排空闲时段；普通搜索/信息提取可以研究 Flash，复杂编码仍保留 Pro。相同 token 数下，Pro 的未命中输入单价是 Flash 的 4.5 倍，输出为 3.375 倍；这不是任务总费用节省承诺，Flash 若增加修复轮数可能抵消收益。

### 8.3 修正此前 Anthropic 缓存类比

DeepSeek 自己的 [context caching](https://api-docs.deepseek.com/guides/kv_cache/)默认开启，依据完整前缀单元匹配。其 Anthropic 兼容接口忽略 cache_control；目前 cache_creation_input_tokens 为 0，不能套用 Anthropic 的 1.25 倍／2 倍缓存写入价格。

兼容文档明确：以最终 message_delta.usage 为准，不与 message_start 相加；input_tokens 为未命中输入，cache_read_input_tokens 为命中输入。不能再次从 input_tokens 扣除命中量，也不能把初始和最终 usage 当两次付费请求。

不含服务端搜索等额外项目时，人民币 token 成本可按：

```text
费用 = (miss_input × miss_rate + cache_read × hit_rate + output × output_rate) / 1,000,000
```

流式输出块应合并为完整 API 请求记一次费用；工具循环中的每次新请求则需要计入。峰谷、模型和实际返回 usage 必须逐请求匹配。局部工具失败造成的后续修复请求不能漏算。

**对 ANE 压缩投资的重要影响：**

- Pro 空闲时段，100K 个缓存命中输入仅 0.015 元，100K 未命中输入为 0.45 元，10K 输出为 0.135 元。
- 若将原本命中的 100K 历史改写为 50K 未命中文本，单次这部分费用变成 0.225 元，反而是原来的 15 倍。这只是规定条件的算术示例，并非已观察到用户存在此问题。
- 高缓存命中时，压缩旧历史未必是最佳省钱方向。新读入的大文件、重复日志、无效探索轮次、额外思考输出和失败重试可能更值得优化。

### 8.4 Thinking、输出和工具功能不能照抄 Claude 原生配置

[DeepSeek Messages 文档](https://api-docs.deepseek.com/zh-cn/api/create-message/)与 [兼容说明](https://api-docs.deepseek.com/guides/anthropic_api/)核查到：

- DeepSeek 可以用 thinking.type=disabled 关闭思考；不适用 Claude 原生某些型号的 always-thinking 限制。
- effort 支持 low/high/max，默认 high；effort=none 也可关闭思考，显式 thinking.type 优先。
- thinking.budget_tokens 被忽略；不能凭修改 MAX_THINKING_TOKENS 就宣称实际推理费用受控。
- 对某些 Claude Code thinking 主 Agent 请求，兼容处理可提高有效 max_tokens，不能当严格输出费用上限。
- thinking 的多轮工具消息有完整回传要求。代理不能为省 token 随意删除 thinking/tool-use 块。
- 某些 Anthropic 服务端工具块／机制并不受支持。Claude Code 本地 MCP 与 DeepSeek 服务端 mcp_servers 不是同一件事，不能因后者忽略就认定本地 MCP 不可用。

简单任务可评估 low 或关闭 thinking，复杂任务保留足够推理；实际 Claude Code UI/env 如何发出这些参数必须验证，不在没有请求证据时声称切换已经生效。本次没有改动它们。

### 8.5 最适合当前预算的行动顺序

1. **成本基线。** 先按 DeepSeek 实际扣款核对型号、miss/cache/output 和请求轮数；界面 Claude 估价仅作辅助。第一阶段不需要模型和额外 API 调用。
2. **零模型优化。** 使用精确的符号导航、文件路径/行号、限定检索范围、日志过滤、项目索引和任务交接记录；修复实际重复读文件与反复探索。保留完整日志和真实退出码，不能用不恰当 grep 管道把失败误报成功。
3. **使用客户端已有能力。** /context 查占用，/mcp 核对实际启用；当前官方文档说明工具定义默认延迟加载，不能按“6 个 MCP = 每轮全 schema”估算。独立任务可用新会话，持续任务保留交接要点；不要固定每 N 轮 compact，需计入摘要成本和前缀重建。
4. **按任务选择 Pro/Flash 与推理强度。** 普通机械工作可以尝试更低成本档，关键设计与改码保留能力；按完成且通过验证的任务计费，不按单次 token 单价选型。
5. **只针对仍存在的上下文浪费开发 ANE 模块。** 若账单显示大量 miss 来自探索代码，优先本地代码 encoder 检索/排序；若主要是 cache read，优先减少无意义轮次；若主要是思考/输出，输入压缩器不能解决大头。

以上顺序旨在先获得低工程成本的收益，再决定 Core AI 适配是否值得。不能为强行使用 ANE 而增加代理复杂度、重复推理或降低编码成功率。

相关官方核查细节另存 [DeepSeek 价格与集成研究](research-evidence/DeepSeek-Pricing-Integration-2026-11-04.md)。已有用户自述汇总数据，尚无细分账单；没有确定个人月费预算，没有声称任何百分比已节省。

## 9. 用户实际用量：两个账号分别计算

2026-11-04 用户提供并澄清，**两组数字各自独立，不是一个账号加上另一个的累计数**：

| 账号 | 约月度/近 30 天 tokens | 开支 | 折合元／百万 tokens | 按 30 天平均 |
| --- | ---: | ---: | ---: | --- |
| A | 17 亿 | 112 元 | 0.06588 | 约 5667 万 tokens／3.73 元每天 |
| B | 34 亿 | 375 元 | 0.11029 | 约 1.133 亿 tokens／12.50 元每天 |

主力为 DS Flash，Pro 用于分析。数字来源是用户陈述，并非本轮读取控制台的结果。两个账号分别评估，B 不是两账号的合计数。

B 的 tokens 是 A 的 2 倍，但开支约 3.35 倍，加权单位 token 成本约为 A 的 1.67 倍。这提示应分别比较模型、峰谷、cache miss、输出/思考的组成。不能仅根据这个比值断定 B 缓存损坏或 Pro 用多了；近 30 天也可能跨越不同价格版本。

两个账号都已主要使用 Flash，后续重点转为：

1. 单独分析两账号费用构成，以 B 的额外费用密度寻找线索，不混合出一个失真的平均数。
2. 对大型项目减少重复探索、额外工具轮次和携带的无关内容，保留完成任务所需的代码原文和状态。
3. Core AI/ANE 检索模块先针对新增、未缓存的源码输入和探索过程；不因总量达十亿级就优先压缩所有缓存历史。

按当日官方 Flash 价，少发 10 亿**已命中输入**只对应约 20–40 元（空闲/高峰）；少发 1000 万**未命中输入**对应约 10–20 元；少生成 1000 万**输出/思考**对应约 40–80 元。这是价格算术，不代表这些桶在任一账号上实际有这么多可删内容。因主力 Flash、另含 Pro、且缺历史分桶，不能用总 tokens 反解准确缓存命中率或承诺可省金额。
