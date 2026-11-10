# DeepSeek 按量 API：价格、缓存与 Claude Code 集成核对

查询日期：**2026-11-04（北京时间）**。仅采用 DeepSeek 官方文档；这是当日页面快照，价格、版本及兼容行为可能变化。没有调用收费 API、读取密钥、安装依赖、下载模型或运行推理；以下不构成实际账单复现。

## 当日模型与人民币价

计价单位均为 **元 / 百万 tokens**，直接来自中文官方价目表，未用美元汇率换算。当前 `deepseek-flash` 对应 **DeepSeek-V4.1-Flash-1017**，`deepseek-v4-pro` 对应 **DeepSeek-V4-Pro-0813**。两者支持思考与非思考；1M 上下文、最大 384K 输出。旧 `deepseek-v4-flash`、`deepseek-v4-flash-vision-exp` 名称会转交当前 Flash 并按其价格计费。[官方模型与价格，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

| 模型 | 时段 | 输入：缓存命中 | 输入：缓存未命中 | 输出 |
| --- | --- | ---: | ---: | ---: |
| deepseek-flash | 空闲 | 0.02 | 1 | 4 |
| deepseek-flash | 高峰 | 0.04 | 2 | 8 |
| deepseek-v4-pro | 空闲 | 0.15 | 4.5 | 13.5 |
| deepseek-v4-pro | 高峰 | 0.30 | 9 | 27 |

高峰为**北京时间周一至周五 09:00–12:00、14:00–18:00，排除中国法定节假日**；其他时间（包括周末及法定假日全天）为空闲，价格为高峰的一半。Search、Fetch 另计，分别 **5 元 / 1,000 次成功请求**。[官方模型与价格，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

模型费用按各桶 token 数分别乘单价；不能用“总输入 tokens × 未命中价”估计全部输入。Search/Fetch 成功请求费用另加；以最终平台扣费为准。[官方扣费规则，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/#扣费规则)

## 缓存与 thinking：应如何记账

DeepSeek 的硬盘缓存默认启用，服务端自动管理。命中要求**完整匹配已落盘的缓存前缀单元**；仅有相同开头不保证当次立即命中。新公共前缀可能在多次请求后才落盘。缓存尽力而为，构建需秒级，闲置后通常数小时至数天清除。OpenAI 格式用 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` 观察命中量。[官方缓存说明，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/guides/kv_cache/)

Anthropic 格式的用量口径如下；流式只取最后的 `message_delta.usage`，不要再加初始用量：[官方 Anthropic 指南，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/guides/anthropic_api/#流式输出与-token-用量)

| 字段 | DeepSeek 的含义 |
| --- | --- |
| `input_tokens` | 未命中缓存的输入 |
| `cache_read_input_tokens` | 命中缓存的输入 |
| `cache_creation_input_tokens` | 恒为 0；没有 Anthropic 式缓存创建机制 |
| `output_tokens` | 生成输出，**包含 thinking tokens** |

因此不要套用 Anthropic 的缓存写入倍率或 TTL 价格；DeepSeek 还会忽略请求里的 `cache_control`。模型输出计价包含思考，最终可见答案很短也可能产生较多付费输出。[官方 Messages 用量定义，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/api/create-message/)

默认开启 thinking，默认 effort 为 `high`。带工具请求的历史思考内容须回传并会进入上下文；不带工具请求时，历史 `reasoning_content` 不进入上下文。不能把普通聊天的思考历史处理方式直接套给编程 Agent。[官方思考模式，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

Anthropic 格式可用 `thinking.type="disabled"` **关闭思考**；`enabled` 开启，`adaptive` 按开启处理。`output_config.effort="none"` 也关闭，但显式 `thinking.type` 优先。推理强度为 `low` / `high` / `max`；别名 `minimal`→`low`，`medium`/`xhigh`→`high`，`ultra`→`max`。这是 DeepSeek 自己的模式与映射，不能套用 Claude 原生模型的 always-thinking 规则。[官方 Messages 思考参数，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/api/create-message/)

## Claude Code 官方接入与费用相关限制

官方接入使用 `ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic` 和 `ANTHROPIC_AUTH_TOKEN=<DeepSeek API Key>`。当日示例把主模型与默认 Opus/Sonnet 配为 `deepseek-flash[1m]`，Haiku、子 Agent 配为 `deepseek-flash`；并设置 `CLAUDE_CODE_EFFORT_LEVEL=max`、`CLAUDE_CODE_AUTO_COMPACT_WINDOW=786432`。**这是官方接入示例，不是最低支出配置，也不代表已核对用户本机实际配置。**[官方 Claude Code 接入，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/quick_start/agent_integrations/claude_code/)

若客户端仍发 `claude-opus*`，DeepSeek 会映射到 Pro，并按 Pro 收费；`claude-sonnet*`、`claude-haiku*` 则映射 Flash。Claude Code Web Search 同时涉及搜索按次费用与额外总结请求的模型 token 费用。[官方 Claude Code 模型映射与搜索，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/quick_start/agent_integrations/claude_code/)

兼容端点并不实现 Anthropic 所有控制：`thinking.budget_tokens` 被忽略；某些 Claude Code/OpenCode 主 Agent 的思考请求中，有效 `max_tokens` 可能被提高，**不能作为严格费用封顶**。`mcp_servers`、`service_tier`、`top_k` 被忽略；工具调用需保留完整思考和工具内容，以免回传失败。[官方 Anthropic 兼容细节，2026-11-04 查询](https://api-docs.deepseek.com/zh-cn/guides/anthropic_api/)

## 对本地辅助节费的直接含义（计算与推论）

下列为根据当日价目表的静态算术，不是实测收益：Flash 空闲时，每少发 10 万**已命中**输入 tokens 只省 **0.002 元**，同量**未命中**输入省 **0.10 元**；每少生成 1 万输出 tokens（含思考）省 **0.04 元**。来源为[官方当日价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)。

因此本地压缩不能仅以“减少总 tokens”验收。它可能改动早期前缀、让原本很便宜的命中输入变成未命中输入，并增加模型修复或重试；应对比同类任务完整费用、质量和往返次数。优先查清实际模型映射、峰谷分布、缓存桶、thinking/输出量和重复工具轮次，再决定本地 Core AI/ANE 辅助值得替代哪一段。以上是基于计费与缓存规则的工程推论，尚未证明任何本地方案节省实际支出。
