# Claude Code 与 Core AI 本地服务的接口边界

核查日期：2026-11-04。仅官方文档与本地 Apple 源码静态核查；本稿未启动模型、编译、安装、下载或调用收费 API。用户最新方向为“建立本地 server，像 Ollama 一样提供服务”，因此 MCP/Hook 降费路线保留为备选。

## 主线：本地 OpenAI 服务 + Anthropic Messages adapter

```text
OpenAI-compatible client → /v1/chat/completions ┐
                                              ├→ Apple llm-server → Core AI 模型
Claude Code → /v1/messages → 本地 adapter ──────┘
```

这是服务接口目标；接上协议不代表现有 Qwen3-0.6B/ctx256 具备 Claude Code 编码能力，也不代表长上下文已经可用。尤其 ctx256 无法容纳通常的 Claude Code 系统提示、工具 schema 和代码历史。Ollama 官方也建议 Claude Code 本地模型配置 64K+ 上下文；此处只作容量差距依据，不能直接把本机 ctx 改成 64K。[Ollama Claude Code 文档](https://docs.ollama.com/integrations/claude-code)

Ollama 官方确认它提供 Anthropic Messages API 子集及 `/v1/messages`；本地连接使用 `ANTHROPIC_BASE_URL=http://localhost:11434` 与占位 token。这证明兼容服务接法可行；不证明 Apple 服务已经具有同样兼容性。[Ollama Anthropic compatibility](https://docs.ollama.com/api/anthropic-compatibility)

后续静态启动例子如下，端口与 model ID 必须匹配实际服务；本轮未执行：

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:PORT \
ANTHROPIC_AUTH_TOKEN=coreai-local \
ANTHROPIC_API_KEY='' \
claude --model qwen3-0.6b
```

上述为借鉴 Ollama 官方手动接法的示例，并非已验收配置。Claude Code settings 可覆盖 shell 设置，必须以实际 `/status` 及本地请求记录核实端点；不要改写用户全局 DeepSeek 配置。[Ollama manual setup](https://docs.ollama.com/integrations/claude-code#manual-setup)

Claude Code 官方 gateway 协议页补充：推理路径可能是 `/v1/messages?beta=true`，路由要按 path 匹配；`/v1/messages/count_tokens` 可选，缺失时客户端自己采用字符估算，adapter 不必伪造精确 token 数；`HEAD /api/hello` 是可拒绝的预热请求。自定义 model ID 默认可能被客户端按 200K 窗口和当前 Claude 能力对待，并发送 adaptive thinking 等字段，不能据此扩张本地模型能力。缓冲后端生成时应即时发送合规初始事件并定期 ping，避免客户端 idle timeout；这仍没有逐 token 展示效果。[Claude Code gateway compatibility guide](https://code.claude.com/docs/en/llm-gateway-protocol)

## Apple 已有接口：可复用与缺口

本地路径前缀：`deployment/qwen3-0.6b/swift-workspace/swift/`。

- `Sources/CoreAILMCommon/ServerAPITypes.swift:10`：ChatCompletionRequest 已定义 tools、tool_choice、parallel_tool_calls、reasoning_effort。
- 同文件 `:158`：ChatMessage 接收 content、tool_calls、tool_call_id、name；这里没有 reasoning_content 历史输入字段。
- 同文件 `:291` 附近：ResponseMessage 能输出 reasoning_content 和 tool_calls。
- `Sources/Tools/llm-server/ChatHandler.swift:45`：已有 `/v1/chat/completions` 路由；`:312` 与 `:581` 有 tool_calls finish_reason 路径。

这些是源码具有接口分支的证据；不是本机模型成功执行 tool calling 或多轮编码的证明。不要因为请求可解码就声称工具质量合格。服务端若会静默忽略未知字段，adapter 更应先验证，避免把 unsupported content 当成空字符串。

## Messages → Chat Completions 的最小明确契约

以下是根据两端协议提出的实现约束，属于工程设计，不声称已经实现：

| Anthropic 输入 | 适配后的 OpenAI 输入 | 不能忽略的边界 |
| --- | --- | --- |
| 顶层 system 字符串或 text blocks | 最前面的 system message | 保持原文顺序；不能混进普通 user 文本 |
| user/assistant text | 同角色 content | 非 text block 不得静默丢弃 |
| tools `{name,description,input_schema}` | tools `[{type:"function",function:{name,description,parameters}}]` | JSON Schema 不可转为普通说明文本；typed/server tools 需另行实现 |
| assistant tool_use `{id,name,input}` | assistant tool_calls；function.arguments 为 JSON 字符串 | 保留 id；input 必须是对象；不要二次 JSON 编码 |
| user tool_result `{tool_use_id,content}` | role=tool、tool_call_id、content | 在对应 assistant 之后；多个结果逐项保留；后续 user 文本单独放回 user |
| tool_result.is_error | 通过明确的本地契约保留错误标记及原文 | OpenAI tool message 没有等价 is_error 布尔位；不能悄悄当成功 |
| max_tokens、stop_sequences | max_tokens、stop | 仍受已加载模型真实 context/output 限制 |
| tool_choice auto/any/tool/none | auto/required/指定function/none | 只有后端实际支持才映射；未知控制应明确报错 |

Anthropic 官方定义 `tool_use.input` 为对象、tool_result 使用原 id、工具结果紧邻调用且位于 user 内容前部；错误以 is_error 表示。adapter 不执行 Bash/Edit 等 Claude Code 工具，仍由 Claude Code 在其权限流程中执行。[Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) 工具 schema 使用 name、description、input_schema；有 type 的原生/服务端工具不是普通 function 定义。[Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools)

建议首版显式支持 text + 普通客户端 function tools，其他块明确报 unsupported，而不是“全部兼容”。对 tool_result 错误可采用固定 JSON 文本封装 `{is_error:true,content:...}`，但必须在工具回合测试中证明模型能识别；这只是本地契约建议，不是标准无损等价。

## 响应、thinking 与 SSE

- OpenAI content → Anthropic text block；OpenAI tool_calls 的 JSON arguments 必须完整解码成 tool_use.input，空/损坏 JSON 返回错误，不能编造 `{}` 后执行。
- finish_reason：stop → end_turn、length → max_tokens、tool_calls → tool_use；未知值或 content_filter 不得默默冒充自然完成。
- 首版建议关闭模型 reasoning（后端确实支持时），拒绝 thinking enabled/adaptive 及已有 thinking/redacted_thinking 历史，明确说明尚未实现。不要伪造 Anthropic signature，也不要把 reasoning_content 当普通答案混发。Apple 当前请求结构不接收 reasoning_content，使有签名 thinking 的往返更不能宣称无损。
- Anthropic SSE 为 message_start → content_block_start/delta/stop → message_delta → message_stop；tool input 使用 input_json_delta；thinking 有 thinking_delta/signature_delta。OpenAI SSE 的 `[DONE]` 不能直接透传为 Anthropic 完成事件。必须按块 index 维护状态，按 tool-call index 拼 arguments，遇 UTF-8/网络分块不能逐 TCP 包直接 JSON.parse。usage 只按完整请求记一次，不能把累计 output_tokens 逐 delta 相加。[Anthropic Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming)

为降低首版复杂度，可先请求后端 `stream:false`，再输出语义完整的 Anthropic SSE 事件；这不是真正逐 token 低延迟流式，首 token 延迟等于后端完整生成耗时，应公开说明。对客户端取消需中止后端，不允许后台继续生成后伪报已取消。真实流式后续再实现。

本地 usage 应来自模型 tokenizer/后端，缺失则明确标记未知，不用字符数冒充 token 数。对 DeepSeek 的计费统计与本地模型 token 统计分开，不能把本地 token × DeepSeek 单价计为已经省下的实际扣款。

## 不加载模型的验收清单

本稿未运行测试；下面供实现阶段以固定 fake upstream fixture 验收，不发真实模型请求：

1. system + 多轮 text 原文与顺序完整；Unicode/换行正确。
2. assistant 含 text 和两个 tool_use；随后 user 同时含两个 tool_result + text；id、schema、JSON 类型、顺序保持。
3. is_error、空结果、未知 id、重复 id、损坏 arguments、unsupported 图片/thinking/server tools：得到明确结果或错误，零静默丢弃。
4. stream 与非 stream 最终 Message 语义一致；完成原因与 usage 一致；SSE 无 OpenAI `[DONE]` 外泄。
5. 超限、上游 4xx/5xx、中途断流、取消：不可合成正常 message_stop 冒充成功；日志不含 auth header、key、请求正文。
6. loopback 默认监听，模型 ID allowlist，单 worker/低并发，后端不可用则明确失败；不自动 fallback 到收费 DeepSeek。

这仅验协议转换。真实 Core AI 推理、ctx/内存、ANE 落点、Claude Code 主 Agent 和编码质量需分开验收；本轮研究不执行这些负载。

## MCP/Hook 备选：准确接口边界

若以后目标回到“强模型继续主力、本地检索/筛选减少输入”，stdio MCP 是独立备选。静态配置示例，仅当该程序实际实现 MCP 时才成立：

```sh
claude mcp add --transport stdio --scope local coreai-context -- /absolute/path/coreai-context-mcp
claude mcp add-json coreai-context '{"type":"stdio","command":"/absolute/path/coreai-context-mcp","args":[]}' --scope local
```

add-json 传单个 server 对象，不带 mcpServers 外壳；`--` 后是服务命令。local scope 为当前项目私有，project scope 为项目 `.mcp.json`。普通 HTTP 聊天 server 不能直接被当作 MCP。[Claude Code MCP](https://code.claude.com/docs/en/mcp) stdio stdout 只能包含 MCP JSON-RPC 消息，诊断走 stderr。[MCP transport spec](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#stdio)

截至本日官方 Hooks：PreToolUse.hookSpecificOutput.updatedInput 改调用参数；PostToolUse 的 additionalContext 只追加，普通 stdout 不透明替换原结果；updatedToolOutput 可以替换任意工具结果，但值必须匹配输出 schema；旧 updatedMCPToolOutput 只处理 MCP。内置工具 schema 不匹配会继续使用原结果。工具已执行的副作用不会撤销，遥测也可能已采集原输出。需核对实际 CLI 版本并用无模型 fixtures 验证再启用。[Claude Code Hooks](https://code.claude.com/docs/en/hooks#posttooluse-decision-control)

## 若以后增加 DeepSeek 透传计费模式

该模式应与纯本地服务显式分开；默认不转发、不携带云 key，也不自动收费 fallback。账号 A、B 分别归因（A 17 亿/112 元，B 34 亿/375 元，均为用户自述；主力 Flash、Pro 分析）。

计费代理逐请求存 task_id、匿名 account_id、model、时间/价格版本、状态、延迟、usage、重试关联，不存密钥/代码/对话正文。DeepSeek Messages 以最终 message_delta.usage 为准：input_tokens 为 miss，cache_read_input_tokens 为 hit，cache_creation_input_tokens 当前 0；不与 message_start 相加。[DeepSeek compatibility](https://api-docs.deepseek.com/guides/anthropic_api/) 中途无 message_stop 属未完整响应，不能写零费用；thinking/tool blocks 与 opaque signature 续传不可乱删。[DeepSeek Messages API](https://api-docs.deepseek.com/api/create-message/)

```text
请求token费用 = (miss × miss单价 + hit × hit单价 + output × output单价)/1e6
任务费用 = 所有请求费用之和 + 搜索/抓取等额外项目
```

模型、峰谷与币种逐请求匹配官方价表；旧月度数据不能强套今日价。账单核对赠送余额、充值余额、并行会话和其他调用；Claude Code 界面成本是估算。[DeepSeek 人民币价表](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) [Claude Code costs](https://code.claude.com/docs/en/costs)

真正省钱需同任务、同验收测试比较基线与方案，计入重试/补读/升级；分别报告成功率、完成任务费用、耗时和本地资源。只压缩字符或安装 MCP 不等于少扣款。DeepSeek 前缀缓存依赖完整 prefix unit，重写旧历史可能增 miss；因此优先处理新增工具输出并冻结已发送历史。[DeepSeek context caching](https://api-docs.deepseek.com/guides/kv_cache/)
