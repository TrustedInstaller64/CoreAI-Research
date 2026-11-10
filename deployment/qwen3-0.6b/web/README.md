# CoreAI 本地聊天试用页

更新日期：2026-11-04。这是完整 Qwen3-0.6B 静态 FP16 部署的轻量本地聊天原型，当前使用 **256 tokens 上下文、10 个模型函数，每次最多生成 96 tokens**。网页服务只用 Python 标准库，不需要额外安装 Python 包，不加载 CDN 或外部资源。

用户已手动对话，并通过 asitop 观察后反馈“确实使用ANE了”。[只读交接快照](../evidence/handoff-state-2026-11-04.json)记录了当时 3 个请求、204 个输出 tokens；日志中的速度只来自这些手动对话，不属于正式跑分。没有保存 asitop 截图或 Instruments 算子轨迹，不能宣称全 ANE、无 GPU 回退或已测得 ANE 占比。本轮跑分和 Instruments 已由用户取消。

## 启动与停止

推荐使用上层启动器，一次启动模型与网页：

```sh
zsh /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/启动聊天.command
```

浏览器入口为 [http://127.0.0.1:8765](http://127.0.0.1:8765)。在启动终端按 `Ctrl+C` 会结束模型和网页服务；也可以运行 [停止聊天.command](../停止聊天.command)。**只关闭网页不会卸载模型。** 启动器、二进制路径、首次加载超时和迁移问题见[部署 README](../README.md)；完整研究与开发状态见[主交接文档](../../../PROJECT_HANDOFF.md)。

只有在 Apple Core AI `llm-server` 已启动、监听 `127.0.0.1:8766`、模型名为 `qwen3-0.6b` 时，才需要单独启动网页服务：

```sh
python3 /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/web/server.py
```

此手动方式下，按 `Ctrl+C` 只停止网页，需另外停止模型服务。不要在上层启动器已运行时再次启动网页占用 8765 端口。

## 对话行为与限制

- 对话只保存在页面的 JavaScript 内存中，刷新或清空即消失；不写入浏览器持久存储。模型服务自身的缓存和日志行为由模型服务控制。
- 每次请求最多携带最近 6 轮成功对话及当前问题；失败消息不加入后续上下文。页面内保留的历史不只限于这 6 轮。单条输入最多 2000 字符，但字符限制不是 token 预算。
- 上下文 **256 tokens** 需同时容纳聊天模板、历史、当前问题及生成，6 轮历史或 2000 字符输入很容易超限。建议简短单轮问题；超限后清空或缩短。交接快照时模型 cache 为 255/256 tokens，不代表还有完整 96 tokens 可生成。
- 使用非流式完整回复；代理固定 `model=qwen3-0.6b`、`max_tokens=96`、`reasoning_effort=none`、`stream=false`。改变 `start_chat.py --max-tokens` 不会改变网页代理的 96 tokens 请求值。
- 生成期间页面禁止重复提交；上游服务启动参数为 `--max-queue-depth 1`。这些限制不构成 CPU、内存或功耗硬上限，长时间加载或生成仍可能占用开发资源。
- 网页及模型服务都只监听 loopback。代理除静态页面外，只转发 `GET /health`、`GET /ready`、`GET /v1/models` 和 `POST /v1/chat/completions`，上游固定为本机 8766 端口；不转发 `/v1/stats`。
- 代理限制 JSON 请求体为 256 KiB、消息数为 1–32、单条内容为 1–8192 字符，仅接受 user/assistant 角色；这些校验不替代模型 token 长度检查。聊天上游等待最多 300 秒，页面等待最多 310 秒。
- 模型回复通过 `textContent` 显示，不执行 HTML。网页访问日志不记录消息正文；模型服务启用了 `--verbose`，其日志包含 token IDs 等调试内容，不能把网页的日志策略扩大为所有后端日志都不含对话信息。
- “模型服务已就绪”来自 `/ready`，只表示服务状态。当前 [index.html](index.html)仍有旧静态文案“ANE 执行状态：尚未验证”，页面没有硬件检测功能；用户 asitop 确认见交接快照，不能把这段界面文字当作实时 ANE 状态。本次交接只更新文档，未修改界面。

## 检查方式

服务已经启动后，以下请求只检查连通性，不触发聊天推理；不要为了更新文档自动启动服务：

```sh
curl --fail http://127.0.0.1:8765/ -o /dev/null
curl --fail http://127.0.0.1:8765/ready
curl --fail http://127.0.0.1:8765/v1/models
```

预期静态页返回 200、`/ready` 返回 `status: ready`、模型列表包含 `qwen3-0.6b`。服务可能在快照之后停止，应以实际返回为准。

需要由使用者主动验证对话时，可在网页发送短问题，或执行以下请求；**这会真实运行模型并增加统计计数**，不属于只读状态检查：

```sh
curl --fail http://127.0.0.1:8765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"请用一句话介绍你自己。"}]}'
```

预期响应包含 `choices[0].message.content`。HTTP 返回、页面等待时间及模型日志速度只描述对话链路，不能确认每个算子的设备落点。
