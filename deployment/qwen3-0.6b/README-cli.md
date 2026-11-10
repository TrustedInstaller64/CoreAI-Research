# CoreAI 命令行聊天（实验）

`coreai` / `coreai_cli.py` 是一个 Ollama 风格的本地 CLI，直接复用现有 `llm-server` 的 OpenAI 兼容接口。它只使用 Python 标准库，不需要网页，也不修改 Apple Swift 源码。

## 启动

```sh
cd /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b

# 方式一：一个命令启动服务并进入聊天
./coreai chat --auto-start --log-level info

# 方式二：前台启动服务，另开终端聊天
./coreai serve --log-level info
./coreai chat --log-level debug
```

默认模型是 `models/qwen3-0.6b-static-fp16-ctx256`，默认服务地址 `127.0.0.1:8766`。首次加载可能约 206 秒；`chat --auto-start` 会等待 `/ready`。

## 常用命令

```sh
./coreai run "用一句话介绍你自己" --log-level info
./coreai run --prompt-file question.txt --max-tokens 96
echo "用三句话介绍杭州" | ./coreai run -
./coreai chat --system "你是简洁的中文助手。" --max-tokens 96
./coreai status
./coreai list
./coreai stop          # 只停止本 CLI 通过 serve/--auto-start 启动的进程
```

聊天内命令：`/clear`、`/stats`、`/system <text>`、`/help`、`/exit`。

## 日志级别

所有命令都支持：

```sh
--log-level debug|info|warning|error
--log-file logs/coreai-cli.log
```

日志写到 stderr，助手回复写 stdout；`--log-file` 会额外追加到文件。推荐先用 `--log-level debug` 排查连接、SSE、token 统计问题，再用 `info` 正常使用。

## 启动报 `Error: nilError`

这通常是 Core AI 特化缓存不一致（例如长上下文/大模型编译被中断）。用 `--clear-cache` 强制重新特化：

```sh
./coreai chat --auto-start --clear-cache --log-level info
```

ctx256 重新特化实测约 213 秒；完成后会重新生成缓存。若仍失败，再检查内存、swap 和 `logs/cli-server.log`。

## 限制

- 默认上下文是 ctx256；网页的 96 token 生成上限不适用于直连 8766，CLI 默认 `--max-tokens 96`，可覆盖，但总上下文仍是 256。
- 失败消息不会加入历史；流式响应没有 usage，CLI 用 `/v1/stats` 前后差值估算 token。
- `--server-verbose` 会让服务日志包含 token IDs；只在调试时启用。
- 当前 `qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01` 已导出但首次加载因内存/swap 阈值停止，不是可用默认模型。
- `serve` 只启动模型服务，不启动网页；Ctrl+C 停止自己启动的服务。`stop` 不会杀外部服务，也不会碰系统 `ANECompilerService`。
