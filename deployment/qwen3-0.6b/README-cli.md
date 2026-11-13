# CoreAI 命令行聊天

`coreai` 是 Ollama 风格的本地 CLI，直接复用现有 `llm-server` 的 OpenAI 兼容接口。主体代码在 [swift-cli](swift-cli)，不需要网页，也不修改 Apple Swift 源码；只有 `build` 目标仍调用 Python 导出器。

首次使用在 `deployment/qwen3-0.6b` 下编译：

```sh
swift build -c release --package-path swift-cli
```

## 快速开始

```sh
cd /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b

# 一次性提问
./coreai run qwen3-0.6b "用一句话介绍你自己"

# 进入交互聊天
./coreai run qwen3-0.6b

# 省略模型则使用默认的 qwen3-0.6b（ctx256）
./coreai run "用一句话介绍你自己"

# 从 stdin 读取
echo "用三句话介绍杭州" | ./coreai run
```

交互模式的输入提示是 `You>>> `。输入 `/bye` 或 Ctrl+D 退出。

第一次启动会自动加载模型；ctx256 首次特化约 206 秒。服务在退出聊天后**保留在后台**，避免每次重新加载。停止：

```sh
./coreai stop
```

## 命令

| 命令 | 作用 |
| --- | --- |
| `coreai run [model] [prompt...]` | 有 prompt 时一次性回答；无 prompt 时交互聊天；省略 model 用默认模型 |
| `coreai chat [model]` | 总是进入交互聊天 |
| `coreai list` | 列出本地完整模型 bundle，`*` 为默认 |
| `coreai ps` | 查看正在运行的模型、上下文和缓存 |
| `coreai show [model]` | 显示模型路径、大小、来源和状态 |
| `coreai build <target>` | 构建 embedding 等 Core AI 模型，带实时 debug/资源面板 |
| `coreai embed [model] [text...]` | ANE 特化并生成 embedding；`--check` 只检查图和特化 |
| `coreai stop [model]` | 停止 CLI 启动的模型服务 |
| `coreai serve [model]` | 前台运行服务，Ctrl+C 停止（调试/手动管理时用） |

模型名可以直接写 `qwen3-0.6b`，也可以写 bundle 全名或 tag：

```sh
./coreai run qwen3-0.6b-ctx32768 "你好"
./coreai run qwen3-0.6b:32768 "你好"
```

`qwen3-0.6b-ctx32768` 已在 2026-11-10 用外置 Core AI 缓存和外置 TMPDIR 成功加载并完成短请求：约 37 分钟到 ready，52 个静态函数，llm-server 缓存新增约 39 GiB；32k 长 prompt 尚未验证，不建议作为日常默认。`qwen3-0.6b-ctx2048` 的首次加载曾超时，也不建议日常使用。

### 1.7B 已导出但运行失败

完整 bundle 已导出到 `deployment/qwen3-1.7b/models/qwen3-1.7b-static-fp16-ctx256`（ctx256，2.93 GiB），但 static-shape 首次图执行失败：服务会显示 `ready`，请求却返回空内容；runner 报 `underlying=0x15`。`coreai list` 将其标记为 `runtime-failed`，运行时会打印警告。

分块实验资产仍可做 CPU-only 验证，但不能作为聊天模型。完整导出与失败证据见 [RESULTS.md](../qwen3-1.7b/RESULTS.md)。

## 常用选项

日常只需要：

```sh
--system "你是简洁的中文助手。"
--max-tokens 96
--thinking             # 聊天模型启用 thinking；embedding 目标不支持
--clear-cache          # 启动时清特化缓存，修复 nilError
```

服务地址、启动等待时间等通过环境变量配置，不再暴露为命令行参数：

```sh
export COREAI_HOST=http://127.0.0.1:8766
export COREAI_STARTUP_TIMEOUT=900
export COREAI_MODEL=qwen3-0.6b-ctx2048   # 改默认模型
```

## 构建 Qwen3-Embedding-0.6B

```sh
./coreai build qwen3-embedding-0.6b --ctx 1024
```

- 自动从 ModelScope 下载 `Qwen/Qwen3-Embedding-0.6B`（约 1.21 GB）并校验 SHA256。
- 导出 FP16、last-token pooling、L2 normalize 的 embedding bundle。
- 输出：`models/qwen3-embedding-0.6b-static-fp16-ctx1024`。
- 构建过程打印 `[debug]` 阶段日志；终端底部有方块进度条、已用时间和 RSS/swap/磁盘/CPU/ANE 图形。
- 先看计划不下载/加载：`./coreai build qwen3-embedding-0.6b --dry-run`。

**Embedding 没有 Thinking。** `--thinking` 只对聊天模型有意义；对 embedding 目标会直接报错。Qwen3-Embedding 的“满血版”指完整 FP16 权重、1024 维、不做权重量化。

### 32768 完整上下文

embedding 的 32768 不能按单张全序列图构建：当前 `SDPA` 会为 16 个 head 物化 `[1, 32768, 16, 32768]` 的分数张量，FP16 约 32 GiB，16 GiB 机器必然 OOM。32768 版本必须使用分块 prefill：

```sh
./coreai build qwen3-embedding-0.6b --ctx 32768 --query-len 256
```

- 输出：`models/qwen3-embedding-0.6b-static-fp16-ctx32768-q256`。
- KV cache 容量仍是 32768；每张静态图只处理 256 个 query token。
- 2026-11-11 实测构建进程 RSS 峰值约 6.0 GiB，swap 稳定在 0.2 GiB；主要占用是 3.5 GiB KV 样本、1.2 GB FP16 权重和导出中间量。仍建议关闭 CCHaha，在裸 Terminal 运行。
- 运行时按 256 token 分块循环，维护 KV cache，并在最后一个 chunk 取 last-token 向量。
- 如果构建仍触发内存压力，改用 `--query-len 64`（输出名带 `-q64`），chunk 数变为 512，但单图内存更低。

### Embedding 推理（ANE）

```sh
./coreai embed --check
./coreai embed "你好，世界"
./coreai embed --instruction "retrieval query" "你好，世界"
```

- `--check` 加载 `.aimodel`，以 `SpecializationOptions(preferredComputeUnitKind: .neuralEngine)` 触发 ANE 特化，只打印函数、输入、state 和输出描述，不做推理。
- 有文本时按 `query_chunk_size` 分块 prefill，输出 1024 维 L2 归一化向量的 JSON 数组；token 数、chunk 数、加载/推理耗时写到 stderr。
- 首次特化会写入外置 `coreai-cache`，可能耗时较久。32768 bundle 的推理会分配约 3.5 GiB KV cache，建议关闭 CCHaha，在裸 Terminal 运行。
- 现有 `ModelStructure` 会因为函数名是 `embed` 而把图判为 dynamic；CLI 明确强制 NeuralEngine，避免误走 GPU。

大内存构建必须在关闭 CCHaha 的裸 Terminal 中运行。

## 聊天内命令

```text
/bye     退出
/clear   清空客户端历史（不重置服务端缓存）
/stats   显示服务端统计
/system <text>  设置系统提示
/model   显示当前模型
/help    帮助
```

## 启动报 `Error: nilError`

通常是 Core AI 特化缓存不一致。用 `--clear-cache` 强制重新特化：

```sh
./coreai run qwen3-0.6b --clear-cache
```

ctx256 重新特化实测约 213 秒。若仍失败，再检查内存、swap 和 `logs/cli-server.log`。

## 限制

- 默认上下文是 ctx256；CLI 默认每次最多生成 96 tokens，可用 `--max-tokens` 覆盖，但总上下文仍是 256。
- 失败消息不会加入历史；流式响应没有 usage，CLI 用 `/v1/stats` 前后差值估算 token。
- 只支持本机 loopback HTTP；不提供远程访问或 API key 管理。
- `coreai stop` 只停止本 CLI 通过 PID 文件识别的服务，不碰系统 `ANECompilerService`。
- `serve` 只启动模型服务，不启动网页。
- Core AI 特化缓存已移到 `/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache`，并在 `~/Library/Caches/coreai-cache` 建立符号链接；外置盘必须保持挂载，否则特化/加载会失败。

## 实现边界

- [swift-cli](swift-cli) 负责命令解析、模型目录、服务生命周期、HTTP/SSE 聊天和交互命令。
- 模型导出依赖 Python 的 `coreai-torch`，因此 `coreai build` 仍通过 `venv/bin/python coreai_build.py` 执行；进度条和资源采样也在 Python 进程中。
- 旧的 `coreai_cli.py` 保留为 Python 实现参考，可手动 `venv/bin/python coreai_cli.py ...` 运行，不再是 `./coreai` 的默认入口。
