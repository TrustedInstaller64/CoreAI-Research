# Qwen3-0.6B / Core AI 本地部署与试用

更新日期：2026-11-04。项目研究和开发交接总入口：[PROJECT_HANDOFF.md](../../PROJECT_HANDOFF.md)。本机为 Apple M1、16 GiB 内存、macOS 27.0.1，部署时使用 Xcode 27.2。

**已完成完整 Qwen3-0.6B 的静态 FP16 部署，当前默认版本为 256 tokens 上下文、10 个推理函数，每次最多生成 96 tokens。用户已手动对话，并在 asitop 观察后反馈“确实使用ANE了”。** 这记录了用户对 ANE 参与的实机确认；没有保存 asitop 截图或 Instruments 算子轨迹，不能据此声称全 ANE、无 GPU 回退或确定的 ANE 计算占比。

用户已取消本轮跑分和 Instruments 采样，不再自动执行。当前没有正式的 CPU/GPU 占用、推理峰值内存、首 token 延迟或并行开发影响测量。

## 当前状态与证据

[2026-11-04 19:05:26 交接快照](evidence/handoff-state-2026-11-04.json)由只读状态请求与已有日志生成，没有额外发起推理。快照记录：

- 网页和 `/ready` 返回 200，模型 `qwen3-0.6b` 状态为 `ready`、`busy=false`、上下文上限 256。
- 模型服务累计处理用户手动对话 **3 个请求、204 个输出 tokens**；累计输入为 412 tokens，存在前缀缓存命中。
- 快照时 cache 为 255/256 tokens，说明短上下文已经接近容量；这不是永久服务状态。
- 用户 asitop 确认原话已记录。快照中的 PID、就绪状态和累计计数只对应该采集时刻，不保证阅读本文时服务仍在运行。

快照和 [server.log](logs/server.log)保留了三次手动对话的日志摘要，包括生成速率 36.5、43.9、43.6 tokens/s。这些是不同输入、输出长度和缓存条件下的运行日志，**不是受控跑分、性能承诺或 ANE 占比测量**；`/v1/stats` 中的平均值也只描述该次服务会话。

## 启动与停止

双击 [启动聊天.command](启动聊天.command)，或运行：

```sh
zsh /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/启动聊天.command
```

启动器加载模型，等待 `/ready`，再启动网页并打开浏览器。网页为 [http://127.0.0.1:8765](http://127.0.0.1:8765)，模型 API 为 [http://127.0.0.1:8766/v1](http://127.0.0.1:8766/v1)。两项服务都只监听本机；启动本身不会发送聊天请求。若端口已占用，启动器退出，不会覆盖已有进程。

不自动打开浏览器时，直接使用 Python 入口；`.command` 包装器不转发命令行参数：

```sh
/Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/venv/bin/python \
  /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/start_chat.py \
  --no-browser
```

在启动终端按 **Ctrl+C**，启动器会结束模型和网页子进程，释放其资源。也可双击 [停止聊天.command](停止聊天.command)，或运行：

```sh
zsh /Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/停止聊天.command
```

停止脚本核对 `logs/server.pid` 对应的可执行路径后，向模型服务发送 TERM，由仍在运行的启动器收尾网页服务。PID 缺失或进程不匹配时不会停止其他进程。只关闭浏览器不会卸载模型；没有配置开机启动或常驻守护服务。

实际入口见 [start_chat.py](start_chat.py)：

| 项目 | 当前值 |
| --- | --- |
| 可执行文件 | `cache/swift-build/out/Products/Release/llm-server` |
| 默认模型 bundle | `models/qwen3-0.6b-static-fp16-ctx256` |
| 模型参数 | `--variant static-shape --server-model-name qwen3-0.6b` |
| 生成参数 | `--no-thinking --max-tokens 96 --temperature 0.7` |
| 服务参数 | `--port 8766 --max-queue-depth 1 --verbose` |
| 启动器可选参数 | `--no-browser`、`--model PATH`、`--max-tokens N` |
| 就绪等待上限 | 900 秒，即 15 分钟 |

`--max-tokens` 只改变传给模型服务的启动参数；[网页代理](web/server.py)每次聊天仍固定发送 `max_tokens=96`。更换 `--model` 不会自动调整网页模型名、生成上限或短上下文界面约定。

## 模型资产与首次加载经过

源模型为官方 `Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`；Apple `coreai-models` 固定提交为 `7fd2063f3ceeba2df21f22eb844e920673aaa1fa`。采用 iOS 静态形状导出，在 Mac 上使用 static-shape 引擎与 ANE 偏好；这里的 iOS 是导出实现名称。完整保留模型 **28 层和全部参数**，没有以裁剪层数换取启动成功。

计算精度为 FP16，未执行 K-means 权重量化，embedding 保留官方默认 INT8 压缩。因此“FP16 部署”不表示 bundle 内每一项存储都是纯 FP16。tokenizer 已嵌入两个 bundle。

| 项目 | 当前默认 ctx256 | 保留的旧 ctx2048 |
| --- | ---: | ---: |
| 上下文上限 | 256 tokens | 2048 tokens |
| 推理函数数 | 10 | 28 |
| bundle 字节数 | 1,050,931,926 | 1,060,329,949 |
| 导出耗时 | 155.28 秒 | 164.07 秒 |
| 导出最大 RSS | 3,385,556,992 bytes | 2,967,552,000 bytes |
| 导出峰值 physical footprint | 3,931,246,552 bytes | 4,173,926,600 bytes |
| 首次加载结果 | 18:55:04 启动、18:58:30 监听，约 206 秒 | 15 分钟内未完成，启动器超时停止 |

函数数减少来自静态上下文/形状组合减少，不是模型只剩 10 层。**导出内存与耗时属于转换阶段，206 秒属于加载阶段，都不能当成推理性能。** 当前 10 个函数的加载结果在 [服务日志](logs/server.log)中；导出数据分别见 [ctx256 日志](logs/export-ctx256.log)和[ctx2048 日志](logs/export.log)。[environment-and-export.json](evidence/environment-and-export.json)记录的是旧 ctx2048 导出，当前资产大小和 metadata 以交接快照为准。

ctx2048 超时记录见 [server-ctx2048-timeout.log](logs/server-ctx2048-timeout.log)。停止 `llm-server` 后，系统以 root 运行的 `ANECompilerService` 曾继续编译；用户通过 macOS 管理员授权窗口取消了该次残留任务。**启动器只能清理自己创建的子进程，不能保证终止独立的系统 ANE 编译服务。** 今后首次特化超时后若仍有持续资源占用，应先核对进程和日志；需要取消系统编译服务时，由用户确认对应任务并授权管理员操作。不要把常规停止脚本视为可清理所有编译任务，也不要仅因一次超时判定模型永远不受支持。

## 资源与使用边界

- 默认 256 tokens 是模型总上下文容量，聊天模板、历史消息、当前问题和生成都消耗容量；每次最多 96 个输出 tokens，不保证每次都有足够剩余空间。建议简短单轮问题，超限后清空页面或缩短输入。
- 页面每次最多携带最近 6 轮成功对话，但保留 6 轮不代表 256 tokens 能容纳它们。页面历史仅在 JavaScript 内存中，刷新/清空即消失；模型服务自身仍有缓存与日志。详细行为见 [web/README.md](web/README.md)。
- `--max-queue-depth 1` 是队列参数，不是 CPU、内存或 ANE 功耗硬限制。当前没有配置进程内存上限或 CPU 配额；首次特化可能明显占用资源。
- ANE preference 允许其他计算单元参与。输入准备、采样和调度也有 CPU 工作；统一内存、带宽与散热仍可能影响开发任务。
- 这是 0.6B 短上下文本地原型；回答质量、大模型替换和并行开发体验没有完成系统评估。日志中的单次速度不能外推到更大模型、长上下文或其他机器。
- `measure_request.py`、Instruments 和正式跑分本轮未执行，已按用户指示取消；不存在需自动恢复的测量任务。

## 离线依赖与迁移

本轮依赖从已有 119 个文件离线安装/解包，没有新增模型或依赖下载。原下载预算约 1.788 GB，低于十进制 3 GB 上限；该数字不是当前部署目录大小或内存上限。新增磁盘占用来自 venv、Swift 依赖解包、构建缓存及两个导出 bundle。来源和校验见 [下载 README](../../downloads/qwen3-0.6b/README.md)。

三个上游源码目录保持原样，`swift-workspace` 是独立构建副本；其 365 个 Swift 源文件最初与上游一致，Package manifests 改为本地 `swift-deps` 路径，并移除未启用的 Xet/YAML/文档/benchmark 可选依赖。[离线准备记录](swift-offline-preparation.json)和[依赖图](swift-offline-dependency-graph.json)保存了该处理。首次构建因沙箱阻止 `dsymutil` 失败，相同离线构建在允许系统构建工具访问后完成，见[构建日志](logs/build-server.log)和[完成日志](logs/build-server-finish.log)。构建脚本显式使用 `--jobs 2`；正常启动已构建服务不需要重跑准备或构建。

当前目录不是直接搬到任意 Mac 即用的安装包：

- 启动脚本相对自身位置寻找模型和二进制，但 `venv/bin/python3.12` 链接到 `/opt/homebrew/opt/python@3.12/bin/python3.12`；`pyvenv.cfg` 也保留本机 Python 3.12.5 路径。
- Swift package manifests 包含 `/Users/TrustedInstaller/Documents/CoreAI/deployment/qwen3-0.6b/swift-deps/...` 绝对路径；目录移动后重新构建前必须修复或重新生成这些路径。
- `prepare_swift_offline.py` 依赖根目录的 `coreai-models` 与 `downloads/qwen3-0.6b`，并会刷新构建副本和 manifests；不能把重跑它当作无副作用的状态检查。
- 目标设备需要兼容的系统框架和本地依赖，可能重新特化；现有 `.aimodel`、二进制和缓存不构成跨机器可复用承诺。当前系统、硬件和导出组合之外的结果需要重新验证。

## 证据入口

- [主交接文档](../../PROJECT_HANDOFF.md)：研究结论、当前开发状态和后续工作边界。
- [只读交接快照](evidence/handoff-state-2026-11-04.json)：服务状态、用户请求计数、两组资产 metadata、日志摘要和用户 ANE 确认。
- [环境与旧 ctx2048 导出记录](evidence/environment-and-export.json)、[ctx256 导出日志](logs/export-ctx256.log)、[当前服务日志](logs/server.log)。
- [首次特化线程采样](evidence/startup-sample.txt)：只证明当时编译器等待 ANE 编译服务，不是模型推理轨迹。

## 命令行聊天（实验）

新增 [coreai](coreai)（Swift 源码在 [swift-cli](swift-cli)），复用现有 `llm-server`，不需要网页。采用 Ollama 风格：`run`、`chat`、`build`、`list`、`ps`、`show`、`stop`、`serve`；输入提示为 `You>>> `；模型可用 `qwen3-0.6b` 等短名选择。`coreai build qwen3-embedding-0.6b --ctx 1024` 仍调用 Python 导出器，可构建 FP16 embedding bundle，带实时 debug 和资源面板。日常只需 `./coreai run qwen3-0.6b "你好"`。用法和限制见 [README-cli.md](README-cli.md)。
