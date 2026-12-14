# Core AI 项目协作规则

更新：2026-12-01。适用于本目录及本地开发工作；子仓库另有规则时，在进入该子树修改前阅读。用户当前明确指示和已有授权优先于本文的项目默认约定；发现冲突时先解释具体冲突，继续不受影响的工作。

## 项目目标与当前基线

主线是 **Core AI 实际使用 ANE，并尽量给日常开发保留 CPU/GPU 和内存**。允许必要主机工作与部分回退。MLX/Metal 能运行模型，不等于完成本项目的 ANE 目标。

2026-11-04 已验证的基线是完整 Qwen3-0.6B、静态图、256 tokens 上下文、FP16 计算与默认 INT8 embedding。用户手动对话并用 asitop 确认 ANE 参与；没有全算子 ANE、无 GPU 回退或正式资源跑分结论。Bonsai2、SSD 分层、ANE 检索／压缩降费服务均未实现。

这是一份开发入口，不是实时服务状态表。模型路径、版本、启动命令和历史结果以 [PROJECT_HANDOFF.md](PROJECT_HANDOFF.md)、实际脚本及带时间的证据为准。

## 每次开始任务

1. 明确本次是研究、文档、代码修改、部署还是实验；依据用户已有授权推进，不为普通可逆修改重复询问许可。
2. 初次接手阅读 [项目交接](PROJECT_HANDOFF.md) 的当前成果、约束和版本部分；后续只读与任务相关的章节。
3. 修改前检查目标目录的规则、实际文件与已有变更；同目录的其他聊天可能同时写文件。保留他人修改，按文件或模块划分并行工作。
4. 根据下表读取对应规范，完成该变更所需的最小有效验证；需要重负载的步骤与轻量编辑分开处理。

| 任务 | 必须读取的资料 |
| --- | --- |
| 修改代码、依赖、配置或整理交接 | [开发流程与约束](docs/DEVELOPMENT.md) |
| 判断完成、修复正确性、模型可用性或 ANE/性能结果 | [验证与证据标准](docs/VALIDATION.md) |
| 下载、导出、编译、加载新模型、扩上下文、量化、性能／费用实验 | [实验与资源规则](docs/EXPERIMENTS.md)，再读交接中的实际配方 |
| 运行或修复聊天 | [部署说明](deployment/qwen3-0.6b/README.md)、[页面说明](deployment/qwen3-0.6b/web/README.md) |
| Bonsai2、AirLLM、Strata、SSD 适配 | [兼容性研究](CoreAI-LLM-Bonsai2-Feasibility.md)、[ANE 研究](CoreAI-ANE-Feasibility.md) |
| 内存容量、wired limit 或 swap | [16 GiB 容量研究](Mac-16GiB-Model-Capacity.md)；其中容量数字是估计 |
| Claude Code / DeepSeek、代码检索、压缩或 API 降费 | [降费研究](CoreAI-Coding-API-Cost-Reduction.md)；先分清已知配置、实际请求和账单 |
| 调用 Windows teacher 服务器（47k teacher、teacher shard、批量重推理） | [NUMA 运行说明](research-evidence/bge-m3-2026-11-11/docagg/NUMA.md)；先跑 `diagnose_numa.ps1` 核对 processor groups 与节点映射 |

## 必须保留的边界

- 下载沿用**累计十进制 3 GB** 上限，已下载部分占用预算。新增文件先核对账本和完整依赖；预计超过时先汇报并等待用户决定。删除本地文件不会恢复已消耗的下载预算。
- 用户已取消此前部署轮次的跑分和 Instruments。接手、写文档或健康检查不会自动恢复这些任务；以后用户明确要求测量时，按新的范围执行。
- 当前任务是文档、静态研究或轻量修复时，保持已有模型和其他项目的运行状态；不顺带启动推理、重编译、升级系统或扩大模型。
- 保留已成功的 ctx256 成品。实验输出使用新目录；启动新任务前核对端口、进程身份和已有任务，避免重复加载。
- ANE 偏好、编译器活动、HTTP 200 与用户观察是不同证据。报告必须写清来源；只有实际取得更强证据后才能扩大结论。
- 现有本地聊天保持 loopback、离线模型和本地 tokenizer。扩展远程访问、引入收费 API 或上传项目数据，应属于用户明确的任务范围。
- Windows teacher 服务器 `Delta-me13` 是双 NUMA：2×Xeon Gold 6138、80 逻辑 CPU、2 个 processor group（40+40；group0=NUMA0、group1=NUMA1，mask 均为 `0xFFFFFFFFFF`）。调用该服务器跑重任务时，必须按 NUMA 节点/processor group 拆分 worker：每个 worker 绑定自己的 group、加载本地模型副本、处理不重叠分片，并用 Task Scheduler/session 0 保证 SSH 断开后继续。不得用单 worker `run_teacher47k_service.ps1` 或未适配 >64 的 `run_teacher47k_numa.ps1` 直接跑长任务。当前 47k teacher 是用户已确认的例外，保持运行至完成，不因 NUMA 改造停止它。

## 修改时最容易踩的坑

- 三个 Apple 克隆是固定研究基线（其中 `coreai-models` 内的 BGE-M3 自研源码与测试共 4 个文件已 1:1 镜像至顶层 [coreai-models-overlay/](coreai-models-overlay/README.md)，可通过 `sync_overlay.py` 校验/同步）；根目录是本地 Git 仓库（当前分支 `bge-m3-fp16-experiments`，3 个本地提交、无远端、未 push）。具体源码修改与隔离方式见开发规范，不自动初始化、拉新 main 或覆盖他人工作。
- `swift-workspace` 是构建副本；重跑 `prepare_swift_offline.py` 会重新复制源码和 manifests。先保存开发改动。
- venv 包并非全部从克隆源码动态加载。`coreai-models` 非 editable 安装；另两库运行时使用固定 wheels。改源码后先确认实际加载来源。
- 当前 256 是总上下文；网页固定最多生成 96 tokens，server 的 96 只是可被 API 覆盖的默认值。
- 首次模型特化可能很重。启动器超时或停止后端，不保证系统 `ANECompilerService` 的任务已取消；按验证规范核对，不对旧 PID 或全部系统服务直接发信号。
- 导出器可能在转换后才检查输出重名；实际配方中的前置检查应保留。Swift 的构建并发不等于 ANE 编译并发。
- `Win32_NumaNode` 在 `Delta-me13` 上不可用；NUMA 映射只能靠 kernel32 `GetNumaNodeProcessorMaskEx`。`SetThreadGroupAffinity` + `Process.Start` 不能把子进程强制放进单个 processor group；group-aware 启动需要 `CreateProcess` + `STARTUPINFOEX` 的 `PROC_THREAD_ATTRIBUTE_GROUP_AFFINITY`。改服务器脚本前先读 [NUMA.md](research-evidence/bge-m3-2026-11-11/docagg/NUMA.md) 并核对实测拓扑。

## 交付

用中文说明结果、变更文件、实际执行的检查、未执行项及其原因。将研究判断、运行事实、用户观察和估算分开。必要状态更新写入对应文档，不把整份交接报告复制进本文件。

文档改动核对链接和命令语法即可，不为此运行模型。代码改动按 [验证规范](docs/VALIDATION.md) 收尾；没有执行的重负载验证如实标注，完成已获授权且不受阻的其余工作。
