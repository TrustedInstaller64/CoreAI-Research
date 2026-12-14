# Core AI / ANE 本地 LLM 项目交接

交接日期：**2026-11-04（Asia/Shanghai）**  
原工作目录：`/Users/TrustedInstaller/Documents/CoreAI`  
当前主线：**官方 Qwen3-0.6B → Core AI 静态图 → Mac 本地对话；用户已观察到 ANE 参与推理。**

本文是当前状态的主入口。三份历史研究报告保留完整来源和源码论证，但其中“尚未下载／运行”的表述只适用于各自研究日期；状态冲突时以本文和 2026-11-04 部署证据为准。本次交接整理没有重新下载、导出、编译、发起推理或跑分。

继续开发的协作入口为 [CLAUDE.md](CLAUDE.md)，配套 [开发流程](docs/DEVELOPMENT.md)、[验证标准](docs/VALIDATION.md) 和 [实验资源规范](docs/EXPERIMENTS.md)。这些规范区分用户约束、项目默认约定与研究建议，不改变本文记录的历史验收范围。

## 阅读导航

- [1. 接手者先读：已经做成什么](#1-接手者先读已经做成什么)
- [2. 用户目标、范围和资源约束](#2-用户目标范围和资源约束)
- [3. 环境与版本固定点](#3-环境与版本固定点)
- [4. Core AI 研究结论](#4-core-ai-研究结论)
- [5. 当前部署结构和运行行为](#5-当前部署结构和运行行为)
- [6. 下载、离线安装与构建](#6-下载离线安装与构建)
- [7. 部署过程、失败记录和性能证据](#7-部署过程失败记录和性能证据)
- [8. Bonsai2、Strata、AirLLM 的研究结果](#8-bonsai2strataairllm-的研究结果)
- [9. SSD 分层为何仍是独立研发项目](#9-ssd-分层为何仍是独立研发项目)
- [10. 目录和成果索引](#10-目录和成果索引)
- [11. 迁移与继续开发](#11-迁移与继续开发)
- [12. 完整资料的阅读顺序](#12-完整资料的阅读顺序)

## 1. 接手者先读：已经做成什么

**完整 Qwen3-0.6B 已在本机通过 Core AI 成功加载并完成用户对话。用户使用 asitop 观察后明确反馈：“确实使用ANE了”。**

当前模型不是截断层的小样：保留完整 28 层和模型参数结构，采用 FP16 计算、官方静态导出路径，最大上下文缩至 256 tokens。没有执行混合 4/8-bit K-means 压缩；但 embedding 保留官方默认 INT8 表示，因此不能描述成“所有权重都未量化的纯 FP16”。

| 事项 | 当前状态 | 证据边界 |
| --- | --- | --- |
| 三个 Apple 官方项目研究与克隆 | 已完成，固定提交见第 3 节 | 不代表底层 Core AI runtime／ANE 编译器完全开源 |
| 本机 Core AI 基础 API | 已运行，能枚举 CPU/GPU/ANE | 基础探针本身不证明模型使用 ANE |
| Qwen3-0.6B 本地部署与对话 | 已完成 | 交接快照记录 3 个用户请求、204 个生成 tokens |
| ANE 参与实际推理 | **用户实机观察确认** | 无保存的 asitop 截图、无算子级 trace |
| 全部模型计算均在 ANE | 未证明 | ANE preference 允许 CPU/GPU 回退 |
| CPU/GPU 占用、推理峰值内存、开发干扰 | 未完成定量测量 | 不把转换内存或启动 CPU 数据当推理数据 |
| 推理速度 | 有服务器自动记录的对话统计 | 无标准化跑分；不能用这些数值比较模型／设备 |
| Bonsai2 → Core AI / ANE | 研究完成，适配未实现 | 未下载 Bonsai2 权重、未转换或运行 |
| AirLLM / Strata 接入 Core AI | 未实现 | 当前上游 Mac 路径没有现成 Core AI/ANE 后端 |
| SSD 逐层／分块推理 | 仅有设计分析 | 现有 runner 没有通用逐层权重换入实现 |

用户最后的验收方式是“让我对话一次，然后我 asitop 看 ANE 使用情况”。**跑分和 Instruments 已按用户要求取消，本轮不再执行，也不是接手后必须自动补跑的收尾项。**

### 立即使用

- 对话入口：[本地聊天页面](http://127.0.0.1:8765/)。
- API 基址：`http://127.0.0.1:8766/v1`，模型名 `qwen3-0.6b`。
- 已运行时直接打开页面；未运行时双击 [启动聊天.command](deployment/qwen3-0.6b/启动聊天.command)。
- 停止：启动终端 Ctrl+C，或双击 [停止聊天.command](deployment/qwen3-0.6b/停止聊天.command)。关闭浏览器页面不会卸载模型。
- 当前仅 256 tokens 总上下文，网页每次最多生成 96 tokens；用简短问题，接近上限时清空对话。
- 这是局域于本机回环地址的试用原型，没有配置开机启动、远程访问或常驻系统服务。

2026-11-04 **19:05:26 +08:00** 的只读快照中，网页与 `/ready` 返回 200，模型 `busy=false`，后台共完成 3 个请求。此状态是时间点记录，不保证迁移或重启后进程仍存活。原始记录：[handoff-state-2026-11-04.json](deployment/qwen3-0.6b/evidence/handoff-state-2026-11-04.json)。

## 2. 用户目标、范围和资源约束

核心目标是释放 CPU/GPU 给普通开发和日常使用：**必须通过 Core AI 实际使用 ANE，最好将模型主要张量计算放在 ANE；允许必要 CPU 调度及少量回退，不强制整个应用完全锁在 ANE。**

“增加模型参数量”指承载更大的模型，不是改变既有模型自身的参数数量。用户最初考虑 AirLLM / [Niko1221/Strata](https://github.com/Niko1221/Strata)，随后希望判断 Bonsai2 是否可行。落实 ANE 约束后，先用官方 Qwen3-0.6B 建立可运行基线。

已获得的授权与执行范围：

1. 克隆三个 Apple 官方仓库开展源码研究；已完成。Strata、AirLLM、Bonsai-demo 通过线上源码核查，没有额外克隆。
2. 下载 Qwen3-0.6B 与必要依赖，下载上限 **3,000,000,000 bytes（十进制 3 GB）**；超过必须先向用户汇报。已准备文件预算约 1.788 GB。
3. 最初仅下载，后续用户明确允许本地部署、安装必要依赖和实际对话，才开始安装、转换及构建。
4. 用户电量不足，要求避免继续消耗性能；后续又明确取消跑分，选择自行用 asitop 观察。
5. 长上下文首次编译超时后，用户明确授权弹出 macOS 管理员窗口停止残留 ANE 编译，再继续短上下文验证；已执行。密码没有进入聊天或脚本参数。

交接不等于授权下载 Bonsai2、升级系统、扩大上下文或进行压力测试。需要新增大文件时重新核对累计下载预算；3 GB 是下载约束，**不是当前目录大小、转换产物大小或 RAM 上限**。

## 3. 环境与版本固定点

### 3.1 本机

| 项目 | 记录 |
| --- | --- |
| 设备 | Apple M1，MacBookPro17,1 |
| 统一内存 | 17,179,869,184 bytes = 16 GiB |
| macOS | 27.0.1，build 26A434 |
| 当前 Xcode | 27.2，build 27B52 |
| 当前 Swift | Apple Swift 6.4.2，target arm64-apple-macosx27.0.0 |
| Python | 已有 `/opt/homebrew/bin/python3.12`，3.12.5 / arm64；使用项目 venv |
| 早期 Core AI 设备探针 | 返回 `h13g`，可用 CPU、GPU、neuralEngine |
| 早期 Metal 查询 | 建议最大 GPU 工作集约 11.84 GiB；不是系统可用 RAM 或硬上限 |

10 月 28/30 日研究时为 Xcode 27.1、Swift 6.4；11 月 4 日部署时已是 Xcode 27.2。**Xcode 27.2 不等于 macOS 已升级至 27.2**，当前系统仍不满足官方 Qwen3.5/3.8 配方的 macOS 27.2+ 条件。

硬件和早期探针：[环境记录](research-evidence/environment-and-repositories.json)。部署系统版本：[环境与第一次导出记录](deployment/qwen3-0.6b/evidence/environment-and-export.json)。本次交接重新读取了 OS/Xcode/Swift 和公共 SDK 接口，没有升级任何软件。

### 3.2 源码、模型与 Python 包

| 仓库 | 固定提交 | 本地目录 |
| --- | --- | --- |
| [apple/coreai-torch](https://github.com/apple/coreai-torch) | `7a18c005deb3e791ac35f201a3d955b77034e947` | `coreai-torch/` |
| [apple/coreai-optimization](https://github.com/apple/coreai-optimization) | `b2f2009ee48449cfa5bbe9e6143609077d03015b` | `coreai-optimization/` |
| [apple/coreai-models](https://github.com/apple/coreai-models) | `7fd2063f3ceeba2df21f22eb844e920673aaa1fa` | `coreai-models/` |

交接检查时三个克隆的 `git status --short` 均为空，没有改动上游源码。项目根目录本身没有 Git 仓库；新增部署脚本和文档不属于三个上游仓库的提交历史。

Qwen 来源：官方 `Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`。

关键安装版本：`coreai-core 1.0.0b3`、`coreai-torch 0.4.3`、`coreai-opt 0.3.0`、`torch 2.9.0`、`transformers 5.12.1`、`torchao 0.17.0`、`numpy 2.3.5`、`scipy 1.18.1`、`huggingface-hub 1.27.0`、`datasets 4.8.5`。完整版本以 Python 锁定清单（`downloads/qwen3-0.6b/metadata/requirements-macos-arm64-py312.txt`）和构建依赖清单（`downloads/qwen3-0.6b/metadata/requirements-build.txt`）为准。

注意三个不同版本空间：

- `coreai-optimization` 研究源码 main 是 0.3.1.dev0，运行环境安装的是固定 wheel 0.3.0。
- `coreai-models` 有 1.0.0 仓库 release，但本次使用上述 main 固定提交；其 Python 包版本与仓库 release 号不是同一概念。
- 本地 `coreai-models/python` 以非 editable 方式安装到 venv；修改源码后不会自动改变已安装包。两个其他克隆主要供研究，运行时实际使用已安装 wheels。

## 4. Core AI 研究结论

### 4.1 与 Core ML、MLX 的关系

Core AI 是 Apple 在 WWDC26 推出的端侧 AI 模型部署框架和工具链，不是某个 LLM。它通过 `AIModel`、`InferenceFunction`、`NDArray` 等接口加载并执行模型，支持 CPU/GPU/ANE；主要模型资产为 `.aimodel`，文档另有可选 AOT 编译路径。

Core ML 仍能承担传统机器学习以及生成式、带状态模型，不能说 Core ML 不支持 LLM，也不能据新框架推出就认定其失效。Core ML 的 `.mlmodel/.mlpackage` 不能未经转换就假设可由 Core AI 的 `AIModel` 直接读取。

MLX 侧重数组计算、动态图和训练／研究，已核查路径使用 CPU/GPU。它是有用的正确性参考，但单纯将模型放到 MLX 并不能达到本项目 Core AI + ANE 的目标。

完整官方来源与比较：[Apple-Core-AI-Research.md](Apple-Core-AI-Research.md)。

### 4.2 三个开源项目的分工

| 项目 | 已确认的作用 | 不能由此推导的能力 |
| --- | --- | --- |
| coreai-torch | 使用 `torch.export` 的 FX/ATen 图，转换为 Core AI IR/AIProgram | 不是任意 PyTorch 程序都可无修改转换；依赖单独发布的 coreai-core |
| coreai-optimization | PTQ/QAT、量化、K-means palettization、剪枝，graph/eager 路线与不同后端 | 支持 2-bit LUT 不意味着直接兼容 Bonsai2 packed 权重 |
| coreai-models | 模型作者实现、压缩配方、导出管线、Swift LLM 引擎、runner/server | 有支持模型不等于任意模型或形状在每台设备都可运行 |

Swift `CoreAILanguageModel` 可以实现 Foundation Models 的 `LanguageModel` 契约，并非只能使用 Apple 内置模型。自定义 Metal kernel 是 GPU 扩展机制，不能当成自定义 ANE kernel 接口。

三个仓库代码为 BSD-3-Clause，但系统 runtime、编译器和 ANE 后端不因这些仓库开源就全部开源。模型权重有独立许可；Qwen 权重许可随下载目录保存。wheel 的 macOS 26 安装标签也不代表 Core AI 系统 runtime 可在 macOS 26 运行。

### 4.3 ANE 可控范围

当前检查到的公共 `SpecializationOptions` 提供：

- `.default`
- `.cpuOnly`
- `init(preferredComputeUnitKind:)`
- 只读 `allowedComputeUnitKinds`、`preferredComputeUnitKind`
- `expectFrequentReshapes`

没有找到 ANE-only 或 CPU+ANE/no-GPU 的公共入口。10 月 30 日真实探针中：

```text
available=["cpu", "gpu", "neuralEngine"]
ANE-preferred.allowed=["cpu", "gpu", "neuralEngine"]
ANE-preferred.preferred=Optional(CoreAIDelegates.ComputeUnitKind.neuralEngine)
cpuOnly.allowed=["cpu"]
```

11 月 4 日重新读取 Xcode 27.2 SDK，公开接口仍符合上述边界；没有重新执行设备探针。[探针输出](research-evidence/ane-options-probe-output.txt)、[Apple preference 文档](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind)。

Core ML 的 `cpuAndNeuralEngine` 是另一个框架的选项，不能套成 Core AI 的开关。当前结论是：**可以构造适合 ANE 的模型并实机验收参与情况，不能靠一个公开配置保证任意模型始终完全留在 ANE。**

### 4.4 为什么当前选择静态 Qwen3

`ModelStructure` 中 `chunkedStatic` 默认偏好 ANE；`dynamic` 默认偏好 GPU 并启用频繁 reshape。Qwen3 有官方 iOS 静态作者实现。这里的 `--platform iOS` 指该模型实现／导出变体，不是“只能在 iPhone 上运行”的结论；本次已在 Mac 上成功执行这条路径。

CPU 仍承担分词、输入 token/position/mask 准备、调度、logits 处理和采样；静态引擎明确存在 CPU fallback sampler。KV bucket 扩容还会分配和复制前缀，不能误写成每个 token 都复制整个 KV。

即使所有重矩阵计算均在 ANE，应用 CPU 也不会为零。ANE 与 CPU/GPU 共享统一内存、带宽、功耗和散热条件；“ANE 有活动”不能等价成“普通开发完全不受影响”。这些影响本轮没有定量测量。

## 5. 当前部署结构和运行行为

```text
浏览器 127.0.0.1:8765
  └─ Python 标准库 HTTP 页面/固定代理（web/server.py）
       └─ 127.0.0.1:8766 Apple llm-server
            └─ CoreAILanguageModels / CoreAIStaticShapeEngine
                 └─ Core AI runtime → 系统调度 CPU / GPU / ANE
                      └─ ctx256 .aimodel + 本地 tokenizer

start_chat.py 管理模型服务与网页服务的生命周期。
```

### 5.1 当前模型配置

| 配置 | 当前值 |
| --- | --- |
| 模型 bundle | `deployment/qwen3-0.6b/models/qwen3-0.6b-static-fp16-ctx256` |
| 完整模型 | Qwen3-0.6B，28 层；未使用层数截断 |
| 作者变体／运行引擎 | iOS static shape / `static-shape` |
| 计算精度 | float16 |
| 压缩 | `--compression none`；embedding 仍为官方默认 INT8 |
| 上下文 | 256 tokens，包含模板、输入、历史和生成 |
| 生成长度设置 | 网页固定上限 96 tokens；server 默认 96，直连 API 可覆盖，上下文不足时会更短 |
| thinking | 关闭；页面固定 `reasoning_effort=none` |
| temperature | 0.7 |
| 队列上限参数 | `--max-queue-depth 1` |
| 当前 bundle 文件字节合计 | **1,050,931,926 bytes** |
| 静态函数 | 10 个；6 个 transformer + 4 个 embedding 辅助函数 |

函数为 `extend_256_8/16/64`、`prompt_opt_256_8/16/64`、`gather_embeddings_8/16/64`、`load_embeddings`。三个 query 长度来自官方静态策略，不能将 decode 简化描述为所有步骤都调用 q_len=1 函数。

本次加载日志显示每个 K/V 缓冲区为 14,680,064 bytes，二者共 29,360,128 bytes；这是当前静态 KV 缓冲区，不包含权重、embedding、编译器、其他中间张量或系统内存。

### 5.2 页面与 API

页面为本项目增加的轻量原型，Apple 模型与 Swift 推理代码没有为此改写。页面不使用 CDN，不调用云端模型，消息通过 `textContent` 显示；Python 代理限制本机 Host/Origin 与固定上游路由。

页面每次携带最近最多 6 轮成功对话及当前问题，使用非流式完整回复。历史只保存在页面 JavaScript 内存，刷新或清空后消失；这不等于后端模型缓存被立即卸载。当前 256 tokens 很容易在数轮后耗尽，6 轮只是客户端条数上限，不保证容纳 6 轮内容。

后端提供 `/health`、`/ready`、`/v1/models`、`/v1/stats`、`/v1/chat/completions` 等接口。页面代理只开放自己的固定子集，`/v1/stats` 要访问后端 8766。

server 的 `--max-tokens 96` 是默认值，不是 API 硬上限；直连请求可通过 `max_completion_tokens` 或 `max_tokens` 覆盖。页面代理则固定传 96，所以单改启动器参数不会提高网页回复长度。上述设置都不能突破已导出的 256 tokens 上下文。

网页访问日志不保存消息正文，但模型服务启用了 `--verbose`，其日志包含 token IDs 等调试信息；不要将“页面不持久化聊天历史”理解成所有后端日志都不含对话信息。

**已知 UI 遗留：**页面 HTML 仍有“ANE 执行状态：尚未验证”的旧静态文字；它不是硬件检测结果。本次仅整理文档，未修改页面代码。当前验收事实以用户 asitop 反馈为准，若以后改文字应显示“用户曾确认”，不要伪装成实时 ANE 遥测。

### 5.3 启停和轻量健康检查

```sh
cd /Users/TrustedInstaller/Documents/CoreAI
zsh deployment/qwen3-0.6b/启动聊天.command
```

或显式不自动打开浏览器：

```sh
deployment/qwen3-0.6b/venv/bin/python deployment/qwen3-0.6b/start_chat.py --no-browser
```

启动器先检查 8765/8766 是否占用，再启动模型，等待 `/ready` 最多 900 秒；模型就绪后启动网页并检查 HTTP 200。运行时任一子服务退出，启动器停止另一个服务。它没有后台自动重启或开机启动功能。

以下只读请求不会触发模型生成：

```sh
curl --fail --max-time 5 http://127.0.0.1:8765/ready
curl --fail --max-time 5 http://127.0.0.1:8766/v1/models
curl --fail --max-time 5 http://127.0.0.1:8766/v1/stats
```

停止：

```sh
zsh deployment/qwen3-0.6b/停止聊天.command
```

停止脚本验证 PID 对应的可执行文件后终止本项目后端，启动器随后清理网页。PID 文件只描述当次进程，不可跨重启照抄。服务日志追加到 `logs/server.log`；该文件包含两次加载和后续用户对话统计。

**停止边界：**启动器 15 分钟超时与停止脚本只能管理用户态子进程，不保证取消系统 root `ANECompilerService` 中已经提交的编译。此前真实出现过后端退出后编译仍继续的情况；详见第 7 节。

## 6. 下载、离线安装与构建

### 6.1 下载账本

| 类别 | 文件数 | 字节数 |
| --- | ---: | ---: |
| 模型权重、配置、tokenizer、许可证与说明 | 9 | 1,519,207,673 |
| Python 运行依赖 wheels | 73 | 219,148,966 |
| Python 安装构建 wheels | 5 | 1,920,356 |
| Swift 固定提交源码归档 | 31 | 37,155,010 |
| DLPack 子模块归档 | 1 | 190,029 |
| **总文件负载** | **119** | **1,777,622,034** |

保存的网络元数据 JSON 合计 260,611 bytes；预算为元数据等小额开销另预留 10,000,000 bytes，合计 **1,787,622,034 bytes**。预留不是实际多下载 10 MB；这些不是网络接口逐包流量。下载使用单连接、8 MiB/s 限速、不自动重试，没有重复下载模型权重。

11 月 4 日部署复用已有文件，**新增模型／依赖下载为 0**。venv、解包依赖、构建缓存和两个导出模型会增加磁盘占用，不能用当前目录大小倒推下载量。

校验已完成：模型 LFS 文件对官方 SHA256，普通文件对 Git blob SHA1；wheels 对锁文件／PyPI SHA256；Swift 归档固定提交并保存本地 SHA256，没有独立上游 SHA256 可供第二方比对。78/78 wheels 的 139 条有效依赖关系通过检查，32 个源码归档可读取。

原始材料：下载说明（`downloads/qwen3-0.6b/README.md`）、计划（`downloads/qwen3-0.6b/download-plan.json`）、实际账本（`downloads/qwen3-0.6b/download-ledger.json`）、SHA256SUMS（`downloads/qwen3-0.6b/SHA256SUMS.txt`）、依赖检查（`downloads/qwen3-0.6b/metadata/dependency-validation.json`）。

### 6.2 Python 安装方式

以下是重建说明，**当前环境已安装，不需再执行**。应在资源允许、需要迁移或重建时使用。

```sh
cd /Users/TrustedInstaller/Documents/CoreAI
/opt/homebrew/bin/python3.12 -m venv deployment/qwen3-0.6b/venv
deployment/qwen3-0.6b/venv/bin/python -m pip install \
  --no-index --find-links downloads/qwen3-0.6b/wheels --require-hashes \
  -r downloads/qwen3-0.6b/metadata/requirements-macos-arm64-py312.txt \
  -r downloads/qwen3-0.6b/metadata/requirements-build.txt
deployment/qwen3-0.6b/venv/bin/python -m pip install \
  --no-index --no-deps --no-build-isolation ./coreai-models/python
deployment/qwen3-0.6b/venv/bin/python -m pip check
```

本次安装、Core AI/PyTorch 导入及 `pip check` 已通过。导出时 torchao 提示其 C++ 扩展与所固定 torch 版本不匹配，相关扩展被跳过；没有为此擅自升级包，当前 FP16 导出成功。此成功不能外推为未来所有量化扩展均可用。

### 6.3 本地 Hugging Face cache

导出器使用官方 ID `Qwen/Qwen3-0.6B`，并强制离线；不是直接把下载目录当成任意可接受的 CLI 模型名称。`snapshot_download` 需要对应 cache 布局：

```text
deployment/qwen3-0.6b/cache/huggingface/hub/
└─ models--Qwen--Qwen3-0.6B/
   ├─ refs/main                        # 内容为固定 revision
   └─ snapshots/c1899de289a04d12100db370d81485cdf75e47ca/
      └─ 9 个文件 → downloads/qwen3-0.6b/model 中的文件
```

当前链接为绝对路径，换目录后需修复。可在新的项目根目录运行下列只操作本地文件的重建命令；它拒绝覆盖已有的非符号链接文件：

```sh
/opt/homebrew/bin/python3.12 - <<'PY'
from pathlib import Path
root = Path.cwd().resolve()
model = root / "downloads/qwen3-0.6b/model"
assert (model / "model.safetensors").is_file(), "请在完整项目根目录执行"
revision = "c1899de289a04d12100db370d81485cdf75e47ca"
repo = root / "deployment/qwen3-0.6b/cache/huggingface/hub/models--Qwen--Qwen3-0.6B"
snapshot = repo / "snapshots" / revision
snapshot.mkdir(parents=True, exist_ok=True)
(repo / "refs").mkdir(parents=True, exist_ok=True)
links = [(source, snapshot / source.name) for source in model.iterdir() if source.is_file()]
for source, target in links:
    if target.exists() and not target.is_symlink():
        raise RuntimeError(f"拒绝覆盖普通文件: {target}")
for source, target in links:
    if target.is_symlink():
        target.unlink()
    target.symlink_to(source)
(repo / "refs/main").write_text(revision)
PY
```

重建 cache 命令是交接辅助说明，本次整理没有再执行。已导出的模型 bundle 自带 tokenizer，正常运行现成 bundle 不依赖这套 Python 导出 cache。

### 6.4 当前成功的导出配方

下面命令重现配置，会进行模型转换并消耗 CPU/RAM；不是接手时必须自动运行的步骤。命令在子 shell 中先检查目标，已有当前成品时会立即退出；重建实验需将 `qwen_export_name` 改为新的名字，并保留原件。这个预检很重要：上游导出器自身在转换后才检查输出重名，直接重复调用会先消耗资源再报错。

```sh
(
set -e
cd /Users/TrustedInstaller/Documents/CoreAI
qwen_export_name=qwen3-0.6b-static-fp16-ctx256
if [ -e "deployment/qwen3-0.6b/models/$qwen_export_name" ]; then
  echo "目标模型已存在；请保留原件并为重建选择新的 qwen_export_name。" >&2
  exit 1
fi
HF_HOME="$PWD/deployment/qwen3-0.6b/cache/huggingface" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
TOKENIZERS_PARALLELISM=false \
deployment/qwen3-0.6b/venv/bin/coreai.llm.export Qwen/Qwen3-0.6B \
  --platform iOS \
  --compression none \
  --max-context-length 256 \
  --compute-precision float16 \
  --output-dir "$PWD/deployment/qwen3-0.6b/models" \
  --output-name "$qwen_export_name"
)
```

实际运行还使用 `nice -n 10` 和 `/usr/bin/time -l`，日志见 `deployment/qwen3-0.6b/logs/export-ctx256.log`。没有下载 C4 等校准数据集。

早期方案中的 `qwen3-0.6b` 短名 + 默认 iOS preset 会选择混合 4/8-bit 压缩，**并非这次成功成品的配方**。当前显式使用 HF ID 和 `--compression none`。未来尝试 palettization 前，要先处理 [compression.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/compression.py) 中 `num_workers=32` 的资源问题。

### 6.5 Swift 离线构建

Apple 原始目录未修改。准备脚本复制其 Swift 工程到 `swift-workspace`，从固定归档解包 31 个包到 `swift-deps`，DLPack 放入 xgrammar 的子模块位置。为确保离线：

- 将 Package manifests 的远程依赖改为本地绝对路径。
- 保留需要的 traits 参数；移除未启用的 Xet、YAML、文档插件、benchmark 依赖与产品引用。
- 保存 `Package.swift.offline-original`；版本化 manifests 改名为 `.offline-original`，避免 SwiftPM 选择它们。
- 不获取 xgrammar 测试用 googletest；关闭的 cpptrace 也未下载。实际构建必需的 DLPack 已准备。

准备时 365 个复制的 Swift 源文件与上游字节一致，差异集中在 manifests；依赖图的根包加 31 个包均解析为本地路径。记录：[准备清单](deployment/qwen3-0.6b/swift-offline-preparation.json)、[依赖图](deployment/qwen3-0.6b/swift-offline-dependency-graph.json)。

```sh
cd /Users/TrustedInstaller/Documents/CoreAI
deployment/qwen3-0.6b/venv/bin/python deployment/qwen3-0.6b/prepare_swift_offline.py
zsh deployment/qwen3-0.6b/build_swift_offline.sh llm-server
zsh deployment/qwen3-0.6b/build_swift_offline.sh llm-runner
```

**重跑 prepare 会重新复制源文件并改写 manifests，可能覆盖接手者对构建副本的修改。先保存自己的变更。** 不要直接在原始仓库运行默认联网 SwiftPM resolve，避免重新获取远程 Git 历史、偏离固定版本和下载预算。

构建脚本使用 release、`--jobs 2`、本地 cache/config/security/scratch、`--disable-prefetching` 与 `--disable-sandbox`。最后一个选项属于 SwiftPM 构建设置，不会绕过外部执行环境的安全限制。

本机 Xcode 27.2 的实际产物：

```text
deployment/qwen3-0.6b/cache/swift-build/out/Products/Release/llm-server
deployment/qwen3-0.6b/cache/swift-build/out/Products/Release/llm-runner
```

不要假设是 `.build/release`。服务器选择引擎参数是 `--variant static-shape`；CLI runner 使用 `--inference-engine-variant static-shape`，两者不通用。当前聊天走 server。

本机没有执行 AOT：尝试查询 `xcrun coreai-build --help` 时工具未找到。现在成功的是 Swift `AIModel` 在设备上加载／特化的路径，不能写成已产出或验证 `.aimodelc`。官方 AOT 文档也没有承诺消除全部设备特化工作。

## 7. 部署过程、失败记录和性能证据

### 7.1 两次导出／加载

| 项目 | 首次 ctx2048 | 当前 ctx256 |
| --- | ---: | ---: |
| 最大上下文 | 2048 | 256 |
| 静态函数数 | 28 | 10 |
| transformer 函数数 | 24 | 6 |
| bundle 字节数 | 1,060,329,949 | 1,050,931,926 |
| 导出墙钟时间 | 164.07 秒 | 155.28 秒 |
| 导出最大 RSS | 2,967,552,000 bytes | 3,385,556,992 bytes |
| 导出峰值 footprint | 4,173,926,600 bytes | 3,931,246,552 bytes |
| 首次加载结果 | 900 秒等待超时，用户进程停止 | 约 206 秒后开始监听 |
| 最终用途 | 保留作历史对照，不是默认模型 | 当前可对话成品 |

以上导出内存和耗时都不是模型推理峰值、首 token 延迟或稳定速度。ctx2048 的 4 个 context bucket × 3 个 query 长度 × 两类 transformer 函数，再加 4 个 embedding 函数，共 28；ctx256 仅保留一个 context bucket，因此是 10。**减少函数与上下文没有减少模型层数。**

时间线均为 11 月 4 日本地时间：

1. 18:36:05，首次 ctx2048 后端启动；18:38:47 进入 ANE 编译，随后显示 24 个 procedures。
2. 启动器等待约 15 分钟后超时并停止后端。系统 root ANE 编译仍继续占用 CPU，因此没有立即再次并发提交更多大型编译。
3. 非交互 sudo 无法取得管理员权限。用户授权后，经 macOS 系统密码窗口发送 TERM；保存日志在 18:53–18:54 区间反复记录 TERM 后剩余事务为零，不能据其中某一行推定发送信号的精确秒数。服务进程仍存在不等于旧任务仍在计算。
4. 18:55:04，ctx256 后端启动；18:55:40 ANE 编译开始，18:55:44 显示 6 个 procedures；18:58:30 开始监听，共约 206 秒。
5. 19:01–19:02，用户自行发送三次请求；随后反馈 asitop 确认 ANE。

ctx2048 的超时不证明该模型永久不可运行或存在死锁；实际结论只是在当时组合和等待限额内未就绪。官方公开选项中没有找到 ANE 编译线程数控制。Swift 编译与导出已使用两线程相关设置，增加 Swift `--jobs` 不会自动改变随后系统 ANE compiler 的并行度。

### 7.2 其他故障和处理

| 现象 | 处理／结论 |
| --- | --- |
| 第一次 Swift 构建在 dsymutil 处报 Operation not permitted | 主要编译已完成；允许系统构建工具访问后，同样离线构建完成。不是模型图错误 |
| torchao C++ 扩展兼容提示 | 保留固定版本；FP16 导出成功，其他量化路径仍需单独验证 |
| ANE 系统日志出现 `no constants source available` | ctx256 后续仍成功加载和对话；没有据这一行判定编译必然失败，也未确认其内部原因 |
| `coreai-build` 不存在 | 没有用 AOT；直接走 runtime 特化 |
| 停止后端后 ANECompilerService 继续运行 | 已在用户授权下清理；未来要核对当前服务身份与活动，不能复制旧 PID |
| 256 tokens 很快耗尽 | 当前是验证用短上下文；先清空对话，不能仅提高 max_tokens 获得更长上下文 |
| 页面仍写 ANE 尚未验证 | 静态 UI 遗留，与最新用户实机观察分开记录 |

Swift server 首次构建约 194.19 秒后在生成 dSYM 失败，获准后的增量完成构建报告 10.89 秒；runner 增量构建报告 12.35 秒。这些只是构建日志，不是模型性能。

原始日志：第一次构建（`deployment/qwen3-0.6b/logs/build-server.log`）、完成构建（`deployment/qwen3-0.6b/logs/build-server-finish.log`）、runner 构建（`deployment/qwen3-0.6b/logs/build-runner.log`）、第一次超时（`deployment/qwen3-0.6b/logs/server-ctx2048-timeout.log`）、系统 ANE 编译记录（`deployment/qwen3-0.6b/evidence/ctx256-startup-system.log`）、完整服务日志（`deployment/qwen3-0.6b/logs/server.log`）。

**外部问题记录，仅作背景：**研究中还查看了 Apple 仓库 [issue #387](https://github.com/apple/coreai-models/issues/387)，本次交接再次核对公开页面。2026-10-27 的报告者称，其不同设备／提交下的 Qwen3-0.6B 首次 ANE 使用超过两分钟，缓存后约八秒；SmolLM2-1.7B 则遇到约 35.5 GB 临时文件分配失败。其 GPU 测试中，将上下文从 4096 降至 512、减少函数数，footprint 从约 17 GB 降至 5.9 GB。这是第三方问题报告，非 Apple 的性能承诺，也不是本机 M1 结果；它说明应关注多函数特化成本，但不能据此确认本次超时根因，或断言是 FP16 导致。

### 7.3 已有的手动对话统计

交接只读取已有日志和 `/v1/stats`，没有再发推理请求。日志原文中的计数／速度：

| 时间 | 日志 prefill tokens | 日志 prefill t/s | 生成 tokens | 日志生成 t/s | 服务端生成阶段耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 19:01:55 | 31 | 62.8 | 96 | 36.5 | 3.12 秒 |
| 19:02:16 | 137 | 213.5 | 96 | 43.9 | 2.83 秒 |
| 19:02:28 | 244 | 737.0 | 12 | 43.6 | 0.61 秒 |

服务器累计 3 请求、412 prompt tokens、204 generation tokens，prefix hit 2 次、miss 1 次；记录的平均 decode 为约 40.06 t/s。这里只说明当前服务曾返回生成结果，**不是标准化基准结果**。

存在前缀复用，prefill token 计数不能直接当作每次新计算 token 数；第三次只生成 12 tokens，已接近 256 总上下文。表中耗时从服务器开始生成计起，不含此前分词与缓存准备，不是 HTTP／网页端到端耗时。服务器速度算法还受首 token 计时边界影响，不能把它当成严格稳定 decode 吞吐或据此断言全程 ANE。未测 CPU/GPU 推理占用、峰值内存、功耗、swap 或与开发任务并行的影响。计时依据见 [ChatHandler.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/Tools/llm-server/ChatHandler.swift)。

没有保存 `.trace`、asitop 截图或 `request-measurement.json`。`measure_request.py` 虽已准备，但按用户要求**没有运行**；`recording-options.json` 和模板枚举也不是采样结果。它们仅保留为未来经用户重新选择后的工具。

## 8. Bonsai2、Strata、AirLLM 的研究结果

### 8.1 Bonsai2 27B 的架构与压缩

以下对应研究时固定的官方配置／源码，不宣称是线上最新版本。旗舰 Ternary Bonsai 2 27B 基于 Qwen3.8；小尺寸 2B/4B/9B 基于 Qwen3.5 系列，不能照搬 27B 的内存数字。

27B 的模型类型为 `prism_hadamard_qwen35` / `qwen3_5_text`，是 **dense hybrid**：

- 64 层：48 linear-attention、16 full-attention；不是 MoE。
- hidden size 5120，FFN intermediate size 17408。
- full-attention：24 query heads、4 KV heads、head dimension 256。
- linear-attention：16 key heads、48 value heads、维度 128，另有卷积与 recurrent state。
- vocab 248320，声明最大上下文 262144；声明长度不是本机能承载的长度。
- 权重包含三值 `{-1,0,1}`、group-128 scale、block-1024 Hadamard/sign 变换；MLX 用 packed 2-bit 表示，embedding 涉及逆变换。

因此不能只把配置里的类型改成普通 Qwen，再将原权重装入。激活变换、scale、权重布局和状态更新必须保持相同数学意义。Core AI 支持某种 2-bit LUT 也不等于文件格式和模型算子已经兼容。

来源：[配置快照](research-evidence/bonsai2-27b-config.json)、[完整可行性报告](CoreAI-LLM-Bonsai2-Feasibility.md)、[官方固定版本 runtime](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-mlx-2bit/blob/fcba37d2117a7077eac6b613b2668d14d9779edd/runtime/runtime.py)。

### 8.2 Core AI / ANE 适配缺口

| 缺口 | 已有依据 | 需要完成的工程 |
| --- | --- | --- |
| OS 条件 | 已核查的官方 qwen3_5 配方要求 macOS 27.2+ | 在满足条件的系统上开发；本次没有升级 OS |
| 模型类型 | registry 未登记 prism_hadamard_qwen35 | 正确识别配置及权重，而不只是改名 |
| 静态作者实现 | qwen3_5 仅有 macOS 路径，没有现成 iOS 静态变体 | 新建形状、布局和输入输出契约 |
| 特殊低比特与 Hadamard | 普通 Qwen 压缩配方不保留相同运算 | 设计导入／算子表示并对照数值 |
| GatedDeltaUpdate | 源码显式 FP32 与 while_loop | 检查真实后端落点；改 FP16 前验证长序列稳定性 |
| hybrid 状态 | KV、conv、recurrent 状态及复用/回滚 | 实现 reset、prefix reuse、rewind、多轮一致性 |

FP32 与循环是风险依据，**不是证明未来编译器永远不能放上 ANE**。Composite op 可能有特殊实现；需要真实特化和执行证据。让投影/MLP 在 ANE、难迁移的状态更新在 CPU 是候选折中，但当前未实现，也不能预先保证 CPU 足够轻。

未下载或运行任何 Bonsai2 权重，没有适配代码，没有精度对照，没有全 ANE 结论。官方 MLX／Prism llama.cpp 路径可作为正确性参考，但不是满足本项目 ANE 约束的最终方案。

### 8.3 为什么 Strata 不能靠配置接入

研究的固定提交：`5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d`。

| 项目 | Strata 当前 Mac 主路径 | Bonsai2 27B |
| --- | --- | --- |
| 后端 | Metal | 本项目希望 Core AI / ANE |
| 层数 | 48 | 64 |
| hidden size | 2560 | 5120 |
| FFN 维度 | 640（专家图） | 17408（dense） |
| 专家 | 512，top-10 | 无 MoE 专家 |
| 主要容量策略 | 路由专家槽位、LRU、pread/F_NOCACHE；非专家常驻 | 需另设计稠密块权重驻留 |

`Window::init` 有明确几何结构检查，依赖其 Qwen3.8-Flash-Next 路线。删除检查不能自动改变 kernels、tensor mapping 和执行图。可以借鉴缓存、I/O 与同步，但 Bonsai2 图、Hadamard、混合状态和 Core AI 后端均属于新增工作。[固定源码](https://github.com/Niko1221/Strata/blob/5e8a4cca7d690ac60ca37eb09e7d0e010099ad6d/metal/src/engine/window.cpp#L435)

### 8.4 AirLLM 的边界

研究提交：`90affd382035287158589ce235414e0dc34201ce`。Mac 正常入口只接受 Llama/Mistral 风格架构，进入手写 MLX decoder；逐层加载不等于通用 Transformers 或 Core AI backend。默认 Mac persister 使用 FP16 NPZ，不能直接保留 Bonsai2 packed-2bit 的容量收益。其公开 4/8-bit compression 代码走 CUDA，不可写成 Apple Silicon 的现成量化支持。

因此 AirLLM/Strata 都不是给当前 Core AI runner 增加几个配置项就能接上的组件。详细代码引用见 [Bonsai2 可行性报告](CoreAI-LLM-Bonsai2-Feasibility.md)。

### 8.5 Bonsai2 容量预算

依据官方固定文件元数据，均未下载：

| 文件 | bytes | GiB（2^30） | 范围 |
| --- | ---: | ---: | --- |
| 27B PTQ1_0 GGUF | 5,946,648,928 | 5.538 | 语言模型，需匹配 Prism 后端 |
| 27B PQ2_0 GGUF | 7,206,168,928 | 6.711 | 语言模型，需匹配 Prism 后端 |
| 27B MLX model.safetensors | 8,595,477,990 | 8.005 | 含视觉塔 |
| Q8_0 mmproj | 629,246,976 | 0.586 | GGUF 视觉路径另加 |
| F16 GGUF | 53,808,408,928 | 50.113 | 不适合本机完整驻留 |

这些任一主要 27B 权重都超过现有 3 GB 下载上限，不能未经用户汇报就下载。文件大小不等于运行峰值内存，含视觉和纯文本文件也不是相同范围。当前研究的主 27B GGUF 清单没有 Q2_0，不能凭格式名构造不存在的下载链接；小型号的供应情况不同。

batch=1、FP16/BF16 KV 的理论预算：

```text
KV bytes/token = 16 full-attention 层 × 2(K,V) × 4 KV heads × 256 × 2 bytes
               = 65,536 bytes = 64 KiB
```

| 缓存长度 | 仅 full-attention KV |
| ---: | ---: |
| 4096 | 0.25 GiB |
| 8192 | 0.50 GiB |
| 16384 | 1.00 GiB |
| 32768 | 2.00 GiB |
| 131072 | 8.00 GiB |
| 262144 | 16.00 GiB |

线性注意力 recurrent state 另约 144 MiB/单序列，还需计入 conv、prefill workspace、logits、视觉、加载/编译副本、分配器和其他应用。这是基于配置的计算，不是本机峰值；不能把 CPU RAM、GPU 内存、ANE 内存相加当作三份物理容量。

元数据：[GGUF](research-evidence/bonsai2-27b-gguf-metadata.json)、[MLX](research-evidence/bonsai2-27b-mlx-metadata.json)。官方 Demo 使用的 native mlx-vlm 路线和 Prism GGUF 路线只被研究，没有在本机执行；普通 mlx-lm 不应被当成无需适配的加载器。

## 9. SSD 分层为何仍是独立研发项目

当前官方 Swift LLM 工厂是 single-asset 引擎，持有已加载的函数和资源；whole-engine unload 是整体释放，不是每层权重读完即丢弃。

以下机制都不能直接证明存在推理时通用 SSD 权重换入：

- Python 导出阶段 memory-efficient/mmap 或 optimization 的 `finalize(mmap_dir)`；
- chunked prefill（切的是输入 token）；
- GPU pipelined engine（计算调度，不是磁盘权重调度）；
- 某些 Gemma PLE 特例中的外部 embedding mmap/token 行读取。

可研究的原型是将 embedding、若干 decoder blocks、head 导成独立 Core AI 资产，自建主机调度器传 hidden states、维护每块状态、预读和回收。首先要证明异步调用结束前资源保活正确、卸载后真实物理驻留下降、状态连续和数值一致。当前没有这套导出器或 runner。

单路稠密 decode 若每 token 从 SSD 读 `W_cold` 字节，实际带宽为 `B`：

```text
仅 I/O 时间下界 ≈ W_cold / B
仅 I/O 吞吐上界 ≈ B / W_cold
```

例如每 token 读 6 GB、带宽假设 3 GB/s，读取就需约 2 秒/token，即约 0.5 token/s 上限，尚未计计算与调度。**3 GB/s 只是算术示例，不是本机 SSD 实测。** 预取能隐藏部分等待，不能消除数据量；MoE 只读部分专家的优势不能直接转移给 dense Bonsai2。

## 10. 目录和成果索引

```text
CoreAI/
├─ README.md                         入口与阅读顺序
├─ CLAUDE.md / AGENTS.md              开发协作规则入口
├─ docs/
│  ├─ DEVELOPMENT.md                 开发流程、约束与文档维护
│  ├─ VALIDATION.md                  最小检查、证据和完成标准
│  └─ EXPERIMENTS.md                 资源、下载、实验记录与回退
├─ PROJECT_HANDOFF.md                本文：当前状态、结论、复现、限制
├─ Apple-Core-AI-Research.md          框架与三个官方项目研究
├─ CoreAI-LLM-Bonsai2-Feasibility.md   Bonsai2 / AirLLM / Strata / SSD 研究
├─ CoreAI-Strata-Integration-Feasibility.md  Strata 结合可行性静态复核（2026-11-10）
├─ CoreAI-ANE-Feasibility.md          ANE 接口、源码与验证方法
├─ research-evidence/                原始环境、Bonsai 元数据、ANE 探针
├─ coreai-torch/                     官方克隆，未修改
├─ coreai-optimization/              官方克隆，未修改
├─ coreai-models/                    官方克隆，未修改
├─ downloads/qwen3-0.6b/
│  ├─ model/                         9 个官方模型文件
│  ├─ wheels/                        78 个固定版本 wheel
│  ├─ swift-sources/                 32 个源码归档
│  ├─ metadata/                      lock、依赖验证、上游元数据、备用配方
│  ├─ download-plan.json
│  ├─ download-ledger.json
│  └─ SHA256SUMS.txt
└─ deployment/qwen3-0.6b/
   ├─ README.md
   ├─ start_chat.py                  进程监督与就绪等待
   ├─ 启动聊天.command / 停止聊天.command
   ├─ prepare_swift_offline.py       离线构建副本生成
   ├─ build_swift_offline.sh         release / jobs=2
   ├─ measure_request.py            已准备但未运行
   ├─ swift-offline-*.json           本地依赖准备和解析证据
   ├─ venv/                         已安装的 Python 3.12 环境
   ├─ swift-workspace/              Apple Swift 构建副本
   ├─ swift-deps/                   解包后的依赖
   ├─ cache/                        HF cache、Swift 编译缓存和二进制
   ├─ models/                       ctx2048 历史包、ctx256 当前包
   ├─ web/                          Python 代理和 HTML/CSS/JS
   ├─ logs/                         安装、构建、转换、服务日志
   └─ evidence/                     当前快照、导出记录、编译采样
```

### 10.1 关键源码入口

以下链接用于接手定位，完整论证和固定提交线上链接保留在三份研究报告：

| 问题 | 文件／符号 |
| --- | --- |
| 导出 CLI 与 embedding 选项 | [llm/export.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/llm/export.py) |
| 静态导出过程 | [export/ios.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/ios.py)、[pipeline.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/pipeline.py) |
| 静态 query/context buckets | [models/base.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/base.py)，`q_lens`、静态函数配置 |
| 模型注册与平台选择 | [registry.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/registry.py) |
| 压缩并发 | [compression.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/export/compression.py)，`num_workers=32` |
| ANE/GPU 默认偏好 | [ModelStructure.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAIShared/Runtime/ModelStructure.swift) |
| 引擎选择 | [EngineFactory.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/EngineFactory.swift) |
| 静态执行、logits、采样、warmup | [CoreAIStaticShapeEngine.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/InferenceEngines/CoreAIStaticShapeEngine.swift) |
| CPU 输入准备 | [InputHandler+StaticBucket.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Handlers/InputHandler+StaticBucket.swift) |
| KV 扩容／回滚 | [StateHandler+Static.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Handlers/StateHandler+Static.swift) |
| 离线 tokenizer | [LanguageModelBundle.swift](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/swift/Sources/CoreAILanguageModels/Bundle/LanguageModelBundle.swift) |
| Qwen3.5 hybrid 实现 | [qwen3_5.py](https://github.com/apple/coreai-models/blob/7fd2063f3ceeba2df21f22eb844e920673aaa1fa/python/src/coreai_models/models/macos/qwen3_5.py) |
| delta FP32／循环 | [_gated_delta_update.py](https://github.com/apple/coreai-torch/blob/7a18c005deb3e791ac35f201a3d955b77034e947/coreai_torch/composite_ops/_gated_delta_update.py) |

### 10.2 证据阅读注意

- `environment-and-export.json` 记录的是第一次 **2048** 导出；当前 256 成品以 `handoff-state-2026-11-04.json`、ctx256 metadata 和日志为准。
- `swift-offline-preparation.json` 中 `build_started=false` 是准备脚本执行时的字段；后来已经完成构建，不能据它否认后续结果。
- `startup-sample.txt` 是启动期间线程采样，只能说明当时调用栈；没有推理占用结论。
- `startup-system-latest.log` 仅有空查询头，没有有效补充事件。
- `recording-options.json`、`available-recording-options.json` 是可用记录设置的枚举，不是 Instruments trace。
- `logs/server.log` 追加保存多次启动，读者应按时间和模型名区分。交接快照只复制请求统计，没有复制用户问题正文。

## 11. 迁移与继续开发

### 11.1 保留哪些内容

应完整保留三份研究报告、本文、原始证据、固定源码、下载清单／哈希／归档、部署脚本及两个模型 metadata。当前 ctx256 bundle 是可用成品，优先保留完整目录和 tokenizer。ctx2048 可用于后续对照，不要误当成当前默认版本。

venv、Swift build cache、已编译二进制和系统 ANE 编译缓存都不应被视为跨目录／跨设备的可移植发行物。当前没有创建独立安装包、发布包、容器或 CI。

### 11.2 换目录或换机器时

1. 保留以上原件与版本固定点；可用已有 SHA256SUMS 检查传输后的下载文件，不要通过重新下载来修复未诊断的问题。
2. 检查系统、硬件、Xcode 和 Python 条件。ANE 特化可能需要重新进行；旧机器速度不能外推。
3. venv 中脚本含原解释器绝对路径，需要在新目录重建 venv；不要假设复制后即可运行。
4. 修复 HF cache 的绝对符号链接，或使用第 6.3 节命令。
5. Swift manifests 的本地依赖同样是绝对路径。先保存构建副本上的开发修改，再运行 prepare 生成新路径，并重新构建。
6. 启动脚本本身按文件位置解析根目录，但依赖上述有效 venv、binary 和模型目录。本机 8765/8766 必须空闲。
7. 历史报告中的绝对文件链接会指向旧目录；本文主要使用相对内部链接，方便迁移。迁移后可集中更新旧报告路径，不要改变其历史结论。

同机同目录继续用当前成品，无需重复转换或构建。服务若仍在运行，先用只读 `/ready` 确认，避免重复启动和资源争用。

### 11.3 建议下一步，但不自动执行

优先级仍是 ANE 实际执行、对开发的干扰、可用模型质量，然后才是最大参数量。

1. **把当前 0.6B 成品保留为回归基线。** 可先修正文案和操作说明；不要让页面假装提供实时 ANE 检测。
2. **需要更正常的对话时，再小步提高上下文。** 例如单独导出 512 版本并保留 256 原件；长上下文增加函数与编译成本，成功和耗时未知。不要直接恢复 2048 并承诺很快。
3. **资源允许后再研究压缩和更大 Qwen3。** 先处理 palettization 的 32 workers、torchao 扩展兼容，再考虑 1.7B/4B。8B 或更大必须重新预算下载、RAM 和开发负载。
4. **若继续 Bonsai2，先做最小数值验证。** 在合适系统上验证 Hadamard+压缩投影，再做单个 full-attention、GatedDeltaNet block，检查多步状态和输出误差，最后才拼完整模型。
5. **只有确有容量不足，再做 SSD block runner。** 先两块原型，证明释放内存、状态连续、I/O 与计算重叠，再扩大。
6. **若用户重新选择精确性能归因，才做 Instruments。** 分开冷加载、prefill、decode；对齐 Core AI/ANE/GPU/CPU 事件并保存 trace。轨道活动时间比不是 FLOPs 占比，不应生成虚假的“99% ANE”数字。

### 11.4 尚未完成且不能对外宣称的内容

- 没有证实全算子 ANE、无 GPU 回退、CPU 接近零。
- 没有正式 CPU/GPU/内存/功耗基准，也没有证明开发工作不受影响。
- 没有验证长上下文、多会话并发、恢复、生产稳定性或模型回答质量。
- 没有完成 Bonsai2 导入、低比特保真、hybrid 静态图或状态适配。
- 没有完成 Strata/AirLLM 的 Core AI 后端或通用 SSD 权重 streaming。
- 没有下载 Bonsai2，没有升级系统，没有扩展下载上限，没有发布远程服务。

## 12. 完整资料的阅读顺序

1. 本文：先了解当前成功状态、限制、启停和版本。
2. [部署 README](deployment/qwen3-0.6b/README.md) 与 [网页 README](deployment/qwen3-0.6b/web/README.md)：实际操作。
3. [Core AI 总览](Apple-Core-AI-Research.md)：Apple 官方框架、转换、压缩和开源边界。
4. [ANE 专项研究](CoreAI-ANE-Feasibility.md)：公共 API、静态路径、CPU 工作及未来归因方法。
5. [Bonsai2 / Strata / AirLLM 可行性](CoreAI-LLM-Bonsai2-Feasibility.md)：完整来源、兼容性和容量算术。2026-11-10 另有 [Strata 结合可行性静态复核](CoreAI-Strata-Integration-Feasibility.md)：以本地固定提交 `504b1433…` 复核，未运行 Strata，未接入 Core AI；与本节旧提交 `5e8a4cca…` 的行号不可互套。
6. 下载阶段记录（`downloads/qwen3-0.6b/README.md`）与 [当前状态 JSON](deployment/qwen3-0.6b/evidence/handoff-state-2026-11-04.json)：预算和原始证据。
7. [16 GiB 容量补充研究](Mac-16GiB-Model-Capacity.md)：2026-11-04 系统内存快照、wired limit/swap 边界、日常与 Agent 并用预算；仅容量估计，未新增模型验证。
8. [Coding API 降费研究](CoreAI-Coding-API-Cost-Reduction.md)：用户进一步明确 Coding 能力需求；4B 容量建议不作为复杂编码主力推荐，后续优先研究强模型 + 本地 ANE 检索/筛选，以及缓存保持的降费路线。
9. [代码小模型选型](research-evidence/Small-Coding-Models-2026-11-04.md)：用户随后选择本地模型服务方向，并明确本轮只要模型选择方案；编码能力优先研究 Coder-7B，未下载或运行新模型。额外编写的服务实验已移出项目，未启用。
9. [开发协作入口](CLAUDE.md)：准备修改代码、配置或开展新实验时，按任务读取开发流程、验证标准与资源规则。

本次交付状态应表述为：**已完成 Qwen3-0.6B 的 Core AI 本地部署与用户对话验证，用户观察确认 ANE 参与；Bonsai2 与 SSD 扩容方案仍处于有源码依据的研究阶段。**
