# M1 / 16 GiB：wired limit、swap 与日常 Agent 并行容量

日期：2026-11-04。本文补充 [项目交接](PROJECT_HANDOFF.md)。只读取系统状态与官方文档，没有修改 sysctl、启动模型、下载权重或跑分。

## 结论

在保留日常桌面、浏览器、IDE，以及 Codex/Claude Code 类云端 Agent 客户端和本机工具的前提下，规划目标是 **4B 4-bit 较稳妥，7/8B 4-bit 为需要控制上下文和后台负载的上沿；12/14B 4-bit 只作收缩其他工作负载后的实验**。这些是容量估计，尚非本机新增部署结果。

特殊低比特模型可能以更高参数量进入类似预算，例如 Bonsai2 27B PTQ1_0，但不代表其 Core AI/ANE 路径已经实现。不能用参数量单独判断内存需求。

## 只读系统快照

本轮查询得到：

| 项目 | 数值 |
| --- | ---: |
| 物理 RAM | 16 GiB |
| iogpu.wired_limit_mb | 0（未设置覆盖值，沿用默认策略） |
| 当前 swap 总量 | 5120 MiB |
| 当前 swap 已用 | 4048.50 MiB，约 3.95 GiB |
| wired pages | 178181 × 16384 bytes，约 2.72 GiB |
| 压缩器实际物理占用 | 342869 × 16384 bytes，约 5.23 GiB |
| Data 卷可用空间 | df 报约 29 GiB |

这是瞬时快照，不是关闭应用后的基线；不能将这些项目与应用 RSS 重复相加。swap 已用不证明此刻持续换页；vm_stat 的 swapins/swapouts 是累计计数，未测其速率。memory_pressure -Q 返回的百分比也不是可直接装模型的空闲物理 RAM。

进程列表能看到 Agent 客户端、CLI、多个 MCP/Node 工具和其他应用，但 RSS 不包含全部被压缩/换出的内容，且共享页可能重复统计。因此下表给出规划预留，而非伪装成精确的按应用物理内存审计。

## sysctl 和 swap 的作用边界

MLX 官方文档将该 sysctl 用作提高系统 GPU wired 上限的方法。wired limit 控制可保持驻留的规模，并非新增加 RAM，也不是所有模型的统一容量开关。设置更高上限不等于立即分配同样多内存。

- [MLX set_wired_limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_wired_limit.html) 指出上限应严格小于物理内存。
- wired 页面在保持 wired 时不能换出；提高实际驻留量会减少留给其他程序的物理内存。[Apple 内核文档](https://developer.apple.com/library/archive/documentation/Darwin/Conceptual/KernelProgramming/security/security.html)
- 普通可分页分配可以利用 swap，MLX 的 memory allocation limit 和 wired limit 是不同概念。[MLX set_memory_limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html)
- Metal 的 recommendedMaxWorkingSetSize 是性能相关建议值，不是新增显存。[Apple Metal 文档](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)

因此不能按“16 GiB RAM + 例如 16 GiB swap = 32 GiB ANE/GPU 驻留容量”计算。可分页权重或显式 SSD offload 可能使更大模型执行，但可能反复读盘；是否支持取决于后端和执行图，没有由 sysctl 得出的统一最大参数量。

没有找到该 IOGPU 参数直接提升 Core AI 的 ANE 模型上限、解除 ANE 编译限制或增加 ANE 专用内存的依据。现有项目实际验证仍是 Qwen3-0.6B；其他容量数字不构成 ANE 兼容性承诺。

## 为日常与 Agent 预留预算

按一个本地模型实例、一个会话、短上下文估算：

| 用途 | 规划预留 |
| --- | ---: |
| macOS、日常应用、浏览器、轻量 IDE | 4–6 GiB |
| Agent 客户端、CLI、MCP、轻量工具执行 | 2–3 GiB |
| 突发与响应余量 | 约 2 GiB |
| 模型进程整体预算 | 约 5–8 GiB |

典型算例为 16 - 5 - 3 - 2 = **6 GiB 留给整个模型进程**，包括权重、KV、计算临时区和运行时。不是只留给权重文件。

以上是规划假设，不是每个应用的固定需求。Xcode 编译、模拟器、浏览器自动化、多 Agent 同时跑构建可能额外消耗数 GiB，应下调模型预算。当前已有较多压缩与 swap，不能承诺在保持所有现有工作负载时立即再增加 6 GiB 模型。

这里的 Agent 预留按云端模型推理、本地客户端与工具计算。如果是本地模型自身驱动 Agent，其模型权重计入模型预算一次；长代码上下文、并发会话和多模型实例另加 KV/状态，不能沿用单会话短上下文预算。云端上下文长度不直接等价于本机同样大小的模型 KV cache。

## 常见 dense 模型的规划量级

下表假设受支持的紧凑 4-bit 表示、单会话、约 2K–4K 上下文和常见 GQA 架构。属于工程估计，不是具体 checkpoint 的文件清单或本机基准。架构、量化、KV 精度及 Core AI 编译表示可能使结果超出范围。

| 模型级别 | 权重粗估 | 整体运行粗估 | 与日常 Agent 并用 |
| --- | ---: | ---: | --- |
| 3/4B 4-bit | 约 2–3 GiB | 约 3–5 GiB | 优先候选 |
| 7/8B 4-bit | 约 4–5.5 GiB | 约 6–8 GiB | 控制上下文、工具负载后尝试 |
| 12/14B 4-bit | 约 7–9 GiB | 约 9–12 GiB | 不作为同时开发的默认方案 |
| 27/32B 4-bit | 约 14–20 GiB | 通常超过上述预算 | 不适合此并行目标 |

原始权重下界为 parameters × bits / 8，尚不含 scale、未量化层、对齐、KV 或 workspace。例如 32B 的纯 4-bit 数值本身约 14.90 GiB；70B 即使纯 2-bit 数值也约 16.30 GiB，未算任何额外开销。swap 不把它们变成适合边开发边用的驻留模型。

若保持 FP16，4B 原始权重约 7.45 GiB，加运行时后已超出典型 6 GiB 模型预算；不要将“4B 4-bit 较合适”误读为“4B FP16 同样合适”。Core AI 静态导出还需关注函数数和编译峰值，低参数量也不保证低加载内存。

## Bonsai2 27B 特例

现有固定元数据记录：PTQ1_0 语言权重 5.538 GiB、PQ2_0 6.711 GiB、MLX 含视觉权重 8.005 GiB。batch=1、4K FP16/BF16 full-attention KV 约 0.25 GiB，recurrent state 理论约 0.14 GiB。

PTQ1_0 仅上述三项即约 5.93 GiB，尚未计 conv、workspace、框架、加载/编译副本。紧凑后端下约 7–9 GiB 是可研究的预算假设，不能作为峰值保证。PQ2_0 和 MLX 路线的余量更小。详细配置、原始文件大小及公式见 [交接第 8 节](PROJECT_HANDOFF.md#8-bonsai2strataairllm-的研究结果)。

因此 27B ternary 可以是容量实验候选，但不能称为已达成的日常并行上限。当前没有可直接使用的 Bonsai2 Core AI/ANE 适配；不能通过提高 GPU wired limit 跳过这个缺口。

## 对本项目的执行建议

保留默认 wired 策略，先把模型进程总预算控制在约 5–6 GiB，再依据实际峰值和开发体验放宽。历史 Metal 建议工作集约 11.84 GiB（10 月环境记录）已经高于这一预算；当前优先问题不是把 GPU 上限推到 14–15 GiB。

下一阶段可研究官方 Qwen3 的 1.7B FP16 或 4B 压缩静态路径，再决定是否推进 8B 压缩；这不等于本轮启动这些任务。需要更长上下文时先算 KV，且另核验 ANE 执行。所有新增权重仍受原下载上限约束。

结论应表述为：**16 GiB 日常开发与 Agent 共存，优先 4B 4-bit、受控尝试 8B 4-bit；14B 是让出其他工作负载的实验，27B 低比特属于特殊后端适配研究。提高 wired limit 与增加 swap 都不能保证提高 Core AI/ANE 的已验证模型上限。**
