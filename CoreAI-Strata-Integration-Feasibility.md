# Core AI × Strata 结合可行性综合报告

- 日期：2026-11-10（Asia/Shanghai）
- 任务：T7/T8 综合矩阵与报告（integration-architect）
- 输入：`research-evidence/strata-2026-11-10/` 下四份分析报告与 [clone-record.json](research-evidence/strata-2026-11-10/clone-record.json)
- 状态：**静态研究草案**。本次只读源码与文档，没有构建或运行 Strata，没有下载模型，没有导出、特化或加载任何 Strata 模型到 Core AI。

> **结论边界（必须先读）**
> 本报告不声称 Strata 已在本机运行，也不声称 Core AI 已能加载 Strata 或其模型。凡涉及运行、吞吐、ANE 落点、内存归还的结论，均为源码事实、文档记录或推断，并已逐项标注。Strata 的克隆记录明确列出未执行构建、运行与依赖安装（`research-evidence/strata-2026-11-10/clone-record.json:83-91`）。

证据标记：

- **[F] 源码事实**：在固定 commit 的源码/文档中直接读到，给出路径与行号。
- **[M] 源码记录的测量**：Strata 文档/注释中的历史数字，本次未复现。
- **[C] 计算估计**：由配置/公式推导，未实测。
- **[P] 项目记录**：`PROJECT_HANDOFF.md` 等已记录的本机历史事实。
- **[I] 推断**：由代码结构或接口推导，未运行验证。
- **[U] 未验证**：需要新实验或缺失输入，当前不能下结论。

---

## 0. 结论摘要

1. **固定基线**：Strata 本地浅克隆位于 `/Users/TrustedInstaller/Documents/CoreAI/Strata`，HEAD `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`（提交时间 2026-11-09T16:55:53+01:00），MIT 许可，工作树干净、detached、shallow；克隆于 2026-11-10 完成（[clone-record.json](research-evidence/strata-2026-11-10/clone-record.json):1-25）。
2. **Strata 是 Metal/CUDA/HIP/SYCL 的 GPU 推理栈，不是 Core AI/ANE 后端**：Mac 主路径只有 Metal；核心头文件直接包含 CUDA runtime；没有 ANE/CoreML 执行路径（`research-evidence/strata-2026-11-10/runtime-model.md:14-16,148-160,219-225`）。
3. **Strata 的容量收益来自稀疏 MoE 专家换入**：dense 权重常驻，每层 routed experts 按 router 路由以 `pread(F_NOCACHE)` 读入 LRU 槽位，并用下一层 router 预测预取；逐层 GPU↔主机握手依赖 Metal command buffer 分段（`research-evidence/strata-2026-11-10/engine-offload.md:21-25,75-114`）。
4. **Core AI 运行时能表达“外部 hidden states + 每块状态”，但没有现成引擎能驱动它**：`InferenceFunction.run(inputs:states:outputViews:)` 与 `NDArray` 足够；官方静态引擎是 token-ID 入、`out_logits` 出的单一资产契约，未知输入会被 coverage check 拒绝；无函数内主机回调、无逐层权重换入、无公开 unload（`research-evidence/strata-2026-11-10/coreai-runtime.md:9-15,98-118,161-212,214-251`）。
5. **不存在“直接接入/配置即用”**：Strata 的 Mac 引擎几何绑定 Qwen3.8-Flash-Next（48 层/2560/512 experts top-10/2 KV heads），与 Core AI 的 Qwen3.8-27B dense 预置不是同一模型；Core AI 没有该 checkpoint 的预置、没有 iOS 静态类，且要求 macOS 27.2+（本机 27.0.1）（`research-evidence/strata-2026-11-10/coreai-model.md:20-27,106-168`）。
6. **本机硬约束**：Strata Q2_0 文件 37.6 GB、需约 46 GB 内存、建议 64 GB；原始包下载约 66–84 GB；本机 16 GiB、剩余下载预算约 1.0 GiB、磁盘约 29 GiB（`Strata/docs/MAC.md:39-53,126-129,234`；[clone-record.json](research-evidence/strata-2026-11-10/clone-record.json):37-46；`research-evidence/strata-2026-11-10/coreai-model.md:232-261`）。
7. **可行路线分层**：C（仅借鉴设计与评测方法）立即可做、风险最高的是 A（本机直接跑 Strata）；B（把主机 offload/SSD 调度概念移植到 Core AI runner）只在中低原型级可行；D（Metal+Core AI/ANE 混合）属研究候选；E（Strata 作为 Windows/Linux 独立路线）与本项目 ANE 主线无关（见第 4 节矩阵）。
8. **推荐的最小下一步（未执行）**：先做 C 的文档/校验清单；若要技术验证，只做 B 的两层 toy 块 E1/E2/E3（hidden-state 块、加载/释放内存、ANE 落点），不下载任何大模型、不承诺完整模型。Go/No-Go 见第 7 节。

---

## 1. 固定基线与证据口径

### 1.1 Strata 固定版本与克隆记录

| 项 | 值 | 证据 |
| --- | --- | --- |
| 仓库 | `https://github.com/Niko1221/Strata.git` | [clone-record.json](research-evidence/strata-2026-11-10/clone-record.json):4-5 |
| 固定 commit | `504b143342a9fe1aa8320a7b31e11f5c0ac265c3` | clone-record:6；本地 `git rev-parse HEAD` 复核 |
| 提交时间 | 2026-11-09T16:55:53+01:00 | clone-record:7 |
| 提交标题 | launcher test 读取 Terminal 版本 | clone-record:8 |
| 克隆日期 | 2026-11-10；完成 2026-11-10T03:37:33Z；复核 03:46:55Z | clone-record:9-11 |
| 本地路径 | `/Users/TrustedInstaller/Documents/CoreAI/Strata` | clone-record:12 |
| 方法 | `git init` + 浅取指定 commit + checkout | clone-record:13 |
| 状态 | detached、shallow、工作树干净、无子模块、无 LFS 指针 | clone-record:15-25 |
| 许可 | MIT（Copyright 2026 Niko1221 and contributors） | `Strata/LICENSE:1-3`；clone-record:73 |
| 体积 | apparent 138,361,693 B；allocated 148,512 KiB；pack 35,073 KiB | clone-record:26-36 |
| 历史版本 | 旧研究提交 `5e8a4cca…` **不在当前浅克隆中** | clone-record:74；`research-evidence/strata-2026-11-10/coreai-runtime.md:31-32`；`coreai-model.md:14` |

**文档一致性注意**：`PROJECT_HANDOFF.md:489,500` 与 `CoreAI-LLM-Bonsai2-Feasibility.md` 中引用的仍是旧提交 `5e8a4cca…` 的在线链接；本次报告的行号一律以本地 `504b1433…` 为准，不能把旧提交的行号直接套用（`research-evidence/strata-2026-11-10/coreai-runtime.md:31-32,308`）。

### 1.2 下载、磁盘与内存硬预算

| 项 | 值 | 证据 |
| --- | --- | ---: |
| 项目下载上限 | 3,000,000,000 B | clone-record:37-38 |
| 克隆前已用 | 1,787,622,034 B | clone-record:39 |
| 克隆前剩余 | 1,212,377,966 B | clone-record:40 |
| 本次克隆 | 138,361,693 B（保守 apparent 口径） | clone-record:41-43 |
| 克隆后剩余 | **1,074,016,273 B ≈ 1.00 GiB** | clone-record:42 |
| pack-only 口径剩余 | 1,176,463,214 B | clone-record:44-45 |
| 克隆阈值 500 MB | 未触发 | clone-record:79-82 |
| 可用磁盘 | 约 29 GiB（2026-11-04 快照） | `research-evidence/strata-2026-11-10/coreai-model.md:237` |
| 本机内存 | M1 / 16 GiB；模型进程典型预算 5–8 GiB | `PROJECT_HANDOFF.md:81`（16 GiB）；`Mac-16GiB-Model-Capacity.md:42-55`（5–8 GiB 预算；`research-evidence/strata-2026-11-10/coreai-model.md:242` 为汇总引用） |

结论：任何 Strata 官方模型（Q2_0 37.6 GB 文件、下载 66–84 GB）在本机现有授权下都不可下载；这是硬阻塞，不是优化问题（`Strata/docs/MAC.md:39-53`；`research-evidence/strata-2026-11-10/coreai-model.md:232-238`）。

### 1.3 本次实际执行与未执行

- 实际执行：读取四份证据报告、clone-record、Strata 源码/文档片段（`geometry.hpp`、`window.cpp`、`docs/MAC.md`、`docs/MODELS.md`、`LICENSE`）、项目既有报告的相关章节；写入本文件。
- 未执行：构建/运行 Strata、安装依赖、下载模型、导出/特化/加载 Core AI 资产、ComputePlan、Instruments、任何基准或内存测量。Strata 文档中的速度/内存数字均为 [M]，不是本机结果（`research-evidence/strata-2026-11-10/engine-offload.md:6-7,369`；`runtime-model.md:6,256-260`；`coreai-runtime.md:409-413`）。

---

## 2. Strata 架构摘要

### 2.1 模型与引擎

- **公开家族**：Qwen3.8-Flash-Next（`qwen4exp`，Mac 主引擎）、Qwen3.6-35B-A3B（`qwen35moe`，仅 CUDA/HIP，Mac 不运行）、DeepSeekV4.1-Flash-1017（独立 `strata-dsv41`）。三者都是 MoE，没有 dense FFN 公开模型（`research-evidence/strata-2026-11-10/runtime-model.md:10-16,24-70`；`Strata/docs/MAC.md:237`）。
- **Flash-Next 几何（Mac 引擎编译期绑定）**：48 层（12 QSA full attention + 36 GDN）、hidden 2560、512 experts（Coder 可 256）、top-10、expert FFN 640、2 KV heads、vocab 248320；`Window::init` 对 19 个字段 + `rms_eps` 比对，不匹配直接拒绝（`Strata/include/strata/core/geometry.hpp:23-60`；`Strata/metal/src/engine/window.cpp:699-708`；`research-evidence/strata-2026-11-10/coreai-model.md:106-119`）。
- **同一仓库明确区分**：`src/split/src/model.hpp:22-42` 把 `FNX_27B`（Qwen3.8-27B dense：64 层/5120/FFD 17408/4 KV）与默认 Flash-Next（48/2560/512/2 KV）分开；名字相同不代表兼容（`research-evidence/strata-2026-11-10/coreai-model.md:115-119`）。
- **会话/状态**：每序列包含 12 层 QSA KV+indexer、36 层 GDN recurrence+conv history、PLE history、gated residual；checkpoint 只保存递推状态，K/V 由主机按位置另存（`research-evidence/strata-2026-11-10/runtime-model.md:126-142`；`engine-offload.md:194-203,230-257`）。

### 2.2 offload / SSD 调度机制（Mac Metal）

- **两类权重**：dense/常驻（模型 mmap 或共享 buffer）；routed experts 存在匿名 mmap arena 的 slot 中，按层尺寸合并 size class，每类一个 LRU（`Strata/metal/src/engine/stream.cpp:125-151,181-221,374-483`；`research-evidence/strata-2026-11-10/engine-offload.md:35-43,49-73`）。
- **逐层握手**：一个 decode 窗口是一条 command buffer，在每层 expert GEMM 前切段；GPU 发 `MTLSharedEvent`，主机 `at_layer` 按 router ids 把缺失专家 `pread(F_NOCACHE)` 读入槽位，再放行 GPU（`Strata/metal/src/mtl_rt.mm:1066-1105`；`Strata/metal/src/engine/window.cpp:1310-1317`；`stream.cpp:620-718`）。
- **预取**：在当前层 FFN 输入上跑下一层 router 的 GEMV，按预测 top-k 预读；预取只能取消尚未开始的 job，已发出的 `pread` 不可中止（`window.cpp:1213-1223`；`stream.cpp:577-618,351-363,643-650`）。
- **边界**：GPU 命令缓冲提交后不可取消；取消只在窗口/chunk 边界；析构无 `munmap/munlock`；失败路径 `exit(3/5/6)`；默认 6 个 I/O 线程、48 次逐层握手/token（`research-evidence/strata-2026-11-10/engine-offload.md:260-305`）。
- **实测记录（[M]，未复现）**：M4 mini 32 GB、IQ3_XXS、arena 12 GB：`.experts` 一读/专家 8.62 tok/s、SSD 等待 31.5 ms/token；GGUF 三读 7.37 tok/s、46.6 ms/token（`Strata/docs/MAC.md:294-305`；`engine-offload.md:282`）。本机 M1 16 GiB 无任何对应数据，不能外推。

### 2.3 后端与平台

- **CUDA-first，不是可运行时替换的 backend 抽象**：核心头文件 `#include <cuda_runtime.h>`；HIP 走 `hip_compat`；Metal 与 SYCL 是独立 CMake 工程；CPU 主要是专家池/测试（`research-evidence/strata-2026-11-10/runtime-model.md:14-16,148-160`）。
- **无 ANE/CoreML 路径**：首方代码/文档检索无命中；自定义 Metal kernel 只能 GPU；没有公开 ANE kernel API（`runtime-model.md:219-225`；`coreai-runtime.md:269-284`）。
- **平台**：Apple silicon M1+ / macOS 15+ 走 Metal；CUDA/HIP/Windows/Linux/SYCL 是另外的工程与文档（`Strata/docs/CAPABILITIES.md:45-51`）。

### 2.4 可复用边界（按代码/策略/不可用分层）

可借鉴（策略/算术级，不是直接复制 Metal 代码）：

1. `arena_budget.h` 的内存预算算术（keep-free、footprint cap、avail 只算可无代价回收页、分步填充、提交前 shrink），纯 C++、可单测、MIT（`Strata/metal/src/engine/arena_budget.h:75-175`；`engine-offload.md:177-203`）。
2. 热度排序初始驻留 + size-class LRU + 当前层 pin + 下一层预测预取 + “未开始才可取消”状态机（`stream.cpp:125-151,351-372,577-618,620-692`）。
3. 无缓冲 I/O（`F_NOCACHE`/`O_DIRECT`）与 `.experts` 旁路连续文件（`stream.cpp:61-65,79-124`；`Strata/src/platform/direct_file.cpp:264-315`）。
4. 状态分解：递推 checkpoint（小、精确）+ 位置化 KV 镜像（大、可按前缀拷贝）+ batch slot 前缀字节拷贝（`window.cpp:255-263,2246-2354`）。
5. 观测口径：命中/预取命中/迟到/miss/取消/等待/填充带宽（`stream.cpp:797-825`）。

需要重写/不可直接复用：Metal 逐层切段与主机回调、`smap` 间接寻址槽位、MSL kernel、Qwen 专属几何/状态布局/`.experts` 格式/MTP 包、macOS VM 统计与 `mlock`（`research-evidence/strata-2026-11-10/engine-offload.md:204-225`；`coreai-runtime.md:320-334`）。

---

## 3. Core AI 约束摘要

### 3.1 模型支持面

- 当前可用基线：Qwen3-0.6B 静态 iOS，ctx256，FP16 计算，默认 INT8 embedding；ANE 参与仅来自用户 asitop 观察，无算子级 trace（`research-evidence/strata-2026-11-10/coreai-model.md:20-44`；`PROJECT_HANDOFF.md:36-39`）。
- Registry：`qwen3_5`/`qwen3_5_moe` 仅 macOS，iOS=No，要求 macOS 27.2+；本机 27.0.1 不满足；没有 48 层/2560/512-expert 的 Strata 预置（`coreai-model.md:131-168`）。
- Bonsai2 27B 是 dense hybrid（64 层/5120/17408，无 MoE），不能套用 Strata 的“按路由只读部分专家”（`coreai-model.md:56-98,188`；`CoreAI-LLM-Bonsai2-Feasibility.md:140-144`）。

### 3.2 运行时 API 与引擎契约

- 可表达：`AIModel.loadFunction` + `InferenceFunction.run(inputs:states:outputViews:)` + `NDArray` descriptor/MTLBuffer/IOSurface；现有静态 Qwen 的 `transformer_input` 就是 hidden-state 形状输入（`research-evidence/strata-2026-11-10/coreai-runtime.md:9,64-96,174-188`）。
- 不可直接使用：官方 LLM 引擎 single-asset、token-ID 入、`out_logits` 出；静态引擎硬编码 `key_cache`/`value_cache`/`load_embeddings`/`extend_*`；未知输入在加载时被 coverage check 拒绝；无 hidden-state 入口；无函数内主机回调/多段图（`coreai-runtime.md:10,98-118,206-212`）。
- 生命周期：`AIModel`/`InferenceFunction` 无公开 unload/驻留查询；释放只能丢引用；`AIModelCache` 只清磁盘特化缓存；释放后 RSS/wired 是否下降**未验证**（`coreai-runtime.md:12,54-62,223-230,365-375`）。
- 状态：静态引擎只接受 0 或 ≥2 个 state，≥2 必须有 `key_cache`/`value_cache`；通用 recurrent state 的 rewind/prefix reuse 未实现（`coreai-runtime.md:116,195,248`）。
- 特化成本：函数数随上下文 bucket 线性增长；ctx2048 首次加载曾等待 900 秒后被停止，系统 `ANECompilerService` 仍在编译（`PROJECT_HANDOFF.md:393-417`；`coreai-model.md:54,252`）。

### 3.3 ANE 边界

- 只能“偏好”：公开 `SpecializationOptions` 没有 ANE-only 或 CPU+ANE/no-GPU；ANE-preferred 的 allowed 集合仍是 CPU/GPU/ANE（`coreai-runtime.md:11,136-148`）。
- 自定义 Metal kernel 发射 `coreai.metal4_kernel`，是 GPU-only；没有公开 ANE kernel API（`coreai-runtime.md:269-284`）。
- 落点只能编译后用 `ComputePlan`/Instruments 检查；preference 不是验收证据（`coreai-runtime.md:292-304`）。

### 3.4 资源目标

- 项目主线：ANE 实际参与，尽量给日常开发保留 CPU/GPU 与内存（`CLAUDE.md` 项目目标）。
- 16 GiB 容量：模型进程典型预算 5–8 GiB；已有约 3.95 GiB swap、5.23 GiB 压缩器占用的历史快照（`research-evidence/strata-2026-11-10/coreai-model.md:242,261`）。

---

## 4. 结合方案矩阵（A–E）

### 4.0 总表

| 方案 | 定义 | 可行性等级 | 一句话结论 | 关键前置/未验证项 | 资源边界 |
| --- | --- | --- | --- | --- | --- |
| **A. 直接使用 Strata/Metal** | 在本机构建并运行 Strata Metal 引擎与其官方模型 | **不可行（当前约束）** | 容量、下载、磁盘、ANE 目标四重冲突 | 需要 ≥64 GB Mac、66–84 GB 下载、独立预算；本机 streaming 未验证 | 下载/磁盘硬阻塞；GPU 占用；不满足 ANE |
| **B. 移植主机 offload/SSD 调度概念到 Core AI runner** | 不复用 kernel，按块导出 hidden-state 图 + 主机调度/预读/状态管理 | **中低（仅主机调度原型）；完整模型低/未验证** | 概念可移植，代码不可复用；先证明接口、生命周期、ANE 落点 | E1 接口、E2 释放后 RSS、E3 ANE 落点、状态连续、特化成本 | toy 原型无需新下载；真实模型仍被 A 的预算阻塞 |
| **C. 仅借鉴设计与评测方法** | 校验清单、tokenizer/API/模板、KV 会话、量化评估、观测口径 | **高** | 立即可做，风险最低，不影响 ANE 主线 | 无关键未验证项；注意许可与语义差异 | 无下载；文档/脚本级；天级 |
| **D. 混合 Metal + Core AI/ANE** | ANE 子图 + Metal/CPU 子图，主机编排 | **低（研究候选，未验证）** | 可拆但难证；GPU 回退会违背保留 GPU 的目标 | 每段落点、跨设备同步/拷贝、两运行时边界 | 小模型原型无需下载；周–月级研究 |
| **E. Strata 作为 Windows/Linux 独立路线** | 在外部 CUDA/HIP/SYCL 机器上独立运行 Strata | **对本项目不适用；外部路线有条件可行（未验证）** | 与 ANE 主线无关；本机无法评估 | 外部硬件/驱动、66 GB+ 模型、独立预算 | 本机 0；外部数十 GB 下载与数小时–数天 |

### 4.1 方案 A：直接使用 Strata/Metal

**定义**：把 Strata 当现成推理栈，在本机构建 Metal 引擎、下载并运行 Qwen3.8-Flash-Next，不与 Core AI 集成。

**可行性等级：不可行（在当前项目约束下）；即使可行也不满足 ANE 目标。**

依据：

- 容量：Q2_0 文件 37.6 GB、需约 46 GB 内存/显存、建议 64 GB（`Strata/docs/MAC.md:39-43`）；本机 16 GiB，模型整体预算约 5–8 GiB（`research-evidence/strata-2026-11-10/coreai-model.md:242`）。
- 迁移策略：16 GiB 上 Q2_0 无法常驻；Strata 把放不下的 pack 标为“从 SSD 读”，低于 16 GB 直接告知不 fit；streaming 只在 32 GB 机器上测过（`Strata/docs/MAC.md:126-129,234`；`coreai-model.md:127,245`）。
- 下载/磁盘：原始 Q2_0/IQ3 包约 66–84 GB（`MAC.md:51`），`MODELS.md:144` 另写 66–76 GB；项目剩余下载约 1.0 GiB、磁盘约 29 GiB（[clone-record.json](research-evidence/strata-2026-11-10/clone-record.json):37-46；`coreai-model.md:237`）。
- 目标冲突：后端是 Metal GPU，不是 ANE；项目要求尽量保留 CPU/GPU 与内存（`runtime-model.md:14-16,219-225`；`CLAUDE.md`）。
- 几何：Mac 引擎只接受 Flash-Next 几何（`Strata/metal/src/engine/window.cpp:699-708`）。

**需要的新工程**：无（只是构建/下载/运行外部软件）；但需要用户把下载预算提高两个数量级、提供 ≥40 GB 磁盘，并在 ≥64 GB Mac 上验证。不是 Core AI 侧工程。

**关键风险**：OOM/swap/watchdog（`Strata/metal/src/engine/arena_budget.h:49-78` 记录了大 arena 触发 panic 的事故背景）；GPU 长时间占用与开发目标冲突；16 GiB streaming 性能/稳定性完全未验证；无 ANE 证据。

**资源/下载/时间边界**：下载 66–84 GB + MTP 草稿层约 6 GB（`Strata/docs/MODELS.md:144`）；磁盘 ≥40 GB；构建 CMake/Metal 与首次特化耗时数小时级（[I] 估算，不是承诺）；本机当前为硬阻塞。**本次未构建、未运行。**

### 4.2 方案 B：把 Strata 的主机 offload/SSD 调度概念移植到 Core AI runner

**定义**：不复用 Strata 的 kernel/引擎，把主机侧调度策略移植到 Core AI：模型切成独立 block 资产/函数，主机传 hidden states、管理每块状态、预读下一块、按引用计数释放。

**可行性等级：中低——主机调度原型有条件可行；完整模型移植为低/未验证。**

支持（源码事实/接口级）：

- 运行时支持命名输入/状态/输出：`InferenceFunction.run(inputs:states:outputViews:)`、`NDArray(descriptor:)`、`MutableViews`；静态 Qwen 的 `transformer_input` 已证明 hidden-state 形状输入不是纸上假设（`research-evidence/strata-2026-11-10/coreai-runtime.md:9,64-96,174-188`）。
- 一个 `AIProgram` 可包含多个 entrypoint，`AIModel.loadFunction` 可按函数加载；`loadFunction` 才物化权重，`AIModel` 本身较轻（`coreai-runtime.md:62,184-186`）。
- 预算算术、热度/LRU、可取消预取、无缓冲 I/O、状态分解、观测口径可作为主机侧设计输入（`engine-offload.md:177-203`）。

缺口（必须新建）：

| 缺口 | 现状 | 需要的新工程 |
| --- | --- | --- |
| hidden-state 块契约 | 官方 LLM 引擎是 token-ID 入/`out_logits` 出；静态引擎拒绝未知输入 | 新导出器：每块 `hidden_in [B,S,H] → hidden_out [B,S,H]`，固定 shape/dtype/layout |
| 每块状态 | 静态引擎要求 KV 对；通用 recurrent rewind 未覆盖 | 每块声明 state names/shapes；reset/checkpoint/restore；多轮一致性 |
| 函数内逐层回调 | Core AI 无等价的 command-buffer 分段/主机回调 | 只能块级拆分（每 N 层一个函数/资产）；函数间开销需实测 |
| 权重换入/卸载 | 无公开 unload、无权重 paging、无动态专家输入接口 | 自建 block pool（loaded/borrow/unloadPending）；丢引用回收；RSS/footprint 证据 |
| 预读 | 无权重 I/O API | 提前 `AIModel(contentsOf:)`/`loadFunction` 下一块；限制并发特化 |
| ANE 落点 | 只有 preference | 每块编译后 `ComputePlan`/Instruments 检查 |

关键风险：

- **奖励模型不匹配**：Strata 的容量收益依赖稀疏 MoE（每 token 只读路由专家）；Core AI 当前基线是 dense Qwen3-0.6B，Bonsai2 27B 也是 dense hybrid。若移植为 dense 块换入，I/O 下界仍是 `W_cold/B`，示例 6 GB/token、3 GB/s → 约 2 s/token（算术假设，不是本机测量）（`PROJECT_HANDOFF.md:542-562`；`engine-offload.md:307-338`）。
- **状态连续**：每块执行前后状态必须连续；卸载后状态仍可达；前缀复用/回滚不能丢 recurrent state（`coreai-model.md:190-203`）。
- **释放是否真实**：没有证据表明丢引用后 wired/RSS 立即下降；这是 B 能否成立的第一道门（`coreai-runtime.md:12,223-230,367-375`）。
- **特化成本**：每块一个函数/资产会放大编译/加载时间；ctx2048 的 28 函数首次加载曾超时（`PROJECT_HANDOFF.md:393-417`）。
- **每个块边界都回主机**：若 hidden-state 搬运和同步吞噬 ANE 利用率，方案失去意义（`coreai-runtime.md:304`）。
- **ANE 不可强制**：块内不兼容算子仍会回退到 CPU/GPU（`coreai-runtime.md:148`）。

**资源/下载/时间边界**：

- **toy 原型（E1–E3）**：使用合成张量或现有 Qwen3-0.6B 的导出设施，不需要新模型下载；新增磁盘以 MB–GiB 级；时间为 1–2 周级 [I 估算]，但每次特化/Instruments 都需用户授权，不能顺带运行。
- **完整 Strata Flash-Next 模型**：与方案 A 相同的下载/容量硬阻塞；另需 Core AI `qwen3_5_moe` 的 iOS 静态实现或 macOS 27.2+ 验证，以及四状态 runner、低比特/Hadamard 保真对照（`coreai-model.md:217-226,265-278`）。
- **目标若为 Bonsai2 27B**：下载 5.5–8 GiB 也超剩余预算；且 dense 无稀疏收益（`coreai-model.md:232-238,244`）。

**结论**：B 的正确表述是“主机调度设计可借鉴、需要新导出器与 runner”，不是“移植 Strata”。先做 E1–E3 三道门，不要先拼完整模型。

### 4.3 方案 C：仅借鉴设计与评测方法

**定义**：不引入 Strata 代码/运行时，只吸收其工程方法与验证口径，用于 Core AI 的导出、加载、服务和评测流程。

**可行性等级：高（立即可做，低风险，无新下载）。**

可借鉴清单：

| 借鉴点 | Strata 证据 | 对 Core AI 的用途 |
| --- | --- | --- |
| 模型元数据/布局/几何的严格校验 | `research-evidence/strata-2026-11-10/runtime-model.md:84-93,206-218`；`Strata/include/strata/artifact/gguf_reader.hpp:554-600,645-665,849-866` | 导出后做“声明形状 vs 编译目标”检查，避免静默跑错 |
| tokenizer 抽取与往返一致性 | `runtime-model.md:99-107`；`Strata/tools/strata_tokenizer.py` | 本地 tokenizer 与推理图分离；`decode(encode(s))==s` 测试 |
| chat template/tool parser/reasoning | `runtime-model.md:104-107,213`；`Strata/serve/chat_template.jinja`、`serve/frontend.py` | 本地聊天/Agent 兼容层设计参考 |
| OpenAI/Anthropic/Responses API | `runtime-model.md:111-122,214`；`Strata/serve/server.py` | 请求/流式/工具/图像/错误语义参考 |
| KV 前缀缓存、会话快照、park 缓存 | `runtime-model.md:137,215`；`Strata/docs/DETAILS.md:714-730` | 多轮/子代理前缀复用设计参考 |
| 量化质量评估（Q8_0 yardstick、top-1/KL/perplexity） | `runtime-model.md:190,216`；`Strata/docs/QUANTS.md:73-86`、`tools/quant_quality.py` | Core AI 低比特/Hadamard 适配的对照方法 |
| 内存预算算术与观测口径 | `engine-offload.md:177-203`；`Strata/metal/src/engine/arena_budget.h:75-175` | 主机调度器预算公式与诊断指标 |
| 基准/证据分层习惯 | `runtime-model.md:256-260`；`engine-offload.md:6-7` | 区分源码事实、历史测量、推断、未验证 |

**需要的新工程**：小规模文档/脚本层（校验清单、导出后检查、证据模板、评测脚本），不需要新 runtime、不需要修改 Core AI 引擎。

**关键风险**：Strata 服务层是 Python，Core AI 是 Swift；模板/解析器与 Qwen 系绑定，其他模型需自写；许可上 Strata 主体 MIT，但 `third_party/` 各自许可，复制代码需逐项审查并保留版权（`runtime-model.md:227`）。即使采用 C 路线，也不得直接复制第三方 kernel；模型权重许可需单独审查。

**资源/下载/时间边界**：无模型下载；无 GPU 任务；文档/脚本为主，天级 [I 估算]。这是当前唯一可以立即推进且不触碰硬件边界的路线。

### 4.4 方案 D：混合 Metal + Core AI/ANE

**定义**：把 ANE 可支持的子图放 Core AI/ANE，把不支持的算子、状态更新或自定义 kernel 放 Metal/CPU，主机编排两段执行。

**可行性等级：低（研究候选，未验证）。**

依据：

- Core AI 的自定义 Metal kernel 发射 `coreai.metal4_kernel`，明确是 GPU 执行单元；没有公开 ANE kernel API（`research-evidence/strata-2026-11-10/coreai-runtime.md:14,269-284`）。
- ANE 只有偏好，无 ANE-only/no-GPU；不兼容算子会导致图分裂与设备间搬运（`coreai-runtime.md:11,148,284`）。
- Strata 的 Metal kernel 是其 GGUF/MoE/量化布局专用，不能直接塞进 Core AI 图；Strata 引擎也不提供可链接的 Core AI 后端（`runtime-model.md:221-226`；`coreai-runtime.md:324,359`）。

**需要的新工程**：按设备/算子拆图的导出器；跨设备 hidden-state/状态搬运与同步；运行时编排；每段 `ComputePlan`/Instruments 证据；延迟与资源测量。

**关键风险**：GPU 回退可能使 ANE 目标落空并持续占用 GPU（与“保留 GPU 给开发”冲突）；同步/拷贝开销未测；两套运行时同进程边界的资源归属不清；数值/布局对齐成本高。

**资源/下载/时间边界**：小模型原型可复用现有 Qwen3-0.6B 或合成图，无需新下载；工程与测量为周–月级研究 [I 估算]；大模型仍受 A 的下载/内存阻塞。**本次未做任何设备拆分或落点测量。**

### 4.5 方案 E：把 Strata 作为 Windows/Linux 独立路线

**定义**：不在本机 macOS/ANE 上结合；把 Strata 部署到有 Windows/Linux + NVIDIA/AMD/Intel GPU 的外部机器上独立运行。

**可行性等级：对本项目主线不适用；作为外部独立路线有条件可行（未验证）；本机无法评估。**

依据：

- Strata 有 CUDA/HIP/SYCL 工程与 Windows/Linux 文档；SYCL 在 CMake 中标为 EXPERIMENTAL，文档成熟度表述不一致（`research-evidence/strata-2026-11-10/runtime-model.md:150-170,156,260`；`Strata/docs/CAPABILITIES.md:45-51`）。
- 本机是 macOS M1；Strata Mac 路径是 Metal，不是 Windows/Linux（`runtime-model.md:150-160`）。
- 模型下载与容量要求与 A 相同甚至更大（DeepSeek 40×384 experts + 203 GB Engram 等）（`runtime-model.md:63-70`）。

**需要的新工程**：无（外部直接部署 Strata）；但需要外部硬件、驱动、模型下载和独立预算。若要与 Core AI 互通，等价于 D 或 B 的新工程。

**关键风险**：与 ANE 目标无关；模型/硬件兼容性未验证；下载 66 GB+；外部机器的数据/预算边界需要用户明确；不能把外部 Strata 成绩当作本机或 Core AI 证据。

**资源/下载/时间边界**：本机 0；外部数十 GB 下载 + 数小时–数天部署与调优 [I 估算]；需要用户另行授权与硬件。**本次未构建、未运行。**

---

## 5. 事实、推断与未验证清单

### 5.1 源码/文档事实（[F]）

- Strata 固定 commit、MIT 许可、浅克隆干净，未构建/未运行（[clone-record.json](research-evidence/strata-2026-11-10/clone-record.json):1-25,83-91；`Strata/LICENSE:1-3`）。
- Mac 引擎几何绑定 Flash-Next；`Window::init` 不匹配即拒绝（`Strata/include/strata/core/geometry.hpp:23-60`；`Strata/metal/src/engine/window.cpp:699-708`）。
- Strata 的 expert streaming、LRU、预测预取、逐层 Metal 握手、状态 checkpoint/KV 分解、无显式 munmap/unlock（`research-evidence/strata-2026-11-10/engine-offload.md:49-114,228-305`）。
- Strata 后端为 CUDA-first，Metal/SYCL 是独立工程，无 ANE/CoreML（`runtime-model.md:148-170,219-225`）。
- Core AI 静态引擎为 single-asset、token-ID 入、`out_logits` 出、KV 对必需、单序列；无 hidden-state 入口、无 unload、无函数内主机回调（`coreai-runtime.md:98-118,161-212,214-251`）。
- Core AI 的 ANE 只有 preference，无 ANE-only/no-GPU；自定义 Metal kernel 是 GPU-only（`coreai-runtime.md:136-148,269-284`）。
- Core AI 没有 Strata 模型的预置，`qwen3_5_moe` 无 iOS 静态类，要求 macOS 27.2+（`coreai-model.md:131-168`）。
- 项目 ctx256 基线、ANE 观察、ctx2048 特化超时等本机记录（`PROJECT_HANDOFF.md:36-39,181-200,393-417`）。

### 5.2 推断（[I]）

- QSA 的展开含义、Strata 的 CPU/GPU 并行收益、ANE 利用率会被块边界吞噬的程度。
- 把 Strata 的主机调度策略映射到 Core AI 后，函数级拆分能否达到可接受吞吐。
- 混合 Metal+ANE 的可行性；Strata dense 与稀疏结果不可直接类比到 Bonsai2。
- 时间估算（1–2 周 toy、周–月研究）均为工程判断，不是承诺。

### 5.3 未验证（[U]）——报告中不得写成已完成

1. Strata 在本机（M1 16 GiB）的构建、运行、峰值内存、swap、速度、ANE/GPU 活动——**均未验证；本次未构建未运行**。
2. Core AI 加载/导出任何 Strata 模型——**没有发生，当前也没有可用的 checkpoint/注册/系统版本路径**。
3. Core AI hidden-state 分块图的导出、加载、运行与数值一致性。
4. 丢引用/`ModelResources.unloadResources()` 后 RSS/wired/footprint 是否真实下降。
5. 同一 `.aimodel` 多函数/多块的权重共享、释放隔离与特化成本。
6. 每块 ANE 落点的 `ComputePlan`/Instruments 证据。
7. 静态引擎在额外 conv/recurrent 状态下的 prefix reuse/rewind 正确性。
8. Strata 的 SSD 数字在 M1 16 GiB 上是否成立；文档数字均为 [M]，未复现。
9. Strata 与 Core AI 同进程链接、两套运行时的资源归属与生命周期。
10. 任何“直接接入/配置即用”的说法所需的全部前置证据（列出见 `coreai-model.md:265-278`）。

---

## 6. 推荐的最小下一步（不执行）

按“先零风险、再最小技术门槛”的顺序：

### 6.1 立即可做（C 路线，零下载）

1. 把 Strata 的校验清单落到 Core AI 导出/加载文档：声明形状 vs 编译目标、tokenizer 往返、KV 前缀/状态契约、量化对照方法、证据分层模板（参考 `runtime-model.md:206-218`；`coreai-runtime.md:292-304`）。
2. 在项目文档中登记本报告的结论与未验证项，避免把 Strata 的 [M] 数字当作本机证据。

### 6.2 最小技术验证（B 路线，仅 toy 块；**本次未执行**）

只做三件事，不做完整模型：

- **E1（接口）**：导出一个两层 toy 模型，每层 `hidden_in→hidden_out` + 一个 state；主机依次 `AIModel.loadFunction` / `InferenceFunction.run`，与单图整模型输出对照。只需合成张量或现有小模型设施，不下载大权重（`coreai-runtime.md:204-212,377-383`）。
- **E2（生命周期）**：同一块加载→run→丢引用→再加载；记录 `physical footprint`/RSS、wired、压缩器/swap、`AIModelCache` 命中与特化耗时。证明释放后确实下降，或明确记录不下降（这是 B 的第一道 go/no-go 门）。
- **E3（ANE 落点）**：对 E1 的块导出 debug info，跑 `ComputePlan`；必要时用 Instruments 复核。若大部分工作落 CPU/GPU，停止 B 的扩展。

明确不做：不下载 Strata/Bonsai2 权重；不构建 Strata；不把 Strata 代码链接进 Core AI；不在现有静态引擎上硬喂 hidden states；不宣称已运行。E1–E3 涉及导出、特化、可能触发 `ANECompilerService`，需要用户明确授权后另起任务执行（项目规则：不随文档任务顺带启动推理/重编译）。

---

## 7. Go / No-Go 条件

### 7.1 全局

- **Go（C）**：文档/校验清单/评测方法借鉴，无下载、无运行，可立即推进。
- **Go（B-toy）**：仅当用户授权 E1–E3，且满足：E1 输出与参考一致；E2 证明真实内存归还且状态连续；E3 显示 ANE 落点可接受（或明确记录混合落点与代价）；特化/调度开销在可接受范围。任何一个失败即 No-Go 回退 C。
- **No-Go（A）**：当前 16 GiB、约 1.0 GiB 下载预算、约 29 GiB 磁盘、无 ANE 目标——全部不满足。只有用户把目标改成“在 ≥64 GB Mac 上复现 Strata”并批准 66–84 GB 下载时才重新评估；即使那样也不解决 Core AI 集成。
- **No-Go（B-full / 真实 Strata 模型）**：下载 66–84 GB > 剩余预算；Q2_0 需约 46 GB 内存 > 16 GiB；本机 streaming 未验证；Core AI 无该模型预置/iOS 类；macOS 27.0.1 < 27.2；无四状态 runner 与低比特保真证据。条件解除前不得安排下载或“接一下试试”。
- **No-Go（D-full）**：未证明具体算子的 ANE/GPU 分割与跨设备开销；不得把自定义 Metal kernel 当作 ANE 扩展；若产生持续 GPU 占用则与本项目目标冲突。
- **No-Go（E）**：不作为本项目主线；只有用户另有多平台硬件与独立预算、并明确要独立研究 Strata 时才考虑，且结果不能算作本机/ANE 证据。

### 7.2 需要用户明确决定的边界

1. 是否把下载预算从 3 GB 提高（若要走 A/B-full/E，至少需要 66–84 GB 量级，取决于 pack）。
2. 是否提供 ≥40 GB 磁盘与 ≥64 GB Mac（A/B-full）。
3. 是否授权 E1–E3 的导出、特化、ComputePlan/Instruments（会占用 ANE 编译与系统资源）。
4. 是否接受“ANE 部分落点 + CPU/GPU 回退”的混合目标（D）；当前项目主线是 ANE 为主，默认答案是 No。

---

## 8. 交付边界与未执行项

- 已完成：综合四份证据报告与 clone-record；核对 Strata 固定 HEAD、许可、文档关键行；写入本报告。
- 未执行：Strata 构建/运行/依赖安装；模型下载；Core AI 导出/特化/加载；ComputePlan；Instruments；任何基准、内存或吞吐测量；任何 Git 提交。
- 本报告没有新增对 Strata 源码或项目的修改；`Strata/` 仍为只读研究克隆（clone-record.json:83-91）。
- 后续文档索引更新（README/交接）由 docs-verifier 的 T9 处理；本报告不直接改写 `PROJECT_HANDOFF.md`，避免与并行任务冲突。

---

## 9. 引用索引

### 9.1 证据报告（本目录）

- [clone-record.json](research-evidence/strata-2026-11-10/clone-record.json)：固定 commit、日期、路径、体积、预算、传输方式、未执行项。
- [engine-offload.md](research-evidence/strata-2026-11-10/engine-offload.md)：offload/arena/LRU/预取/状态/取消/释放/边界。
- [runtime-model.md](research-evidence/strata-2026-11-10/runtime-model.md)：模型家族、加载、tokenizer/API、后端、量化、可参考/冲突面。
- [coreai-runtime.md](research-evidence/strata-2026-11-10/coreai-runtime.md)：Core AI 运行时 API、静态/动态引擎、ANE、卸载、块调度缺口、E1–E5 建议。
- [coreai-model.md](research-evidence/strata-2026-11-10/coreai-model.md)：Qwen3-0.6B 基线、Bonsai2、Strata 几何、Core AI registry/导出、容量与预算。

### 9.2 Strata 本地源码（固定 504b1433）

- `Strata/LICENSE:1-3`：MIT。
- `Strata/include/strata/core/geometry.hpp:23-60`：Flash-Next 几何默认值。
- `Strata/metal/src/engine/window.cpp:699-708`：几何不匹配拒绝。
- `Strata/src/split/src/model.hpp:22-42`：FNX_27B 与 Flash-Next 显式区分。
- `Strata/metal/src/engine/stream.cpp:61-65,79-124,125-151,351-372,577-618,620-718`：I/O、旁路文件、size class、取消/预取、at_layer。
- `Strata/metal/src/engine/arena_budget.h:75-175`：预算算术。
- `Strata/metal/src/mtl_rt.mm:1066-1105`：Metal 分段与主机握手。
- `Strata/docs/MAC.md:39-53,126-129,234,294-310`：容量、streaming、实测记录 [M]。
- `Strata/docs/MODELS.md:144`：下载 66–76 GB（与 MAC.md:51 的 66–84 GB 不一致，按较大值计）。

### 9.3 项目文件

- `PROJECT_HANDOFF.md:36-39,181-200,393-417,487-500,542-562`：ctx256 基线、ANE 观察、特化超时、Strata/Bonsai2 对照、SSD 下界。
- `CoreAI-ANE-Feasibility.md:85-91`：ANE 目标下 SSD 分层的边界。
- `CoreAI-LLM-Bonsai2-Feasibility.md:140-144`：稠密 SSD 的 `W_cold/B` 下界。
- `Mac-16GiB-Model-Capacity.md:42-55`：16 GiB 进程预算。
- `CLAUDE.md`：项目目标、下载/运行/验证边界。

### 9.4 证据等级汇总

- 本报告第 2–3 节为 [F] 为主（源码/文档直接陈述），少量 [I] 已标注。
- 第 4 节各方案的等级与时间边界为综合判断，包含 [I]；所有“运行/吞吐/ANE 落点”均为 [U]，除非明确标为 [M]（Strata 文档记录，未复现）。
- 任何未在本地复现的数字（Strata 吞吐、SSD 等待、内存占用）不得作为本机结论引用。
