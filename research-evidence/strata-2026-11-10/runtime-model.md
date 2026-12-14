# Strata 模型与运行时层分析

- 分析对象：`/Users/TrustedInstaller/Documents/CoreAI/Strata`
- 固定 commit：`504b143342a9fe1aa8320a7b31e11f5c0ac265c3`（2026-11-09，已用 `git rev-parse HEAD` 核对；工作树无已跟踪文件改动）
- 方法：只读阅读 `src/`、`include/`、`metal/`、`sycl/`、`serve/`、`integrations/`、`strata.py`、`strata_cli/`、CMake、requirements、README/docs。
- **本次未构建、未运行、未下载模型、未调用 API、未做 ANE/Metal/SYCL 实测。** 下文“事实”指代码或文档明示；“推断”指由命名、注释和结构推出；“未验证”指没有运行证据或文档没有给出可复核数据。

---

## 0. 结论摘要

1. **模型架构**：公开支持三个顶层家族：Qwen3.8-Flash-Next（GGUF arch `qwen4exp`）、Qwen3.6-35B-A3B（`qwen35moe`）、DeepSeekV4.1-Flash-1017（独立 `strata-dsv41` 引擎）。两个 Qwen 家族都是 **MoE + 混合序列混合器**：Qwen3.8 是 36 层 Gated DeltaNet（GDN，循环状态）+ 12 层 QSA 稀疏全注意力（带 indexer/top-k），Qwen3.6 是 GDN + 稠密注意力（约 3:1）。**没有 dense（非 MoE）公开模型**；“dense hybrid”若指“稠密注意力 + 线性注意力”，Qwen3.6 符合；若指 dense FFN，则三个家族都不是。
2. **加载/服务**：GGUF v3、mmap、多 shard；严格校验架构键、张量布局、文件内边界，并按编译期几何拒绝不匹配模型。tokenizer 不放在引擎里，而是从 GGUF 抽出到 pack 的 `tokenizer/`，由 Python 服务器按字节级 BPE 加载；chat template 优先用模型自带的 Jinja。API 同时提供 OpenAI Chat Completions、OpenAI Responses、Anthropic Messages。
3. **后端**：不是 Metal 专属，也**不是可运行时替换的通用后端抽象**。主引擎以 CUDA 源码为基准；HIP 走兼容层；Metal 是独立 CMake 工程 + `metal_compat`（把 CUDA 调用名映射到 Metal runtime）；SYCL 是独立工程 + 迁移副本；CPU 主要承担专家池/测试，不是 Qwen 家族的完整推理后端。无 ANE/CoreML 路径。
4. **量化**：读取器明示支持 F16/BF16、Q4_0/Q5_1/Q8_0、Q4_K/Q5_K/Q6_K、IQ1/IQ2/IQ3、Q2_0（type 42，该引擎主打的 ternary 2-bit）、NVFP4、MXFP4、Gyro/APR trellis（TQ2_T/TQK6/TQK7/TQP5-7）等。Hadamard 有两处实际用途：Gyro 专家的激活侧旋转；Q4_0 KV 的 256 点 FWHT 旋转。KV 默认 INT8，另有 q4_0、k8v4、streaming、grow。
5. **对 Core AI**：可参考的是 **GGUF 元数据/布局校验、tokenizer/chat template/tool parser、OpenAI/Anthropic 兼容层、KV 前缀缓存/会话快照、量化质量评估方法**；冲突的是 **执行后端（CUDA/PTX/Metal/SYCL，无 ANE）、模型规模/专家 offload/SSD 流式、动态 MoE 调度与大内存假设、静态编译期几何**。Strata 不能作为 Core AI 的 ANE 推理实现直接复用；最多是服务层与验证方法参考。

---

## 1. 支持的模型架构

### 1.1 家族清单（事实）

`include/strata/artifact/model_family.hpp:15-25` 只枚举了两个 GGUF 架构：

| 家族 | GGUF arch | 引擎路径 | 公开状态 |
|---|---|---|---|
| Qwen3.8-Flash-Next 及其变体 | `qwen4exp` | 主 Flash-Next 引擎 | 公开；README `README.md:33-40`、AGENTS `AGENTS.md:3-4` |
| Qwen3.6-35B-A3B | `qwen35moe` | 独立 `src/qwen35`，CUDA/HIP 的 `strata` 在入口切换 | 公开；`docs/QWEN36.md:3-9` |
| DeepSeekV4.1-Flash-1017 | 不走 `model_family.hpp` | 独立 `strata-dsv41`（`src/dsv41`） | 公开；`docs/DEEPSEEK41.md:3-6`、`docs/AI_REFERENCE.md:32` |

`model_family.hpp:51-62` 还说明：Flash-Next 路径只跑 `Qwen4Exp`；`qwen35moe` 在 CUDA/HIP 构建里由 `main()` 切到自己的引擎，SYCL 构建没有该路径，会以 `model_family_not_supported` 拒绝。另一处独立入口见 `src/qwen35/q36_main.cpp:1-5`。

### 1.2 Qwen3.8-Flash-Next（`qwen4exp`）

**事实**（`include/strata/core/geometry.hpp:24-66`、`include/strata/core/family_layout.hpp:139-217`）：

- 48 层 trunk，hidden `n_embd=2560`，词表 248,320。
- `full_attention_interval=4`：第 3、7、…、47 层为全注意力，共 12 层；其余 36 层为 GDN。`session.hpp:1-14` 明确写“12 QSA states (KV cache + indexer) and 36 GDN states (recurrence + conv history)”。
- QSA 层：24 个 query heads、2 个 KV heads、head_dim 256、RoPE 旋转 64 维；indexer 4 个 query heads、key 宽 128、每 4 个 cell 池化一个 key、top-k 预算 2048 个 cell。`has_indexer()` 的注释是“false: dense attention only”，反过来说明 QSA 是带 indexer 的稀疏选择。
- GDN 层：state size 128、16 个 K heads、48 个 V heads、conv kernel 4。
- **每层都是 MoE**：512 个 routed experts，top-10，FFN 宽 640；另有一个 shared expert（`n_ff_shexp=640`）。
- **每层都有 hyper-connections**：`hc=4`，低秩 320；残差不是普通 pre-norm。
- **MTP**：`n_mtp_layers` 是模型文件内 MTP block 数；Flash-Next 文档描述“model's own MTP layer drafts up to 3 tokens”（`docs/HOW_IT_WORKS.md:43`、`docs/DETAILS.md:338`）。
- **PLE/n-gram**：布局表之外，`token_embd.weight`、`output.weight` 之外还有 PLE 表；`session.hpp:83-88` 把 PLE 历史明确列为序列状态；`docs/HOW_IT_WORKS.md:31` 描述 SSD 上的 n-gram 表。

**推断**：QSA 是“全注意力 + indexer 选 top-k cell”的稀疏注意力；`idx_top_k=2048`、`idx_block=4`、`compress_ratios` 校验（`include/strata/artifact/gguf_reader.hpp:768`）都指向这种结构。仓库没有给出一篇完整的模型论文定义，因此“QSA = Qwen Sparse Attention”的展开名属于推断。

**是否 dense hybrid**：不是 dense 模型。它是 **MoE + 混合注意力（36 GDN 循环层 + 12 稀疏全注意力层）**。如果“dense hybrid”仅指注意力混合器，那么它属于 hybrid，但注意力半边是稀疏的而不是稠密。

### 1.3 Qwen3.6-35B-A3B（`qwen35moe`）

**事实**：

- 35B MoE，3B active，256 experts，top-8（`docs/QWEN36.md:3-4`）。
- 同一份 tokenizer、同样的 GDN + gated-attention 3:1 层模式（`model_family.hpp:3-5`）。
- 与 Qwen3.8 不同：`family_layout.hpp:63-66` 明确把 `hc/hc_lr` 置 0（普通 pre-norm 残差），把 `idx_q_heads/idx_key_dim` 置 0（**dense attention，无稀疏 indexer**）。
- GGUF 自带 MTP block：读取 `qwen35moe.nextn_predict_layers`，布局表在 trunk 之后检查 `blk.40` 的 `nextn.*` 张量（`family_layout.hpp:63-64, 210-216`）。
- 独立引擎在 CUDA/HIP 上；SYCL 和 Mac 不跑（`docs/QWEN36.md:7-9`、`docs/AI_REFERENCE.md:34`）。

**结论**：Qwen3.6 是 **MoE + GDN/稠密注意力混合**，符合“dense attention hybrid”的常见含义；它也不是 dense FFN 模型。

### 1.4 DeepSeekV4.1-Flash-1017

**事实**：

- 40 层、每层 384 experts、每 token 用 6 个；旁边有 203 GB n-gram/Engram 表（`docs/DEEPSEEK41.md:3-6`）。
- 独立引擎 `strata-dsv41`，`src/dsv41`，移植自 Project Maya 的 `maya-ds4`（MIT，notice 在 `third_party/project-maya`）。
- Unsloth UD-Q8_K_XL 为 9 shards、508.4 GB，experts 为 MXFP4，其余 BF16；官方 2-bit 套件为 IQ1_M / IQ2_XXS / IQ2_XS（`docs/DEEPSEEK41.md:3-6`、`docs/AI_REFERENCE.md:32`）。
- 硬件：NVIDIA Windows/Linux、DGX Spark、Strix Halo、Radeon AI PRO R9700、Apple Silicon 64 GB+；**不支持 Intel Arc**（`docs/AI_REFERENCE.md:32`）。

### 1.5 其他几何头不是公开模型

`include/strata/core/geometries/q4_lite.hpp`、`q4_mid.hpp`、`q4_big.hpp` 是合成的编译目标（文件头均写“A synthetic target …, not a published model”），分别模拟 35B-A3B 类、122B-A10B 类、397B-A17B 类形状。它们用于验证几何可选择性，不应计入“支持的模型”。

---

## 2. 模型加载、tokenizer/chat template、API、KV/状态

### 2.1 模型加载与校验

**事实**：

- **GGUF 读取器不依赖 ggml**：`include/strata/artifact/gguf_reader.hpp:397` 起是 `GgufFile`，支持 mmap；`gguf_reader.hpp:554-600` 的 `GgufModel` 一次打开同一模型的全部 shard，元数据只从第 1 个 shard 读，张量按名字跨 shard 查找。
- **多 shard 防错**：后续 shard 的 `split.count/split.no/split.tensors.count` 必须与第 1 个一致；总张量数必须对得上；同名张量出现在两个 shard 直接拒绝（`gguf_reader.hpp:562-577`）。Unsloth 的 UD-Q4_K_XL 甚至是“shard 1 只有元数据、没有张量”的极端情况（`:557-560`）。
- **每个张量必须落在文件内**：`in_bounds()` 检查已知字节数不超过 payload 剩余（`gguf_reader.hpp:594-600`）。
- **布局表**：`family_layout.hpp:154-234` 为两种家族分别列出每层和全局张量名与 GGUF 形状；`check_gguf_layout()` 逐项检查存在性、形状、块大小、边界；`qwen35moe` 的表是完整的，出现表外 `blk.*` 也拒绝（`:236-282`）。
- **几何从 GGUF 读，再与编译期形状对比**：`geometry_from_gguf()`（`family_layout.hpp:31-94`）读取 `embedding_length`、`block_count`、`attention.*`、`ssm.*`、`expert_*`、`full_attention_interval`、`hyper_connection.*`、`attention.indexer.*` 等；`compiled_geometry_mismatch()`（`:99-136`）逐个字段与 `kCompiledGeometry` 比较，不一致就拒绝。`geometry.hpp:6-15` 说明 CUDA/HIP kernel 把多数维度固定在编译期，每个 kernel `static_assert`，所以模型形状必须在编译目标内。
- **架构守卫**：`check_architecture()` 对 `qwen4exp` 走严格几何检查；对 `qwen35moe` 要求所有几何键都存在（`gguf_reader.hpp:645-665, 849-866`）。不认识的 arch 按名字拒绝，不会误跑。
- **运行时形态**：`StrataEngine` 让一个 `strata --serve` 进程常驻，权重、专家 arena 和 VRAM tier 只加载一次，通过 stdin/stdout 收发 token id（`serve/server.py:23-25, 1209-1211`）。
- **pack**：tokenizer 从 GGUF 元数据抽出到 `<pack>/tokenizer/`（`tools/strata_tokenizer.py:3-10, 486-526`）；Gyro/Hadamard 还会生成 `hadamard.txt`，native expert 包生成 `native_experts.txt` v5（`include/strata/kernels/cpu/hadamard.hpp:12-15`、`expert_layout.hpp:109` 附近）。`docs/QUANTS.md:24-28` 说明同一个 Qwen3.8 文件中 attention/SSM/hyper-connection/shared-expert/PLE 键值/token embedding 是 Q8_0，router F32，QSA indexer BF16，输出头 Q8_0。

**推断**：引擎直接读 GGUF 或读 pack 的 `experts.bin` 取决于配置与量化类型；仓库同时存在两条路径（`--mmap-experts` 读 GGUF、native pack 读 `experts.bin`，见 `docs/DETAILS.md:247-251` 与 `docs/NVFP4.md:44-46`）。没有在本次 checkout 里运行验证。

**未验证**：加载耗时、峰值内存、shard 校验在真实模型上的行为、pack 生成的完整性；本次未运行 `setup.py`、`strata-load` 或引擎。

### 2.2 tokenizer 与 chat template

**事实**：

- tokenizer 的“参考实现”是 `tools/strata_tokenizer.py`。它读取 pack 的 `vocab.json`、`merges.txt`、`token_type.json`、`tokenizer.json`，实现 GPT-2 byte-level BPE；示例模型 vocab 248,320、merges 247,587，预分词器名为 `qwen35`；DeepSeek-V3/V4.1 用 `deepseek3` 规则（`tools/strata_tokenizer.py:1-14, 48-69, 191-202`）。
- 关键设计是**往返一致性**：`decode(encode(s)) == s`，覆盖多字节 UTF-8、emoji、组合字符、空白和控制字节；未知的 pre-tokenizer 直接报错，绝不拿 Qwen 规则去切别的模型（`:1-14, 104-122`）。
- 服务器在启动时加载 pack tokenizer；若配置文件指定 `tokenizer` 目录则覆盖默认 `pack/full/tokenizer`；找不到 `vocab.json` 且 engine 是 `strata` 就报错，不会静默用字节 tokenizer（`serve/server.py:9897-9898, 10041-10063`）。
- chat template：优先用模型 pack 里的 `chat_template.jinja`；否则用仓库默认 `serve/chat_template.jinja`（`serve/server.py:10183-10191`）。默认模板是 Qwen 系 `<|im_start|>` 格式，支持 system/developer 合并、`<think>` 推理段、`enable_thinking` / `reasoning_effort`（xhigh/medium/low）、XML 风格工具调用、vision/video 占位符（`serve/chat_template.jinja:42-94, 106-183`）。
- 输出侧 `serve/frontend.py` 的 `OutputParser` 增量解析 `<think>`、正文和 `<tool_call>`，处理代码围栏、被引用的调用、未闭合调用、工具名别名等；Anthropic 消息到内部消息的转换在 `anthropic_to_messages`（`serve/frontend.py:655-677, 1173-1269`）。

**结论**：tokenizer/chat template 属于 **Python 服务层**，引擎只接受 token id。这与 Core AI 若采用“本地 tokenizer + CoreML 图”的分层有直接参考价值。

### 2.3 OpenAI / Anthropic / Responses API

**事实**：

- 端点：`POST /v1/chat/completions`（OpenAI，流式/非流式）、`POST /v1/messages`（Anthropic，流式/非流式）、`POST /v1/responses`（OpenAI Responses，**无状态**，不保存 response）、`POST /v1/messages/count_tokens`，以及 `GET /v1/models`、`/models`、`/props`、`/slots`、`/health`、`/mcp`、`/v1/status`（`serve/server.py:6-25, 8180-8260, 8662-8664`；文档 `docs/AI_REFERENCE.md:94-100`）。
- OpenAI 与 Anthropic 共用同一条聊天/生成路径；Anthropic 请求经 `anthropic_to_messages()` 转成内部 messages/tools/kwargs，工具经 `anthropic_tools()` 处理，SSE 事件由 `anthropic_events()` 生成（`serve/server.py:8824-8839, 7343`）。
- 推理内容：支持 `reasoning_effort`、`enable_thinking`、Anthropic 的 `thinking`/`budget_tokens` 语义（`serve/frontend.py:147-178, 677-751`）。
- 工具调用：模板使用 XML `<tool_call>`；服务层解析成 OpenAI/Anthropic 的原生 tool call；支持 MCP 工具，但只有请求显式带 `"strata_mcp": true` 才提供（`serve/server.py:11-12`）。
- 图像：OpenAI `image_url` 与 Anthropic image block 经 `strata-vision`（mmproj）编码成 embedding（GENI）后进入引擎；支持 base64、http(s)、本地路径，WebP/TIFF/AVIF 先用 Pillow 转 PNG（`serve/server.py:13-16`）。
- 上下文：prompt 本身超长直接 400，不截断；prompt 能放下但 prompt+max_tokens 放不下时默认缩短 max_tokens，可用 `--no-fit-max-tokens` 恢复严格 400（`serve/server.py:17-21`）。
- 并发：默认“one sequence at a time behind a FIFO”（`serve/server.py:7`）；但 Qwen3.6 独立引擎支持 `--parallel N` / `--batch N`，每个 slot 保留自己的 KV/循环状态（`docs/QWEN36.md:74-75`）。**这是文档/实现的差异点**：服务器默认串行与引擎批处理是两层能力，不应混为一谈。
- 认证：`Authorization: Bearer` 或 `x-api-key`；本地默认 loopback；跨网络时可启用 API key（`serve/server.py:9906-9908`、AGENTS.md:63）。

**结论**：这是一个“OpenAI + Anthropic + Responses”兼容前端，兼容层是 Strata 最适合被 Core AI 借鉴/复用的部分之一。

### 2.4 KV 与状态

**Qwen3.8（事实）**：

- 每个序列的状态包括：12 个 QSA 层的 KV cache + indexer、36 个 GDN 层的 recurrence + conv history、gated residual、PLE 历史、每 token 的 expert handoff（`include/strata/core/session.hpp:1-14, 29-48, 83-88`）。
- 零 token 路径分配：`session_bytes()`/`session_init()` 一次性按 `max_cells` 切好所有层的状态，避免首 token 时 `cudaMalloc`（`session.hpp:91-102`）。
- KV 选项（`docs/DETAILS.md:229-237`）：
  - `--kv int8` 默认，8-bit。
  - `--kv q4_0`：Hadamard 旋转后 4-bit，KV 内存约减半，128K 约快 4%，长文精度下降（perplexity +8-12%）。
  - `--kv k8v4`：K 8-bit、V 旋转 4-bit，比 8-bit 少 23% KV，长文比 q4_0 更准，prompt 慢 2-5%。
  - `--kv-streaming`：KV 主体留在 RAM，只把 attention 读取的部分放 VRAM（128K 约 1.7 GB RAM），给专家 cache 腾 VRAM。
  - `--kv-grow`：按请求实际到达的 cell 分配 VRAM，单 GPU、全 KV 在 VRAM、所有专家在 RAM 等条件满足才启用。
- 页表/流式结构：`include/strata/core/layer.hpp:210-235` 有 fp16/INT8/q4/k8v4 的 K/V pool、`page_table`、`kv_mode`（0 全 VRAM、1 流式、2 drafter ring）；`include/strata/kernels/kv_q4.hpp:1-13` 说明 Q4_0 每 cell/head 144 B，而 INT8 1,056 B。
- 会话缓存：最多 6 个 RAM checkpoint，每个约 118 MB；每轮 assistant turn 开始、每 16K prompt token 取一个；只在 prompt token 与图片完全前缀匹配时复用；另有 host-RAM 会话 park 缓存和自定义格式的磁盘 session 文件（`docs/DETAILS.md:714-730`）。
- MTP/draft 状态也算 session 状态的一部分；多 GPU layer split 时按 layer range 切分状态（`session.hpp:50-60`）。

**Qwen3.6（事实）**：每个 batch slot 在 32K 上下文下保留 1.5 GB fp32 K/V（10 个 attention 层 + MTP block，45 KB/token）和 0.07 GB 循环状态；slot 数受 VRAM 限制（`docs/QWEN36.md:74-75`）。

**DeepSeek（事实）**：KV cache 在 VRAM；默认上下文 8192，可到 1M；长 prompt 的 indexer 工作量随长度平方增长；专家/RAM/SSD 由独立引擎管理（`docs/DEEPSEEK41.md:3-9, 109-117`）。

---

## 3. 后端：Metal 专属还是可替换？

### 3.1 结论

**不是 Metal 专属；但也不是通用、运行时可插拔的后端抽象。** 主引擎是 **CUDA-first** 的源码树；HIP 通过兼容层；Metal 和 SYCL 是各自独立的 CMake 工程/移植副本；CPU 主要作为专家计算池、测试和工具用途。

### 3.2 证据

- `CMakeLists.txt:3-5`：一个工程构建 CUDA（`STRATA_ENABLE_CUDA`）、HIP（`STRATA_ENABLE_HIP`；split/DeepSeek 是 `STRATA_BUILD_SPLIT`/`STRATA_BUILD_DSV41`）、CPU-only build 和测试；Intel Arc SYCL 引擎是 `sycl/` 的独立工程；Metal 引擎是 `metal/` 的独立工程。
- CUDA 与 HIP 互斥：`CMakeLists.txt:90-104, 167-168`。HIP 通过 `include/strata/platform/hip_compat/` 把 CUDA 名称映射到 HIP；gfx906 又是另一套 wave64 兼容层（`:90-103`）。
- SYCL：`sycl/CMakeLists.txt:1-7` 明确“separate project”，`src/X.cu` 迁移为 `sycl/src/X.dp.cpp`，上游文件不编辑；CMake 把 SYCL 标为 EXPERIMENTAL（`CMakeLists.txt:22-29`），而 `docs/AI_REFERENCE.md:33` 说 Intel Arc 已有发布引擎——**文档与构建注释的成熟度表述不一致**，应以实际发布包和验证为准。
- Metal：`metal/CMakeLists.txt:1-20` 说明 macOS-only、独立工程；`:91-126` 把 `src/core` 等共享 host 源码原样编译；`:131-134` 明确“每个 .cu 通过 `include/metal_compat` 以 C++ 编译，该头文件把 CUDA runtime 名称映射到 Metal runtime”；`:152-164` 为 DeepSeek 再编一份带 `STRATA_DS4_RUNTIME` 的 Metal runtime。`docs/MAC.md:3-7, 277-280` 也描述“PC host code 原样编译，CUDA runtime 调用映射到小型 Metal runtime”。
- 核心头文件直接包含 CUDA：`include/strata/core/session.hpp:21` 是 `#include <cuda_runtime.h>`；`src/core/session.cpp`、`src/core/graph.cpp` 等使用 `cudaGraphExec_t` 等类型。说明抽象边界是源码/兼容层，而不是运行时 backend interface。
- 有 inline PTX：`docs/INTEL.md:371-375` 列出 `qsa_prompt_attn`、`qsa_select` 的 block scores、`native_qsa_score` 三个 kernel 含 `mma.sync`/`ldmatrix`/`cp.async`，SYCL 只能用“旧卡”回退；sm_90 cluster sampler/QSA top-k 在 SYCL 无对应实现。
- CPU：`CMakeLists.txt:4` 的 CPU-only build 存在；CPU 专家池（AVX2/AVX-512、IQ/K-quant/TQ/NVFP4 kernel）是主引擎的一部分（`include/strata/kernels/cpu/*`、`docs/HOW_IT_WORKS.md:27-28`）；DeepSeek 也有 CPU expert 路径（`src/dsv41/ds4_gg_cpu.cpp`、`ds4_iq_cpu.cpp`）。但 Qwen3.8 的完整 forward 仍以 GPU 为主体，CPU 不是可替换的完整 Qwen 后端。

### 3.3 家族 × 后端（事实 + 文档）

| 家族 | CUDA | HIP | Metal | SYCL | CPU |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 是 | 是 | 是 | 是（发布/实验表述不一致） | 专家池/工具，不是完整推理后端 |
| Qwen3.6-35B-A3B | 是 | 是 | 否 | 否 | 专家池 |
| DeepSeekV4.1 | 是 | 是 | 是（独立 `strata_ds4`） | 否 | CPU expert 路径 |

来源：`docs/AI_REFERENCE.md:32-34`、`docs/QWEN36.md:7-9`、`docs/MAC.md:235-237`、`CMakeLists.txt:3-5`。

---

## 4. 量化、Hadamard 与低比特表示

### 4.1 读取器承认的 GGUF 类型（事实）

`include/strata/artifact/gguf_reader.hpp:55-136` 列出：F32、F16、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q8_1、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、Q8_K、IQ2_XXS、IQ2_XS、IQ3_XXS、IQ1_S、IQ4_NL、IQ3_S、IQ2_S、IQ4_XS、I8、BF16、TQ1_0、TQ2_0、MXFP4、NVFP4、Q1_0、Q2_0，以及 Agention 分支的 PTQ1_0、TQ2_T、TQK6、TQK7、TQP5/TQP6/TQP7。

- **Q2_0（type 42）**：注释称其为 “PrismML ternary 2-bit encoding this engine targets”；块几何为 64 值/18 字节（`gguf_reader.hpp:138-140`）。这是本引擎相对 llama.cpp 的自定义类型。
- **NVFP4（type 40）**：64 值 = 4 个 UE4M3 子块 scale + 32 字节 E2M1 codes；另有每 expert/projection 的 FP32 `weight_scale_2`（`gguf_reader.hpp:231` 附近、`docs/NVFP4.md:6-8`）。
- **Gyro/APR trellis**：TQ2_T/TQK6/TQK7 与 TQP5-7 是 trellis 编码，专家存储在 Hadamard 旋转基（`docs/GYRO.md:3-7, 42-45`）。
- **MXFP4**：DeepSeek UD-Q8_K_XL 的 routed experts（`docs/DEEPSEEK41.md:3-6`）。

### 4.2 各量化族的实际用途（事实/文档）

- Qwen3.8 的公开包：ISTA-DASLab 的 Q2_0/IQ2_XS/IQ3_XXS/IQ3_S、Coder IQ1_M；Unsloth 的 UD-IQ4_XS/UD-Q4_K_XL/UD-Q5_K_XL/UD-Q6_K_XL/Q8_0；Gyro-S/M（TQ1_0/TQ2_0/TQK 等）；NVFP4 三版（`docs/AI_REFERENCE.md:64-71`、`docs/QUANTS.md:16-28`）。
- 同一个 Qwen3.8 文件里：attention/SSM/hyper-connection/shared-expert/PLE K-V/token embedding = Q8_0；小向量、norm、router = F32；QSA indexer = BF16；输出头 = Q8_0（UD-IQ4_XS 为 Q6_K）；PLE 表 = IQ4_NL 或 Q8_0（`docs/QUANTS.md:24-28`）。**这是“低比特表示”的实际分布：大头在 experts/PLE，dense 侧仍 Q8_0/BF16/F32。**
- DeepSeek：官方 2-bit 套件 IQ1_M 1.75 bpw、IQ2_XXS 2.00 bpw、IQ2_XS 2.25 bpw；UD-Q8_K_XL experts 为 MXFP4（`docs/DEEPSEEK41.md:3-6, 20-30`）。
- 质量评估不是“能加载”就结束：`tools/quant_quality.py` 用 Q8_0 作 yardstick，报告 top-1 一致率、KL、perplexity；`docs/QUANTS.md:73-86` 列出 UD-Q6/Q5/Q4、IQ4_XS、IQ3_S/XXS、Q2_0 的实测数字。

### 4.3 Hadamard 的两处真实用途（事实）

1. **Gyro/APR 折叠专家**：`include/strata/kernels/cpu/hadamard.hpp:1-12` 说明部分 GGUF 把 routed experts 存在 block-Hadamard 旋转基：权重是 `H_b (s ⊙ W)`，`H_b` 是归一化 Sylvester-Walsh-Hadamard，`s` 是 ±1 符号向量；因为 `H_b` 正交，推理时在激活侧做 `H_b (s ⊙ x)` 即可等价还原。GGUF 用 `prism.hadamard.*` 元数据声明；`tools/iq_pack.py` 写 `hadamard.txt` 和 `native_experts.txt` v5。
2. **Q4_0 KV**：`include/strata/kernels/kv_q4.hpp:1-13` 说明 K/V 先过 256 点正交 FWHT，再量化为 ggml Q4_0；query 同样旋转，因此 `<Hq,Hk>=<q,k>`，分数不变；输出再逆旋转。每 cell/head 144 B，相比 INT8 1,056 B 显著节省；INT8 KV 也可选用旋转 `STRATA_KV_ROT=1`（`include/strata/core/layer.hpp:223-226`）。
3. GPU 侧有 `hadamard_rows` / `hadamard_rows_f16` 和 CPU 侧 `hadamard_rotate`，并有 parity 测试（`include/strata/kernels/iq_kernels.hpp:51-52, 104-108`、`src/kernels/native_expert_parity.cpp:90-100, 400-422`）。

**推断**：Hadamard 在这里是“用正交旋转把离群通道摊平，使 2/4-bit 量化可用”的标准技巧，不是训练时的 Hadamard 变换；它对低比特精度和 KV 压缩都有实际收益，但实现绑定 GPU/CPU kernel。

**未验证**：没有本次运行的质量/速度数据；上述精度数字全部来自仓库文档，未独立复核。

---

## 5. 对 Core AI / ANE 的参考与冲突

### 5.1 可作为参考的部分

| 参考点 | 证据 | 对 Core AI 的价值 | 限制 |
|---|---|---|---|
| GGUF 元数据/布局/几何的严格校验 | `gguf_reader.hpp:554-600, 645-665, 849-866`；`family_layout.hpp:31-136, 240-282` | 模型导出后做“声明的形状 vs 编译目标”检查，避免静默跑错；可直接借鉴为 Core AI 导出/加载校验清单 | 面向 GGUF；Core AI 用 CoreML/自有格式，需要重写检查器 |
| 静态形状 guard 与零 token 路径分配 | `geometry.hpp:6-15`；`family_layout.hpp:99-136`；`session.hpp:91-102` | 与 ANE 的静态图/固定形状思路相近；可参考“编译期形状 + 运行时拒绝不匹配” | Strata 是 GPU 静态 kernel；ANE 图编译约束不同 |
| tokenizer 抽取与往返一致性 | `tools/strata_tokenizer.py:1-14, 191-202, 486-526` | 本地 tokenizer 与推理图分离；byte-level BPE 的往返测试方法可复用 | Python 实现；Core AI 若用 Swift/ObjC 需移植 |
| chat template / tool parser / reasoning 解析 | `serve/chat_template.jinja:42-183`；`serve/frontend.py:1173-1269` | 本地聊天/Agent 兼容层的现成设计：system 合并、thinking、XML tool call、代码围栏/引用处理 | 与 Qwen 模板绑定；其他模型需自己的模板与解析器 |
| OpenAI/Anthropic/Responses 兼容 API | `serve/server.py:6-25, 8180-8260, 8662-8664, 8824-8839` | Core AI 若暴露本地模型，可参考其请求/流式/工具/图像/错误语义 | 服务器是 Python；依赖 token-id 引擎边界 |
| KV 前缀缓存、会话快照、park 缓存 | `docs/DETAILS.md:714-730`；`session.hpp:50-60` | Agent 多轮/子代理复用前缀的设计参考 | 绑定 GPU 状态与 118 MB checkpoint 假设 |
| 量化质量评估方法 | `docs/QUANTS.md:73-86`；`tools/quant_quality.py` | 用 Q8_0 作 yardstick 的 top-1/KL/perplexity 评估流程 | 测量的是 Strata kernel 上的量化，不是 ANE 上的 CoreML 量化 |
| Metal 移植的“兼容层”经验 | `metal/CMakeLists.txt:1-10, 131-134`；`docs/MAC.md:3-7, 277-280` | 说明把 CUDA 主机代码迁到另一 runtime 需要 compat 层与 kernel 重写；可作为移植成本评估 | Metal ≠ ANE；ANE 没有 CUDA-like 编程模型 |

### 5.2 与 Core AI 冲突的部分

1. **没有 ANE/CoreML 执行路径（事实/搜索）**：在首方代码与文档（`src/ include/ serve/ metal/ strata_cli/ docs/` 等）搜索 `coreml`、`ANE`、`neural engine` 无命中（本次搜索排除了 `third_party/`、`history/`、`bench/`）。Strata 的加速器是 CUDA/HIP/Metal/SYCL GPU，不是 Apple Neural Engine。
2. **CUDA 深度耦合（事实）**：`session.hpp:21` 直接包含 `cuda_runtime.h`；`cudaGraphExec_t`、`cudaMalloc`、`cudaHostRegister` 出现在核心状态/缓存路径；HIP 依赖 `hip_compat`，Metal 依赖 `metal_compat` 把 CUDA 名称映射过去。**这不是可替换 backend 接口，移植到 ANE 等于重写执行层。**
3. **inline PTX 与 GPU 专用 kernel（事实）**：`docs/INTEL.md:371-375` 明确列出 `mma.sync`、`ldmatrix`、`cp.async` 的 kernel；QSA/GDN/MoE 的 kernel 面向 SIMT/tensor core。CoreML/ANE 不支持这些 PTX/内存模型。
4. **模型规模与内存模型（事实）**：Qwen3.8 是 24,576 个 routed experts（48×512，`docs/HOW_IT_WORKS.md:27`）、每 token 10 个；DeepSeek 是 40×384 experts + 203 GB Engram（`docs/DEEPSEEK41.md:3-6`）。Core AI 当前基线是 Qwen3-0.6B、ctx256、ANE/16 GiB 容量目标（项目 CLAUDE.md）。直接复用模型/权重不现实。
5. **运行时调度假设冲突（事实/推断）**：Strata 依赖 GPU/CPU 并行专家计算、VRAM/RAM/SSD 三级 cache、专家路由自适应、MTP/suffix 推测、batch slots、conversation park；`session.hpp:11-14` 明确“host 决定每层何时运行，让 CPU 专家池在 GPU 下一层时启动”。ANE 是图级执行、控制流/动态路由受限；Core AI 的目标是尽量保留 CPU/GPU 和内存给日常开发，而 Strata 的设计是尽量占满 GPU/内存。
6. **静态编译期几何绑定具体形状（事实）**：`geometry.hpp:6-15` 说 kernel 把维度固定在编译期，不同形状需要重新编译/选择 geometry header。ANE 也是静态图，但约束来自 CoreML 编译器（算子支持、palettization、布局），不能直接套用这些 CUDA 几何。
7. **依赖与许可（事实/推断）**：Strata 本体 MIT，但 `third_party/` 含 ggml、llama.cpp、Project Maya 等，模型权重有各自许可；若把代码并入 Core AI，需要逐项许可审查。Core AI 当前只做研究与本地开发，不应直接复制第三方 kernel。
8. **下载预算（事实）**：DeepSeek 官方套件 239–274 GB，Qwen3.8 包 58.5–188.2 GB；项目规则是累计 3 GB 下载预算。**不能为本次结合评估下载这些模型**；本报告也未下载。

### 5.3 结论

- **能用的**是“外围工程”：模型校验、tokenizer/chat template/tool parser、OpenAI/Anthropic 兼容服务、KV/会话缓存设计、量化评估方法。这些可以作为 Core AI 服务层或导出/验证流程的参考。
- **不能直接用的**是“执行核心”：CUDA/HIP/Metal/SYCL kernel、QSA/GDN/MoE 实现、专家 offload/SSD 流式、动态调度、编译期几何。它们与 ANE 的编程模型、内存模型和 Core AI 的轻量目标冲突。
- **建议**（推断）：若 Core AI 要借鉴 Strata，优先抽出 **API/聊天模板/工具解析/校验清单** 作为独立层，避免把 GPU 引擎带入；ANE 执行仍应走 CoreML/Core AI 原生路径。是否值得做，需要 integration-architect 在综合矩阵中结合 Core AI 运行时分析（T5）判断。

---

## 6. 关键文件索引

| 主题 | 文件 |
|---|---|
| 家族/架构守卫 | `include/strata/artifact/model_family.hpp`、`include/strata/artifact/gguf_reader.hpp` |
| 几何/布局 | `include/strata/core/geometry.hpp`、`include/strata/core/family_layout.hpp`、`include/strata/core/geometries/*.hpp` |
| 状态/KV | `include/strata/core/session.hpp`、`include/strata/core/layer.hpp`、`include/strata/kernels/kv_q4.hpp` |
| Qwen3.6 引擎 | `src/qwen35/q36_main.cpp`、`src/qwen35/q36_engine.cu` |
| DeepSeek 引擎 | `src/dsv41/`（`ds4_model.cu`、`ds4_gguf.cu`、`ds4_gg_cpu.cpp` 等） |
| Metal | `metal/CMakeLists.txt`、`metal/src/mtl_rt.mm`、`metal/kernels/*.metal` |
| SYCL | `sycl/CMakeLists.txt`、`sycl/src/`（迁移副本） |
| 服务/API | `serve/server.py`、`serve/responses.py`、`serve/frontend.py`、`serve/chat_template.jinja` |
| tokenizer | `tools/strata_tokenizer.py` |
| 量化文档 | `docs/QUANTS.md`、`docs/GYRO.md`、`docs/NVFP4.md`、`docs/DEEPSEEK41.md` |
| 构建 | `CMakeLists.txt`、`metal/CMakeLists.txt`、`sycl/CMakeLists.txt`、`requirements*.txt` |

---

## 7. 证据等级与未验证项

- **事实**：固定 commit 下代码/文档的直接陈述；已标注 `path:line`。
- **推断**：QSA 的展开含义、pack/GGUF 两条加载路径的具体选择、ANE 兼容性判断、性能含义。
- **未验证**：没有构建、没有运行引擎、没有调用 API、没有 ANE/Metal/SYCL 实测；文档中的速度/精度数字未独立复核；`docs/AI_REFERENCE.md` 与 `sycl/CMakeLists.txt` 对 SYCL 成熟度的表述存在差异，需以实际发布包为准。
