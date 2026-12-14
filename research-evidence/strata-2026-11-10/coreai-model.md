# Core AI 模型与导出入路分析：Qwen3-0.6B、Bonsai2 27B、Strata Qwen3.8-Flash-Next

日期：2026-11-10（Asia/Shanghai）
任务：#6「分析模型/导出/容量兼容性」
范围：模型元数据、Core AI registry/导出代码、现有 Qwen3-0.6B bundle 元数据、Strata 本地克隆（HEAD `504b143…`）的源码/文档。
方法边界：**本报告没有启动模型、没有下载权重、没有运行导出或基准、没有读取 `main.mlirb` 大二进制**。所有容量数字均标注为元数据、计算估计或未验证；不把文件大小当运行峰值，不把声明上下文当本机可用上下文。

证据标记：
- **[M] 元数据**：直接读取的配置、文件大小或上游模型卡字段。
- **[C] 计算估计**：由配置/文件大小按公式推导，未实测。
- **[P] 项目记录**：`PROJECT_HANDOFF.md` 等已记录的历史事实；其中 ANE 参与仅来自用户 asitop 观察，不是算子级 trace。
- **[U] 未验证**：需要新实验或缺失输入，当前不能下结论。

本地路径均相对 `/Users/TrustedInstaller/Documents/CoreAI`。行号以本报告修订时的文件为准。Strata 本地克隆位于 `Strata/`，HEAD=`504b143342a9fe1aa8320a7b31e11f5c0ac265c3`，工作树干净，约 145 MB，且为浅克隆（`git rev-parse --is-shallow-repository` 返回 true）；此前报告引用的上游提交 `5e8a4cca…` 在该浅克隆中无法解析，因此本修订的行号和事实以本地 HEAD 为准。Strata 的引擎/运行时细节仍归任务 #3/#4；本报告只使用模型几何、`Window::init` 校验和 `docs/` 预算表。

---

## 0. 结论摘要

1. **当前可用基线是 Qwen3-0.6B 静态 iOS 变体，不是通用大模型加载器。** 28 层、hidden 1024、FP16 计算、默认 INT8 embedding、ctx256；bundle 1,050,931,926 bytes；10 个静态函数。ANE 参与仅由用户 asitop 观察确认，没有算子级 trace 或跑分。
2. **Bonsai2 27B 是 dense hybrid，不是 MoE。** 64 层（48 linear-attention + 16 full-attention），hidden 5120、FFN 17408；ternary + group-128 scale + block-1024 Hadamard。最小语言权重 PTQ1_0 5.538 GiB，理论 4K 运行预算约 7–9 GiB，未实测。
3. **Strata 的 “Qwen3.8-Flash-Next” 与 Core AI 的 “Qwen3.8-27B” 不是同一几何。** Strata macOS `Window` 的编译期几何是 48 层（12 full-attention + 36 GDN）、hidden 2560、512 experts（Coder 可 256）、top-10、expert FFN 640、2 KV heads；Core AI 的 Qwen3.8-27B 预置是 dense 64 层、hidden 5120、FFN 17408。二者只是名字都含 “Qwen3.8”。
4. **Core AI 有 `qwen3_5_moe` 类，但没有 Strata 模型的预置、没有 iOS 静态路径，且要求 macOS 27.2+。** 本机 macOS 27.0.1 不满足；`qwen3_5`/`qwen3_5_moe` 在 README 中 iOS 一栏均为 No。
5. **Strata 的 offload 只适用于“可分离的稀疏专家”，不能直接搬到 dense Bonsai2。** 其 Mac 引擎只跑 Qwen3.8-Flash-Next；本地 `docs/QWEN36.md:3-9,140` 明确 Qwen3.6-35B-A3B（35B 总参数/3B 激活/256 experts/top-8）不在 Mac 引擎运行。
6. **16 GiB M1 上不存在可直接接入的容量路径。** Strata Q2_0 的 mapped file 为 37.6 GB、需要 46 GB 内存/显存、推荐 64 GB（`Strata/docs/MAC.md:41`）；16 GB Mac 只能走 SSD streaming，且官方只在 32/34 GB 上测过。下载预算按文档较大值 66–84 GB（`docs/MAC.md:51`；`docs/MODELS.md:144` 另写 66–76 GB，两处不一致），远超累计 3 GB 下载上限和约 29 GiB 可用磁盘。
7. **任何“直接接入/配置即用”的说法都不成立。** 至少还缺：可获取的 HF checkpoint、Core AI registry/authoring 支持、iOS 静态实现或 macOS 27.2+ 验证、低比特/Hadamard 数值对照、四状态 runner 验证、SSD 分块原型、目标模型 ANE 实测、下载预算与磁盘批准。

---

## 1. 当前 Qwen3-0.6B 基线与 Bonsai2 27B 架构/容量

### 1.1 Qwen3-0.6B（已部署基线）

| 项目 | 值 | 证据 |
| --- | --- | --- |
| 架构 | `Qwen3ForCausalLM`，28 层，hidden 1024，intermediate 3072，16 Q / 8 KV heads，head_dim 128，vocab 151936，tied embeddings | [M] `downloads/qwen3-0.6b/model/config.json:2-29` |
| 原生最大位置 | 40960 | [M] 同上 `:14` |
| 导出变体 | iOS static shape，FP16 计算，`--compression none` | [P] `PROJECT_HANDOFF.md:181-198`；[M] `deployment/qwen3-0.6b/models/qwen3-0.6b-static-fp16-ctx256/metadata.json:1-27` |
| embedding | 官方默认 INT8 表示；bundle metadata 的 `compression` 为 `null` 不等于所有权重未量化 | [P] `PROJECT_HANDOFF.md:28-30`、`:189`；[M] 上述 `metadata.json:23`；[M] `coreai-models/models/qwen3/README.md:113` |
| 上下文 | 256 tokens 总上下文（模板+输入+历史+生成） | [M] `metadata.json:11`；[P] `PROJECT_HANDOFF.md:190-192` |
| bundle 大小 | **1,050,931,926 bytes**：`main.mlirb` 1,039,503,499 + `main.hash` 32 + 内层 metadata 307 + 外层 metadata 577 + tokenizer 11,427,511 | [M] 目录 `deployment/.../qwen3-0.6b-static-fp16-ctx256/` 的实际文件字节；合计与 [P] `PROJECT_HANDOFF.md:195` 一致 |
| 静态函数 | 10 个：6 transformer + 3 gather + 1 load embeddings | [P] `PROJECT_HANDOFF.md:196-198`；[C] 由 `base.py`/`ios.py` 推导，见下 |
| KV 缓冲 | 每个 14,680,064 bytes，K/V 合计 29,360,128 bytes | [P] `PROJECT_HANDOFF.md:200`；[C] 28 层 × 1 batch × (8×128) × 1 × 256 × 2 B = 14,680,064 |
| ANE | 用户 asitop 观察确认参与；无截图、无算子 trace、无全算子 ANE 结论 | [P] `PROJECT_HANDOFF.md:36-39`、`:447-451` |
| 性能 | 仅服务器日志：3 请求、204 生成 tokens、平均 decode 约 40.06 t/s；不是标准基准 | [P] `PROJECT_HANDOFF.md:437-451` |

**10 个函数的推导（[C]，代码元数据）**：
- `BaseForCausalLMForiOS.IOS_STATIC_QUERY_LENS = (8, 16, 64)`：`coreai-models/python/src/coreai_models/models/base.py:1069-1073`。
- cache ladder 从 256 开始翻倍到 `max_context_length`：`base.py:1075-1076`、`:1216-1239`。
- 每个 (cache_len, q_len) 生成一个 transformer 特化：`base.py:1203-1247`。
- transformer 入口被 trace 两次（`extend` + `prompt_opt`）：`coreai-models/python/src/coreai_models/export/ios.py:81-89`。
- ctx256：1 bucket × 3 q × 2 = 6 个 transformer 函数；gather 3 个；load 1 个；合计 10。ctx2048：4 buckets × 3 × 2 = 24 + 3 + 1 = 28，与交接记录一致（`PROJECT_HANDOFF.md:395-407`）。

**为什么这很重要**：函数数随上下文 bucket 线性增加，而不是随参数量线性增加。ctx2048 首次加载超过 900 秒等待后被停止，系统 `ANECompilerService` 仍在编译（[P] `PROJECT_HANDOFF.md:393-417`）。任何“更大模型/更多块”的方案都必须先算这个特化成本。

### 1.2 Bonsai2 27B（研究元数据，未下载）

| 项目 | 值 | 证据 |
| --- | --- | --- |
| 模型类型 | `prism_hadamard_qwen35` / 文本 `qwen3_5_text`；dense hybrid，不是 MoE | [M] `research-evidence/bonsai2-27b-config.json:2-5`、`:90-91`；[P] `PROJECT_HANDOFF.md:457-466` |
| 层数/类型 | 64 层：48 `linear_attention` + 16 `full_attention`（4 层一循环） | [M] 配置 `:17-82`、`:94` |
| hidden / FFN | hidden 5120；intermediate 17408 | [M] 配置 `:14-16` |
| full-attention | 24 Q heads、4 KV heads、head_dim 256、partial rotary 0.25、mrope | [M] 配置 `:12`、`:93-110` |
| linear-attention | 16 key heads、48 value heads、维度 128、conv kernel 4、`mamba_ssm_dtype: float32` | [M] 配置 `:83-88` |
| 词表/上下文 | vocab 248320；`max_position_embeddings` 262144 | [M] 配置 `:89`、`:113` |
| 低比特 | 三值 `{-1,0,1}`、group-128 scale、block-1024 Hadamard/sign；MLX packed 2-bit | [M] 配置 `:2529-2536`、`:115-2528`（modules 的 `block:1024`）；[P] `PROJECT_HANDOFF.md:466-468` |
| 视觉 | 配置含 vision tower（`components.vision=true`），MLX 文件含视觉权重 | [M] 配置 `:2538-2564`；[M] `research-evidence/bonsai2-27b-mlx-metadata.json` 的 `siblings` 中 `model.safetensors` |
| MLX 参数量 | 约 27.36B（`safetensors.total=27,359,638,768`） | [M] `bonsai2-27b-mlx-metadata.json` 的 `safetensors.parameters.total` |

**已发布文件大小（[M]，均未下载）**：

| 文件 | bytes | GiB（÷2^30） | 范围 |
| --- | ---: | ---: | --- |
| 27B PTQ1_0 GGUF | 5,946,648,928 | 5.538 | 语言模型，需匹配的 Prism 后端 |
| 27B PQ2_0 GGUF | 7,206,168,928 | 6.711 | 语言模型，需匹配的 Prism 后端 |
| 27B MLX `model.safetensors` | 8,595,477,990 | 8.005 | 含视觉塔 |
| 27B mmproj BF16 / Q8_0 | 931,145,856 / 629,246,976 | 0.867 / 0.586 | 视觉路径另加 |
| 27B F16 GGUF | 53,808,408,928 | 50.113 | 不适合本机完整驻留 |

来源：`research-evidence/bonsai2-27b-gguf-metadata.json`（`gguf.totalFileSize`、`siblings[].size`）、`research-evidence/bonsai2-27b-mlx-metadata.json`（`siblings[].size`）；与 [P] `PROJECT_HANDOFF.md:508-520` 一致。

**容量计算（[C]，batch=1、FP16/BF16 KV）**：
```text
KV bytes/token = 16 full-attn 层 × 2(K,V) × 4 KV heads × 256 head_dim × 2 bytes
               = 65,536 bytes = 64 KiB
```
| 缓存长度 | 仅 full-attention KV |
| ---: | ---: |
| 4,096 | 0.25 GiB |
| 8,192 | 0.50 GiB |
| 16,384 | 1.00 GiB |
| 32,768 | 2.00 GiB |
| 131,072 | 8.00 GiB |
| 262,144 | 16.00 GiB |

线性注意力 recurrent state 另约 144 MiB/单序列，还需 conv、prefill workspace、logits、视觉、加载/编译副本和其他应用。PTQ1_0 + 4K KV + recurrent ≈ 5.93 GiB；紧凑后端下 **7–9 GiB 是可研究预算假设，不是峰值保证**（[C]；[P] `PROJECT_HANDOFF.md:522-538`、`Mac-16GiB-Model-Capacity.md:74-80`）。262144 是模型声明，不是本机可用上下文。

**结论**：Bonsai2 27B 是 dense hybrid，没有任何可供 Strata 式“按路由加载专家”的 MoE 专家；其低比特收益来自 ternary/Hadamard packed 表示，不是稀疏激活。Core AI 支持某种 2-bit LUT 不等于能直接读取该文件格式或保持相同数值（[P] `PROJECT_HANDOFF.md:466-468`、`:485`）。

---

## 2. Strata 的 Qwen3.8-Flash-Next/MoE 假设与 Core AI 已支持模型

### 2.1 Strata macOS 实际假设的模型几何（本地克隆）

Strata 本地克隆 HEAD `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`（工作树干净，约 145 MB，浅克隆）中，`metal/src/engine/window.cpp:123` 从 `metal/src/engine/geo.h:19-47` 取得编译期几何；默认值写在 `include/strata/core/geometry.hpp:23-60`：

- 主干：`n_embd=2560`、`n_layers=48`、`qsa_interval=4`，即 **12 个 full-attention + 36 个 GDN linear-attention**（`geometry.hpp:24-26`；`geo.h:28-30`）；`n_vocab=248320`、`rms_eps=1e-6`（`geometry.hpp:27-28`）。
- Full attention：`n_head=24`、**`n_head_kv=2`**、`head_dim=256`、`n_rot=64`、indexer 4 heads × 128 dim、`idx_top_k=2048`（`geometry.hpp:39-46`）。
- GDN：`ssm_state_size=128`、`ssm_k_heads=16`、`ssm_v_heads=48`、`ssm_d_conv=4`、conv channels 10240、value dim 6144（`geometry.hpp:31-36`）。
- Hyper-connection：`hc=4`、`hc_lr=320`（`geometry.hpp:49-50`）。
- MoE：`n_expert=512`、`n_expert_used=10`、`n_ff=640`、shared expert 640（`geometry.hpp:53-58`）；Coder 剪枝版可只有 256 experts（`window.cpp:699-707`）。
- 校验：`Window::init` 调用 `strata::geometry_unsupported(g)`，并额外检查 `experts_ok = g.n_expert == NEXP || (NEXP == 512 && g.n_expert == 256)` 与 `g.n_expert_used == TOPK`；不满足则报 `"metal window: the geometry differs from Qwen3.8-Flash-Next's"`（`window.cpp:699-707`）。

同一个仓库还在 `src/split/src/model.hpp:22-42` 明确区分两个模型：
- `FNX_27B`：Qwen3.8-27B，dense，`N=5120`、`NL=64`、`NEXP=512`、`TOPK=10`、`FF=640`、`FF_SH=640`、`NKVH=4`、`FFD=17408`；
- 默认（Flash-Next）：`N=2560`、`NL=48`、`NEXP=512`、`TOPK=10`、`FF=640`、`NKVH=2`。

这直接证明 Strata 自己把 Flash-Next 与 Qwen3.8-27B 分开；前者不是后者的别名。

本地 `docs/` 进一步说明：
- Mac 引擎在 M5 Max 128 GB 上常驻；M4 Mac mini 32 GB、M1 Max 34 GB 上专家从 SSD streaming；其他芯片未测（`Strata/docs/MAC.md:27-29`）。
- GPU 映射模型主文件并保持驻留；Metal 允许约 3/4 统一内存常驻（`MAC.md:36-37`）。Q2_0 文件 37.6 GB、约需 46 GB、建议 64 GB（`MAC.md:39-43`）。
- Shard 1 的专家进 RAM，第二个 shard（29 GB lookup table）留在 SSD；“RAM 至少为 experts + 约 10 GB”才 fit（`docs/MODELS.md:121-123`）；Q2_0 experts 34 GB、Coder 23 GB（`:125-131`）。
- Coder 保留每层 512 experts 中的 256 个，IQ1_M，shard 1 29.6 GB（`MODELS.md:166-169`）。
- Qwen3.6-35B-A3B 是 35B 总参数/3B 激活/256 experts/top-8，NVIDIA 与 AMD 可跑，**Mac 引擎不运行该 family**（`docs/QWEN36.md:3-9,140`；`docs/CAPABILITIES.md:65`）。
- 低于 16 GB 统一内存的 Mac 被告知模型不 fit；16 GB 上所有 pack 都只能从 SSD streaming（`MAC.md:126-129`）；streaming 只在 32 GB 上测过（`MAC.md:234`）。

**因此**：Strata 的 “Qwen3.8-Flash-Next” 是 48 层（12 full + 36 GDN）、hidden 2560、512（或 256）experts、top-10、expert FFN 640、2 KV heads 的稀疏 MoE，不是 Core AI 预置里的 Qwen3.8-27B dense（64 层/5120/17408/4 KV heads）。名字相同不构成兼容性证据。

### 2.2 Core AI 的模型支持面

Core AI registry 的模型类（[M] `coreai-models/python/src/coreai_models/models/registry.py:186-208`）：
- `qwen2`：macOS + iOS；
- `qwen3`：macOS + iOS；
- `qwen3_moe`：仅 macOS；
- `qwen3_5`：仅 macOS，`hf_config_attr="text_config"`，`hf_state_dict_prefix="model.language_model."`；
- `qwen3_5_moe`：仅 macOS，与 `qwen3_5` 共用 `Qwen3_5ForCausalLM`；
- 未登记的类型直接 `KeyError`：`registry.py:230-237`。

Core AI 的 LLM 预置（[M] `coreai-models/python/src/coreai_models/model_registry.py:312-422`）：
- `qwen3.5-0.8b/2b/4b/9b/27b`、`qwen3.6-27b`、`qwen3.8-27b`；
- `qwen3.5-35b-a3b`、`qwen3.6-35b-a3b`、`qwen3.5-122b-a10b`；
- 全部为 **macOS** 变体、`bfloat16`、`compression="none"`、`max_context_length=262144`；
- 其中 `qwen3.8-27b` 在 `:379-389`；MoE 项在 `:390-422`。

平台与系统条件（[M] `coreai-models/models/qwen3_5/README.md:20-33`）：
- Qwen3.5/3.6/3.8 的 macOS 一栏均为 “Yes (27.2+)”，**iOS 一栏均为 “No”**；
- MoE checkpoint（`-A3B`、`-A10B`）与 dense 使用同一个模型类；
- 导出默认 macOS、4-bit 权重（`qwen3_5_cfg.yaml`）、bfloat16 计算；README 明确 27.2+ 条件。

导出侧的硬条件：
- iOS variant 要求 `entry.ios_class` 存在，否则 `ValueError: Model ... does not support iOS variant`：`coreai-models/python/src/coreai_models/export/pipeline.py:245-246`。
- `qwen3_5` 禁止 `--num-layers` 截断与 graph-mode 量化：`coreai-models/python/src/coreai_models/models/macos/qwen3_5.py:362-365`。
- 只有 macOS 走 `from_hf_memory_efficient` 逐层加载；iOS 仍走整模型 RAM 路径：`pipeline.py:352-381`、`:524-529`。

### 2.3 对照结论

| 问题 | 结论 | 依据 |
| --- | --- | --- |
| Strata 的 “Qwen3.8-Flash-Next” 是否等于 Core AI 的 “Qwen3.8-27B”？ | **否**。Flash-Next：48 层（12 full+36 GDN）/2560/512 或 256 experts/top-10/FFN640/2 KV；Qwen3.8-27B：64 层/5120/17408 dense/4 KV | [M] `Strata/include/strata/core/geometry.hpp:24-58`；[M] `Strata/src/split/src/model.hpp:22-42`；[M] `bonsai2-27b-config.json:12-16`；[M] `model_registry.py:379-389` |
| Core AI 是否“支持 MoE”？ | **类别层面支持**：`qwen3_5_moe` 已注册，35B-A3B/122B-A10B 有预置；但仅 macOS、无 iOS static | [M] `registry.py:204-208`；[M] `model_registry.py:390-422`；[M] `qwen3_5/README.md:20-33` |
| Core AI 是否有 Strata 这个 checkpoint 的预置？ | **没有**。预置中没有 48 层/2560 hidden/512 experts 的条目 | [M] `model_registry.py:312-422` |
| 能否直接 `coreai.llm.export` Strata 的 GGUF/pack？ | **不能**。GGUF/Strata pack 不是 `from_hf`/`from_hf_memory_efficient` 读取的 HF safetensors；且 `AutoConfig` 的 `model_type` 需在 registry 中 | [M] `pipeline.py:228-246`；[M] `registry.py:230-237` |
| 能否走 iOS 静态（ANE 偏好）路径？ | **当前不能**。`qwen3_5` 无 iOS 类，README iOS=No；只有 macOS dynamic 路径 | [M] `pipeline.py:245-246`；[M] `qwen3_5/README.md:20-33`；[P] `PROJECT_HANDOFF.md:160-162` |
| 系统是否满足？ | **不满足**。Qwen3.5/3.8 要求 macOS 27.2+，本机 27.0.1 | [M] `qwen3_5/README.md:20-31`；[P] `PROJECT_HANDOFF.md:84-89` |

**关键判断**：即使只看 Core AI 侧，Strata 的 Mac 模型也不是“已支持模型的另一个名字”；它是一个不同的 MoE checkpoint。Core AI 的 `qwen3_5_moe` 类提供了“可能作者实现”的起点，但没有该 checkpoint 的配置、权重格式、iOS 静态图或状态布局证据。

---

## 3. 复用 Strata offload/SSD 思路所需的形状、状态与导出条件

### 3.1 形状条件：必须是可分离的稀疏专家

Strata 的容量收益来自：
- 每层 512 experts、top-10 路由；
- 每 token 只读取路由到的专家；
- 非专家权重常驻，热专家留在 wired arena，下一层 likely experts 预读；
- 16 GB Mac 上所有 pack 都从 SSD streaming。

这要求模型：
1. 是 MoE，且专家数足够多、top-k 足够稀疏，使每 token 的专家字节量远小于全模型；
2. 专家权重在导出资产中可按专家独立寻址；
3. 专家到文件字节范围的映射稳定，可做 `pread`/mmap/预读；
4. 非专家部分能被常驻预算容纳。

**Bonsai2 27B 不满足**：它是 dense hybrid，没有 routed experts；若做 SSD 分层，只能按层/块切分稠密权重，失去“只读一部分专家”的稀疏收益（[P] `PROJECT_HANDOFF.md:496-500`、`:542-562`；`CoreAI-LLM-Bonsai2-Feasibility.md:72-86`）。

### 3.2 状态条件：四类状态、按层类型分配、可恢复

Core AI 的 Qwen3.5/3.8 实现（[M] `qwen3_5.py:409-423`）：
- 状态为 `keyCache`、`valueCache`、`convStates`、`recurrentStates`；
- KV 只按 `full_attention` 层数分配，conv/recurrent 只按 `linear_attention` 层数分配（`:430-438`）；
- conv/recurrent 形状固定，不随 seq 增长（`:496-503`）；
- `exports_prefill_graph=True`，用 prefill 入口只填状态（`:367-372`）。

iOS 静态基类目前只声明两个 KV 状态（[M] `base.py:1107-1127`）；`qwen3_5` 没有 iOS 类，因此四状态在 iOS static 引擎中的分配、reset、prefix reuse、rewind、多轮一致性和 chunked prefill 都**没有现成证据**。任何块级 offload 必须保证：
- 每块执行前后状态连续；
- 块卸载后状态仍可达；
- 前缀复用/回滚不会把某块的 recurrent state 丢失；
- 多轮对话不串状态。

### 3.3 导出条件：注册、加载、布局、函数数、runner 合约

| 条件 | 当前状态 | 证据 |
| --- | --- | --- |
| `model_type` 在 registry 中 | `prism_hadamard_qwen35` 不在；`qwen3_5_moe` 在 | [M] `registry.py:199-237` |
| 有 iOS 类（若要 ANE 静态） | `qwen3_5` 无；iOS 直接拒绝 | [M] `pipeline.py:245-246`；[M] `qwen3_5/README.md:20-33` |
| 权重可被 `from_hf_memory_efficient` 逐层加载 | 需要 HF safetensors + `hf_config_attr`/`hf_state_dict_prefix`；GGUF/pack 不适用 | [M] `base.py:815-936`；[M] `pipeline.py:352-381` |
| `_mutate_state_dict` 可融合布局 | Qwen3.5 会融合 qkv_gate、qk_norm、linear attn in_proj、conv、switch_mlp；自定义 pack 需提供等价映射 | [M] `qwen3_5.py:526-638` |
| 量化可表示 | Qwen3.5 默认 4-bit per-block（block 32），SwitchLinear 用 4-D block；不支持 graph-mode | [M] `qwen3_5_cfg.yaml:1-53`；[M] `qwen3_5.py:364-365` |
| 静态函数数可控 | 每 (cache_len, q_len) 一个特化，乘 2 个 transformer 入口 | [M] `base.py:1203-1247`；[M] `ios.py:81-89` |
| runner 能接收分块 hidden states | 现有 LLM runner 输入是 token IDs/positions；不是 hidden-state 接口 | [P] `PROJECT_HANDOFF.md:549-553`；`CoreAI-LLM-Bonsai2-Feasibility.md:100` |
| 资源可保活/可释放 | 需自建调度器并证明异步执行期间不释放、卸载后 RSS 真降 | [P] `PROJECT_HANDOFF.md:542-553` |

### 3.4 最小可行条件清单（若要做原型）

1. 选一个**真正的稀疏 MoE**（每层 experts 可分离、top-k 明确），先不用 27B dense。
2. 其 HF config/tokenizer/权重可获取，且能映射到 Core AI 的 `qwen3_5_moe` 或新作者实现。
3. 先做**单层/单专家**数值对照（低比特编码、scale、Hadamard/旋转、路由）。
4. 再做**一个 full-attention block + 一个 linear-attention block**，验证四状态和输出误差。
5. 再把若干 block 导成独立资产，写主机调度器传 hidden states，验证状态连续、RSS 下降、I/O 与计算重叠。
6. 最后才拼完整模型并测 16 GiB 下的峰值、swap、tokens/s 和 ANE 参与。

任何一步失败，都不能用“Strata 在 32 GB M4 上能跑”来替代本机证据。

---

## 4. 下载、内存、上下文预算与失败风险

### 4.1 下载与磁盘（硬约束）

- 项目下载上限：累计十进制 **3,000,000,000 bytes**；已记录总负载 **1,777,622,034 bytes**，加 10,000,000 bytes 元数据预留后 **1,787,622,034 bytes**（[P] `PROJECT_HANDOFF.md:67`、`:72`、`:250-262`）。
- 剩余预算：`3,000,000,000 − 1,787,622,034 = 1,212,377,966 bytes ≈ 1.13 GiB`（[C]）。
- 任何 Bonsai2 主权重：PTQ1_0 5.538 GiB / PQ2_0 6.711 GiB / MLX 8.005 GiB，**单项即超剩余预算数倍**（[M] `bonsai2-27b-*.json`）。
- Strata Qwen3.8-Flash-Next：本地 `docs/MAC.md:39-43` 给出 Q2_0 文件 **37.6 GB**、约需 **46 GB**、建议 **64 GB**；IQ3_XXS 47.0 GB / 55 GB / 74 GB；IQ3_S 54.8 GB / 63 GB / 96 GB；UD-Q4 82.6 GB / 91 GB / 128 GB。下载量文档不一致：`MAC.md:51` 写原始 Q2_0/IQ3 包约 **66–84 GB**，`docs/MODELS.md:144` 写三个较小尺寸 **66–76 GB**；预算应按较大值 66–84 GB 计。**远超下载上限，也超过约 29 GiB 的 Data 卷可用空间**（[P] `Mac-16GiB-Model-Capacity.md:23`，快照值）。
- 结论：在现有授权下，**不能下载**上述任一模型；必须先由用户决定是否提高下载预算并提供磁盘空间。

### 4.2 内存与上下文（16 GiB）

- 日常桌面+浏览器+IDE 预留 4–6 GiB；Agent 客户端/CLI/MCP 2–3 GiB；突发余量约 2 GiB；模型进程整体预算约 **5–8 GiB，典型算例 6 GiB**（[P] `Mac-16GiB-Model-Capacity.md:42-55`）。
- dense 模型规划：3/4B 4-bit 约 3–5 GiB 整体，7/8B 4-bit 约 6–8 GiB，12/14B 约 9–12 GiB，27/32B 4-bit 约 14–20 GiB，通常超出并行目标（[P] `Mac-16GiB-Model-Capacity.md:61-70`）。
- Bonsai2 27B：PTQ1_0 5.538 GiB 权重 + 4K KV 0.25 GiB + recurrent 约 0.14 GiB ≈ 5.93 GiB，尚未计 conv、workspace、框架、加载/编译副本；**7–9 GiB 是假设，不是保证**（[C]；[P] `PROJECT_HANDOFF.md:538`、`Mac-16GiB-Model-Capacity.md:74-80`）。
- Strata Qwen3.8-Flash-Next：低于 16 GB 被告知不 fit，16 GB 上所有 pack 只能 streaming；实测只覆盖 M4 mini 32 GB 与 M1 Max 34 GB，其他芯片未测，且 streaming 只在 32 GB 上测过（`Strata/docs/MAC.md:27-29`、`:126-129`、`:234`；`docs/CAPABILITIES.md:49`）。16 GB M1 的峰值、swap、速度均 **[U]**。
- 上下文：Bonsai2 64 KiB/token；8K=0.5 GiB、16K=1 GiB、32K=2 GiB。262144 需要 16 GiB，仅 KV 就占满整机，不能作为可用上下文（[C]；[P] `PROJECT_HANDOFF.md:522-538`）。Strata Flash-Next 的 KV 需要其 config（full-attention 层数/heads/head_dim），当前未取得，不能只按 48 层推算（[U]）。

### 4.3 失败风险清单

| 风险 | 证据/现状 | 影响 |
| --- | --- | --- |
| Compile/特化超时 | ctx2048 等待 900 秒未就绪；ctx256 约 206 秒；后端停止后系统 ANE 编译仍继续 | 高。更大模型/更多函数可能再次超时并留下 root 编译任务（[P] `PROJECT_HANDOFF.md:393-417`） |
| OS 条件 | Qwen3.5/3.8 要求 macOS 27.2+；本机 27.0.1 | 阻塞。当前不能走官方 Qwen3.5/3.8 配方（[P] `PROJECT_HANDOFF.md:84-89`） |
| 无 iOS 静态路径 | qwen3_5 README iOS=No；只有 macOS dynamic | 高。macOS dynamic 默认偏 GPU，与 ANE 目标冲突（[P] `PROJECT_HANDOFF.md:160-162`） |
| 无 ANE-only 保证 | 公共 `SpecializationOptions` 只允许 preferred，不能锁 ANE | 中。只能实机观察，不能承诺全算子 ANE（[P] `PROJECT_HANDOFF.md:137-158`） |
| 低比特不保真 | ternary + group-128 + block-1024 Hadamard ≠ 普通 2-bit LUT | 高。直接转普通 Qwen 权重会数值错误（[P] `PROJECT_HANDOFF.md:466-468`） |
| 四状态未适配 | qwen3_5 有 4 states；iOS static 基类只声明 2 KV | 高。需要新 runner/状态布局（[M] `qwen3_5.py:409-423`；[M] `base.py:1107-1127`） |
| SSD 吞吐下界 | 6 GB/token ÷ 3 GB/s ≈ 2 s/token（3 GB/s 是假设，非本机实测） | 高。dense streaming 可能只有 <1 token/s（[P] `PROJECT_HANDOFF.md:556-562`） |
| 16 GB 无实测 | Strata 只在 M4 mini 32 GB / M1 Max 34 GB 上测 streaming；16 GB 官方称不 fit（`Strata/docs/MAC.md:27-29,126-129,234`） | 高。不能承诺本机可运行 |
| 下载/磁盘 | 3 GB 上限剩余约 1.13 GiB；Q2_0 文件 37.6 GB、三个较小尺寸下载 66–76 GB（`MAC.md:51` 另写 66–84 GB）；磁盘约 29 GiB | 硬阻塞。必须先获用户批准 |
| 内存压力 | 2026-11-04 快照已有约 3.95 GiB swap 使用、5.23 GiB 压缩器占用 | 中。叠加 6+ GiB 模型进程风险高（[P] `Mac-16GiB-Model-Capacity.md:13-25`） |

---

## 5. “直接接入”说法所需的未验证证据

以下每项都必须有可复核证据，缺一项就不能说“直接接入”：

1. **可获取的模型 checkpoint**：官方 HF（或等价）仓库的 config/tokenizer/license/revision，且几何与 Strata 的 48/2560/512/10/640 一致。Strata 的 GGUF/repack 不是 Core AI 可读权重。
2. **Core AI registry/authoring 支持**：`AutoConfig` 能识别 `model_type`；`resolve_model` 不报 `Unknown model type`（当前 `prism_hadamard_qwen35` 会报，`registry.py:230-237`）。
3. **iOS 静态实现或 macOS dynamic 的 ANE 证据**：当前 `qwen3_5` iOS=No；需要新增 iOS 类或证明 macOS dynamic 在本机实际走 ANE 且满足项目目标。
4. **macOS 27.2+ 真机验证**：当前 27.0.1 不满足；需要在满足条件的系统上完成导出、加载、特化。
5. **低比特/Hadamard 保真**：ternary、group-128 scale、block-1024 Hadamard/sign 与 Core AI 量化/2-bit LUT 的逐层数值对照和生成质量对照。
6. **四状态 runner**：key/value/conv/recurrent 的分配、reset、prefix reuse、rewind、chunked prefill、多轮一致性；iOS static 引擎目前只有两 KV 状态。
7. **SSD 分块原型**：独立 block 资产 + 主机调度器；证明异步执行期间资源保活、卸载后真实 RSS 下降、状态连续、预读与计算重叠、可接受吞吐（本机 M1）。
8. **目标模型 ANE 实测**：目前只有 Qwen3-0.6B 的用户 asitop 观察；目标模型需要同等或更强的证据，且不能把“ANE 有活动”外推为“全算子 ANE”。
9. **容量与预算批准**：下载上限从 3 GB 提高到至少 66–84 GB（按文档较大值）、磁盘 ≥40 GB、16 GiB 下实测峰值/swap/速度；这些都需要用户明确决定。
10. **Strata 集成接口证据**：Strata 是 Metal C++ 引擎，不是可被 Core AI 链接的库；需要其公开/稳定的 API、资源生命周期和权重格式证据（归 strata-engine/runtime 任务）。同样，Core AI 当前没有 per-expert streaming 接口（`PROJECT_HANDOFF.md:542-553`）。

---

## 6. 证据分级与来源

### 6.1 已读取（只读，未运行）

本地：
- `PROJECT_HANDOFF.md`、`CoreAI-LLM-Bonsai2-Feasibility.md`、`Mac-16GiB-Model-Capacity.md`
- `research-evidence/bonsai2-27b-config.json`、`bonsai2-27b-gguf-metadata.json`、`bonsai2-27b-mlx-metadata.json`
- `coreai-models/python/src/coreai_models/models/registry.py`
- `coreai-models/python/src/coreai_models/model_registry.py`
- `coreai-models/python/src/coreai_models/export/ios.py`
- `coreai-models/python/src/coreai_models/export/pipeline.py`
- `coreai-models/python/src/coreai_models/models/base.py`
- `coreai-models/python/src/coreai_models/models/macos/qwen3_5.py`
- `coreai-models/models/qwen3/README.md`、`models/qwen3_5/README.md`、`models/qwen3_5/qwen3_5_cfg.yaml`
- `downloads/qwen3-0.6b/model/config.json`
- `deployment/qwen3-0.6b/models/qwen3-0.6b-static-fp16-ctx256/metadata.json` 及其 `.aimodel/metadata.json`、目录文件大小
- 未读取：`main.mlirb`（1.04 GB 二进制）、任何权重文件。

Strata 本地克隆（2026-11-10，工作树干净，约 145 MB，浅克隆）：
- `Strata/metal/src/engine/window.cpp:123`、`:693-707`（编译期几何别名、`Window::init` 校验）
- `Strata/metal/src/engine/geo.h:19-47`（几何派生量：12 full / 36 GDN、2 KV heads）
- `Strata/include/strata/core/geometry.hpp:23-60`（Flash-Next 默认几何）
- `Strata/src/split/src/model.hpp:22-42`（`FNX_27B` 与默认 Flash-Next 的显式区分）
- `Strata/docs/MAC.md:27-29,36-37,39-53,126-129,234`（内存/streaming/下载）
- `Strata/docs/MODELS.md:40-43,121-145,166-169`（各 pack 大小/内存规则/Coder）
- `Strata/docs/QWEN36.md:3-9,140`、`Strata/docs/CAPABILITIES.md:49,65`（Qwen3.6-35B-A3B 不支持 Mac）
- HEAD：`504b143342a9fe1aa8320a7b31e11f5c0ac265c3`；此前报告引用的上游提交 `5e8a4cca…` 在本地浅克隆中不可解析，旧提交仅作历史来源，本修订行号均以本地 HEAD 为准。

### 6.2 事实分类

| 类别 | 内容 | 不代表 |
| --- | --- | --- |
| 元数据 | Qwen3 配置/28 层；Bonsai2 64 层/5120/17408/248320；文件字节；Strata 本地 `geometry.hpp`/`window.cpp` 常量；Core AI registry/预置 | 本机运行峰值、速度、ANE 落点 |
| 计算估计 | Qwen3 KV 14,680,064 B/缓冲；Bonsai2 64 KiB/token；4K=0.25 GiB；recurrent ≈144 MiB；7–9 GiB 假设；剩余下载 1.13 GiB | 实测内存/swap/吞吐 |
| 项目记录 | Qwen3-0.6B 已部署、用户 asitop 观察 ANE、ctx2048 超时、ctx256 206 秒 | 全算子 ANE、标准化跑分 |
| 未验证 | Strata Flash-Next 在本机 M1 16 GB 的峰值/速度；Core AI 对该模型的可导出性；四状态 iOS runner；SSD 分块 RSS 下降；目标模型 ANE 参与 | 不能写成已完成或可承诺 |

### 6.3 建议交给下游的判断

- **integration-architect**：应把“Strata 思路可借鉴”限定为 **MoE 专家缓存/I/O/预读/同步设计**；不要把 Bonsai2 dense 27B 或 Strata Flash-Next 当成 Core AI 现成可加载模型。短期可行路线仍是 Qwen3 小模型 + Core AI iOS static；中期若要 MoE，先解决 macOS 27.2+、`qwen3_5_moe` 导出和四状态 runner；SSD 分层应作为独立原型，先证明两块/少量块的 RSS 与状态。
- **team-lead**：当前 3 GB 下载预算、约 29 GiB 磁盘和 16 GiB 内存与任何 27B/Strata 目标都不相容；在用户明确提高预算和改变容量目标前，不应安排下载或“直接接入”验证。
