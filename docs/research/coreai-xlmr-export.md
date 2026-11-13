# Core AI 上导出 XLM-R / BGE-M3 encoder：primitive 盘点与 gap

- 日期：2026-11-11
- 作者：coreai-export（团队 bge-m3-ane）
- 关联任务：#4 Core AI encoder primitive 盘点、#5 XLM-R encoder 导出 gap
- 方法：只读静态分析（源码、文档、skills、既有 recipe）。**未修改任何源码，未下载权重，未执行导出/编译/设备运行。**
- 证据目录：`/Users/TrustedInstaller/Documents/CoreAI`；下文路径均相对此目录。

## 0. TL;DR

1. `coreai-models` **没有可注册的 BERT / XLM-R / RoBERTa encoder**：`coreai_models/models/registry.py` 只登记 causal 解码器；`coreai.llm.export BAAI/bge-m3` 会在 registry 查表处 KeyError；`coreai_models/export/ios.py` 的 `export_ios_model` 是 causal-LM 专用契约（4 个 entrypoint + KV cache + causal mask），不能直接承载 encoder。
2. **ANE 所需 primitive 基本齐备**：`LayerNormReauthored`、`GELUReauthored`、`BidirectionalSDPA`、int8 embedding + 外置表模式都可复用；BERT 式 FFN 有内联实现可参照（`models/ios/sam3/text_encoder.py`）。缺口是 pooling primitive、共享 BERT-FFN primitive、双向 attention 单测。
3. **最关键的阻塞点是 attention 契约**：`BidirectionalSDPA` 的 mask 布局是 `(B,H,Q,K)`（与 `SDPA` 的 ANE 布局相反），其 576-query chunk 实现会切 mask 的 query 维；因此广播式 padding mask `(B,1,1,K)` 只在 query≤576 时正确，8192 必须 chunk 时会失效。而 8192 全量 scores 约 2 GiB fp16，不能不分块。必须在 #13/#15 先定 mask/分块契约。
4. **两个静默 parity 坑**：XLM-R 的 position ids 按 HF 4.33 `create_position_ids_from_input_ids` 生成，公式为 `(cumsum(input_ids != pad) + past) * mask + padding_idx`；pad=1 时首 token id=2、pad 位置=1、8192 个有效 token 的最大 id=8193，不是 `arange(0..)`。`type_vocab_size=1` 的 token_type embedding 那一行权重未必为 0，不能未经检查就丢弃。
5. **最小实现路径**：A) 独立 HF 直出 recipe（冒烟/GPU 参考，非 ANE）；B) `models/ios/xlmr_encoder.py` BC1S 重写 + SAM3-lite 风格导出（`cast_to_16_bit_precision` → 可选 palettize → `TorchConverter` 多 entrypoint）。tiny 验证可零权重零下载：本地 `XLMRobertaConfig(64/1 层/4 头/seq 32)` → 重写 vs HF PSNR ≥70 dB → `run_compare_coreai`。

## 1. 结论级别与方法

- **已确认（读源码/文档）**：registry 与 pipeline 结构、primitive 名单与实现、recipe 行为、iOS 静态契约、ANE 约束文档、导出流程 helper。
- **推导（算术）**：scores/权重/embedding 的内存与体积。
- **未知（需实测）**：真实 BGE-M3 权重下 token_type 行是否为 0、fp16 重写模型的真实 PSNR、编译后 ANE residency、8192 的编译时间与峰值内存、Core AI runtime 对该图的 specialization 行为。
- 本次没有运行任何东西；所有“应/建议”均为设计判断。

## 2. 现有资产盘点

### 2.1 iOS 侧可复用 primitive

路径：`coreai-models/python/src/coreai_models/primitives/ios/`

| XLM-R 所需能力 | 现有实现 | 复用结论 / 注意点 |
|---|---|---|
| 词嵌入 / 位置嵌入 / token_type | `LoadEmbeddings` + `GatherEmbeddings`（`embedding.py`）；`quantize_per_tensor` / `dequantize_per_tensor`（`quantization.py`） | 可复用。`LoadEmbeddings` 表形状 `(V,1,D)`，int8 时走 `coreai::fused_dequant_gather_reshape` 自定义 op（带 MLIR lowering，`export/mlir_ops.py`）。XLM-R 词表 250002，应外置该表（同 iOS LLM 的 embedding 外部化模式）。 |
| LayerNorm | `LayerNormReauthored`（`layer_norm.py`） | 可复用。按 BC1S 的 channel 维（dim=1）归一化，weight/bias 为 `(1,D,1,1)`，eps 用 fp16 张量。注意：ANE 文档建议优先高层 `nn.LayerNorm`，但其归一化维是最后一维；在 BC1S `(B,C,1,S)` 上直接 `nn.LayerNorm` 会归一化 S（错误），所以 encoder 应使用该重写 primitive（或先 permute 到 `(B,S,D)`，但会多一次宽维转置）。 |
| GELU（精确 gelu） | `GELUReauthored` / `gelu_ane`（`gelu.py`） | 可复用。sigmoid-tanh 近似，无 erf、无 f32 常量；docstring 记录相对精确 GELU 的 PSNR ≈92 dB。BGE-M3 的 `hidden_act="gelu"`（erf 精确版）与它有差异，parity 预算需包含这一项。 |
| BERT 式 FFN（fc1 → GELU → fc2） | **无共享 primitive**；`mlp.py` 是 SiLU-gated LLM MLP | 不可直接 import。现成实现内联在 `models/ios/sam3/text_encoder.py`（`mlp_fc1`/`mlp_fc2` Conv2d + `GELUReauthored`）与 `image_encoder.py`（`fc1`/`fc2` + `gelu_ane`）。#16 可复制 5 行结构，或另提共享 primitive（源码改动）。 |
| 双向 attention | `BidirectionalSDPA`（`bidirectional_sdpa.py`） | 可复用（SAM3 已在用，但 SAM3 传的是 causal mask；该 primitive 本身支持 `None` 或任意 additive mask）。详见第 4 节。 |
| causal attention 参考 | `SDPA` / `BlockedSDPA`（`sdpa.py`） | 不适用双向，但其 mask 布局、`-40000`、online-softmax 分块是重要参照。 |
| position ids | 无 primitive | 建议作为图输入（int32，预计算），不要在图内做 cumsum。见 5.2。 |
| pooling（CLS / mean / L2 norm） | **无 primitive** | 需自行实现（slice + `x*x` sum + `rsqrt` + `clamp`），或放 Swift runtime。CLIP recipe 有图内 L2 normalize 先例；Qwen3 iOS 有图内 matmul head 先例。 |
| attention mask | 无通用 primitive | 见第 4 节与 5.4。 |

`primitives/ios/__init__.py` 已导出：`BidirectionalSDPA`、`GELUReauthored`、`GatherEmbeddings`、`KVCacheHandler`、`LayerNormReauthored`、`LoadEmbeddings`、`MLP`、`RMSNorm`、`RoPECache`、`SDPA`、`dequantize_per_tensor`、`gelu_ane`、`quantize_per_tensor`。

### 2.2 可复用的导出机制

- `TorchConverter` + `get_decomp_table()`（`coreai-torch/coreai_torch/`）；`add_exported_program(..., entrypoint_name=...)` 支持一个资产内多个 entrypoint（先例：SAM3 lite 的 `image_encode` / `text_encode` / `detect`）。
- `coreai_opt.casting.cast_to_16_bit_precision(exported_program)`（`coreai-optimization/src/coreai_opt/casting/casting.py`）：fp32→fp16 转换，带溢出检查。SAM3 lite 采用“fp32 导出 → cast”的路径，而不是 `model.half()`。
- 压缩：`coreai_opt.palettization.KMeansPalettizer`，SAM3 lite 用 `PerGroupedChannelGranularity(axis=0, group_size=...)`，并显式保持 `enable_per_channel_scale=False`（注释说明：per-channel scale 会生成 rank-6 LUT，ANE 最大 rank 5，直接拒绝）。embedding 用 per-tensor int8（iOS 预设默认如此）。
- `AIProgram.set_static_shape_config` / `set_hardware_constraints`：iOS LLM 管线在用（`export/ios.py`、`models/base.py`）；SAM3 lite 与独立 recipe 未设置，依赖默认。
- 测试：`tests/_runner_infra/testing_utils.py` 的 `run_compare_coreai(model, inputs, use_fp16_precision=...)` 会执行 export → convert → `save_asset` → Core AI runtime 加载 `"main"` → 与 torch 对比，是零权重 tiny 闭环验证的关键 helper。
- 编译：`xcrun coreai-build compile model.aimodel --preferred-compute neural-engine`（skills 文档）；residency 属于 #8。

### 2.3 近邻 model recipe

| 路径 | 内容 | 对 XLM-R 的价值 |
|---|---|---|
| `coreai-models/models/roberta/export.py` | HF `RobertaModel(add_pooling_layer=False)` 直出；输入仅 `input_ids`（int32）；输出 `last_hidden_state`；dtype f16/bf16/f32；`--dynamic` 时 seq ≤512；`TorchConverter` + `get_decomp_table` | 架构最近。但：static 默认按参考句（"Hello, my dog is cute"，约 8 tokens）静态化，**不是 512**；无 attention_mask、无 pooling、无 ANE 重写；未用 `cast_to_16_bit_precision`。 |
| `coreai-models/models/clip/export.py` | HF CLIP 直出；传 `attention_mask`；图内 L2 normalize；静态 batch=1、seq=77 | encoder + mask + 图内归一化的独立 recipe 先例。 |
| `coreai-models/models/t5/export.py` | HF T5 encoder-decoder 直出，输出 logits + encoder_last_hidden_state | encoder 直出先例。 |
| `coreai-models/python/src/coreai_models/models/ios/sam3/text_encoder.py` | BC1S 重写的 CLIP text encoder：token+position embedding、LN→attn→残差→LN→2 层 GELU FFN→残差、final LN；`nn.Linear`→`nn.Conv2d(1x1)`；`BidirectionalSDPA`；mask 为 causal、`-40000` | **结构上最接近 XLM-R**，可作重写模板；但 causal mask、CLIP 权重、无 pooling，且位于 sam3 包内，不能直接当通用 encoder 注册。 |
| `coreai-models/python/src/coreai_models/models/ios/sam3/image_encoder.py` | BC1S ViT：LN→attention→残差→LN→fc1→GELU→fc2→残差；`_linear_to_conv2d` helper | BERT FFN + LayerNorm 的另一个参照。 |
| `coreai-models/python/src/coreai_models/segmentation/{export,pipeline}.py` | SAM3 lite 导出：3 个 entrypoint、静态 `max_text_seq_len`、`cast_to_16_bit_precision`、KMeans palettize、`save_asset` | **推荐套用的导出流程模板**。 |

### 2.4 registry / pipeline 现状（gap 的核心）

- `coreai-models/python/src/coreai_models/models/registry.py`：`ModelEntry` 的键是 HF `model_type`；当前只有 `gemma3*`、`gpt_oss`、`mistral`、`mixtral`、`olmo2`、`qwen2/3/3_5/3_moe/3_vl`、`muse_glimmer*`、`diffusion_gemma*`、`phi3`。**没有 `roberta` / `xlm-roberta` / `bert`**。
- `coreai-models/python/src/coreai_models/export/pipeline.py`：`ExportConfig.variant` 仅 `macOS|iOS`；iOS 走 `export_ios_model`；iOS 动态 batch/attn_mask 被显式拒绝（“iOS has its own causal-mask export contract”）。
- `coreai-models/python/src/coreai_models/export/ios.py`：iOS 导出固定 4 个 entrypoint：`load_embeddings`、`gather_embeddings`、`extend`、`prompt_opt`；`BaseForCausalLMForiOS` + KV cache + causal mask 是硬契约。**不适合 encoder。**
- `coreai-models/python/src/coreai_models/model_registry.py`：`UTILITY_PRESETS` 中有 `roberta-base`、`t5-*`（`task="encoding"`、standalone script），`UtilityModel.platforms` 默认 `("iOS","macOS")`。这**只是目录信息**，不代表 ANE 已验证；**没有 BGE-M3 / XLM-R 条目**。
- `coreai-models/README.md`：iOS 模型要求导出时固定 context length；iOS 预设名以 `_static` 结尾；iOS 压缩预设默认把 embedding 量化到 8-bit per tensor。

## 3. ANE 布局与精度硬约束

来源：`coreai-models/skills/skills/model-authoring/references/neural_engine_rules.md`、`common_issues.md`、`segmentation/pipeline.py` 注释、`models/base.py`、`export/mlir_ops.py`。

1. **布局 BC1S**：`(B, C, 1, S)`；矩阵乘用 `nn.Conv2d(kernel_size=1)`，Linear 权重 `[O,I]` → Conv2d 权重 `[O,I,1,1]`。纯 BC1S 数据流可直接喂 Conv2d（`sam3/text_encoder.py` 写法）；Qwen3 的 `(B,S,1,C)` + 每次 projection 前后 `transpose(-3,-1)` 也可用，但多拷贝。encoder 建议纯 BC1S。
2. **末维对齐**：ANE 把最后一维当 width；输入/输出最后维需 64B 对齐、建议 ≥32 个 fp16（64B），power-of-2 最佳。单例末维会被 padding 到 64B（fp16 32× 浪费）。→ 静态 8192 理想；tiny 用 32/64，**不要用 8**。
3. **rank ≤5**：rank-6+ 中间张量被拒绝。SAM3 注释具体指出 per-channel scale 造成 rank-6 LUT；保持 `enable_per_channel_scale=False`。
4. **dtype**：ANE 支持 fp16 / int8 / int16；fp32 回退 GPU/CPU。任何 Python float 字面量或 fp32 常量都会产生 f32 buffer。mask 禁用 `-inf`，用 `-40000.0`（fp16 可表示，`exp(-40000)→0`）。
5. **静态 shape**：iOS “one function per static shape”；无动态 batch/seq。动态 shape 只在 macOS/GPU 路径。
6. **embedding**：ANE 形状 `(V,1,D)`，外置为输入缓冲；`HardwareConstraints(AllocationType.IOSurface, interleave=[8,1,1])` 是 iOS LLM 的现成约定。
7. **per-head attention**：ANE 无 fused SDPA，必须逐头计算；长上下文分块以压中间张量。
8. **fp16 数字**：长序列逐 token 累加会漂移；encoder 无 KV cache，但 24 层 + 8192 仍建议用 chunked 计算（此处 chunk 指 attention query 分块，不是逐 token）。
9. **验证门槛（skill 经验值）**：重写 vs 源 torch >70 dB；编译 vs torch ≥40 dB；4-bit palettized ≥35 dB。测试里也可用 `assert_close` 的 rtol/atol，但 PSNR 更能反映 fp16/压缩退化。

## 4. 双向 attention 契约与 8192 风险（重点）

### 4.1 `BidirectionalSDPA` 的 mask 布局

源码：`coreai_models/primitives/ios/bidirectional_sdpa.py`。

- docstring：`attention_mask` 为 GPU 布局 `(B, num_heads, query_seq, key_seq)`，屏蔽位置 `-40000.0`；`None` 表示无 mask。
- `_standard_forward`：每头 `q @ k` → `(B,1,Q,K)` → `permute(0,3,1,2)` → `(B,K,1,Q)`；所有头 `cat(dim=2)` → `(B,K,H,Q)`；乘 scale；`mask.permute(0,3,1,2)` 后相加；`softmax(dim=1)`（在 K 上）。
- **与 `SDPA` primitive 相反**：`SDPA`/`BlockedSDPA` 的 mask 是 ANE 布局 `(1,K,1,Q)`（`sdpa.py` docstring 与测试均如此）。两者都使用 `-40000`，但布局不可混用。
- 该 primitive 名为 “Bidirectional”，但 SAM3 `text_encoder.py` 实际传的是 causal mask；它本身支持任意 additive mask 或 `None`。

### 4.2 576-chunk 与广播 padding mask 的冲突（可复现的代码事实）

`BidirectionalSDPA.forward`：`if query_seq > self.query_chunk_size（默认 576）: _chunked_forward(...)`。

`_chunked_forward` 中：

```python
mask_chunk = attention_mask[:, :, start:end, :] if attention_mask is not None else None
```

- 若传 **per-key padding 广播 mask `(B,1,1,K)`**（最省内存的形式）：`dim2 == 1`。`start=0` 时切片得到 `(B,1,1,K)`；`start=576` 时 `[..., 576:1152, ...]` 在 dim2 上为空 → 与 scores `(B,K,H,chunk)` 相加时维度不匹配，导出/编译失败。
- 若传 **每 query 的完整 additive mask `(B,H,Q,K)`**：8192×8192×16 = 1.07e9 元素 ≈ 2 GiB fp16，仅 mask 就与 scores 同量级，不可行（即使它能让 chunk 切片成立）。
- 因此 8192 双向 attention 的 padding mask 契约必须先解决，三种候选：
  1. 在 encoder 侧 subclass/覆盖 `_chunked_forward`：当 `attention_mask.shape[2] == 1` 时不切 mask，直接复用同一广播 mask（语义上正确：key 维 mask 与 query 无关）。最小改动，约 1–2 行。
  2. 每档静态长度只接受“无 padding”（精确长度），由 runtime 选择精确长度的函数；但任意长度无法穷举，仍需要 padding 档。
  3. 不用该 primitive，另写 chunked 双向 attention（把 mask 加法移入每个 chunk 的内部），成本更高。
- 建议在 #15 把契约写成：**输入 `attention_mask` 为 int32 `(1,S)`（1=有效，0=pad），图内转成 fp16 additive mask（`(1-mask)*-40000`）**；`position_ids` 单独作为 int32 输入。这样既不展开 `(B,H,Q,K)`，也不依赖未 chunk 的路径。
- **mask 布局必须按 attention 实现区分**：`BidirectionalSDPA`/Q 用 `(1,1,1,S)`；`BlockedSDPA`/F 用 `(1,S,1,1)`（dim1=ctx，便于按 key block 切）。两者不能混用。

### 4.3 内存量级（推导）

- 全量 `full_scores = cat(head_scores, dim=2)` 形状 `(1, K, H, Q)`；8192/16 头 fp16：`8192×16×8192×2 B = 2,147,483,648 B ≈ 2 GiB`；softmax 再产生一份同样大小。
- 576-chunk：`8192×16×576×2 B ≈ 151 MB ≈ 144 MiB` 每 chunk 的 scores；softmax 再一份；8192/576 ≈ 15 个 chunk。
- 结论：8192 必须 chunk；576 仍偏大，建议 #6/#13 评估 128/256 chunk、或按 head 循环、或 head-major 重排以降低 L2 峰值。此数值是算术推导，不是实测。

### 4.4 对 #6/#13/#14 的输入

- query-chunk（attention 内部分块）与 q256 的 query-chunk（输入侧分块）是两层不同机制，不要混用同一参数。
- mask 语义、chunk 大小、静态长度 ladder 三者耦合；只改 chunk 大小不能修复 4.2 的布局冲突。
- F/BlockedSDPA 用 `(1,S,1,1)`；Q/BidirectionalSDPA 用 `(1,1,1,S)`。不要把 `(1,1,1,S)` 传给 BlockedSDPA。
- `-40000` 在 fp16 下安全；不要使用 `torch.finfo(dtype).min` 或 `-inf`。

## 5. XLM-R / BGE-M3 结构事实与两个 parity 坑

### 5.1 配置事实（本地已有证据）

路径：`research-evidence/bge-m3-2026-11-11/hf-config/config.json`、`tokenizer_config.json`（本地已有，无需下载权重）。

| 字段 | 值 |
|---|---|
| architectures | `XLMRobertaModel` |
| hidden_size / layers / heads | 1024 / 24 / 16（head_dim 64） |
| intermediate_size | 4096 |
| vocab_size | 250002 |
| max_position_embeddings | 8194 |
| type_vocab_size | 1 |
| pad / bos(cls) / eos(sep) / mask | 1 / 0 / 2 / 3 |
| hidden_act | `gelu`（erf 精确版） |
| layer_norm_eps | 1e-5 |
| model_type | `xlm-roberta` |
| tokenizer | `XLMRobertaTokenizer`，`model_max_length=8192` |

结构与 BERT/RoBERTa 家族一致：embeddings（word + position + token_type 求和 → **embeddings LayerNorm**，eps=1e-5）→ 24 ×（多头自注意力 → 残差相加 → **post-LN** → 2 层 FFN + GELU → 残差相加 → **post-LN**）→ **没有 final LN**；双向 attention；无 causal mask；可选 pooler（BGE-M3 dense 直接取 `last_hidden_state` 位置 0 + normalize，不用 HF pooler 输出）。#16 tiny 实测：误写为 pre-LN 时 fp32 PSNR 仅 40.95 dB，更正为 post-LN 后 125.16 dB。

### 5.2 坑 1：position_ids 是 cumsum 规则，不是 arange

HF RoBERTa/XLM-R 在 `position_ids=None` 时用 `create_position_ids_from_input_ids`。HF 4.33 快照（`research-evidence/bge-m3-2026-11-11/source-snapshots/hf433-xlmr-modeling.py:1575-1577`）的实际实现是：

```python
mask = input_ids.ne(padding_idx).int()
incremental_indices = (torch.cumsum(mask, dim=1).type_as(mask) + past_key_values_length) * mask
return incremental_indices.long() + padding_idx
```

等价于 `(cumsum(input_ids != 1) + past) * mask + 1`（past=0）。

- pad=1 时：首 token id=**2**，pad 位置 id=**1**，8192 个有效 token 的最大位置 id=**8193**。
- 位置表必须是 8194 行（索引 0..8193）；按 8192 建表会差一。
- 右 padding：pad 位置 id 固定为 padding_idx，不复用最后有效位置。
- 若在重写模型里用 `arange(S)` 或“从 1 开始的 cumsum”，会与 HF 产生系统性偏移，表现为 PSNR 正常下降但不报错。**必须用 HF 生成或复现同一公式。**
- 建议契约：`position_ids` 作为图输入（int32 `(1,S)`），由 Python/Swift runtime 预计算；不要在导出图内做 cumsum（会引入 scan、静态图成本、且 audit 困难）。
- 上界：`max_position_embeddings=8194`，8192 token 时最大 id=8193，正好落在表内。

### 5.3 坑 2：token_type 只有一行，但未必是 0

- `type_vocab_size=1` 意味着 token_type 恒为 0，embedding 表只有一行 `(1,1024)`。
- 但该行是训练得到的向量，**通常非 0**；它会在 LayerNorm 之前加到 word+position 上。丢掉它会改变所有 token 的表示（尤其影响 CLS dense）。
- 不能把它折叠进 word embedding（LN 非线性），也不能忽略（除非实测确认全 0）。
- 建议：作为一个常量 `(1,1024)` 加到 embedding 和上（或作为 `(1,1,1024)` 的 bias），成本可忽略；是否为零由 #10/#11 在拿到权重后验证，再决定能否删除。

### 5.4 mask 与 special tokens

- HF `attention_mask`：1=有效，0=pad；HF 内部展开为 additive mask（`torch.finfo(dtype).min`）；ANE 重写必须换 `-40000`。
- 双向 attention 的 padding mask 与 query 无关；**F/BlockedSDPA 必须用 key-only `(1,S,1,1)`（dim1=ctx），`(1,1,1,S)` 只属 BidirectionalSDPA/Q，禁止混用**（见 4.2 与 Gate A §2.2）。
- CLS 取第一个 token 的输出：BC1S 下为 `hidden[:, :, 0, 0]` 或 slice `S` 的 0:1；BGE-M3 的 dense 还需 L2 normalize（`x / max(norm, eps)`）。二者都没有现成 primitive。
- `dense`、`sparse`、`colbert` 是三个不同 head；base checkpoint 只含 encoder；sparse/colbert 的线性层在额外权重文件中（不在本次范围，见 #3/#19）。

## 6. 最小改动方案

### 6.1 方案 A：HF 直出冒烟（非 ANE，验证链路）

目标：最快拿到可加载的 `.aimodel`，验证 XLM-R 图能被 `TorchConverter` 转出、runtime 能跑；不承诺 ANE residency。

- 新增 `coreai-models/models/bge_m3/export.py`（PEP 723 header，仿 `models/roberta/export.py` 与 `models/clip/export.py`）：
  - `transformers.XLMRobertaModel.from_pretrained(model, add_pooling_layer=False)`；
  - 输入 `input_ids`（int32）+ `attention_mask`（int32），显式 pad/truncate 到目标长度（8192 或较小的调试长度）；
  - 输出 `last_hidden_state`（可选 `cls_embedding` 与 normalize）；
  - dtype f16/f32；`--include-debug-info`；`TorchConverter` + `get_decomp_table`；
  - 可选 `--seq-len`、`--model`、`--output-dir`、`--overwrite`。
- 可选：`model_registry.UTILITY_PRESETS` 加一条（`task="embedding"`, `export_script="models/bge_m3/export.py"`）。**不需要**改 `models/registry.py`。
- 预期问题：`nn.Linear`、eager/SDPA attention 分解、f32 常量、`torch.where` 动态 i1（见 `tests/test_model_units/test_primitives/test_ios/conftest.py` 注释：HF SDPA 分解含 Core AI runtime 不支持的动态 i1）。因此该方案只能作为链路/数值参照，不能作为 ANE 交付。

### 6.2 方案 B：BC1S 重写 + ANE 导出

- 新增 `coreai-models/python/src/coreai_models/models/ios/xlmr_encoder.py`：
  - `XLMRobertaEncoderForiOS(nn.Module)`，构造参数来自 config；`from_source_model`/`from_pretrained` classmethod 加载 HF state dict；
  - embeddings：token `(V,1,D)`（或 `nn.Embedding` + permute）、position `(8194,1,D)`、token_type 常量；三路求和并 permute 到 BC1S 后过 `LayerNormReauthored`（embeddings LN，eps=1e-5）；
  - 每层（post-LN）：q/k/v/out `Conv2d(1×1, bias=True)` → `BidirectionalSDPA`/`BlockedSDPA` → 残差相加 → `LayerNormReauthored` → `Conv2d(D→4D)` → `GELUReauthored` → `Conv2d(4D→D)` → 残差相加 → `LayerNormReauthored`；
  - **没有 final `LayerNormReauthored`**；`last_hidden_state` 就是最后一层 post-LN 输出；
  - 输入：`input_ids` int32 `(1,S)`、`position_ids` int32 `(1,S)`、`attention_mask` int32 `(1,S)`（或 additive fp16 `(1,1,1,S)`，二选一，见 4.2）；
  - 输出：`last_hidden_state`（BC1S `(1,D,1,S)`，必要时同时回 `(1,S,D)`），可选 `cls_embedding`（normalize 后 `(1,D)`）。
- 可选 `models/ios/bge_m3.py`：encoder + CLS pooling + normalize（sparse/colbert 后置），便于 #22/#23 接入。
- 导出脚本 `models/bge_m3/export.py` 按 SAM3-lite 流程：
  1. `model.eval()`；构造静态参考输入（`torch.randint`/zeros，dtype 按契约）；
  2. `torch.export.export(model, args=(...))`；
  3. `run_decompositions(get_decomp_table())`；
  4. `cast_to_16_bit_precision(exported_program)`；
  5. 可选 `KMeansPalettizer`（Conv2d/Linear only；skip embedding/norm/bias；`enable_per_channel_scale=False`）；
  6. `TorchConverter(mode=RELEASE/DEBUG).add_exported_program(..., entrypoint_name=..., input_names=..., output_names=...)`；
  7. `coreai_program.save_asset(path, metadata)`（metadata 用 `coreai_models.export.metadata.build_aimodel_metadata` 或 `AIModelAssetMetadata`）。
- 可在同一资产里放多个 entrypoint：`embedding`（load table）、`encode`（transformer+pooling），或单 `main`；最终由 #22/#23 的 Swift 契约决定。

### 6.3 目录与文件清单（供 #16 实施）

```text
coreai-models/
  models/bge_m3/
    export.py                 # 独立 recipe（PEP 723；A 或 B 的入口）
    README.md                 # 导出命令、输入契约、已知限制
  python/src/coreai_models/
    models/ios/xlmr_encoder.py
    models/ios/bge_m3.py      # 可选：encoder + CLS dense + normalize 组装
    model_registry.py         # 可选：UTILITY_PRESETS 一行
  python/tests/test_model_units/
    test_models/test_ios_layers/test_xlmr_encoder.py
    test_primitives/test_ios/test_bidirectional_sdpa.py   # 目前缺失
```

### 6.4 明确不改的东西

- 不改 `coreai_models/models/registry.py`（causal LM 注册表），除非另建 encoder 专用导出管线（不是最小改动）。
- 不改 `export/ios.py` 的 causal 契约。
- 不改现有 primitives；若必须修 4.2，在 encoder 侧 subclass，或作为独立 issue 提给 coreai-models 上游。

## 7. tiny 零权重验证路径

目标：在 **不下载任何权重** 的前提下，验证“重写模型数值正确 + 能被 Core AI 转换并执行”。

### 7.1 步骤

1. 本地构造 tiny HF 模型：
   ```python
   from transformers import XLMRobertaConfig, XLMRobertaModel
   cfg = XLMRobertaConfig(
       vocab_size=100, hidden_size=64, num_hidden_layers=1,
       num_attention_heads=4, intermediate_size=128,
       max_position_embeddings=64, type_vocab_size=1,
       pad_token_id=1, hidden_act="gelu", layer_norm_eps=1e-5,
   )
   ref = XLMRobertaModel(cfg, add_pooling_layer=False).eval()
   ```
2. 构造输入：`input_ids (1,32)`（随机，含 0/2/3，不含 1 或用右 padding 用例）；`attention_mask (1,32)`；`position_ids` 用 HF 的 `create_position_ids_from_input_ids` 生成（验证 5.2）。
3. 用 HF state dict 加载重写模型（Conv2d 权重 `unsqueeze(-1).unsqueeze(-1)`，LN 权重 `reshape(1,D,1,1)`）；fp32 下与 HF `last_hidden_state` 对比，**PSNR ≥70 dB**；再做 fp16。
4. 用 `run_compare_coreai(model=reauthored, inputs=(input_ids, position_ids, attention_mask), use_fp16_precision=True)`：完成 export → convert → Core AI runtime 执行 → 与 torch 对比。这一步验证 lowering；它默认走可用计算单元，**不证明 ANE residency**。
5. 可选：按 SAM3 配置做一次 palettize（如 encoder w6/gs8），PSNR ≥35 dB。
6. 可选：`xcrun coreai-build compile --preferred-compute neural-engine` + residency/内存检查（归 #8）。
7. 只有以上通过后，才进入完整 BGE-M3 权重导出（#19；下载受累计 3 GB 预算约束）。

### 7.2 tiny 形状建议

- `hidden_size=64`、`heads=4`（head_dim=16）、`intermediate=128`、`layers=1`、`vocab=100`。
- `seq=32` 或 `64`：32 个 fp16 恰好 64B（末维对齐下限），64 更安全；**不要用 8**。
- batch=1（ANE/iOS 契约；静态）。
- 覆盖两个 mask 用例：全有效；尾部 padding（例如 24 有效 + 8 pad），专门验证 4.2 的契约。

### 7.3 数字门槛

| 比较 | 门槛 | 来源 |
|---|---|---|
| 重写 vs HF（torch） | >70 dB | model-authoring skill |
| 编译后 vs torch（fp16） | ≥40 dB | model-authoring skill；working-with-coreai 给 >50 dB、低于 40 调查 |
| 4-bit palettized | ≥35 dB | model-authoring skill |

### 7.4 常用命令（示意，未执行）

```bash
# repo 内（uv 隔离）
cd coreai-models && uv run models/<...>/export.py --help
uv run pytest python/tests/test_model_units/test_models/test_ios_layers/test_xlmr_encoder.py -q

# 编译探针
xcrun coreai-build compile path/to/model.aimodel --preferred-compute neural-engine
```

## 8. 全尺寸资产时的注意点

- **encoder 权重**：24 层 ×（4×1024² attn + 2×1024×4096 FFN）≈ 302M 参数；fp16 ≈ 604 MB（十进制）。加 embedding 250002×1024 ≈ 256M → 512 MB fp16 / 256 MB int8；总计 fp16 ≈ 1.1 GB。iOS 文档建议模型 <2 GB，需为 runtime/系统留余量。
- **embedding 外置**：沿用 iOS LLM 的 `load_embeddings` 模式与 IOSurface `interleave=[8,1,1]`，并默认 int8 per-tensor；否则 250k 表会显著抬高峰值与加载时间。
- **静态长度**：iOS 每条静态 shape 一个函数；固定 8192 对短 query 浪费 O(S²)。可考虑长度 ladder（如 32/64/128/256/512/1024/2048/4096/8192），由 runtime 选择；成本是编译时间与资产体积。最终是 Gate B 决策。
- **mask/position**：无论 ladder 还是固定 8192，padding mask 与 position_ids 的契约必须一致（见 4.2/5.2）。
- **压缩**：只 palettize Conv2d/Linear 权重；不压 embedding、norm、bias（skill 建议）。SAM3 的 per-grouped-channel 配置与 `enable_per_channel_scale=False` 可直接复用。
- **资产 metadata / bundle**：当前 bundle kind 主要覆盖 llm/vlm/diffusion/segmenter；embedding 模型的 kind/metadata 需要 runtime-cli 决定（#22/#23）。

## 9. 风险登记

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| 1 | 8192 双向 attention 内存/编译 | 无法导出或峰值过高 | query chunk（576→更小）、head-major、#6/#13 实测 |
| 2 | padding mask × chunk 布局冲突 | 错误 parity 或导出失败 | #15 契约 + encoder 侧 1–2 行 subclass |
| 3 | position_ids 1-based 偏移 | 静默数值退化 | 作为图输入，用 HF 生成；单测覆盖 |
| 4 | token_type 未验证为 0 | CLS/dense 偏移 | 常量 `(1,1024)` 相加；#10/#11 验证 |
| 5 | HF 直出无法 ANE residency | 性能不达标 | 必须走 BC1S 重写；HF 直出只作参照 |
| 6 | f32 常量/`-inf`/动态 i1 | 分段/回退/编译失败 | 用现有 fp16-safe primitives；mask `-40000`；避免 `torch.where` |
| 7 | 250k embedding 体积 | 加载/内存压力 | 外置 + int8；必要时 palettize 其他层 |
| 8 | 静态长度策略未定 | 短 query 延迟差或编译爆炸 | Gate B 裁决 ladder vs 8192 |
| 9 | 无 encoder CLI/metadata kind | 集成阻塞 | #22/#23 扩展 Swift/CLI |
| 10 | 无 parity harness | 无法定量验收 | #11/#12 建 torch 参考 + PSNR 门槛 |
| 11 | GELU 近似差异 | 累积误差 | 92 dB 预算；必要时对比 erf 实现 |
| 12 | 未实测 | 以上均为静态推断 | #8/#17 用 tiny 实测闭环 |

## 10. 未决问题 / 任务映射

- #13：8192 图设计——chunk 大小、是否 head-major、是否 ladder。
- #15：mask/padding/token_type/layout 契约——int32 mask → fp16 additive `(1,1,1,S)`；position_ids 作为输入；token_type 处理；输入 dtype/名称。
- #16：实现 encoder 导出 primitive——xlmr_encoder.py + bge_m3 export 流程；修复/绕过 4.2。
- #17：tiny config 导出烟测——本文件第 7 节。
- #8：ANE tiny shape/region probe——compile/residency/内存。
- #22/#23：图输入与 CLS dense 运行时、扩展 coreai embed。
- #19：完整 FP16 资产；下载受 3 GB 预算约束。
- 待实测确认：token_type 行是否为 0；重写 fp16 的真实 PSNR；`BidirectionalSDPA` 576-chunk 在 8192 下的编译时间/峰值；mask subclass 修复后的编译行为。

## 附录 A：证据索引

- `coreai-models/python/src/coreai_models/primitives/ios/bidirectional_sdpa.py`（mask 布局、576 chunk、`-40000`）
- `coreai-models/python/src/coreai_models/primitives/ios/sdpa.py`（ANE mask `(1,K,1,Q)`、`BlockedSDPA`）
- `coreai-models/python/src/coreai_models/primitives/ios/{layer_norm,gelu,embedding,quantization,mlp}.py`
- `coreai-models/python/src/coreai_models/models/ios/sam3/text_encoder.py`（BC1S BERT-like encoder 模板）
- `coreai-models/python/src/coreai_models/models/ios/sam3/image_encoder.py`（BC1S ViT 模板）
- `coreai-models/python/src/coreai_models/models/registry.py`（无 encoder 注册）
- `coreai-models/python/src/coreai_models/model_registry.py`（UTILITY_PRESETS：roberta/t5）
- `coreai-models/python/src/coreai_models/export/{ios,pipeline}.py`（causal-LM iOS 契约、静态/动态限制）
- `coreai-models/python/src/coreai_models/models/base.py`（iOS entrypoint、static shape config、HardwareConstraints）
- `coreai-models/python/src/coreai_models/segmentation/{export,pipeline}.py`（SAM3 lite 多 entrypoint / cast / palettize 流程）
- `coreai-models/models/{roberta,clip,t5}/export.py`（近邻 recipe）
- `coreai-models/skills/skills/model-authoring/references/{neural_engine_rules,common_issues}.md`（BC1S、rank≤5、fp16、mask、对齐）
- `coreai-models/python/tests/_runner_infra/testing_utils.py`（`run_compare_coreai`）
- `coreai-models/python/tests/test_model_units/test_primitives/test_ios/conftest.py`（HF SDPA 动态 i1 限制）
- `research-evidence/bge-m3-2026-11-11/hf-config/{config,tokenizer_config}.json`（XLM-R/BGE-M3 配置）

## 附录 B：本次未执行 / 未验证

- 未下载 BGE-M3 权重；未运行 HF forward；未执行 torch.export / TorchConverter / coreai-build / 设备运行。
- 未验证 token_type 行数值、真实 fp16 PSNR、编译后 residency、8192 编译时间/峰值。
- 未验证 `BidirectionalSDPA` 576-chunk 的 subclass 修复在具体 Core AI 版本上的编译行为；这是建议，不是已实现结论。
