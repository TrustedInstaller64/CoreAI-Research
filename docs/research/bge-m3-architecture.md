# BGE-M3 XLM-R 结构、权重与内存规格

状态：静态配置规格（2026-11-11）。主体仅使用 HF 小型配置与头部权重；§5 已引入 pytorch-ref 的真实权重验证结果（由该任务下载/运行，不是本静态任务）。
来源模型：`BAAI/bge-m3`，HF commit `5617a9f61b028005a4858fdac845db406aefb181`（lastModified 2024-07-03）。
证据目录：[research-evidence/bge-m3-2026-11-11](../../research-evidence/bge-m3-2026-11-11/)。

## 1. 结论摘要

| 项目 | 值 | 证据等级 |
| --- | --- | --- |
| 主干 | `XLMRobertaModel`（encoder-only，无 decoder/casual mask） | 配置确认 |
| 层数 / hidden / heads / head_dim | 24 / 1024 / 16 / 64 | 配置确认 |
| FFN intermediate | 4096；GELU（exact erf），非 tanh 近似 | 配置 + 源码 |
| LayerNorm | 全部 post-LN，eps=1e-5 | 源码 |
| 词表 / 位置表 | 250002 / 8194；绝对位置嵌入，padding_idx=1 | 配置确认 |
| type_vocab_size | 1（所有 token 共用同一行；真实权重已验证非零：abs_max 0.1996、std 0.01589，不可折叠） | 配置 + 真实权重验证 |
| 最大 token 数 | 8192（含 `<s>` 与 `</s>`） | 配置 + 实测 |
| 参数量 | encoder 566,705,152 + pooler 1,049,600 + heads 1,050,625 = **568,805,377** | 由配置计算 |
| checkpoint | 仅 `pytorch_model.bin` **FP32 2,271,145,830 B**；HF 仓库无 safetensors、无 FP16 ONNX | HF API 实查 |
| FP16 权重 | encoder **1.133 GB**（1.056 GiB）；含 heads 1.136 GB | 计算估计 |
| 8192 全量 attention score | FP16 每层 16×8192²×2 B = **2.000 GiB**（未融合实现）；q256×8192 分块为 **64 MiB** | 计算估计 |

## 2. 证据与文件

- `config.json`、`tokenizer_config.json`、`special_tokens_map.json`、`1_Pooling/config.json`、`modules.json`、`sentence_bert_config.json`、`sentencepiece.bpe.model`、`tokenizer.json` 等小型文件已保存到
  [hf-config/](../../research-evidence/bge-m3-2026-11-11/hf-config/)（共 24,289,983 B，SHA-256 见该目录 `SHA256SUMS`）。
- FlagEmbedding 源码快照（master `897baa67c0ffddbfccf4e6776ff55310d67809d4`，2026-10-27）保存在
  [source-snapshots/](../../research-evidence/bge-m3-2026-11-11/source-snapshots/)。
- HF v4.33.0 的 `modeling_xlm_roberta.py` / `tokenization_xlm_roberta.py` 也已快照；BGE-M3 卡记录为 transformers 4.33.0。

## 3. 精确结构

### 3.1 Embedding（`XLMRobertaEmbeddings`）

| 张量 | shape | 参数 | 说明 |
| --- | --- | --- | --- |
| `embeddings.word_embeddings.weight` | 250002 × 1024 | 256,002,048 | `padding_idx=1`；真实权重中 pad 行非零（abs_max 0.01538），不可清零 |
| `embeddings.position_embeddings.weight` | 8194 × 1024 | 8,390,656 | 绝对位置；`padding_idx=1`，真实权重 row 1 全零（已验证） |
| `embeddings.token_type_embeddings.weight` | 1 × 1024 | 1,024 | 所有 token 都取第 0 行；已验证非零（abs_max 0.1996、std 0.01589） |
| `embeddings.LayerNorm.{weight,bias}` | 1024 | 2,048 | eps=1e-5 |

前向：`LayerNorm(word + position + token_type)`（inference 时 dropout=0）。三路 embedding 相加后只做一次 LayerNorm。

### 3.2 Encoder 单层（24 层完全同构）

每个 `XLMRobertaLayer`：

1. `attention.self.query/key/value`: Linear(1024→1024)，各 1,048,576 + 1,024 bias
2. 16 头重排，head_dim=64；`scaling = 64^-0.5 = 0.125`；bidirectional 全注意力，无 causal mask
3. `attention.output.dense`: Linear(1024→1024) + bias
4. **post-LN**：`LN(dense(attn) + residual)`（`XLMRobertaSelfOutput`）
5. `intermediate.dense`: Linear(1024→4096) + bias；GELU（`ACT2FN["gelu"]`，PyTorch `F.gelu` 精确 erf 版本）
6. `output.dense`: Linear(4096→1024) + bias
7. **post-LN**：`LN(dense(ffn) + residual)`（`XLMRobertaOutput`）

单层参数 12,596,224；24 层 302,309,376。

### 3.3 顶层与池化

- 顶层 `pooler.dense`（1024×1024 + bias，1,049,600 参数）在 checkpoint 中存在，但 sentence-transformers 的 CLS pooling 使用 `last_hidden_state[:,0]`，**导出可跳过 pooler**。
- Dense 输出规格（CLS + L2 normalize）见 [bge-m3-heads.md](bge-m3-heads.md)。

## 4. 位置编码：最易错的 parity 点

源码（v4.33 与 v5 一致）：

```python
mask = input_ids.ne(padding_idx).int()                     # padding_idx = 1
incremental_indices = torch.cumsum(mask, dim=1) * mask
position_ids = incremental_indices.long() + padding_idx
```

实测（transformers 5.12.1 `XLMRobertaEmbeddings.create_position_ids_from_input_ids`）：

| input_ids | position_ids |
| --- | --- |
| `[0, 100, 2]` | `[2, 3, 4]` |
| `[0, 100, 2, 1, 1]` | `[2, 3, 4, 1, 1]` |
| `[0, 5842, 500, 2, 1]` | `[2, 3, 4, 5, 1]` |

要点（与常见误解不同，必须按此实现）：

1. **不是 `arange(0..L-1)`**，也不是简单的 `cumsum(...)-1+1`。首 token 位置 id 是 **2**；第 N 个有效 token 位置 id 是 **N+1**。
2. padding 位置的位置 id 是 **1**（`padding_idx`），即使用 position embedding 的第 1 行（PyTorch 在初始化时把该行置零并屏蔽梯度；按标准 HF 初始化应为零向量，仍建议权重检查）。padding 位置**不会**复用最后一个有效位置。
3. 因此 8192 token 的合法位置区间是 **2..8193**，正好落在 8194 行表内；位置 0 永不使用。这也是 `max_position_embeddings=8194` 而最大 token 数为 8192 的原因。
4. 左 padding 时有效 token 仍从 2 开始（`[1,1,0,100,2] → [1,1,2,3,4]`）；本模型按右 padding 使用。
5. 对固定 shape 的 ANE 图，推荐把 `position_ids` 作为显式输入（CPU 预计算），或在图内实现同一 cumsum 公式；不要使用常量 `arange`。

## 5. token_type_embeddings：已验证非零，不能折叠

- `type_vocab_size=1`，所有 token 的 token_type_id 都是 0，因此 `token_type_embeddings` 等价于**每个 token 相加的同一个 1024 维常量向量**。
- 真实权重验证（pytorch-ref，2026-11-11；HF `pytorch_model.bin`，sha256 `b5e0ce3470…`；见 `bge_m3_reference_fp16.json`）：

  | 指标 | 值 |
  | --- | --- |
  | shape | (1, 1024) |
  | all_zero | **False** |
  | abs_max | 0.1995849609375 |
  | mean | 0.0006509539 |
  | std | 0.0158931036 |

- 折叠为 0 的实测影响（`token_type_fold_impact.json`；dense = CLS + L2 归一化后的向量）：

  | 样本 | seq len | cosine | max_abs |
  | --- | --- | --- | --- |
  | en_short | 4 | 0.9997709 | 0.0022697 |
  | zh_short | 32 | 0.9995134 | 0.0053406 |
  | mixed | 64 | 0.9989454 | 0.0050201 |
  | zh_long | 512 | 0.9959350 | 0.0094299 |

- 结论：**不得折叠为 0**。导出时保留为逐 token 常量 bias（1024 个数，不影响图结构），并在资产 metadata 记录来源与哈希。
- **padding 长度敏感性**：FP16 下不同 padding 长度可能使 dense 的 max_abs 达到 0.046（pytorch-ref 实测提示）。验收/parity 必须固定同一 `input_ids` 与 `attention_mask`，不能拿不同 padding 长度的结果互比。
- 证据：[token_type_fold_impact.json](../../research-evidence/bge-m3-2026-11-11/ref-impl/results/token_type_fold_impact.json)、[bge_m3_reference_fp16.json](../../research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json)。

## 6. 权重清单与 checkpoint 事实

- HF 仓库文件实查（`?blobs=true`）：
  - `pytorch_model.bin` = 2,271,145,830 B（FP32）。
  - **无 `model.safetensors`**；**无 FP16 ONNX**；`onnx/model.onnx` 仅 724,923 B，真实权重在外部数据 `onnx/model.onnx_data` = 2,266,820,608 B。
  - `colbert_linear.pt` = 2,100,674 B（FP16 存储），`sparse_linear.pt` = 3,516 B（FP16 存储）。
- 参数量核算（与文件大小吻合）：

| 部分 | 参数 |
| --- | --- |
| word embeddings | 256,002,048 |
| position embeddings | 8,390,656 |
| token_type + emb LN | 3,072 |
| 24 × layer | 302,309,376 |
| **encoder 小计** | **566,705,152** |
| pooler（可跳过） | 1,049,600 |
| colbert head | 1,049,600 |
| sparse head | 1,025 |
| **合计** | **568,805,377（约 568.8M）** |

- 官方 `M3Embedder` 默认 `use_fp16=True`（FlagEmbedding `inference/embedder/encoder_only/m3.py`），即上游推理通常以 FP16 运行；config 中 `torch_dtype: float32` 只描述 checkpoint 存储。

## 7. 内存估算（B=1，FP16，N=tokens）

### 7.1 权重

| 项 | 字节 | 十进制 | 二进制 |
| --- | --- | --- | --- |
| encoder FP16 | 1,133,410,304 | 1.133 GB | 1.056 GiB |
| + 两个 head FP16 | 1,135,511,554 | 1.136 GB | 1.058 GiB |
| word embedding 单独（FP16） | 512,004,096 | 512.0 MB | 488.3 MiB |
| word embedding 单独（INT8 可选） | 256,002,048 | 256.0 MB | 244.1 MiB |
| position embedding FP16 | 16,781,312 | 16.8 MB | 16.0 MiB |
| 单层 FP16 | 25,192,448 | 25.2 MB | 24.0 MiB |

### 7.2 激活与 attention 工作集

隐藏态 `[1,N,1024]` FP16 每份 = 2,048·N 字节；FFN 中间态 `[1,N,4096]` FP16 = 8,192·N 字节。

| N | hidden 单份 | 全量 score 每层（16×N²×2B） | FFN 中间态 |
| --- | --- | --- | --- |
| 256 | 0.50 MiB | 2.0 MiB | 2.0 MiB |
| 512 | 1.00 MiB | 8.0 MiB | 4.0 MiB |
| 1024 | 2.00 MiB | 32 MiB | 8.0 MiB |
| 2048 | 4.00 MiB | 128 MiB | 16.0 MiB |
| 4096 | 8.00 MiB | 512 MiB | 32.0 MiB |
| 8192 | 16.0 MiB | **2.000 GiB** | 64.0 MiB |

关键结论：

1. 8192 全量双向 attention 若按非融合方式物化 score（16×8192×8192 FP16），单层就是 2.000 GiB；softmax 再写一份就是 4.000 GiB 瞬时。即使逐层复用，也远超本项目 16 GiB 机器的可用余量，不能作为单个 ANE tensor 或单层中间结果。
2. 若使用 SDPA/FlashAttention 类流式 softmax 或按 query 分块：q256 × 8192 keys 的 score 块为 16×256×8192×2 B = **67,108,864 B（64 MiB）**；q128 为 32 MiB，q512 为 128 MiB。这是 q256 设计的内存依据。
3. 24 层若不复用激活（每层 4 份 hidden + FFN 中间态），N=8192 时约 3 GiB；导出时应让层间 buffer 复用或逐层运行。
4. 以上均为 tensor 尺寸计算，不是 ANE 实际分配量；ANE 编译器/驱动的真实占用需要 task #6/#8 的实测。

### 7.3 其他导出成本

- 全量 attention 权重（Q/K/V/O）每层 4×1024×1024 FP16 = 8 MiB；24 层共 192 MiB。
- FFN 权重每层 2×1024×4096 FP16 = 16 MiB；24 层共 384 MiB。
- embedding 表占 FP16 权重的 45%（512 MB / 1.135 GB）。若为省内存用 INT8 embedding，需要单独评估检索精度；当前基线只确认 INT8 embedding 在 Qwen3 项目可用，BGE-M3 未验证。

## 8. 建议的导出/运行时输入契约

- 输入：`input_ids: int32[1, L]`、`attention_mask: int32[1, L]`；`position_ids: int32[1, L]`（推荐显式输入或由 mask 精确推导）。
- `token_type_ids` 不需要作为运行时输入；使用已验证的非零常量行 0（§5），不得折叠为 0。
- 输出：`last_hidden_state: FP16[1, L, 1024]`。dense/sparse/colbert 的读取方式见 [bge-m3-heads.md](bge-m3-heads.md)。
- 导出侧（coreai-export）建议实际布局为 BC1S `(1, 1024, 1, S)`（含 pad 位，由下游 mask；CLS 恒在位置 0），与上述 ND 语义等价；heads 默认不随主干图导出，按需单独加载。
- attention mask：加性 mask，mask=0 位置填 `torch.finfo(dtype).min`；FP16 下为 **-65504**，不是 -inf。导出图必须使用同一数值，否则 softmax 前 logits 的数值行为不同。
- 推理期 dropout 全关；不使用 pooler；无 causal mask；无 relative position bias。
- 长度：8192 为**含 special token 的总长**，实际内容最多 8190 tokens（`<s>` + 8190 + `</s>`）。tokenizer 见 [bge-m3-tokenizer.md](bge-m3-tokenizer.md)。
- 数值：FP16 目标下建议 parity 以 HF/FlagEmbedding 的 `use_fp16=True` 为参考；`gelu` 为精确 erf 版本，不要替换成 tanh 近似。

## 9. 未验证项与风险

1. ~~`token_type_embeddings` 第 0 行数值未验证~~：已由 pytorch-ref 真实权重验证为非零（§5），风险关闭。
2. ~~`position_embeddings` 第 1 行需确认~~：真实权重验证为全零（`bge_m3_reference_fp16.json`），风险关闭；注意 `word_embeddings` pad 行非零（0.01538）。
3. FP16 下不同 padding 长度可能使 dense max_abs 达 0.046；parity 必须固定同一 `input_ids`/`attention_mask`（§5）。
4. ANE 上 LayerNorm eps=1e-5、FP16 softmax、GELU erf 的数值误差未测；需 parity 阶段的余弦/最大绝对差阈值。
5. transformers 4.33（模型卡）与 5.12（本机 venv）在 attention 实现路径（SDPA vs 手写）上可能不同，语义一致但浮点结果可能有微小差异；parity 时应固定版本并记录。
6. 官方线上推理默认 FP16；FP32 全精度参考只用于调试。

## 10. 复现命令与证据

```bash
# 配置与小型权重（已保存）
curl -sL https://huggingface.co/api/models/BAAI/bge-m3?blobs=true
# 位置 id 实测（venv 内）
python -c "from transformers.models.xlm_roberta.modeling_xlm_roberta import XLMRobertaEmbeddings as E; import torch; print(E.create_position_ids_from_input_ids(torch.tensor([[0,100,2,1,1]]),1))"
```

证据文件：

- [config.json](../../research-evidence/bge-m3-2026-11-11/hf-config/config.json)
- [SHA256SUMS](../../research-evidence/bge-m3-2026-11-11/hf-config/SHA256SUMS)
- [hf433-xlmr-modeling.py](../../research-evidence/bge-m3-2026-11-11/source-snapshots/hf433-xlmr-modeling.py)（position ids、post-LN、SelfOutput/Output）
- [fe-m3.py](../../research-evidence/bge-m3-2026-11-11/source-snapshots/fe-m3.py)（上游 FP16 默认、池化调用）
- 导出侧交叉研究：[coreai-xlmr-export.md](coreai-xlmr-export.md)（coreai registry 缺口、BC1S 重写方案）
- 真实权重验证：[token_type_fold_impact.json](../../research-evidence/bge-m3-2026-11-11/ref-impl/results/token_type_fold_impact.json)、[bge_m3_reference_fp16.json](../../research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json)
