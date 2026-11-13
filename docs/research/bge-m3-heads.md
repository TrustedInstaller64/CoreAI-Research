# BGE-M3 dense / sparse / ColBERT 输出规格

状态：静态权重头部 + FlagEmbedding 源码规格（2026-11-11）。未下载 2.27 GB 主干、未运行模型。
依赖：[bge-m3-architecture.md](bge-m3-architecture.md)（hidden state 与 token 对齐）、[bge-m3-tokenizer.md](bge-m3-tokenizer.md)（token id 语义）。
证据：[research-evidence/bge-m3-2026-11-11/hf-config](../../research-evidence/bge-m3-2026-11-11/hf-config/) 与 [source-snapshots](../../research-evidence/bge-m3-2026-11-11/source-snapshots/)。

## 1. 结论摘要

| 输出 | 来源 | 形状/维度 | 归一化 | 备注 |
| --- | --- | --- | --- | --- |
| dense | `last_hidden_state[:, 0]`（CLS） | 1024 | L2（默认开启） | 不是 pooler/tanh 输出 |
| sparse | `relu(Linear(1024→1)(last_hidden_state))` → 按 token id 取 max | 250002 稀疏向量 / 或每 token 1 个权重 | 无 | 排除 `<s>`/`<pad>`/`</s>`/`<unk>` |
| ColBERT | `Linear(1024→1024)(last_hidden_state[:, 1:])`，mask 后逐 token L2 | (L-1) × 1024 | 逐 token L2（默认开启） | 排除 CLS，**包含 EOS**，排除 padding |

头部权重文件实测（`torch.load` 格式，zip + pickle，纯 Python 解析，未安装/加载 torch 也确认）：

| 文件 | 张量 | shape | dtype | data 字节 |
| --- | --- | --- | --- | --- |
| `colbert_linear.pt` | weight | 1024 × 1024 | **FP16 (HalfStorage)** | 2,097,152 |
| | bias | 1024 | FP16 | 2,048 |
| `sparse_linear.pt` | weight | 1 × 1024 | **FP16 (HalfStorage)** | 2,048 |
| | bias | 1 | FP16 | 2 |

参数量：colbert = 1,048,576 + 1,024 = 1,049,600；sparse = 1,024 + 1 = 1,025；合计 1,050,625。

## 2. dense（句向量）

实现（FlagEmbedding `finetune/embedder/encoder_only/m3/modeling.py` 与 `research/BGE_M3/modeling.py`）：

```python
if sentence_pooling_method == "cls":
    dense = last_hidden_state[:, 0]          # 位置 0，CLS = <s>
if normalize_embeddings:
    dense = F.normalize(dense, dim=-1)       # L2, eps=1e-12
```

- 维度 1024；每条约 2 KB（FP16）。
- 官方 `M3Embedder` 构造默认 `normalize_embeddings=True`，所以公开 API 返回的是已归一化向量；模型类本身默认 `False`，自建时要显式确认。
- sentence-transformers 路径：`modules.json` = Transformer → `1_Pooling`（`pooling_mode_cls_token=true`）→ `2_Normalize`；同样取 CLS 再 L2，**不经过 `pooler.dense`/tanh**。
- 空文本（`[0,2]`）CLS 仍是 `<s>` 位置的 hidden state，可正常输出。

## 3. sparse（lexical weights）

### 3.1 公式

```python
token_weights = torch.relu(sparse_linear(last_hidden_state))   # [B, L, 1]，Linear 带 bias
# 推理默认（return_sparse_embedding=False）返回每 token 权重 [B, L, 1]
# 聚合（_process_token_weights，CPU/NumPy）：
for w, idx in zip(token_weights, input_ids):
    if idx not in {cls=0, eos=2, pad=1, unk=3} and w > 0:
        result[str(idx)] = max(result[str(idx)], w)
```

等价公式：

```text
w_v = max_{t : input_ids[t] = v} relu( W_sparse · h_t + b_sparse )
v ∈ {4..250000}   # 0/1/2/3 强制为 0
```

- `sparse_linear` 为 `nn.Linear(1024, 1)`，weight (1,1024)、bias (1,)，**FP16 存储**；输入是最后一层 `last_hidden_state`（1024 维，全部位置）。
- 同一 token id 出现多次时取 **max**（不是求和；重复词只保留最大权重）。
- 特殊 id 在聚合后强制为 0：`<s>`=0、`<pad>`=1、`</s>`=2、`<unk>`=3。普通词表 id 从 4 开始，不会与这些冲突。
- padding 位置的 hidden state 仍会算出权重（pad id=1），随后被 id 过滤掉；不影响结果。
- `relu` 之前的 bias 参与计算，不能省略 bias。
- 公开输出两种形态：
  1. `lexical_weights`：`{str(token_id): float weight}`，仅保留 w>0 且非 special 的项（FlagEmbedding 默认）；
  2. `return_sparse_embedding=True`：`float[250002]` 稠密向量（scatter_reduce amax，special 置零）。FP16 全向量约 500 KB/条，多数为 0。
- 打分：两个 dict 的公共 key 上 `sum(q_w * p_w)`；无归一化、无 temperature（公开 `compute_score` 中 temperature 默认 1.0）。

### 3.2 token 对齐

- 输入 token 序列包含 `<s>` 与 `</s>`（见 tokenizer 规格）；每 token 一个权重，聚合时按 id 合并。
- 未登录字符 `<unk>`(3) 的权重会被丢弃。
- 对 q256 分块：sparse 权重是逐 token 的，必须按**全局 token 下标**对齐后聚合；不能每块独立输出 dict 再相加，正确语义是全局 max。

## 4. ColBERT（multi-vector）

### 4.1 公式

```python
colbert_vecs = colbert_linear(last_hidden_state[:, 1:])        # 去掉 CLS，保留 t1..EOS
colbert_vecs = colbert_vecs * mask[:, 1:][:, :, None].float()  # 官方顺序：先 mask 置 0
if normalize_embeddings:
    colbert_vecs = F.normalize(colbert_vecs, dim=-1)           # 再逐 token L2
# FP16 图实现必须交换顺序：先 normalize，再乘 mask（见下方数值陷阱）
```

- `colbert_linear` 为 `nn.Linear(1024, 1024)`，weight (1024,1024)、bias (1024,)，FP16 存储。
- **不包含 CLS**（位置 0 被切掉）；**包含 EOS**（`</s>` 位置在 mask 中为 1，且公开 API 的切片保留它）。
- **FP16 归一化顺序（数值陷阱，不是可选优化）**：官方 Python 顺序是先乘 mask 置零、再 `F.normalize`；在 FP16 下 `F.normalize(eps=1e-12)` 的 eps 下溢为 0，零 pad 行会做 0/0 产生 **NaN**（pytorch-ref 实测）。图内实现必须**先逐 token L2 归一化，再把 pad 行置零**；有效 token 与官方逐位相同，pad 行得到确定的 0 而不是 NaN/未定义。dense 的零向量防护见 §6.2（`max(norm, 1e-6)` 或 FP32 累加），两者属于同一类 FP16 eps 问题。
- 公开 API 每条文本返回 `(L-1) × 1024` 数组，`L = sum(attention_mask)` 为该条真实 token 数（含 `<s>`/`</s>`）；即保留位置 1..L-1 = `t1..t_{L-2}` + EOS，无 CLS、无 pad。
- 每条长度 8192 的文档：8191 个向量 × 1024 × 2 B ≈ **16.8 MB**（FP16），是三种输出中最大的；q256/q8192 编排必须把它算进带宽和内存。
- 归一化开关：官方 `M3Embedder` 默认 `normalize_embeddings=True`；未归一化时内积不再等价余弦。

### 4.2 打分（MaxSim）

公开 `M3Embedder.colbert_score`（当前 master）：

```python
token_scores = einsum('in,jn->ij', q_reps, p_reps)   # [Q_tokens, P_tokens]
scores = token_scores.max(-1).values                 # 每个 query token 取 passage 最大相似度
score = scores.sum() / q_reps.size(0)                # 除以 query token 数（= Lq-1，含 EOS）
```

- 无 temperature（公开路径 temperature=1.0）。
- 训练/内部 `compute_colbert_score` 用同样 MaxSim，但会再除以 `self.temperature`；推理模型默认 temperature=1，两者一致。
- 官方非对称用法允许 query/passage 使用不同 max_length（默认各 512，可设 8192），但 token 集合规则相同。

## 5. 组合分数

当前 `M3Embedder.compute_score` 返回 `dense`、`sparse`、`colbert`、`sparse+dense`、`colbert+sparse+dense`：

```text
combined = (w0 * dense + w1 * sparse + w2 * colbert) / (w0 + w1 + w2)
```

- 代码默认权重 `[1.0, 1.0, 1.0]`（并打印日志）；README 示例使用 `[0.4, 0.2, 0.4]`，两者都需显式记录，不能假设固定权重。
- dense 分数是归一化向量内积（余弦）；sparse 是 dict 内积；colbert 是 MaxSim 均值。三者量纲不同，组合权重是业务参数，不属于模型权重。

## 6. 导出/运行时建议

1. **head 文件独立于主干**：`colbert_linear.pt`、`sparse_linear.pt` 是单独 FP16 文件，不在 backbone state dict（`pytorch_model.bin` 的参数量与校验和只覆盖 encoder+pooler）。导出时单独加载并转为 1×1 Conv2d；dense-only 路径不需要加载两个 head。
2. **dense**：只需 `last_hidden_state[:,0]` + L2；可在图内或 CPU 侧做。图内归一化注意 FP16：`F.normalize(eps=1e-12)` 的 eps 在 FP16 下下溢为 0（FP16 最小正 subnormal ≈5.96e-8），理论零向量会产生 NaN/Inf。建议用 `max(norm, 1e-6)` 或 FP32 累加后 cast；metadata 记录 `normalize_embeddings` 开关，CLI 不得对已归一化向量再次归一化。
3. **sparse**：`sparse_linear` 是 1×1024 的逐 token 点积（8192 token ≈8.4M MAC），计算量可忽略。建议图输出每 token 权重 `[1,L,1]`，由 CLI 做 max 聚合（需要 input_ids 在 CPU 侧），或图内 scatter_reduce 输出 `[1,250002]`。前者输出带宽小（L×2 B），后者约 500 KB/条。q256/tile 图必须携带全局 token 偏移，聚合语义是全局 max，不是逐块 max 再合并。
4. **ColBERT**：1024×1024 逐 token GEMM = 1.05M MAC/token（2.10 MFLOP/token）；8192 token ≈8.59G MAC（≈17.2 GFLOP），是 heads 中的主要计算；输出 8191×1024 FP16 ≈16.8 MB/条。建议作为可选 entrypoint/独立资产，dense 默认路径不承担它。输出布局与 coreai-export 对齐：BC1S `(1,1024,1,S-1)`（去位置 0 的 CLS、保留 EOS、pad 先 mask 后归一化）。
5. 三个头都是逐 token 的（dense 取固定位置 0），与 q256 分块兼容，但必须保证 token 下标全局一致；ColBERT 的 CLS 切除与 EOS 保留要在最终拼接时处理，避免 chunk 边界把 EOS 当 CLS。
6. heads 权重已是 FP16；主干是 FP32 checkpoint，需要转换。FP16 推理是官方默认（`use_fp16=True`）。
7. 归一化开关是输出契约的一部分：资产 metadata 必须记录 `normalize_embeddings` 值；CLI 不能对已归一化向量再次归一化（重复归一化数值上幂等，但会掩盖配置错误）。

## 7. 未验证项与风险

1. 本次未读取 head 权重数值，只确认 shape/dtype；head 输出 parity 需在 `pytorch-ref`/`parity` 阶段用真实权重跑。
2. “ColBERT 包含 EOS”来自当前 master 与 research 代码（均 `[:, 1:]` + 保留至 `tokens_num-1`）；若后续实现改用旧版 FlagEmbedding（某些旧示例去掉 EOS），向量条数会差 1，需锁定源码 commit。
3. sparse 的公开 dict 路径与 `return_sparse_embedding` 全向量路径在数值上应一致（同为 amax + special 置零），但 dtype 路径不同（FP16 计算→numpy float32），未实测逐位一致。
4. 组合权重默认值随版本变化（代码 [1,1,1] vs README [0.4,0.2,0.4]），不要把某一组当模型常量。
5. FP16 ColBERT 若按官方顺序（先 mask 后 normalize）并把官方 eps 直接搬进图，零 pad 行会出 NaN；必须按 §4.1 交换顺序。该行为已由 pytorch-ref 实测确认，不是可选项。
6. 空文本/单 token 文本的 ColBERT 输出长度为 1（只有 EOS），MaxSim 的 query token 数为 1；边界行为需 parity 覆盖。

## 8. 证据链接

- 头部张量解析依据：[colbert_linear.pt](../../research-evidence/bge-m3-2026-11-11/hf-config/colbert_linear.pt)、[sparse_linear.pt](../../research-evidence/bge-m3-2026-11-11/hf-config/sparse_linear.pt)（zip/pickle 结构，`HalfStorage`）。
- 池化与头实现：[fe-m3-fin-modeling.py](../../research-evidence/bge-m3-2026-11-11/source-snapshots/fe-m3-fin-modeling.py)（`_dense_embedding`/`_sparse_embedding`/`_colbert_embedding`/`forward`/`compute_*_score`）。
- 公开聚合与打分：[fe-m3.py](../../research-evidence/bge-m3-2026-11-11/source-snapshots/fe-m3.py)（`_process_token_weights`、`_process_colbert_vecs`、`colbert_score`、`compute_score`）。
- sentence-transformers 配置：[1_Pooling/config.json](../../research-evidence/bge-m3-2026-11-11/hf-config/1_Pooling_config.json)、[modules.json](../../research-evidence/bge-m3-2026-11-11/hf-config/modules.json)。
