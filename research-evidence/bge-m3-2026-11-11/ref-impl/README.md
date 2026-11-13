# BGE-M3 参考实现与 parity harness（任务 #10 / #11 / #12）

本目录是 Core AI FP16 ANE 图的**可执行规格**：逐算子复刻 HF XLM-R encoder（post-LN、exact GELU、
双向全注意力、加性 mask），并提供 HF 对照脚本与固定样例参考向量 harness。

运行环境：`deployment/qwen3-0.6b/venv/bin/python`（torch 2.9.0、transformers 5.12.1）。
所有脚本从仓库根目录运行。**未下载 2.27 GB 主权重，未运行完整 8192。**

## 文件

| 文件 | 用途 |
| --- | --- |
| `bge_m3_ref.py` | 参考 encoder：embeddings、单层、24 层、CLS+L2、sparse/colbert 语义；`--selftest` 验证 position id |
| `parity_tiny.py` | #10 门禁：tiny 配置逐中间量对比 HF（fp32 + fp16），tokenizer fast/slow 契约检查 |
| `parity_full24.py` | #11 门禁：全尺寸 24 层 FP16 随机权重、32/256/512 token、中/英/混合样例，HF 逐层对比 |
| `parity_harness.py` | #12：真实权重下的固定样例集参考向量（dense/sparse/colbert）与比较命令；**需主权重** |
| `results/samples.json` | #12 固定样例集（文本、ids、mask、position_ids、shape），不依赖权重 |
| `results/` | 运行证据 JSON（`parity_tiny.json`、`parity_full24_fp16.json`） |

## 两个必须对齐的阱

1. **position_ids**（源码 + 实测）：`position = cumsum(input_ids != 1) * mask + 1`。
   首个有效 token 是 **2**，padding 是 **1**（position 表 padding 行），**不复用最后有效位置**。
   8192 有效 token 用 2..8193。**不是 arange(0..L-1)**。图必须显式输入或按此公式内算。
   （团队口头公式“从 1 开始/复用最后有效位置”与源码、实测均不符，以 `parity_tiny.json` 的 5 组用例为准。）
2. **token_type_embeddings** 形状 (1,1024)，所有 token 共用第 0 行并相加。数值是有训练的参数，
   主线 checkpoint 未下载前**不得假定为 0**。参考实现始终加载真实行；资产折叠前必须读权重并写 metadata，
   `parity_harness.py generate` 会把该行统计写入参考 JSON 的 `weight_parity_points`。

## 已完成的验证

- `parity_tiny.py`：all_pass。fp32 与 fp16 下 embeddings、每一层 hidden state、attention probs、
  单层内部量（q/k/v、attn dense、post-LN、FFN dense、exact GELU、FFN post-LN）与 HF **逐位相同**
  （max_abs = 0.0）；mask 值 = `finfo(dtype).min`（fp16 = -65504），pad key 概率为 0；
  arange 位置反例可被检出（embedding max_abs ≈ 2.1）；同一内容不同 padding 长度 CLS 完全一致。
- `parity_full24.py --dtype fp16 --seq-lens 32,256,512`：all_pass。24 层全尺寸、4 种样例的
  每层输出与最终 last_hidden_state、CLS、L2 normalize 与 HF **逐位相同**（max_abs = 0.0），
  peak RSS 1.81 GB。随机权重只验证结构与数值路径，不代表真实模型质量。
- tokenizer：fast（`tokenizer.json`，FlagEmbedding 默认路径）与 #2 探针一致。
  注意 transformers 5.12.1 已无纯 Python sentencepiece slow tokenizer：`XLMRobertaTokenizer`
  是 `TokenizersBackend`，用 `sentencepiece.bpe.model` 加载后普通文本全部变 `<unk>`（已记录在证据 JSON）。
  **参考与运行时只使用 fast 路径。**

## 参考输出契约（#3）

- dense：`last_hidden_state[:, 0]` → L2（M3Embedder 默认 normalize=True；模型类默认 False，须显式声明）
- sparse：`relu(sparse_linear(hidden))` 逐 token；同 id 取 **max**；排除 {0,1,2,3}；只留 w>0
- colbert：`colbert_linear(hidden[:, 1:]) * mask[:, 1:]`，逐 token L2；排除 CLS、**包含 EOS**、pad 置零；
  空串 `[<s>,</s>]` 只有 1 个向量

## 真实权重工件（2026-11-11 已生成）

- 模型目录：`downloads/bge-m3/model/`（`pytorch_model.bin` 2,271,145,830 B，
  SHA-256 `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`，
  与 HF LFS oid 一致；来源/批准/账本见 `downloads/bge-m3/download-ledger.json`）。
- 参考向量：`results/bge_m3_reference_fp16.json`（1.72 MB，7 个固定样例，官方 FP16 约定；
  每例含 input_ids/attention_mask/position_ids 和 base64 原始字节的 dense/colbert、sparse dict）。
- 固定样例集（不依赖权重）：`results/samples.json`。

`verify-ref` 结果（`results/verify_ref_result.json`，all_pass）：
`missing_keys=[]`、`unexpected_keys=[]`；全部样例 dense `max_abs=0.0`（与 HF 逐位相同），
colbert 有效 token 行 `max_abs=0.0`，sparse key 集合一致；pad 行两侧均为 0。
`colbert_vectors` 对 pad 行采用“归一化后置零”：官方代码在 FP16 下对零向量归一化会产生 NaN
（eps=1e-12 下溢），但其后立即按 token 数切片丢弃；有效 token 数值与本实现逐位相同。

**真实 token_type 行不是零**：`all_zero=false`, `abs_max=0.1995849609375`,
`std=0.0158931035`（已写入参考 JSON 的 `weight_parity_points`）。把该行折叠为 0 会改变 dense：
`results/token_type_fold_impact.json` 中 4 个样例 dense cosine 0.9959–0.9998、
max_abs 0.0023–0.0094（512 token 最明显）。因此资产/导出必须保留该行（或折叠后明确接受
非 exact parity）；position padding 行 1 实测全零，word padding 行 1 实测非零（abs_max 0.0154），
但 pad 位置不参与任何输出。

主权重 2026-11-11 经用户批准下载。参考向量按官方 FP16（M3Embedder use_fp16=True）生成；
本会话不跑满 8192，最长 512 token。

## 下游契约对齐（team-lead 2026-11-11 最终裁决 A）

bundle sidecar `metadata.json → contract` 为唯一权威，写：`attention_impl=bidi_tiled`、
`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、
`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、
`mask_layout`。`.aimodel` 内嵌 full_8192 仅非权威镜像，parser 不因差异 fail closed，且必须接受
query_tile；不使用 `bundle/implementation.json`。本目录的 parity harness 只依赖参考 JSON 中的
input_ids/attention_mask/position_ids 与输出向量，不读取该 metadata；固定 shape 验收仍以参考
JSON 的原样输入为准。

评估口径（2026-11-11，覆盖速度门禁）：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学
精确的图内 tiling 可接受）> 速度**。延迟只记录，不作为拒绝条件；F/MPSGraph 仅在没有 full-ANE
路径时 fallback。本目录现有参考向量最长 512 token；**full 8192 参考向量暂缓生成**：team-lead
2026-11-11 指示等 C 的 cold load/ANE 任务结束、内存回落后再单独安排（4–6GB 峰值会干扰）。
当前验收使用 512 参考与 vs F 对比；若 Gate C 需要 exact 8192 参考，由 team-lead 另行通知。
