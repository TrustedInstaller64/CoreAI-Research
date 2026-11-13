# BGE-M3 执行契约：完整 8192 上下文与 q256

- 日期：2026-11-11
- 作者：attention-design（团队 bge-m3-ane）
- 关联任务：#7 q256 语义、#13 full 8192 设计、#14 q256 query-chunk 设计
- 状态：F v1.1 已完成；Q 设计已完成，等待 #8 的 tiny ANE 证据
- 备注：用户已澄清目标是“最大限度利用 ANE + 模型完整性能”，q256 不再作为唯一硬验收；F 与 Q 都由 ANE 证据和 parity 决定。

## 1. q256 的无损定义

BGE-M3 是双向 encoder，没有 causal KV cache。q256 只取“图内 attention query tile”这一无损语义：

- 一次推理调用覆盖完整（pad 到静态 S 的）序列；
- 每层把 query 维切成 `Q_t=256` 的 tile（8192/256=32，无 ragged）；
- 每 tile 使用该层全序列 K/V（8192 keys）；
- K/V 每层只投影一次；tile 输出沿 query 维拼接；tile 间无 softmax 状态、无跨调用 KV cache；
- 数学上与 full attention 等价，仅有 fp16 重结合差异。

四个参数必须分开，禁止再用一个 `query_chunk_size` 混指：

| 参数 | 值 | 含义 |
|---|---:|---|
| `graph_query_tile` Q_t | 256 | 图内 query tile 行数 |
| `runtime_query_len` Q_r | 8192（或静态桶） | 单次调用 query 数 |
| `sdpa_query_chunk` Q_c | 576（BidirectionalSDPA 默认） | 实现细节，必须 Q_t ≤ Q_c |
| `key_block` B_k | 512/1024/2048 | 仅 full 方案使用 |

被排除的解释：

- **运行时 q256 多次调用**（Qwen3 KV-cache prefill 语义）：encoder 无 causal KV cache；若外置层间 K/V，24×(1+32)=792 次调度、约 25.8 GB K/V 读，精确但不可作主契约。
- **256-token 独立窗口**：丢失跨窗口双向上下文，只能标 `windowed_approx`，不能通过 full-context 验收。
- **静态输入长度桶 256**：对 ≤256 输入精确，但不是完整上下文。
- **检索侧文档/查询分块**：应用策略，与模型执行契约无关。
- **BidirectionalSDPA 的 576 内部 chunk**：实现参数，不是 q256；q>576 且传 key-only mask 时会在第二个 chunk RuntimeError（#6 已观测）。

## 2. Contract F（full 8192，ANE 优先基线）

精确、单次调用，但不满足字面 q256 tile；metadata 必须标 `full_query`。

- 结构：embeddings（word + position + token_type 求和）→ **embeddings LayerNorm**（eps=1e-5）→ 24 × post-LN（`LN(attn + residual)`、`LN(ffn + residual)`）→ **无 final LayerNorm**；CLS 取 `last_hidden_state` 位置 0。详见 `bge-m3-architecture.md` §3 与 `gate-a-feasibility.md` §2.5。

### 输入

- `input_ids` int32 `(1,8192)`，右 pad=1；
- `position_ids` int32 `(1,8192)`，按 HF 公式 `(cumsum(ids != 1) + past) * mask + 1`；pad=1 时首 token=2、pad 位置=1、8192 有效 token 最大 id=8193（位置表 8194）；
- `attention_mask` int32 `(1,8192)`，1/0。

### 图内 mask

- 转 f16 additive `(1,8192,1,1)`（dim1=ctx），只用 0/-40000；禁用 `-inf`/`finfo.min`；
- **布局不可混用**：F/BlockedSDPA 用 `(1,S,1,1)`，沿 dim1（ctx）切 key block；Q/BidirectionalSDPA 才用 `(1,1,1,S)`。把 `(1,1,1,S)` 传给 BlockedSDPA 会从第二个 key block 起切出空张量。
- BlockedSDPA 的 `cat([mblock]*1, dim=2)` 在 BGE-M3 MHA（kv_group_size=1）下保持 dim2=1，因此 key-only `(1,ctx,1,1)` 对 q=8192 合法；GQA 才需要 `(1,ctx,1,q)`，不可外推。

### attention 与峰值

- 每层 `BlockedSDPA(head_dim=64, block_size=B_k)`，full query 8192，key 分块，online softmax；
- q/k/v `(1,1024,1,8192)`；每 head q `(1,1,8192,64)`；每 block s/p `(1,1,8192,B_k)`；
- attention 峰值（B_k=1024）：s 16 MiB + p 16 MiB + q/o 2 MiB + K/V block 128 KiB ≈ **34 MiB**；512≈17 MiB；2048≈66 MiB；
- FFN：fc1 输出 `(1,4096,1,8192)` fp16 = **64 MiB**；
- `GELUReauthored` 是 5–6 个 elementwise，未融合时 liveness 可达 3–4×64 MiB + hidden → **单层 live peak 约 220–340 MiB**；
- 验收：单张量 ≤100 MiB（FFN 64 MiB 例外记录）；单层 live peak 目标 ≤350 MiB；>400 MiB 需对照 exact `aten.gelu`、最小函数式 GELU 或验证编译器融合。

### 图粒度

- whole-model（约 31k–43k ATen 估算）编译风险最高；
- per-layer 24 entrypoints（每层约 1.3–1.6k ops，边界 I/O 806 MB/inference）为安全基线；
- 6×4 层组（约 5–6k ops/图，I/O 201 MB）为折中；
- per-layer 不承诺降低常驻内存；权重常驻问题归 #19/#22。

### metadata 与统计

- `execution_contract: full_query`、`runtime_query_len: 8192`、`attention_key_block_size`、`graph_granularity`；
- 不复用 `query_chunk_size`；
- 节点数分三段记录：torch.export 原始 / decomp 后 / cast 后；按算子族单列 view/permute/slice/split/cat/expand、bmm/matmul、cast、elementwise、softmax；
- `AIModelAsset.summary(include_statistics=True)` 首次调用打印完整 schema；rank≤4 为硬约束。

## 3. Contract Q（q256 + full K/V）

精确、单次调用、字面 q256；等待 #8 数据决定 Q-B/Q-HM。

- 每层先算 K/V `(1,1024,1,8192)` 各 16 MiB，之后 32 个 q tile，每个 q `(1,1024,1,256)`；
- 每 tile 使用全 8192 keys，单次 softmax（不是 online）；tile 间无状态；
- mask：key-only f16 `(1,1,1,8192)`（16 KiB），所有 tile/head 复用；加到 `(1,1,256,8192)` 上广播。

### Q-B（最小改动 fallback）

- 直接按 tile 调 `BidirectionalSDPA`；q_t=256≤576 走 `_standard_forward`，不触发 576 chunk；key-only mask permute 后广播合法；
- 峰值：full_scores `(1,8192,16,256)`=64 MiB，softmax 再 64 MiB，加 K/V 约 128–160 MiB；
- 每层 1024 matmul、约 2k ops；
- 风险：64 MiB tile 可能溢出片上缓存；32 tile 各读一次全层 K/V，最坏 1 GiB/层、24 GiB/inference。

### Q-HM（head-major，推荐候选）

- 外层 16 head、内层 32 tile；每 head K/V 各 1 MiB 驻留复用；
- 每 head-tile s `(1,1,256,8192)`=4 MiB，softmax 4 MiB，峰值约 **10 MiB**；
- 无 head cat，需 encoder 侧约 25–30 行新小模块，独立 parity/rank≤4 测试；每层 1024 matmul、512 个 8192 宽 softmax、约 3.6k ops；
- 风险：每 head 2 MiB 驻留是假设；若不驻留，退化到 24 GiB K/V 重读。

## 4. 复杂度

- 每层 QK+PV 约 274.9 GFLOP，24 层约 6.6 TFLOP；F/Q 相同，分块不减少 FLOPs。
- 每层 score 元素固定 1.074G（2.15 GB fp16）；分块只降低峰值，除非片上融合。

| 维度 | F | Q-B | Q-HM |
|---|---|---|---|
| 字面 q256 | 否 | 是 | 是 |
| attention 峰值 | 34 MiB | 64–160 MiB | ~10 MiB |
| K/V 流量/层 | 32 MiB（读一次） | 32 MiB–1 GiB | 32 MiB–1 GiB（驻留假设） |
| score 流量/层 | spill 时 ≤2.15 GiB | spill 时 ~4 GiB | 大概率片上 |
| matmul/层 | 256 | 1024 | 1024 |
| ops/层 | ~1.3k | ~2k | ~3.6k |
| ANE 先例 | ctx65k/q8 测试；q8192 未测 | SAM3 q576/ctx5184 | 无 |
| 主风险 | q8192 行维、整图规模 | 64 MiB 驻留、K/V 重读 | 新代码、softmax 碎片化 |

## 5. Gate A 选项

- **A1 = F**：full 8192 + BlockedSDPA key block；需用户豁免“字面 q256”；当前 ANE 优先基线。
- **A2 = Q-HM**：字面 q256 tile，head-major，~10 MiB；待 #8 编译/rank/驻留证据。
- **A3 = Q-B**：最小改动 fallback，64–160 MiB tile；待 #8。
- **A4 = S2（每层 K/V + runtime 循环）**：仅整图无法编译且 q≥512 时考虑；792 次调度、25.8 GB K/V 读。
- **A5 = windowed**：仅产品降级，Gate C 拒绝。
- **D0 = 全量 8192 scores**：拒绝（单层 2.15 GB fp16）。

用户已明确目标是“最大限度利用 ANE + 完整模型性能”，所以 F 与 Q 由 #8 的 ANE/内存/质量证据决定，不默认字面 q256 优先。

## 6. 验收

- **Mask 布局硬约束**：F/BlockedSDPA 的内部 additive mask 必须是 `(1,S,1,1)`（dim1=ctx=8192）；`(1,1,1,S)` 只属于 Q/Bidi query-tile 草稿。把 `(1,1,1,S)` 传给 BlockedSDPA 会从第二个 key block 起切出空张量；边界输入仍是 int32 `(1,S)`。
- 语义 vs HF fp32：PSNR≥50 dB、CLS cosine≥0.9999；
- F vs Q tile 不变性：PSNR≥60 dB、cosine≥0.99999；
- padding 不变性：pad id 随机化 max|Δ|≤1e-6；
- position 测试：`[0,100,2,1,1]` → `[2,3,4,1,1]`；
- mask 负例；
- 单张量 ≤100 MiB（FFN 64 MiB 例外记录）；单层 live peak 目标 ≤350 MiB；>400 MiB 需 GELU 融合证据；
- rank≤4；全 fp16，无 f32 常量；
- metadata 禁止复用 `query_chunk_size`。

## 7. 待办与证据

- #8：F q=8192 行维、Q-B 64 MiB spill、Q-HM rank/编译、GELU liveness、LayerNorm eps subnormal、key-only mask broadcast、summary/节点计数。
- #14：依赖 #8；Q-B/Q-HM 最终选择。
- #15：mask 边界 int32 `(1,S)` vs f16；fp16 CLS eps；D1/F 与 Q 的 metadata。
- #19/#22：per-layer 24 entrypoints 的权重常驻未知。
- #10/#11：用真实权重确认 token_type 行是否为 0。

## 8. 未验证

- 所有峰值、op 数、ANE residency 均为静态推导或源级估算，未在本机执行完整 BGE-M3、未触发 ANE 特化、未运行 8192 推理。
- `BlockedSDPA` 现有测试全是 q_len=8；q=8192 未测。
- LayerNorm eps=1e-5 在 fp16 subnormal 区的 FTZ 行为未知。
- `GELUReauthored` 未融合时的真实 liveness 未知。
