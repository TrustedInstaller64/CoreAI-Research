# Task #6：BGE-M3 8192 双向 attention 内存与 ANE 候选

日期：2026-11-11 · 负责人：ane-compiler · 范围：静态分析 + tiny 探针，不加载完整模型，不触发完整 ANE 特化。

证据分级约定：

- **[观测]**：本机实际运行或仓库源码/文件直接可核对。
- **[推导]**：由已确认的 config/源码和算术得出，未在设备上测量 shape。
- **[假设]**：待 #8/#13/#17 或 perf 任务验证。

## 1. 已确认的模型事实

来源：`research-evidence/bge-m3-2026-11-11/hf-config/config.json`（本地文件）与 BAAI/bge-m3 公开 config。

| 项 | 值 |
| --- | --- |
| 架构 | XLMRobertaModel（encoder-only，双向，无 causal mask） |
| hidden / heads / head_dim | 1024 / 16 / 64 |
| layers / MLP | 24 / 4096 |
| 位置编码 | 学习式绝对位置，`max_position_embeddings=8194`，无 RoPE |
| vocab / pad | 250002 / pad_token_id=1 |
| 归一化 / 激活 | LayerNorm eps=1e-5（fp32 参数，导出需 fp16 化）/ GELU（erf） |
| 最大输入 | sentence_bert_config：8192 |
| pooling | CLS 向量（position 0），随后 L2 normalize |
| dropout | 0.1，eval 不生效 |
| type_vocab | 1（token_type_ids 全 0，可省） |

## 2. 内存表（fp16，S=8192，16 heads）

**[推导]** 用 config 精确算术得到（脚本为一次性算术，未保存）。

### 权重

| 项 | 大小 |
| --- | --- |
| embedding（250002×1024，fp16） | 512.0 MB |
| position（8194×1024，fp16） | 16.8 MB |
| 每层（QKVO 4×1024² + MLP 2×1024×4096 + 4×1024 LN） | 25.17 MB |
| 24 层 | 604.2 MB |
| **FP16 总重** | **1133 MB** |
| embedding INT8 时总重 | 877 MB |

### 每层激活（S=8192）

| 项 | 大小 |
| --- | --- |
| hidden | 16.8 MB |
| Q / K / V 各 | 16.8 MB |
| MLP up/gate 各 | 67.1 MB |
| K+V（若外置缓存一层） | 33.6 MB |
| K+V（24 层全部外置） | 805 MB |

### attention 分数（(heads, query, key)，fp16）

| query 分块 | 分数张量 |
| ---: | ---: |
| 8192（full） | **2147.5 MB** |
| 2048 | 536.9 MB |
| 576（Apple SAM3 默认 chunk） | 151.0 MB |
| 512 | 134.2 MB |
| **256** | **67.1 MB** |
| 128 | 33.6 MB |
| 64 | 16.8 MB |

full-query 8192 + 按 key 分块时，单 head 的分数块：block=1024 → 16.8 MB；block=2048 → 33.6 MB；block=512 → 8.4 MB。

### mask（fp16）

| 形态 | 大小 | 适用性 |
| --- | ---: | --- |
| 全量逐 query `(1,1,8192,8192)` | 134.2 MB | 不必要 |
| 逐 query 分块 `(1,1,256,8192)` | 4.2 MB | q 分块时可用 |
| **key-only padding mask `(1,1,1,8192)`** | **16 KiB** | 单序列/批内 key padding 足够（CLS pooling 只需 query 行有效） |

BGE-M3 的 mask 语义只有 padding（无 causal、无 token-type），因此 **key-only mask 是正确且最省的契约**。但当前 `BidirectionalSDPA` 的 query 分块代码会沿 query 维切 mask：`attention_mask[:, :, start:end, :]`（`coreai_models/primitives/ios/bidirectional_sdpa.py:63`）。**[观测]** tiny 复现：

- `BidirectionalSDPA(head_dim=8, query_chunk_size=4)`，q=8、key=16、key-only mask `(1,1,1,16)` → 第二个 chunk 抛
  `RuntimeError: The size of tensor a (4) must match the size of tensor b (0) at non-singleton dimension 3`。
- 同 shape 的逐 query mask `(1,1,8,16)` 分块正常，数值与不分块一致（max err 0）。
- `BlockedSDPA`（MHA，key-only `(1,16,1,1)`）正常，与 full SDPA 的 fp32 误差 1.6e-4。

结论：q 分块必须把 key-only mask 在图内 expand 成 `(1,1,q_chunk,K)`（或改 primitive 支持 broadcast）；这是 #15 mask 契约的具体缺口。

### 总分数体量不变量

**[推导]** 不论怎么分块，一层要计算的 score 元素数都是 `16×8192×8192 ≈ 1.07G`，fp16 合计 2.15 GB/层，24 层约 **51.5 GB**。分块只降低峰值驻留，不降低总计算/总离芯片流量。只有让每个 score/p 块在被算出后立即用于 p@v 并留在片上，才能避免 2.15 GB/层 的 DRAM 往返；这正是 online-softmax 分块的价值，也是 BlockedSDPA 注释里“plain flash denominator overflows fp16 past ~15k keys”所对应的长上下文路径。

## 3. 仓库内可复用的 ANE attention 实现

### BidirectionalSDPA（首选语义参考）

`coreai_models/primitives/ios/bidirectional_sdpa.py`

- 逐 head `split`，`q @ k` 后把 16 个 head 的分数 `cat` 成 `(1, key, 16, query)`，softmax 在 dim=1（key/channel），再逐 head 与 V 相乘，最后 `cat` 回 `(1, 16*64, 1, query)`。
- mask 采用 GPU 布局 `(B, H, query, key)`，内部 permute 成 `(B, key, 1, query)`；`-40000.0`。
- query > `query_chunk_size`（默认 576）时按 query 切块，块间完全独立。
- **生产先例 [观测源码]**：SAM3 iOS 图像编码器 `models/ios/sam3/image_encoder.py` 使用完全相同几何——hidden 1024、16 heads、head_dim 64，4 个 global attention 层，global token 数 72×72=5184，默认 chunk 576（9 块）。其单块分数张量约 95.5 MB。说明 Apple 自身在 iOS 目标上接受“每块数十 MB 分数 + 全 key”的图。**未在本机测量其 ANE 驻留**。

### BlockedSDPA（长上下文/低峰值候选）

`coreai_models/primitives/ios/sdpa.py:156-256`

- 沿 key 轴按 `block_size` 走 online softmax：`m_new=max(m, s.max)`、`p=exp(s-m_new)*inv_block`、`den=den*corr+sum(p)`、`o=(o*prev+pv)/den`。
- 每 KV head 把该组 query 头堆到行轴，K/V 块只流过一次；MHA 时 group=1，等价于逐 head。
- `inv_block = 1/sqrt(block_size)`，把指数权重缩小，防止 fp16 分母随 key 数增长溢出；注释给出阈值约 15k keys。
- `_MAX_TRANSPOSE_DIM = 65536`；ctx > 65536 才改走 `(v @ pᵀ)ᵀ`。8192 不触发。
- 注释明确：block 循环在导出时展开，op 数随 ctx 增长（`models/ios/gemma4_text.py:699`）；iOS 端按 (context bucket, query length) 各自生成静态 program。
- **[观测源码]** 测试 `test_ios_layers/test_flash_attention.py` 断言所有 compute tensor rank ≤4，并在 ctx=65536、fp16 下给出 9.2e-4 最大误差；测试是数值/rank 证据，不是 ANE 驻留证据。

### ANE 硬约束（`coreai-models/skills/.../neural_engine_rules.md`）

- rank ≤5；测试按 rank ≤4 执行；fp16/int8/int16；fp32 op/常量回退 GPU/CPU。
- 无融合 SDPA；逐 head 显式计算。
- mask 为 `(1, key, 1, query)`，`-40000` 不是 `-inf`。
- softmax 放在 channel 维优于空间维；本实现 softmax 在 key/channel，query 宽度可被编译器切分。
- 最后维（宽度）对齐 64B；q=256→512B、512→1KB、576→1152B、8192→16KB，均对齐。
- 转置宽度上限 65536；过大/无谓 reshape 会触发拷贝，且有“instruction-reorder window”限制（BlockedSDPA 源码注释称 unflatten/reshape 会溢出，改用 tensor_split）。

## 4. q256 在 encoder 中的可能语义

BGE-M3 是双向 encoder，**没有 causal KV cache**；“q256 增量 prefill”不能照搬 Qwen3 的 q256 契约（`deployment/qwen3-0.6b/coreai_build.py:774` 的 `query_chunk_size` 配合因果 KV cache 多次调用）。可能的语义只有：

### S1. 图内 query tile（精确，推荐）

整图输入仍是完整 8192（ids 或 hidden），attention 内部把 query 分 32 个 256 块；每块的 K/V 来自同一层全序列投影，块间独立，数学上精确。q256 是**实现 tile**，不是运行时调用契约。权重与 K/V 只需算一次。

### S2. 运行时按 q256 多次调用 + 层间外置 K/V（精确但昂贵）

把每层拆成“KV 投影图”+“attention 图”，主机在层内保存 K/V，32 次调用共用。代价 **[推导]**：

| q 块 | chunk 数/层 | K+V 读取/层 | 24 层 K+V 读取 | 调用数 |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 32 | 1074 MB | **25.8 GB** | 792 |
| 512 | 16 | 537 MB | 12.9 GB | 408 |
| 576 | 15 | 503 MB | 12.1 GB | 384 |
| 1024 | 8 | 268 MB | 6.4 GB | 216 |

再加上每层 hidden 输入输出 33.6 MB（24 层 806 MB）。层内 K/V 依赖该层全序列 hidden，无法像因果 prefill 那样边算边推进层；所以 792 次调度/25.8 GB 是这条路线的固有成本。**不推荐作为主契约**，只有在图规模被迫拆分时才考虑，且应选大 q（≥512）。

### S3. 256-token 独立窗口（近似，需明确降级）

把 8192 文档切成 32 个独立 256 序列分别编码再池化。这**改变语义**（失去跨窗口双向上下文），只能作为超长 fallback，不能称为等价执行契约。q256 若被外部验收理解为这种形式，必须明确标注近似。

**结论给 #7/#14**：BGE-M3 的 q256 唯一无损语义是 S1（图内 tile）。运行时契约应是“每次调用覆盖完整序列（或按静态长度桶）”，而不是 q256×32 次调用。

## 5. 候选 attention 设计与风险

### D0. 完整 8192×8192 分数、无分块（拒绝）

- 单层分数 2.15 GB；softmax 后再 2.15 GB（可能复用）；与 1.13 GB 权重、其他激活叠加，超过 16 GiB M1 的安全余量，也与项目此前的内存压力/冻结风险冲突。
- 即使能编译，2.15 GB/层的写读往返至少 51.5 GB/推理；不可作为 ANE 主路径。仅建议 pytorch-ref 在 CPU/GPU 上做正确性参考。

### D1. 全 query（8192）+ key 分块 + online softmax（首选候选）

- 结构：`BlockedSDPA(head_dim=64, block_size=512/1024/2048)`，MHA group=1，key-only mask `(1,ctx,1,1)` 可直接广播（已验证）。
- 单 head 单块峰值：block=512 → p 8.4 MB；1024 → 16.8 MB；2048 → 33.6 MB。另加 o 1 MB、m/den 各 16 KiB、Q 1 MB；远低于 D0，也低于 SAM3 先例的 95 MB。
- 每层 op 规模：16 heads × (ctx/block) 个块；block=1024 时 128 个 head-block 步，每步 2 个 matmul + 约 6–8 个逐元素/规约。比 q256 逐块方案（约 1024 个 matmul/层）少 4 倍的 matmul 数，单算子更大，通常更利于 ANE。
- 风险：整 query 8192 作为“行”维度，BlockedSDPA 现有测试只覆盖 q_len=8；需要 #8 验证 q=1024/8192 的导出 rank、转置宽度和 compiler 行为。fp16 分母：8192 keys 均匀 worst case 8192（为 fp16 max 的 12.5%），即使不 fold `inv_block` 也不会溢出，fold 后约 90.5，余量更大。
- 混合建议：若 8192 行导致编译/调度问题，退到 q=1024–2048 × block=1024，峰值 p=2.1–4.2 MB，但每层块步数升到 512–1024。

### D2. q256（或 576）+ 全 key 物化分数（次选）

- `BidirectionalSDPA`，图内 32 个 q256 tile（或 15 个 q576 tile）。单 tile 分数 67.1 MB（q256）/151 MB（q576）；K/V 每层 33.6 MB。
- 优点：单次 softmax、逻辑简单，最接近 Apple 的 SAM3 生产形态；q=256 的峰值比 SAM3 的 95 MB 还低。
- 缺点：每层 32×16=512 个 qk + 512 个 pv matmul，op 数更多且更碎；分数块 67 MB 大概率溢出片上缓存，回到 2.15 GB/层 的往返；若整图 24 层都展开 32 tile，图规模约 24×32×（30+ 算子）≈ 2 万+ 算子，编译/重排风险高。
- mask 缺口：必须先把 key-only mask expand 成逐 tile 的 `(1,1,q_chunk,K)`，或修 `BidirectionalSDPA` 的分块切片逻辑。

### D3. 图边界：整模型一张图 vs 每层一张图

- 整模型一张图：无层间 I/O（省 806 MB/推理），但 attention 展开后算子数巨大，且 ANE 特化把整个 24 层作为一个编译单元，失败代价高（与项目此前“首次特化可能很重”的经验一致）。
- 每层一张图（24 次调用）：单图层约 1.5–2.5k 算子，I/O hidden 16.8 MB×2/层（共 806 MB/推理），24 次调度；把编译爆炸半径限制在一层，也便于复用 Strata/block 式调度经验。建议在 #13/#17 先用 tiny config 对比两种图的导出/特化耗时，再决定。
- 备选：首尾 embedding/池化 head 独立函数，中间 transformer 层按层资产（24 个 function 或 24 个资产）。

## 6. ANE region formation 风险清单

按严重度排序（均需 #8 或 #17 的 tiny 编译/运行证据）：

1. **图规模/编译单元**：24 层 × q tile 或 key block 展开后算子数上万；BlockedSDPA 注释与 Gemma4 导出均把“按 context/query 各自生成静态 program”作为既定做法。优先每层图或整模型但更小的 tile。**[假设]** 整图 24 层一次特化可能耗时/耗内存过高。
2. **大分数张量**：67 MB（q256）可能超出片上缓存；16.8 MB（block=1024）仍可能溢出。选择 block ≤1024 以争取片上驻留；实际驻留无法由静态分析证明。
3. **softmax/规约宽度**：BidirectionalSDPA 的 softmax 在 key=8192 的 channel 维，是推荐方向（空间维可切），但 8192 长规约是否被编译器拆成多 kernel 未验证；BlockedSDPA 每块只规约 512–2048，更稳。
4. **rank 与 dtype**：两 primitive 的 compute tensor 均 rank ≤4；必须保持 fp16 常量/缓冲（scale、-40000、GELU 系数），任何 Python float 或 `exp` 上采成 f32 都会导致 region 回退。GELU 需用仓库 `gelu_ane`（sigmoid 近似，PSNR ~92 dB）或验证 exact GELU 的 fp16 lowering。
5. **转置/布局**：8192 < 65536 上限；但未对齐的 reshape/unflatten 会触发拷贝或 instruction-reorder 溢出，优先 `split`/`tensor_split`/切片（BlockedSDPA 已按此写）。
6. **mask 布局不一致**：`BidirectionalSDPA` 要 GPU 布局 `(B,H,Q,K)`；`BlockedSDPA` 要 `(1,ctx,1,q)`。两者不能混用；key-only mask 在分块路径当前会失败。
7. **静态形状桶**：iOS/Core AI 的惯例是每个 (context, query) 一个 program；若支持 256/512/…/8192 多桶，特化次数线性增长。建议先做单一 8192 桶 + 运行时 padding，再评估短文本桶的收益。

## 7. 数值与验收建议（供 #7）

- **正确性**：q256 tile / blocked 输出 vs PyTorch 全 attention（fp32 参考、fp16 执行）：逐元素 max abs；CLS 向量 cosine ≥ 0.9999、PSNR ≥ 50 dB（仓库对 fp16 的通用期望）。
- **padding 不变性**：同一文本 padding 到 8192 与不 padding（有效长度）的 CLS 结果一致；所有 pad key 的贡献严格为 0；全 pad query 行只影响其自身输出。
- **fp16 稳定性**：8192 keys 均匀/尖峰分布下 softmax 分母 ≤8192，无 inf/NaN；-40000 的 mask 行为与 HF -inf 等价（有效行）。
- **内存**：单层 attention 峰值 ≤ ~100 MB（q256）或 ≤ ~35 MB（blocked 1024），整模型峰值需单独测；不能让分数张量达到 GB 级。
- **图约束**：所有 compute tensor rank ≤4、dtype 全 fp16、无动态 shape、无 f32 常量；导出后核对 `AIModelAsset.summary(include_statistics=True)` 的 compute/storage types。
- **执行契约**：优先“每次调用覆盖完整序列”；若必须分块，块大小 ≥512，且明确总 I/O 与调度次数预算。

## 8. 本轮未执行

- 未加载 BGE-M3 权重、未下载权重（仅读取公开 config 与团队本地 hf-config）。
- 未导出/特化完整 24 层图；未运行 8192×8192 全 attention。
- 本机 `xcrun coreai-build` 不存在；完整 AOT/ANE 特化证据留给 #8（tiny 图）和 #17。
- 未做性能测量；上文 FLOPs（8192 tokens 约 11.5 TFLOP，其中 QK+PV 6.6 TFLOP）只是算术量级，不是耗时结论。

## 9. 给下游的具体请求

- **attention-design（#7/#13/#14）**：确认 q256 采用 S1（图内 tile）语义；在 D1（全 query + key block）与 D2（q256 + 全 key）之间用 #8 的 tiny 编译结果做裁决；把 key-only mask 契约写进 #15。
- **coreai-export（#5/#15）**：盘点导出链对 `split/cat`、`maximum/exp`、`tensor_split`、`softmax(dim=1)` 的 lowering；确认 fp16 常量策略；评估将 `BidirectionalSDPA` 的 chunk mask 切片改成支持 `(B,1,1,K)` broadcast 的最小改动。
- **architect-lead**：Gate A 可先按“D1 可行、D2 备选、D0 拒绝、S2 不作主契约”推进；最终需 #8 的 tiny ANE 证据。
