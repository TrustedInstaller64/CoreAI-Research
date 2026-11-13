# Gate A 可行性裁决：BGE-M3 Contract F

- 日期：2026-11-11
- 裁决：architect-lead（team `bge-m3-ane`）；落盘：team-lead
- 状态：**有条件通过（Conditional GO）**；任务 #9 已 completed
- 证据入口：`research-evidence/bge-m3-2026-11-11/ane-compiler/task8-tiny-ane-probe.md`（§5.1、§10 已按裁决后修正更新）
- 说明：本文件是 Gate A 决策记录。数值以 #8 报告与本文件第 8 节为准；未验证项不得写成已通过。

## 0. 裁决

**一句话**：D1/Contract F 为唯一主契约；放行 #16/#17 进入实现；#18 完整图与 #19 资产/特化必须等 #17 出口验收全绿，Gate B 用 tiny 烟测 + 完整资产 + 首轮特化日志复核。q256 = 检索侧分块（应用层），不进图。无停止项。

- 主契约 **F/D1**：单次调用 full 8192（含 special，右 pad）、全 query 8192、每层 `BlockedSDPA` key 分块（默认 `B_k=1024`，512/1024/2048 可调）、online softmax、key-only additive mask f16 `(1,S,1,1)`（0/-40000）、MHA（kv_group=1）、24 层 FP16、CLS+L2、dense 优先。
- **q256 定义**：检索侧文档/查询分块（application scope）；图内 query tile（Q-HM/Q-B/D2）不采纳、不作为 Gate A/C 验收，不得声称 full-doc 等价。未来若评估 D2，须 PSNR≥60 dB、cosine≥0.99999 且 ANE 利用率/延迟优于 F，另行评审。
- 拒绝：D0（物化 8192² scores，2.0 GiB/层）；S2（runtime 792 calls / 25.8 GB K/V 读）；S3（256 窗口，语义降级）。
- 放行边界：#16/#17 现在开工；#18/#19 等 #17 验收；不在本会话加载完整模型、不触发完整资产特化。

## 1. 依据（证据分级）

- **【源码确认 + 计算估计】** 24L/1024/16h/dh64/FFN4096/exact GELU/post-LN eps=1e-5；encoder 566,705,152（含 heads 568.8M）；FP16 权重 1.133 GB，embedding 512 MB；全量 score 2.000 GiB/层；position=HF cumsum 公式（首 token=2、pad=1、8192 有效→2..8193，非 arange）；token_type 非零（真实权重 abs_max 0.1996），不可折叠。
- **【本机复现】** tokenizer：SP Unigram 250002；`<s>=0`/`pad=1`/`</s>=2`/`unk=3`/`mask=250001`；HF id=SP id+1；右 pad；8192 含 special（内容 8190）；只认 fast `tokenizer.json`（transformers 5.12 slow 路径损坏）。
- **【源码确认 + 真实权重验证】** dense=CLS row0→L2；sparse=relu(Linear(hidden)) 按 token id 取 max、排除 0–3；colbert=Linear(hidden[:,1:])*mask 逐 token L2（排除 CLS、含 EOS、pad 置零）。
- **【源码确认】** 无 encoder registry；`export/ios.py` 为 causal-LM；必须 BC1S 重写；不改 `registry.py`/`export/ios.py`/现有 primitive。
- **【本机复现，tiny 随机权重】** F q8192/ctx8192/B_k1024：5448 decomp 节点（raw 4312）、rank 4、未融合 liveness 87.2 MB、load 11.45 s、run 0.99 s、PSNR 94.02 dB（vs 同 primitive full per-query mask CPU，**非 HF parity**）、无 NaN；B_k 512/1024/2048 均通（节点 10696/5448/2824，liveness 70.4/87.2/120.9 MB，load 15.45/11.45/7.56 s）；key-only 必须 `(1,S,1,1)`；Bidi q=577+key-only 导出 `IndexError`（负例）；Q-B q256/ctx8192 PSNR 68.73 dB、静态 liveness 151 MB（仅 fallback）；Q-HM 仅 export（375 节点/44 MB，未编译）。
- **【本机复现，≤512 token】** 真实权重 dense/colbert max_abs=0.0、sparse key 一致、missing/unexpected=[]；8192 未跑；FP16 不同 padding 长度 dense max_abs 可达 0.046 → 固定图验收必须用完全相同 ids/mask。
- **【未验证】** 24 层 8192 整图（外推约 130k 节点）未编译；per-layer 24 entrypoints 权重常驻未知；ANE 仅 preferred-ANE 加载/运行，无逐 region 驻留/利用率/延迟；`xcrun coreai-build` 不存在，用 OS runtime 特化替代。

## 2. 冻结契约（#16/#17/#18 必须遵守）

1. 输入：`input_ids` int32 `(1,S)`、`position_ids` int32 `(1,S)`（HF 公式、显式输入，禁止 arange）、`attention_mask` int32 `(1,S)`；S=8192 单桶（ladder 归 Gate B）。
2. 图内 mask：f16 additive `(1,S,1,1)`（dim1=ctx），仅 0/-40000；`(1,1,1,S)` 只属 Bidi/Q，禁止混用；GQA 结论不外推（本模型 MHA）。参考用 `finfo.min(-65504)`，需在 #17 证明有效 token 输出在阈值内一致、pad 概率=0。
3. position 测试：`[0,100,2,1,1]→[2,3,4,1,1]`；arange 实现必须被测试拒绝。
4. token_type：保留非零常量行并记哈希；不得折叠为 0。
5. 布局 BC1S `(1,D,1,S)`；三路 embedding 求和后先 permute 到 BC1S，再过 **embeddings LayerNorm**（eps=1e-5）；每层是 post-LN（`LN(attn+residual)`、`LN(ffn+residual)`）；**无 final LN**；rank≤4。
6. dtype：fp16 图；`storage_types` 审计（F blocked 图无 Float32；LN+GELU 与 Q-B 各有 1 个 Float32 条目需逐项查明；`compute_types` 含 Float32 不算回退证据）；禁 BF16；mask/eps 用 f16 buffer，避免 Python float 生成 f32 常量。
7. attention：`BlockedSDPA(head_dim=64, block_size=B_k)`，MHA；默认 `B_k=1024`；#17 可在 512/1024/2048 择优，须同时记录节点/liveness/PSNR；online softmax。若 #27 未获授权，B_k 保持 1024，2048 不启用。
8. FFN/GELU：exact gelu vs `GELUReauthored` 由 #17/真实权重 parity 裁决（tiny liveness 142.6 vs 209.7 MB、PSNR 58.75 vs 69.01 各自 CPU 参考，不能据此选型）；单张量≤100 MiB（FFN 64 MiB 记录例外）、单层 live peak≤350 MiB、>400 MiB 必须 exact-gelu/融合证据。
9. LayerNorm eps=1e-5：`validated; no global FTZ evidence`（var=1e-4：vs eps=1e-5 误差 5.3e-4，vs eps=0 误差 5.3e-2，约 100× 差距）；near-subnormal variance caveat（var≈1e-6，max err 0.18，无 NaN）。默认 eps=1e-5 不变、不回退 6.1e-5；#17 只做真实权重 feature variance 分布确认（记录用，不是闸门）。不得写成“LN 完全安全/FTZ 已解决”。原始证据：`probe/ln_eps_sweep.{py,log,json,npz}`（eps fp16 bits `0x00a8`，subnormal）。
10. 图粒度：基线 per-layer（24 entrypoints，单图 5.4k 节点）；4 层组为候选；24 层整图只做探针、不承诺；F-G2 权重常驻未验证，不得宣称省内存。
11. metadata：`attention_query_mode=full_8192`、`execution_contract=single_call_full_context`、`runtime_query_len=8192`、`attention_key_block_size`、`graph_granularity`、`mask=key_only_additive_f16`、`dtype=fp16`、`layers=24`、`context_length=8192`、`pooling=cls_l2`、`position_ids=input_hf_cumsum`；禁止复用 `query_chunk_size`；检索侧可选 `retrieval_chunk_size=256`、`scope=application`。

## 3. #17 出口验收（#18 硬闸门）

- 重写 vs HF torch fp32：PSNR≥70 dB（tiny 1 层 64/4h/seq64，含全有效与右 pad 两用例）。
- 编译后 fp16 vs torch：≥40 dB（>50 dB 更稳，<40 必查）；#8 的 91.7–94 dB 是 primitive 级证据，不替代端到端。
- 负例：Bidi q>576+key-only 必失败；错误 mask 布局必失败；pad token id 随机化后 valid 输出 max|Δ|≤1e-6。
- position 反例、token_type 非零、storage/dtype 审计、rank≤4、无 matmul/reshape/unflatten 残留。
- tiny 图 preferred-ANE 加载/运行成功，记录 load/run/节点/liveness（证据口径见 U1）。
- 全绿才允许 #18/#19；否则 Gate A 复评（回退 B_k/subclass/GELU 变体，或停止）。

## 4. 风险 Top

- R1 24 层整图未实测（约 130k 节点外推），per-layer 为爆炸半径基线【计算估计】；36k 节点代理为 ctx2048/q512、attention-only，不能外推为 24×8192 已验证。
- R2 单层 live peak 由 FFN 主导（209.7 MB reauthored），真实层含残差可能近 300 MB【本机复现 tiny】。
- R3 GELU 选型未决【未验证】。
- R4 LN eps=1e-5 validated（no global FTZ evidence；var=1e-4 100× 差距）；near-subnormal（var≈1e-6）为 fp16 精度/规约边界，真实权重 variance 确认归 #17（记录用，非闸门）。
- R5 Float32 storage 残留需查明（LN+GELU、Q-B 各 1 条）【本机复现】。
- R6 8192 真实权重 parity 未跑，FP16 padding 敏感性【本机复现≤512】。
- R7 per-layer 权重常驻未知【未验证】。
- R8 无 encoder CLI/bundle metadata kind（#22/#23）；Swift tokenizer 仅 fast `tokenizer.json`【源码确认】。
- R9 固定 8192 对短文本浪费 S² 算力，ladder 成本归 Gate B【候选方案/计算估计】。
- R10 ANE 证据只有 preferred-ANE 加载/运行【本机复现】。
- R11 #17 tiny 烟测期间出现 transient ANE OOM（Code 53，重试后成功）；24 层/8192 需保留内存余量与重试策略。
- R12 #17 日志含 ANE 编译告警（F32 I/Os not supported）与一次拓扑排序错误；`compute=neural_engine` 只是请求的 specialization，`cpu_fallback_after_ane_oom=false` 只表示未显式切到 CPU specialization，**不能证明无 MPSGraph/分区回退或逐 region ANE 驻留**。#18 进一步显示：int32 mask 触发 2× F32 I/O + 2× ANECCompile 拓扑排序失败；additive f16 mask 将 F32 告警降为 0，但拓扑排序失败仍 2×，两者 load 均成功。Gate B 必须裁决 mask 模式并量化拓扑失败，不得声称 ANE-first。
- R13（#32 真资产）：preferred-ANE load OK（26/26、217.8 s、RSS 51→2190 MB），但 OS 缓存 delegate 目录只有 `MPSGraph/mpsExecutable.mpsgraphpackage`，**无 ANE delegate**；当前 F/D1 资产实际由 MPSGraph 承载。#33 冷编译攻坚前不得声称 ANE-first/驻留；此前 Gate A 的“F 可行”仅指 preferred-ANE 加载/运行。
- R14（#33 归因）：`BlockedSDPA` 在 q=8/ctx=16/block=8 的最小图仍触发 `ANECCompile` 拓扑排序失败、无 ANE 区域；与尺寸、B_k、mask、dtype 无关。`BidirectionalSDPA` + q256 图内 tiling 的合成单层（11,739 节点、liveness 252.8 MB、cold 30.36 s）与 4 层串联均 `fullyPlacedOnANE`；需改 builder、重建资产并完成 parity/perf 后才能作为 ANE 交付路径。

## 5. 用户确认/知悉项

- **U1（确认）**：接受“preferred-ANE 可加载/运行 + tiny PSNR/节点/liveness”为 Gate A/B 可行性证据；若要利用率/逐 region 驻留/延迟，需重新授权 Instruments/powermetrics（此前取消），否则 Gate C 不得声称 ANE 利用率。
- **U2（确认）**：完整权重导出、完整资产特化、8192 推理等重负载由用户在裸 Terminal（关闭 CCHaha）执行；团队交付命令 + 日志 + 验收脚本。
- **U3（Gate B 前）**：固定 8192 单桶 vs 长度 ladder 的算力/编译/资产权衡。
- **U4（Gate B 前）**：资产约 1.1 GB FP16（embedding 512 MB）；INT8 embedding 减 256 MB 但检索精度未验证。
- **U5（记录）**：用户 v2 = F 主契约 + q256 检索侧；D2 不阻塞。如已变请纠正。

### 用户决定（2026-11-11）

- **U1 已确认**：资产就绪后允许短时 `powermetrics`/OS runtime trace；测前告知命令、预计时长和资源影响；Instruments 需另行申请。
- **U2 已确认**：完整权重导出、完整资产特化、8192 推理默认由用户在关闭 CCHaha 的裸 Terminal 执行，团队提供命令、日志与验收脚本。**#19 例外（2026-11-11）：用户授权先在当前会话直接跑；若失败/OOM，再切裸 Terminal。**
- **24 层整图**：用户预先批准；但必须在 #17/#18 通过且内存允许后顺序执行，不与其他重负载并行；失败则回退 per-layer/4-layer。
- **性能基线**：以 **F 实测延迟**为基线；任何 q256/D2 方案必须不慢于 F，且满足 parity 门禁（PSNR≥60 dB、cosine≥0.99999），否则不采用。
- **U3/U4**：固定 8192 单桶 vs 长度 ladder、FP16 vs INT8 embedding，仍留到 Gate B 前决定。
- **Q-B pivot（2026-11-11）**：F/BlockedSDPA 在当前编译器无法 ANE（#33 最小图复现）；用户选择分阶段 pivot 到 `BidirectionalSDPA` + q256 图内 tiling。采用门槛：ANE 放置 + parity 达标即可，延迟单列报告，不要求快于 MPSGraph F。先 #38 单层/4 层验证，再 #39 全量重建；证据前禁止 ANE-first。
- **优先级（2026-11-11）**：**FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确的图内 tiling 可接受）> 速度**。速度不作为拒绝条件；F/MPSGraph 仅作 fallback；不得为速度牺牲 full ANE。

## 6. Gate B 复核点

#17 烟测、#19 资产、ANE 首轮特化日志（冷启动/缓存命中/run）、真实权重 8192 parity、per-layer 权重常驻、GELU/eps 最终值、静态长度策略。Gate C 再验 8192 与检索侧 q256 契约、FP16 dense/sparse/colbert 质量、ANE 证据等级。

## 7. 任务处置

- #9 completed；#16/#17 解除阻塞；#18/#19 等 #17 全绿。
- #16 由 graph-export 实施 per-layer primitive + tiny 烟测；#15 保持冻结，不重开。
- 本文件与 `task8-tiny-ane-probe.md` §10 共同构成 Gate A 记录；若两者冲突，以本文件第 8 节的裁决后修正为准。

## 8. 裁决后修正（2026-11-11）

1. **LN eps**：`eps=1e-5 validated; no global FTZ evidence`（var=1e-4：5.3e-4 vs eps=0 5.3e-2）；near-subnormal variance caveat（var≈1e-6，max err 0.18，无 NaN）。默认 eps 不变；#17 只做真实权重 variance 分布确认（记录用，不是闸门）。原始证据：`probe/ln_eps_sweep.{py,log,json,npz}`（eps fp16 bits `0x00a8`，subnormal；var=1e-4 双参考）；不再按 report-table transcription 标注。
2. **storage**：`storage_types` 审计需写明——F blocked 图无 Float32；LN+GELU 与 Q-B 图各有 1 个 Float32 条目，尚未定位是否进入计算区；`compute_types` 含 Float32 不能单独判回退。
3. **峰值口径**：attention liveness 87.2 MB = 53.6 MB 增量 + 33.6 MB K/V 常驻；单层估算 313.7 MB（87.2 + 209.7 + 16.8）未含投影/残差，≤350 MiB 目标偏紧，#17 需实测整层并允许按证据放宽。
4. **GELU/B_k**：默认 Reauthored、B_k=1024；exact 与 B_k=2048 均为条件性备选，需真实权重 parity 与 #27 证据；若 #27 未获授权，B_k 保持 1024，2048 不启用。
5. **结构更正（#16 tiny 验证）**：XLM-R 的 embeddings 在 word+position+token_type 求和后有 **embeddings LayerNorm**；每层为 post-LN（`LN(attn + residual)`、`LN(ffn + residual)`），不是 pre-LN；24 层后 **无 final LayerNorm**。pre-LN 版本 fp32 PSNR 仅 40.95 dB，更正后 125.16 dB。`coreai-xlmr-export.md` §5.1/§6.2 已同步；#18 必须采用此结构。
