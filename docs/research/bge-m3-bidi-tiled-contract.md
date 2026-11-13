# BGE-M3 Q-B（Bidi tiled q256）契约

- 日期：2026-11-11
- 状态：用户批准分阶段 pivot；**Q-B 为 ANE conditional primary，F 为 MPSGraph fallback**
- 证据：`research-evidence/bge-m3-2026-11-11/ane-compiler/task33-ane-delegate.md`；`docs/research/gate-a-feasibility.md` R14
- 说明：本文件是 Q-B 的契约锚点；#34/#35/#36/#37 与 Gate C 均以此为准。未完成验证前不得写 ANE-first/已通过。

## 0. 用户优先级（2026-11-11）

1. **FULL ANE**：真实 24 层资产必须 `fullyPlacedOnANE`/`noGPUActivity`，这是最高优先级。
2. **完整性能**：完整 8192 上下文、FP16、模型质量/parity；数学精确的图内 tiling 可接受。
3. **速度**：只记录，不作为拒绝条件。

含义：F/MPSGraph 仅在没有 full-ANE 路径时作 fallback；不得为速度牺牲 full ANE；Q-B A 与 C 都按“full ANE + 质量”比较，C 若通过 parity 可优先于 Q-B。

## 1. 背景与决策

#33 证明 `BlockedSDPA`（Contract F）在当前 Core AI 编译器下无法 ANE：

- 最小 q=8/ctx=16/B_k=8（1512 节点、0 F32）即触发 `ANECCompile: Couldn't do topological sort`；
- B_k、尺寸、int32 mask、cast、拆图均无效；
- 真资产 int32/additive 的 MPSGraph manifest 均无 `fullyPlacedOnANE/noGPUActivity/ANE_region`，`ANERegionsHash` 为空。

`BidirectionalSDPA` + q256 图内 tiling 的合成单层/4 层已 fully-placed。真权重单层 cold pilot（#34）进一步确认：**A（27，additive_f16 mask entrypoint）fullyPlacedOnANE=true、noGPUActivity=true、ANE_region=2**，context 29.54 s、layer_00 load 0.12 s、RSS 52→133 MB、F32=3、拓扑=0；**B（26，int32 layer mask）仅部分 ANE（fully=false）**。A 选定。

Q-B vs F（同权重/输入/mask，S=1024）：1L fp16 **69.44 dB**、4L **62.83 dB**，cosine ≥0.999999，满足采用门槛 60/0.99999；vs HF 的 4L 56.08 dB 主要是共享 fp16 路径误差，不是 Q-B 独有；exact 8192 未验证。用户批准分阶段 pivot：

- **Q-B 为 ANE conditional primary**
- **F 降为 MPSGraph fallback / 数值参考，不得标 ANE**
- F fallback 生产资产 = `full_build_hf_fp16`（int32、26 functions、main SHA `eeb08e9e…`）；`full_build_hf_fp16_additive`（27、`eba6ed1c…`）仅是 #33 冷编译 probe，不得作为 F 基线或混用。
- 采用门槛：**ANE 放置 + parity 达标即可；延迟单列报告，不要求快于 MPSGraph F**

## 2. 执行契约

- 单次调用完整 8192；per-layer 24 entrypoints；外部 `input_ids/position_ids/attention_mask` 为 int32 `(1,S)`。
- 每层 Q 按 256 切 32 tiles；每个 tile 用 `BidirectionalSDPA(q=256, key=8192)` 与全 K/V；输出 `cat(dim=3)` 后过 O 投影。
- LN/MLP/权重布局沿用 XLM-R：embeddings LN → 每层 post-LN → 无 final LN → CLS row0+L2。
- Mask 边界：`mask` entrypoint 输出 f16 `(1,S,1,1)`（0/-40000）或 layer 直接 int32 `(1,S)`（A/B pilot 决定）；层内 `permute` 到 Bidi `(1,1,1,S)`。`(1,S,1,1)` 不得直接进 Bidi。
- 26 vs 27 entrypoints 由 #34 pilot 以 **fullyPlacedOnANE + 0 F32 + 0 拓扑** 选择；默认 A（27，mask entrypoint）。
- **runtime contract（bundle `metadata.json → contract`，权威）**：`attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、`execution_contract=single_call_full_context`、`mask_layout=boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)`；`attention_key_block_size=n.a.`。runtime parser 接受 query_tile；实际强制 `attention_impl=bidi_tiled`、`query_tile_scope=in_graph`、`query_tile_size=256`、`runtime_query_len=context_length=8192`、`layers=24`、`mask=key_only_additive_f16`；`query_tiling` 仅校验 >0（**不强制 32**），`mask_layout` 仅做允许形态子串校验。
- **`.aimodel` 内嵌 metadata**：可保持 `full_8192` 作为非权威镜像；不因 attention_query_mode 差异 fail closed；交叉校验仅 name/kind/context/entrypoints，且**只在无 `assets.roles` 的单资产路径执行**；roles bundle（#42）不做内嵌 metadata 交叉校验。
- 检索侧 `retrieval_chunk_size=256`/`scope=application` 与图内 tile 分开命名。**不再使用 `bundle/implementation.json`**（B 方案已撤销）。

## 3. 验收

### ANE 判据（必须解析 MPSGraph manifest）

- `ANERegionsHash[h13g]` 第二段非空（不是 `E3B0C442…`）；
- `Entry Function Attributes` 含 `mps.fullyPlacedOnANE`、`mps.noGPUActivity`、`mps.ane.calleeName`/`ANE_region`；
- 不看 `main-this-delegates/` 是否有独立 ANE 目录；不以 Profiler `delegate_id` 或 preferred 请求代替。

### 图与数值

- 0 F32 I/O、0 `Couldn't do topological sort`；rank≤4；无 `matmul/reshape/unflatten` 残留。
- 单层 S=8192 目标：约 11.7k 节点、liveness ≤350 MB；24 层整图约 28 万节点未实测。
- tile 不变性：PSNR≥60 dB、cosine≥0.99999；真实 HF parity 由 #36/#25 守门，Q-B 68.73 dB 只是同 primitive 参考，不是 HF parity。
- exact 8192 parity 需 S=8192 HF 参考；未生成前标 UNVERIFIED。**zh_long 已生成同 padding 参考（2026-11-12）**：HF-512 与 HF-8192-padded 输出逐比特一致，判分结论按 fp16 统计口径见 §6；其余样本的同 padding 参考未单独生成（padding 效应在该样本上已证明为零）。
- sparse/ColBERT：ANE final hidden + 官方 FP16 CPU heads，标 hybrid，不写端到端 ANE 三头。

### 性能

- 记录冷 load、warm-cache load、重复热推理，分源报告；24 层约 12 min 是冷 load/特化上界，不是推理延迟。
- 用户门槛：ANE + parity 达标即可；延迟单列，不作为硬性“必须快于 F”。

## 4. 任务链

| 任务 | 内容 | 负责人 |
|---|---|---|
| #34 | builder `bidi_tiled` + 单层/4 层 pilot（A/B、tile parity、cold manifest） | graph-export |
| #35 | 真实权重 24 层重建（新 SHA、cold load manifest） | asset-build |
| #36 | Bidi tiled parity（dense/sparse/ColBERT） | parity |
| #37 | 冷编译/ANE/perf 验收 | ane-compiler |
| #30 | Gate C 最终验收 | architect-lead |

## 5. 未关闭项

- A/B entrypoint 形态（#34 pilot）
- 24 层真实资产与逐层 cold load（#35）
- 真实 HF parity 与 exact 8192（#36）
- 层内 permute 是否被编译器折叠（#37 验证）
- runtime parser 的 query_tile 支持与 Release 时间戳（parser 已 GO，等 tests/Release）
- **vec-blocked 候选（task33b）**：全 head 向量化 BlockedSDPA（full_8192、精确 online softmax、mask `(1,S,1,1)`）合成单层 B=256 为 1094 节点 / liveness 238.1 MB / fully ANE；#34 pilot 评估，若通过可替代 Q-B（更少节点、精确、mask 不变）。
- F fallback 的 MPSGraph 延迟与 Q-B ANE 延迟对比（#37）

## 6. 增补：24 层整资产 ANE 放置结论（2026-11-11）

状态：**证据已出，bundle 形态待 architect/用户确认；未修改既有生产契约。**

| 资产 | main.mlirb SHA | entrypoints | cold context | manifest ANE |
|---|---|---:|---:|---|
| 24L 全量（embed/mask/24×layer/cls） | `bae130bc…3efa1` | 27 | 660 s / 137 s（干净重跑） | **无区域**（`ANERegionsHash` 第二段空，fully=0；ANECCompile FAILED=0） |
| 24L layers-only（mask + layer_00–23） | `ba55af2c…a23e56` | 25 | 635 s | **fully ANE**（fullyPlacedOnANE=24，noGPUActivity=24，region 非空） |
| 4L 全量（embed/mask/layer00–03/cls） | `74cb65bc…3c4e2f` | 7 | 99.9 s | **fully ANE** |

- 结论：24 层图本身可 full ANE；**embed/cls 与 24 层同资产导致整资产 ANE 放置被放弃（all-or-nothing）**。首次 24L 编译的 `Failed to allocate memory for file backing`（内部盘 1.7 GiB free）是资源失败，不是 ANE 不支持；干净重跑 0 失败但仍无区域。
- 可行路径：**layers-only 24L ANE 资产 + 独立 embed/cls 资产（或 embed/cls 走 CPU/MPS）**；embed-only 资产有 ANE region 但非 fully placed。这需要 bundle/metadata 与运行时多资产编排变更，且是对 §2「单资产 27 entrypoints」的契约修改；未获确认前，24L 全量单资产只能标 MPSGraph fallback，禁止 ANE-first。
- 决定（team-lead，2026-11-11，按用户优先级 FULL ANE）：采用 **向后兼容的 `assets.roles` 多资产路径**（仅 `assets.main` 时保持旧单资产行为）；layers-only 24L 为 ANE 交付资产，embed/cls 作为独立角色；任务 #40/#41。发布形态仍需用户最终确认；在此之前 parity 与 ANE 证据分开标注。
- **A 为主**：24L layers-only `ba55af2c…` 已 24/24 fully ANE；C 仅单层 full ANE，作为可选优化，暂不集成。
- **质量阈值定稿（2026-11-11；最终端到端口径已被 2026-11-12 fp16-stats 取代）**：1L fp32 ≥60 dB/cos 0.99999；1L fp16 ≥55；4L fp32/fp16 ≥55/50；C vs A/F ΔPSNR≤0.5 dB；最终 #25/#36 vs HF fp32：CLS cos≥0.9999、hidden PSNR≥50。60 dB 不再作为 4L fp16 门槛（F/Q-B/C 均 55.9–56.1，属共享 FP16 累积）。同引擎导出 parity 仍用严格 60/0.99999；跨引擎（ANE vs MPSGraph）按 hidden ≥50 dB、CLS cos≥0.9999/0.99999 双记，不作最终质量门。
- **24L 资产级实测（2026-11-11）**：S=8192 分进程，layers-only ANE vs 24L 全量 MPSGraph，同 hidden/mask。layer_00 PSNR 58.88 dB / cos 0.99999863 / max_abs 0.043（严格 60 差 1.12 dB）；24 层整链 PSNR 25.86 dB / cos 0.99494 / max_abs 10.81。两 bundle 的 24 层权重 SHA 全同、层图节点全同（11,744），逐层 norm 仅差 0.003–0.27% → 判为**跨引擎浮点方向漂移累积**，不是权重/图错误；不得据此写 24L parity 通过，最终以 HF parity 判。
- **final bundle（历史记录，2026-11-11；数字已被后续记录取代）**：`asset-build/bge_m3_multi_asset_fp16/`（layers `ba55af2c…` 24/24 fully ANE；prepost `076960b0…`；roles embed/cls→prepost、layers→layers；当时静态校验 156 PASS；当时 runtime Release 21:50:54，38/38）。**修正**：per-function manifest 显示 prepost 仅 `cls` fully/noGPU，`embed` 部分放置；最终静态校验 158 PASS（current bundle，`static_validation_42_aneclaimfix.json`）、runtime 00:25:44 / 39/39（原始日志 `parity/results/logs/swift_test_2026-11-12.log`；2 skipped）；**Swift CLI `--check` 只完成静态/加载检查（load-only；旧 sidecar 656.2 s、final sidecar 热缓存 0.09 s）；真实多资产推理来自 Python runtime 的 4-role 运行与 final sidecar 真实 CLI embed（均已 PASS）。**
- **HF 中间门（team-lead 采纳 architect 建议；24L 最终口径已被 2026-11-12 fp16-stats 取代）**：先用现有 4L fully-ANE 资产 `74cb65bc…`（S=8192）对 HF fp32 同 ids/mask 跑资产级 parity；门槛 CLS cos≥0.9999、valid-token hidden PSNR≥50、无 NaN/Inf。**4L 已 PASS，随后生成 24L HF 参考**；失败则停止排查，不直接接受。24L 最终 HF 硬门槛：CLS cos≥0.9999、hidden PSNR≥50；目标 cos≥0.99999、PSNR≥55；sparse/ColBERT 另列；exact 8192 未生成参考前 UNVERIFIED。**24 层 fp16 下 hidden PSNR≥50/token-min 门不可达（官方 HF-fp16 自身 43.04 dB/0.9951），已改为 vs HF-fp16 的统计口径。** **判据口径注记**：hidden PSNR≥50 只作为 **4L 中间门**判据（51.84 dB PASS）；24L final hidden 为诊断值（vs padded FP16 ref **32.96 dB**、vs HF FP32 **33.35 dB**；纯 HF FP16 vs FP32 final **43.04 dB**，`parity/results/layer_dumps/hf_fp16_vs_fp32_layers.json`），不得写成当前 Gate C 已过/应过项，最终措辞待 team-lead 裁决。7/7 PASS 为 **fp16-stats** 口径；same-pad 严格 token-min 下 zh_long 会 FAIL（token_min **0.9313** / mean **0.99941165**），属已知口径差；exact-8192 same-pad 的 zh_long 与 fp16-stats 的 zh_long 数字**逐位相同**。**padded 参考本身无偏差**：`ref_zh_long_pad8192.json` 的 zh_long heads 与 shipped 512 FP16 reference 逐字节相同，输入前 512 项相同；`padded_ref_8192/hidden4l_zh_long.f16` 与 `layer_dumps/hf512/layer_23_zh_long.f16` SHA-256 相同（`40a751fa…`）。因此 same-pad ColBERT FAIL 与 24L hidden 32.96 dB 不是 padding 偏差。
- **4L 资产运行实测（2026-11-11）**：4L fully-ANE 资产 `74cb65bc…`，样本 zh_long，ANE 路径 wall 88.16 s（load 主导）、infer **2.66 s**、max RSS **1.29 GB**、dense norm **1.000524**、无 NaN/Inf。与 shipped 24L ref 的 dense cos 0.221 是**基线错误（4L vs 24L）**，不是 4L 质量结论。**4L HF fp32 参考已生成并判定 PASS（cross-pad）**：dense cos 0.99999857 / PSNR 85.22 dB；sparse cos 0.99999815 / Jaccard 1.0；ColBERT tokcos_min 0.99997973 / PSNR 79.90 dB；hidden PSNR 51.84 dB / cos_mean 0.99999571；硬门通过，目标 55 dB 未达；exact 8192 UNVERIFIED。证据 `parity/results/4l_hf_gate/{ref4l,judge_4l,judge_hidden_4l}.json`。
- **资源约束**：A 侧 24L 逐层重跑遇 `Failed to allocate memory for file backing`，cache 可能需在空间足够时干净重编译；不得删除旧 F/用户资产。
- **24L final bundle HF 实测（2026-11-11，official HF FP16 ref，cross-pad）**：final roles 链（prepost embed → layers 24 层 → prepost cls）cold 602 s（layers 特化 585.9 s）、24 层推理 13.6 s、RSS 907 MB。**dense PASS**：cos 0.9999611、max_abs 0.00096、PSNR 71.2 dB；**sparse PASS**：cos 0.999978、Jaccard 1.0、PSNR 94.7 dB；**ColBERT FAIL**：token cos min **0.9313**、mean **0.99941**（阈值 0.999/0.9995；511 token 中 6 个 <0.99、28 个 <0.999），PSNR 59.4 dB。MPSGraph 24L 对照（同一全量资产）dense 0.9999864 / sparse 0.999993 PASS，ColBERT min **0.9801**、mean 0.99988 仍 FAIL → **ColBERT 逐 token 漂移是 24 层共享实现/fp16 累积问题，不是 ANE 放置或 ANE 特有数值**。
- **7 样本矩阵（24L final ANE，历史记录）**：empty、en_short、zh_short、control_chars、rare_han、mixed 六例 dense/sparse/ColBERT **全部 PASS**（ColBERT min ≥0.999945）；仅 **zh_long（512 token）ColBERT FAIL**。结论：长文本逐 token 漂移是当前唯一质量缺口；dense/sparse 全样本通过。exact 8192 与同 padding HF 参考当时 UNVERIFIED（zh_long 同 padding 已于 2026-11-12 生成，padding 效应为零）。**该条的 Gate C pending 已被 2026-11-12 fp16-stats 验收取代：7/7 PASS。**
- **最终 roles 资产（2026-11-11，部分数字已被取代）**：`layers` = `ba55af2c…`（mask+24 layers，24/24 fully ANE）；`prepost` = `076960b0…`（embed+cls，2 entrypoints；**per-function manifest：`cls` fully+noGPU，`embed` 部分放置**；cold 0.784 s、0 F32/0 拓扑）。`assets.roles={embed:assets/prepost.aimodel, layers:assets/layers.aimodel, cls:assets/prepost.aimodel}`；runtime 严格拒绝 `"host"`，embed/cls 复用同一资产。runtime Release 21:50:54，38/38 tests（历史；已由 00:25:44 / 39/39 取代，39/39 原始日志见 `parity/results/logs/swift_test_2026-11-12.log`）；mask_input_dtype 为纯信息字段，行为由 asset descriptor 决定；**Swift CLI `--check` 只完成加载检查（load-only；旧 sidecar 656.2 s、final sidecar 热缓存 0.09 s）；4-role 推理来自 Python runtime，final sidecar 真实 CLI embed 已 PASS。**
- **FULL ANE 上限实测（2026-11-11）**：24 层 + cls 已 fully ANE；**f16-only mask 图**（输入 f16 `(1,S)`、输出 f16 `(1,S,1,1)`）cold load manifest `fullyPlacedOnANE=1/noGPUActivity=1/region 非空`。**embedding word gather 在当前工具链无法 fully ANE**：f16 外部表/常量表（512 MB）、32k 行（64 MB）、1024 行（2 MB）、`index_select` lowering 均为 fully=0（最小 6 节点图；ANE region 存在但非 fully）；int8 fused gather 的 composite lowering 报类型签名不匹配，绕过 composite 后 gather_nd 形状推断错误；`iosurface_view` + 标准 `aten.embedding` lowering 也触发同一 `mps.gather_nd` 类型错误。结论：整管线 FULL ANE 被 embedding gather 阻断，属上游编译器/lowering 问题；24 层 transformer 计算已是 full ANE。
- **用户决定（2026-11-12）**：**接受 embed 放 GPU**；要求尽可能多 ANE。交付口径改为：`layers`（24/24 fully ANE）+ `cls`（fully）+ 独立 `mask` 角色（f16-only，fully ANE）走 ANE；`embed` 保留在 prepost（部分 ANE/GPU）。`assets.roles.mask` 为可选角色；存在时 host 将 int32 mask 转 f16 后调用 mask 资产。证据 `ane-compiler/ane-full-ceiling.md`。
- **4-role 真机校验（2026-11-12，zh_long）**：`roles` = embed/cls→prepost、layers→layers、mask→mask（`defe278a…`，f16 `(1,S)`→additive `(1,S,1,1)`，fully ANE）。runtime Release **00:25:44**（11,620,968 B，**39/39 tests（原始日志 `parity/results/logs/swift_test_2026-11-12.log`；2 skipped）**）支持可选 mask role；静态校验 **158 PASS / 0 FAIL**（current bundle，`static_validation_42_aneclaimfix.json`）。
  - mask 资产输出 `(1,8192,1,1)`，与 CPU additive **max_abs 0.0**；load 0.01 s。
  - 全链 dense/hidden 与 3-role（layers 内嵌 mask）输出**逐字节相同**（dense `4c088ead…`、hidden `159ae137…`），dense_norm 均为 0.9997297525 → mask role 数值精确，zh_long 既有 judge 结论（dense/sparse PASS、ColBERT min 0.9313 FAIL）原样沿用；**最终 fp16-stats 统计口径为 7/7 PASS（token-min 仅诊断）**。
  - 首次加载 mask 资产报 `Foundation._GenericObjCError`，原因是旧特化缓存损坏；归档 `defe278a…` 缓存条目后干净特化即 0.01 s，非资产/图缺陷。
  - 该轮 layers 缓存为冷，layer_00 墙钟含一次惰性特化（~520 s），总 534.21 s、peak RSS 1.81 GB；热缓存 24 层推理仍为 13.6 s。证据 `parity/results/24l_final_hf_gate/roles4_mask/{manifest.json,compare_vs_3role.json}`。
- **同 padding 定因（2026-11-12，zh_long）**：生成 S=8192 同 padding 参考（`parity/ref_padded_blocked.py`，查询分块、逐行 softmax 覆盖全部 8192 key；512 长度下与既有 HF 参考 dense/colbert/sparse **max_abs=0.0**）。
  - **padding 效应为零**：HF-512 vs HF-8192-padded 的 dense/colbert/sparse 全部 max_abs=0.0（`padding_effect.json` 不含 hidden 对比，hidden 不作此声明）；同 padding judge 与 cross-pad judge 的 ColBERT `tokcos_min` 完全一致（0.9313445）→ **zh_long ColBERT FAIL 不是 cross-pad 伪差**。
  - **逐层归因**：emb 64.79 dB → layer_09 47.17 → layer_11 41.40 → layer_12 36.24 → layer_23 32.96 dB。把资产自己的层输入喂给 HF 单层，输出与资产层输出约 55.8–58.4 dB（与层号/输入漂移基本无关）→ 每层实现“忠实”，误差逐层累积放大。
  - **GELU 贡献有界**：图层用 `gelu_variant="reauthored"`（sigmoid/tanh 近似），HF 用精确 erf。改用 tanh-GELU 的 HF 单层与资产输出一致性从 ~58.3 升至 ~60.4 dB（L00），即 GELU 约占每层差异 1–2 dB；其余 ~57–60 dB 来自 LN/softmax/residual 的 fp16 实现差异。证据 `parity/results/layer_dumps/{compare_layers,layer_impl_attribution,layer_impl_variants}.json`。
  - **fp16 噪声地板**：HF-fp16 vs HF-fp32 最终 hidden 43.04 dB、ColBERT token cos min 0.9951（7/511 <0.999）、MaxSim diff 1.24e-4；资产 vs HF-fp16 hidden 32.96 dB、min 0.9313（6/511 <0.99、28 <0.999）、MaxSim diff 2.95e-4；资产 vs HF-fp32 min 0.9225、MaxSim diff 1.66e-4，dense/sparse PASS。
  - **门槛可达性**：24 层 fp16 下，hidden PSNR≥50 dB 与 ColBERT min≥0.999（vs fp32）连官方 HF-fp16 参考自身都不满足（43.04 dB / 0.9951）。
  - **用户决定（2026-11-12）**：最终验收改为 **vs 官方 HF-fp16 参考的统计口径**（`judge.py --mode fp16-stats`）：dense/sparse 阈值不变；ColBERT 以 token-cos mean≥0.999 + MaxSim abs diff≤0.001 + max_abs≤0.06 + PSNR≥50 为硬门，per-token min 与 hidden PSNR 仅记录。7 样本 **全部 PASS**（zh_long ColBERT mean 0.99941 / MaxSim diff 2.95e-4），证据 `judge_fp16_stats_all7.json`；负样本对照仍 FAIL。FULL ANE 交付形态不变。
  - **FP32 探针与最终决定（2026-11-12）**：同一 Bidi q256 单层 S=8192，fp16 图 `fullyPlacedOnANE=1/noGPUActivity=1/region 非空`（cold 29.88 s）；fp32 图 `fully=0/noGPU=0/ANERegionsHash 空`（cold 1.48 s，未触发 ANE 编译）。**FP32 与 FULL ANE 互斥**；用户确认 **保持 FP16**。FP32 仅作数值参考/诊断路径，不作交付。证据 `ane-compiler/probe/fp32_layer_probe.{py,json,log}`、`ane-full-ceiling.md` §5。
- **生产 Swift CLI 真机（2026-11-12）**：
  - `coreai embed --bundle <4-role bundle> --check`：成功；旧 sidecar 冷特化 **656.2 s**（wall 656.41 s）、peak RSS **1.97 GB**；**post-change（final sidecar `8fb081fb…`）热缓存 0.0 s 特化、wall 0.09 s、RSS 21 MB（load-only）**；unique assets=3；roles 函数数 embed[1]/layers[24+mask]/cls[1]/mask[1]；contract query_tile / single_call_full_context；唯一告警是 layers 内嵌 mask 的 F32 I/O 提示（24 层不受影响）。
  - 真实 `coreai embed --bundle <bundle> "Hello world"`：**PASS**；`compute=ANE`、`tokens=4 padded=8192 dim=1024 layers=24 normalized=1`、`load=0.0–0.1 s`、`infer=16.93–23.85 s`、wall 21–24 s、max RSS ≈2.0 GB；dense vs HF `en_short` **cos 0.9999864 / max_abs 0.0009766 / PSNR 75.76 dB**（两次运行逐位一致）。
  - 前两次真实 embed（554 s、908 s）失败于 `Foundation._GenericObjCError`；根因是 **mask 资产特化缓存损坏**（Python 侧同复现；归档缓存后冷 0.198 s / 热 0.012 s 正常）。恢复：归档 `coreai-cache-archive/` 下对应条目并重新特化，**不删除缓存**。
  - 一次运行报 `tokens=5` 且向量 vs 参考 cos 0.775；随后两次同命令 tokens=4 且与参考一致，未复现，列为待观察。
  - `swift test`：原始日志 `parity/results/logs/swift_test_2026-11-12.log`，**39 tests / 5 suites 通过（2 个用例 skipped：1 个 load-only `loadOnlyInterfaceCheck` + `dumpReferenceSamples`）**，exit 0。
  - 证据：`parity/results/logs/{swift_cli_embed_live.log,swift_cli_embed_live_retry.log,swift_cli_embed_live_retry2.log,cli_tok_1.*,cli_tok_2.*,swift_test_2026-11-12.log,swift_cli_check_postchange.log,swift_cli_embed_incident_2026-11-12.md}`。
- **exact 8192 真实 token 质量（2026-11-12，FAIL）**：8192 个真实 token、无 padding；参考为 query-blocked HF-identical（3752.7 s、RSS 3.96 GB）。结果 dense cos **0.9981171**、sparse common_max_abs **0.01373**、ColBERT mean **0.994057** / MaxSim **0.00525** / min **0.4193** / PSNR 49.35、hidden **23.06 dB** → 全部低于 fp16-stats 门。排除 embeddings（64.70 dB，全 8192 位置一致）、ANE 放置与 layers 缓存（512 对照 L20/L22/L23 = 57.72/56.85/55.76 dB）；局部归因随深度劣化（L00 52.35 → L11 54.25 → L20 38.23 → L22 33.63 → L23 26.08 dB）。结论：**8192 个非零 key 下 fp16 attention 累加误差在深层放大**，不是 padding/缓存/GPU 问题。**不得声称 complete-8192 质量**；短上下文（≤512 有效 token）仍 7/7 PASS；检索侧应分块。证据 `parity/results/exact8192_gate/RESULT.md`；Gate C §6。
- **C fp16 修复实验（2026-11-12/13，非交付）**：C（vec-blocked exact online softmax）单层真实权重 fully ANE，L00/L11/L23 vs HF **58.85/57.80/54.70 dB**（Bidi 52.35/54.25/26.08）；24-function 合并资产**无 ANE 区域**，每进程约 4 个 ANE 上下文，可用形态为 6 段 × 4 层单层资产。C-exact（exact erf GELU）分段链真 ANE exact8192：dense **0.9998413**、hidden **30.76 dB**、ColBERT mean **0.999146（过）/ MaxSim 4.1e-4（过）**，但 dense/max_abs 未过门。结论：C 修掉 ANE 特有误差，剩余为共享 fp16 残差；**未纳入交付 bundle**。证据 `parity/results/exact8192_gate/RESULT.md`、`ane-compiler/c_pilot/`。
- **canonical 裸 Terminal 验收（2026-11-13）**：`gate-c/run_gate_c.sh`（SHA `2ebe6d75…`，修复 zsh `status` 只读变量后）在 final sidecar 上 **PASS**：`embed_cold` exit0（load 0.0 s、infer **15.23 s**、compute=ANE）、`--check` exit0（roles unique=3、24L/S=8192/query_tile）、`embed_warm` exit0（infer **14.51 s**）、cold/warm 向量**逐字节相同**（dim 1024、norm 1.0000015461529466）、`swift test` **39/39**、max RSS **2.06 GB**；Release `fd4f6ebd…`、metadata `8fb081fb…`、manifest `c951970e…`。**冷却说明**：该 cold 使用热磁盘特化缓存（load 0.0 s）；纯冷尝试 `evidence-20261113T013203Z/` 在 24 层冷编译后加载 mask 时 `_GenericObjCError`，属运行时顺序问题，见 `gate-c/CANONICAL_RUN_NOTES_2026-11-13.md`。证据 `gate-c/evidence-20261113T015952Z/`；Gate C 签署 PASS（限定范围）。
  - 证据：`parity/results/24l_final_hf_gate/{judge_samepad_8192,judge_hidden_samepad_8192,judge_vs_fp32,judge_hidden_vs_fp32}.json`；`parity/results/padded_ref_8192/{ref_zh_long_pad8192.json,padding_effect.json,hidden4l_zh_long.f16}`。
- **bundle sidecar 修正与 ANE 声明（2026-11-12）**：`role_assets.prepost.fully_placed_on_ane` 由 `true` 改为 `false`（per-function manifest：`cls` fully/noGPU，`embed` 部分放置）；两个 `.aimodel` 资产二进制未改。metadata SHA `1db1aa7b…`→**`8fb081fbda5d7b6e170c611fcfa9df612faedf6bd2b25449fa4dfed60501b0c1`**，bundle_manifest SHA `9182e25f…`→**`c951970e965b61e33d562b9657f1d7433e9cacb7f4dc6da687ea647b80d8855a`**，总字节 1,158,117,487→**1,158,117,781**；静态校验重跑 **158 PASS / 0 FAIL**（`static_validation_42_aneclaimfix.json`）。旧 SHA 保留为历史记录。
- **“唯一非 full 是 embed”的准确范围**：指**外部 mask role 路径实际使用的 entrypoints**（24 layers + cls + mask 全 full，embed 非 full）。layers 资产自身的 int32 内嵌 `mask` entrypoint 仍是 25 个函数中唯一非 full 的那个；交付路径改用外部 f16 mask 资产，因此该函数不进入执行链。
- 设计文档：`docs/research/bge-m3-layers-only-bundle.md`。
- 证据：`research-evidence/bge-m3-2026-11-11/asset-build/ANE_24L_SCALE_FINDING.md`；各 `logs/cold_asset_check*/cold_summary.json`。
