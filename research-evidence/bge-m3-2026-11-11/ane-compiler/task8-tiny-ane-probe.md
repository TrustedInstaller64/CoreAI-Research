# Task #8：ANE tiny shape / region probe（D1/F 优先）

日期：2026-11-11 · 负责人：ane-compiler · 范围：tiny 图、随机权重；未加载 BGE-M3 权重、未下载模型、未跑 8192 全模型推理。

## 0. 环境与方法

- 机器：Apple M1，macOS 27.0.1；`ANECompilerService` 常驻（root，启动于 23:05）。
- 工具链：`coreai_torch 0.4.3` + 包内 `coreai` 0.4.x；`USE_OS_COREAI=1` 使用 OS Core AI runtime。
- `xcrun coreai-build` 在本机不存在（`xcrun: unable to find utility "coreai-build"`）。替代验证：
  1. `torch.export` + `run_decompositions(get_decomp_table())` 统计图；
  2. `TorchConverter.to_coreai()` + `AIModelAsset.summary(include_statistics=True)`；
  3. `AIModel.load(path, SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine()))`，await 后执行。
- 首次特化一个全新小图约 259 s（smoke），命中缓存后 0.3 s；后续新图 1–34 s 不等（见 §6）。这符合“首次特化很重”的项目经验。
- 所有探针脚本与日志：`research-evidence/bge-m3-2026-11-11/ane-compiler/probe/`（`probe_ane.py`、`*.log`、`assets/`）。
- 证据等级：运行时成功/数值是 **[观测]**；未融合 liveness、FLOPs、线性外推是 **[推导]**；未测的驻留/延迟是 **[假设]**。

## 1. summary API schema（首次完整打印）

`AIModelAsset.load(path).summary(include_statistics=True)` 实际可访问字段：

| 字段 | 类型/样例 | 说明 |
| --- | --- | --- |
| `function_names` | `["main"]` | 函数名 |
| `function_inputs(name)` | `[("q","NDArray (Float16, 1 × 1024 × 1 × 8192)"), ...]` | 输入签名 |
| `function_outputs(name)` | `[("out","NDArray (Float16, ...)")]` | 输出签名 |
| `function_states(name)` | `[]` 或无 state | 状态描述符 |
| `storage_types` | `[("Float16",532483),("Int32",254),("UInt32",54)]` | `include_statistics=True` 时填充 |
| `compute_types` | `["Float16","Float32","Int32","UInt32"]` | 可能是算子声明类型集合，不能单独当“实际全部 fp16”证据 |
| `operation_distribution` | `[("bmm",256),...]` | 排序后的算子计数 |

注意：`dir(summary)` 只暴露 `storage_types`（pybind 实现不完整），不要用 dir 判 schema。**summary 不含 rank/shape 统计**；rank 从导出侧 `ep.graph` 节点 `meta["val"].shape` 读取（本次全部 rank=4）。

## 2. F/D1 主路径：BlockedSDPA（q=8192，key-only mask）

### 2.1 编译/运行结果（preferred Neural Engine）

| 形状 | decomp 节点 | raw export 节点 | rank | 未融合 liveness | load | run（首次） | PSNR vs full-mask 参考 | max err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q512 / ctx4096 / B_k1024 | 2824 | — | 4 | — | 4.93 s | 1.33 s | 92.34 dB | 3.66e-4 |
| **q8192 / ctx8192 / B_k1024** | **5448** | **4312** | **4** | **87.2 MB** | **11.45 s** | **0.99 s** | **94.02 dB** | **3.05e-4** |
| q8192 / ctx8192 / B_k512 | 10696 | — | 4 | 70.4 MB | 15.45 s | 0.63 s | 91.74 dB | 4.88e-4 |
| q8192 / ctx8192 / B_k2048 | 2824 | — | 4 | 120.9 MB | 7.56 s | 0.77 s | 93.80 dB | 3.66e-4 |

- **q=8192 行维可用 [观测]**：现有仓库测试只覆盖 q=8；本次实测 q=8192 图可导出、转换、首选 ANE 加载并执行，无 NaN/Inf。
- key-only mask `(1,ctx,1,1)` 与 full per-query mask `(1,ctx,1,q)` 数值一致（参考为同一 primitive 的 full-mask CPU 执行；PSNR 92–94 dB，fp16 差异）。**F 内部布局必须是 `(1,S,1,1)`；`(1,1,1,8192)` 是 BidirectionalSDPA 的 GPU 布局，BlockedSDPA 会按 dim1 切空。**
- liveness 随 B_k 增大：70.4 / 87.2 / 120.9 MB（含 33.6 MB K/V 输入常驻）；B_k=512 节点数约 2×，B_k=2048 约 0.52×。attention 峰值（不含 FFN）按 B_k=1024 约 87 MB。
- 每 head-block 平均（B_k=1024，5448 节点 / 128 迭代）：bmm 2、view 6、squeeze 6、slice 3.4、permute 2.25、expand 4、cat 1.1。**无 `matmul` / `reshape` / `unflatten` / `tensor_split` 残留**（`residual_named_ops = {}`）。
- 运行时 `run_s` 是首次调用值，含预热/编码噪声，不是性能结论；未使用 Instruments/powermetrics（此前跑分已取消）。

### 2.2 dtype 证据（独立于 rank）

- `blocked` 图（b1024/b2048）：`storage_types` 无 Float32（Float16 + Int32 + UInt32）；`compute_types` 仍列出 Float32（疑为能力/声明集，不能据此判定回退）。
- `bidi`（Q-B）图：`storage_types` 有 **1 个 Float32** 条目，其余 Float16。
- LN+GELU 图：`storage_types` 有 **1 个 Float32** 条目 + UInt64；FFN 图无 Float32 storage。
- 结论：**“全 fp16”需要按 storage 与图节点 dtype 分别验证；“compute_types 含 Float32”不能单独作为失败证据。** #17/#18 导出时建议把 `storage_types` 固化为验收项，并检查那 1 个 Float32 常量是否进入计算区。

## 3. key-only mask / q 边界（F 与 Q-B）

- **F（BlockedSDPA）**：`(1,ctx,1,1)` 广播在 MHA（kv_group_size=1）下正确；q=8192、ctx=8192 实测 PSNR 94.0 dB。GQA 的 `cat([mblock]*G,dim=2)` 会产生 `(1,1,G·q,B)`，与 `rows=G·q` 对齐，但本次未测 GQA。
- **Q-B（BidirectionalSDPA）**：
  - q=256、key=8192、key-only `(1,1,1,8192)`：走 `_standard_forward`（q≤576，不分块），导出 370 节点，首选 ANE 运行成功，PSNR **68.73 dB**（vs full per-query mask 参考，max err 1.74e-3），无 NaN。
  - q=576 同 mask：导出成功（370 节点）。
  - **q=577 + key-only：导出失败 `IndexError: list index out of range`**（负例）。原因即 `_chunked_forward` 沿 query 维切 key-only mask，第二个 chunk 得到空张量。✅ 契约必须 `Q_t≤576`，或修改 primitive 支持 broadcast mask。
  - full per-query mask 在分块路径可正常工作（mask 4.2 MB @q256；134 MB @q8192，不推荐）。
- **Q-B 的 64 MiB spill 未直接测量**：静态未融合 liveness = **151.0 MB**（67.1 MB scores + softmax 结果 + 其他）；OS runtime 可加载运行，但没有 per-tensor 驻留/Spill 指标。若需证明 spill，需要 Instruments/自定义内存探针（当前未授权跑分）。

## 4. Q-HM 原型（可选 fallback，export-only）

- 形状：16 heads、head_dim 64、q=256、key=8192；外层 per-head，`s=(1,1,256,8192)`=4 MiB，softmax 在最后一维 8192；无 head-score cat。
- 结果：**375 decomp 节点**（raw 215）、rank 4、未融合 liveness **44.0 MB**、asset 0.023 MB；`view 96 / permute 80 / expand 64 / slice 48 / bmm 32 / mul 16 / add 16 / softmax 16 / cat 1`。
- 未编译/未运行（D2 已降为可选）；仅证明该形状可导出、rank≤4、峰值显著低于 Q-B（44 vs 151 MB 静态估计）。

## 5. LayerNorm eps=1e-5（subnormal）与 GELU/FFN 峰值

### 5.1 LayerNorm eps

- 输入常量（方差=0）、fp16 图、eps=1e-5（fp16 值约 1.0012e-5，低于 min normal 6.1035e-5）：首选 ANE 运行输出**精确为 0，无 NaN/Inf**，与 fp32 参考一致（ref32 全有限、max 0）。
- 上述常量测试**不能区分 eps=1e-5 与被 FTZ 归零**：方差=0 时分子也为 0，任何有限 eps（包括 FTZ 后的 0）都输出 0。
- 补充测试（ane-compiler，2026-11-11）：沿 channel 轴构造非恒定近零方差输入，缓存 fp16 LN+GELU 图 vs fp32 参考：

  | channel 方差 | vs fp32 eps=1e-5 | vs fp32 eps=0 | 判断 |
  | ---: | ---: | ---: | --- |
  | 1.0 | 8.4e-4 | 8.5e-4 | 正常 |
  | 1e-2 | 3.2e-3 | 3.8e-3 | 正常 |
  | 1e-4 | 5.3e-4 | 5.3e-2 | **eps 生效，未被 FTZ** |
  | 1e-6 | 1.82e-1 | 8.41e-1 | fp16 subnormal 精度边界；无 NaN |

- eps buffer 实测：fp16 bits `0x00a8`（168，值 1.001358e-5，subnormal=true）；`ln.weight/bias` dtype=fp16。

- 结论：**`eps=1e-5` validated；无全局 FTZ 证据**（var=1e-4：5.3e-4 vs eps=0 5.3e-2，约 100× 差距）；var≈1e-6 属 fp16 subnormal 精度/规约边界（误差 0.18，无 NaN）。默认 eps 保持 1e-5、不回退 6.1e-5；#17 仅做真实权重 feature variance 分布确认（记录用，不是闸门）。不得写成“LN 完全安全/FTZ 已解决”。
- 原始证据：`probe/ln_eps_sweep.{py,log,json,npz}`；eps fp16 bits `0x00a8`=168（1.00136e-5，subnormal），ln.weight/bias dtype=fp16；var=1e-4 时运行时贴合 eps=1e-5、明显偏离 eps=0。
- 备注：一次早期探针因 `model.float()` 原地转 fp32，导出成 fp32 图（2050 个 Float32 storage），已修正为深拷贝并重跑；上表是修正后的 fp16 结果。

### 5.2 FFN / GELU（S=8192）

| 变体 | decomp 节点 | 未融合 liveness | asset | load | run（首次） | PSNR（vs 同变体 fp16 CPU） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GELUReauthored（仓库 `gelu_ane`） | 19 | **209.7 MB** | 16.79 MB | 3.92 s | 0.112 s | 69.01 dB |
| exact `F.gelu` | 9 | **142.6 MB** | 16.79 MB | 0.61 s | 0.028 s | 58.75 dB |
| `x*sigmoid(1.702x)` | 11 | 209.7 MB | 16.79 MB | 未编译 | — | — |

- fc1 输出 `(1,4096,1,8192)` fp16 = 64 MiB；未融合 liveness：reauthored ≈ 3×64 + 输入 ≈ 210 MB，exact gelu ≈ 142.6 MB（少一个 64 MB 中间态）。
- 两个变体都可在首选 ANE 下编译/运行，无 NaN。注意 PSNR 比较的是各自 CPU 参考；exact gelu 的 58.75 dB 更低，可能是 ANE lowering 近似或 fp16 评估方式差异，需 #12/#25 用真实 HF 权重裁决，不能据此选型。
- **attention 峰值与 FFN 峰值分列**：F/B_k1024 attention 未融合 liveness 87.2 MB；FFN 142.6–209.7 MB。整层峰值由 FFN/GELU 主导，符合 attention-design 的提醒；若编译期不融合，单层峰值可能接近 300 MB（FFN 链 + 残差/hidden 同时活跃时，未实测）。

## 6. 图粒度：per-layer vs 4-layer vs 24-layer（代理图）

用 N 个串联 BlockedSDPA（q=512、ctx=2048、B_k=1024、key-only mask）作 attention-only 代理；每层 1512 节点，线性增长。

| 层数 | raw export 节点 | decomp 节点 | load（特化） | 进程 max RSS | 运行 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | — | 1512 | 1.45 s | 352.0 MB | 成功 |
| 4 | — | 6033 | 5.19 s | 466.7 MB | 成功 |
| 8 | — | 12061 | 10.65 s | 625.0 MB | 成功 |
| 24 | 29645 | **36173** | **33.77 s** | **1457.3 MB** | 成功（ref 跳过） |

- 编译时间与 RSS 随层数近似线性；24 层 attention 代理（36k 节点）在本机可编译、可运行，无 OOM。
- F q=8192/ctx8192/B_k1024 的单层图为 5448 节点，load 11.45 s。若 24 层 attention 全部展开，外推约 **130,752 节点**（24×5448；未编译）。真实层还含投影（4×1024²）与 MLP（2×1024×4096），算子数占比小于 attention；权重 25.17 MB/层、24 层约 604 MB。
- 结论：**每层一图（5.4k 节点、~11 s、0.31 MB 图）可把编译爆炸半径压到一层；4 层一组约 22k 节点（按 24 层 36k 节点/33.8 s 线性估计 ~20 s）；24 层整图约 130k 节点，需真实导出后再测。** Qwen3-0.6B ctx256 整模型 28 层已有 ANE 跑通先例（项目基线），说明万级节点整图并非绝对不可行；但 8192 attention 展开量级大 10–40×，建议先 per-layer/4-layer，再决定 F-G2（24 entrypoints）。
- **F-G2 权重常驻问题未解**：本次未验证多 entrypoint 资产是否只加载被调函数权重；留给 #19/#22。在确认前，F-G2 只作为降低编译爆炸半径的方案，不能假设降低常驻内存。

## 7. 运行时/ANE 证据边界

- 首选 `Neural Engine` 的 `AIModel.load` + 执行成功（allowed kinds 仍含 CPU/GPU），所有图 rank=4、静态 shape、storage 以 Float16 为主。
- `Profiler` 只返回高层的 Runtime Activity Codes（Function Setup/Reshape/Encode/Prepare 等），`compile_ids.delegate_id` 为 null，**没有逐 region 的 ANE/GPU 分配证据**。
- 因此本报告只能写“**preferred-ANE 路径可加载/运行**”，不能写“全部算子驻留 ANE”。#27 若需要利用率/延迟，需用户重新授权 Instruments/powermetrics 或 OS 运行时 trace。
- 首次 `run_s` 不用于性能结论。

## 8. 失败/负例记录

1. BidirectionalSDPA **q=577 + key-only mask 导出失败** `IndexError: list index out of range`（chunk mask 切空）。q=576 正常。
2. 早期 LN 探针因 `model.float()` 原地转换导出 fp32 图（已修正；fp16 结果见 §5）。
3. `xcrun coreai-build` 不存在；AOT 编译未执行，改用 OS runtime 特化。
4. 未执行：24 层 ×8192 整图编译、完整模型加载、8192 全模型推理、Q-HM 编译、Q-B spill 直接测量、GQA mask 用例、真实权重 parity。

## 9. 给下游的结论（Gate A / #13 / #15 / #19 / #27）

- **D1/F 可行**：q=8192、key-only `(1,S,1,1)`、B_k=512/1024/2048 均 rank 4、可特化、可执行；PSNR 91.7–94.0 dB（vs full-mask 参考）。B_k=1024 是节点/峰值折中（5448 节点、87 MB）。
- **建议图粒度**：先 per-layer（24 次调用）或 4-layer 组，单图 5.4k–22k 节点；24 层整图待真实导出/编译实测。
- **验收项固化**：`storage_types` 无意外 Float32、rank≤4（汇总 raw/decomp/cast 三段，cast 段本机工具缺失）、BF16 禁止、图内无 matmul/reshape/unflatten 残留。
- **FFN 峰值**：exact GELU 的未融合 liveness 比 Reauthored 低约 67 MB（142.6 vs 209.7 MB）；但 PSNR 表现需真实权重裁决。#17 导出时应把 FFN 峰值与 attention 峰值分列。
- **ANE 利用率**：本机只能证明 preferred-ANE 加载/运行；逐 region 证据缺失，#27 需另行授权测量。

## 10. Gate A 裁决（team-lead，2026-11-11）

**结论：有条件通过（Conditional Pass，D1/F）。** 允许进入 #16/#17 的 primitive 实现与 tiny 烟测；不把 24 层整图或完整模型推理视为已验证。

### 通过项（[观测]）

- q=8192 / ctx=8192、key-only `(1,S,1,1)`、B_k=512/1024/2048 均可导出/转换/首选 ANE 加载执行，rank=4，无 NaN/Inf。
- B_k=1024 作为基线：5448 decomp 节点、未融合 liveness 87.2 MB、PSNR 94.02 dB（vs 同 primitive full per-query mask CPU 参考，**非 HF parity**）。
- 24 层 attention 代理 36,173 节点可编译/运行，进程 max RSS 1457 MB；只证明该代理（ctx2048/q512、attention-only）规模可编译/运行，**不得外推为 24×8192 已验证**。
- FFN/GELU 与 attention 峰值可分别测量；attention 87.2 MB = 53.6 MB 增量 + 33.6 MB K/V 常驻。
- GELU 默认保持 Reauthored（209.7 MB）；exact（142.6 MB）仅作 fallback，待真实权重 parity。
- LayerNorm `eps=1e-5` validated：无全局 FTZ 证据（var=1e-4：5.3e-4 vs eps=0 5.3e-2）；var≈1e-6 为 fp16 subnormal 精度/规约边界（误差 0.18，无 NaN）；#17 真实权重 variance 确认仅记录，不是闸门。
- Q-B 仅 q≤576 合法；q=577+key-only 复现 IndexError，负例成立。

### 约束（进入实现即生效）

1. 图粒度：per-layer（24 entrypoints）或 4-layer 组；24 层整图另立实验，须在 #17/#18 之后、内存复核后由用户批准。
2. 每层 attention 固定 `BlockedSDPA` + key-only `(1,S,1,1)`；B_k 默认 1024，512 作内存 fallback，2048 仅在整层 ≤350 MiB 且 #27 显示延迟/利用率更优时启用；若 #27 未获授权，B_k 保持 1024，2048 不启用。
3. FFN/GELU 必须单独报告未融合 liveness 与真实峰值；exact `F.gelu` 与 `GELUReauthored` 的选型由真实权重 parity（#12/#25）决定，不用各自 CPU 参考的 PSNR 直接比较。
4. 验收固化到 #17/#18（#13 为设计记录；#15 已冻结，#16 实现遵循其契约，不再改写）：`storage_types` 无意外 Float32（F blocked 图无 Float32；LN+GELU 与 Q-B 各有 1 个 Float32 条目，需定位是否进入计算区）；rank≤4（raw/decomp 分段）；BF16 禁止；无 `matmul`/`reshape`/`unflatten` 残留；FFN 与 attention 峰值分列。
5. 顺序执行，不并行启动多个编译/特化；每次重负载前检查内存与 swap。
6. 单层峰值按 87.2（attention 含 K/V）+ 209.7（Reauthored FFN）+ 约 16.8（hidden）≈ 313.7 MB 估算，尚未含投影/残差；≤350 MiB 目标偏紧，#17 必须实测整层，允许按证据放宽。

### 未验证（不得写成已通过）

- 无逐 region ANE 驻留证明：Profiler `delegate_id=null`；仅有 preferred-ANE 路径加载/运行。
- LayerNorm：原始证据已落盘 `probe/ln_eps_sweep.{py,log,json,npz}`（eps bits `0x00a8` subnormal；var=1e-4 双参考）；#17 仍需真实权重 feature variance 分布确认（记录用，非闸门）。
- 单层真实整层 liveness（含投影/残差）未测，≤350 MiB 目标待复核；LN+GELU 与 Q-B 各有 1 个 Float32 storage 条目，尚未定位是否进入计算区。
- `xcrun coreai-build` 不存在，未做 AOT 编译；OS runtime 特化结果不等同于 AOT 编译结论。
- 24 层 ×8192 真实图（外推约 130k 节点）、完整模型加载、8192 真实权重 parity、Q-HM 编译、Q-B spill、GQA mask 均未执行。
- F-G2 24 entrypoints 的权重常驻未验证（#19/#22）。

### 用户决定（2026-11-11）

- **测量**：资产就绪后允许短时 `powermetrics`/OS runtime trace；测前告知命令、预计时长和资源影响；Instruments 另行申请。
- **24 层整图**：用户已预先批准；须 #17/#18 通过且内存允许后顺序执行，失败回退 per-layer/4-layer；不与其他重负载并行。
- **性能基线**：F 实测延迟；任何 q256/D2 不得慢于 F，且 parity 达标（PSNR≥60 dB、cosine≥0.99999），否则不采用。
- **重负载执行**：完整权重导出、完整资产特化、8192 推理由用户在裸 Terminal（关闭 CCHaha）执行。
- 当前内存已回落（空闲约 1.6 GiB，swap 仍高）；#16 只做代码与 tiny 烟测，暂不启动大图编译。
