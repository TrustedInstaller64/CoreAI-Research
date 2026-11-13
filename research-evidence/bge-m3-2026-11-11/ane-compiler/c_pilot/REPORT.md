# C 候选 standalone 探针（真实 layer_00 + vec-blocked B=256）

日期：2026-11-11 · 负责人：ane-compiler · 未修改生产 builder · C vs F 由 parity 任务另行补齐。

## 0. 当前结论

- **当前 C 资产（SHA `c6b31983…`）cold load 后 fully-placed on ANE**：`fullyPlacedOnANE` / `noGPUActivity` / `ane.calleeName` / `ANE_region` 全部存在，`ANERegionsHash[h13g]` 第二段非空；0 F32、0 拓扑错误。
- 单层与 4 层 parity 与 Q-B A 同基线（见 §3）；C 是**精确** online-softmax + 仓库 reauthored GELU。
- 按用户优先级 **FULL ANE > 完整性能 > 速度**：C 的结构证据为 **full ANE + parity≈A**；**不单方面判定“达标/不达标”**。1L fp32 62.88 dB≥60、cosine 0.99999970 通过；fp16/4L 用 cosine 与 A/F parity 比较，最终质量判据以 #25/#36 的真实 HF parity 为准。采用前仍需 team-lead/用户显式选择，metadata 在决定前不改。
- **旧资产全部作废、不得引用**：`929f0f69…`/`61663f18…`（~7 dB）与 `382878…`（早期 scale 修复版，已由当前版本取代）。当前唯一有效 C 资产 = `c6b31983…`。
- **决策（team-lead，2026-11-11）**：A（24L layers-only `ba55af2c`）为主交付；C 仅单层 full ANE，作为**可选优化暂不集成**、未采用；B=512/q 阶梯停止；perf 另列、测量暂停。

## 1. 资产与图（当前）

| 项 | 值 |
| --- | --- |
| asset | `research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/layer00_vec_b256_s8192.aimodel` |
| main.mlirb SHA-256 | **`c6b3198302714adc86f6b05d48c38e35ba4afc779b21f41dca5bb7e54c825b22`** |
| 内容 | 真实 layer_00 权重（16 tensors），LN+QKV+VecBlocked(q8192/B256)+O+MLP |
| decomp nodes | **1098** |
| rank | 4 |
| view-like ops | 488 |
| 未融合 liveness | **238.1 MB** |
| residual matmul/reshape/unflatten/tensor_split | 无 |
| asset size | 25.27 MB |
| 导出耗时/RSS | ~14 s / 816 MB |

## 2. Cold load（单进程，preferred Neural Engine，无推理）

| SHA | load_s | RSS | F32 告警 | 拓扑错误 | ANE manifest |
| --- | ---: | ---: | ---: | ---: | --- |
| **`c6b31983…`（当前唯一有效）** | **103.51 s** | **543 MB** | **0** | **0** | **fullyPlacedOnANE / noGPUActivity / ANE_region；ANERegionsHash 非空** |

旧 `382878…` 的 cold 结果仅保留在 `load_382878_superseded.log` 作历史，不得引用。

- 缓存路径：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434/org.python.python/c6b319…/6C51…/model.aimodelx/main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/manifest.plist`
- 系统日志里 1 条包含 "F32 I/Os" 的文本是 `log stream` 的谓词行，**不是**告警；排除后 F32=0、topo=0。
- 速度仅记录，不作采用门槛。

## 2.1 B 全表（C 配置）

| B | 图 | nodes | liveness | cold load | ANE manifest | 状态 |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 256 | 真实 layer_00（当前资产） | 1098 | 238.1 MB | 103.51 s / RSS 543 MB | fullyPlacedOnANE/noGPUActivity/ANE_region；ANERegionsHash 非空 | 已测 |
| 512 | 合成 attention-only | 530 | 337.1 MB | 未测 | fullyPlacedOnANE/noGPUActivity/ANE_region（早期合成图） | 真实 layer 冷测因内存暂停 |
| 1024 | 合成 attention-only | 274 | 606.6 MB | 未测 | fullyPlacedOnANE | **排除：>350 MB** |

- B=512 真实 layer_00 冷测原计划 ~100 s、RSS ~550 MB；执行前检测到 swap **4703.5/5120 MB**、free **416 MB**，按内存规则暂停，改用户裸 Terminal 低内存窗口执行。
- B=1024 仅结构证据，不推荐。

## 3. Parity（S=1024 / valid=896，与 A/B 同构造）

| 层数 | dtype | PSNR (dB) | cosine | max_abs | mean_abs |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | fp32 | 62.88 | 0.99999970 | 0.01779 | 5.40e-4 |
| 1 | fp16 | 59.62 | 0.99999917 | 0.03906 | 7.39e-4 |
| 4 | fp32 | 58.18 | 0.99999911 | 0.01309 | 9.63e-4 |
| 4 | fp16 | 55.88 | 0.99999827 | 0.04688 | 1.19e-3 |

对照 Q-B A 的同 harness 结果：1L fp32 62.98/fp16 59.75；4L fp32 58.35/fp16 56.08。C 与 A 差距 ≤0.2 dB，无 C 特有退化；fp16 均略低于字面 60 dB（A 也一样），cosine 均 ≥0.99999。
输入构造与 `graph-export/qb_parity_check.py` 相同（seed 0、同 hidden/mask/valid，HF 用 extended mask、C 用 additive `(1,S,1,1)`）；hidden 的具体随机值受模型初始化消耗 RNG 影响，跨 harness 严格对拍时以 parity 任务的输入为准。
算法为**精确** online softmax；GELU 为仓库 reauthored 近似（A/B 相同）。

## 4. Root cause 与 selftest 假通过修复

- 根因：`VectorizedBlockedSDPA` 原先把 `1/sqrt(head_dim)` 乘在 `exp` 之后；分子 `p@v` 与分母 `sum(p)` 同乘会抵消，等价于**没有 attention scaling**，与 HF 的 scores 前缩放不一致 → parity ~7 dB。
- 自测假通过：参考实现也漏了 `* dim**-0.5`，与错误实现同构，所以 tiny 自测显示 ~1e-6。
- 修复：scores 先 `* scale` 再 mask/max/exp；参考 `scores = (q@k^T) * dim**-0.5 + mask`；tiny 自测现为 fp32 4.8e-7、fp16 1.2e-3（q64/k128/B32）。
- `vec_blocked_probe.py`/`vec_blocked_matrix.py` 同步修正；此前 ANE 放置结论仍是结构性的，数值需按修复后实现。

## 5. 导出输入构造（供 parity 复用）

- `hidden_states`: f16 `(1,1024,1,8192)`（导出时 `torch.randn`；形状/布局为契约，具体随机值不影响图）。
- `int_mask`: int32 `(1,8192)`；前 7168 为 1，后 1024 为 0（`export-valid=7168`）。
- `attention_mask`（C 资产输入）: f16 additive `(1,8192,1,1)`，`(1 - int_mask) * -40000`，即前 7168 个 key 为 0、后 1024 为 -40000。
- 输出 `out`: f16 `(1,1024,1,8192)`。
- F 生产资产的 layer_00 边界输入是 int32 `(1,8192)`；C 是 additive f16。做 C vs F 时使用同一底层 int_mask。

## 6. 决策状态（2026-11-11）

- A 为主交付（24L layers-only `ba55af2c`，24/24 fully ANE）；C 单层候选、**暂不集成/未采用**。
- B=512 真实冷测与 q 阶梯停止；速度/测量暂停；旧 C SHA 作废记录保留。
- 若未来重新评估 C，需要真实 24L/4L C 资产、最终 parity 与显式选择；当前不继续。

## 6.1 待办 / 边界

- C vs F layer_00 parity 尚未成功：parity 在 2026-11-11 的一次尝试使用 `AIModel.load(asset, opts)` + `load_function` 路径，390.79 s 后抛 `Foundation._GenericObjCError 错误0`、无输出（证据 `parity/results/c_vs_f_layer00_asset_attempt1.failed.json`）。本 C asset 在 `AIModelAsset.load(asset).executable(opts)` 路径 cold 103.51 s / warm 均成功。建议 retry 使用后一路径 + `await fn({...})`，并在裸 Terminal 低内存窗口执行；该失败不作为 C parity 结论。
- 未改生产 builder、未集成、未重建 24L；24L 冷编译未测。
- C 采用前需 team-lead/用户显式选择；决定前 metadata 不改回 full_8192/blocked_vectorized。速度只记录，不作门槛；最终质量判据以 #25/#36 为准。
- tiny 82 节点不 ANE 的红旗仍成立；本结论只对全尺寸（q8192/B256）C 资产。
- 规模依赖机制未证：假设与 ANE region 的最小工作/张量粒度阈值有关，但此前 q 阶梯被 lead 停止，不能引用 partial 结果。需在用户裸 Terminal、单进程、低内存窗口重新做 q=256/512/1024/2048/8192（固定 ctx=8192/B256）后再给机制结论。
- 当前内存状态：swap 4703.5/5120 MB、free 416 MB；已暂停所有 C 重负载。
