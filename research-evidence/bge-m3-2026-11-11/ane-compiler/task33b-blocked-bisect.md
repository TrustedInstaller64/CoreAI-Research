# Task #33 追加：BlockedSDPA 算子级二分与向量化修复候选

日期：2026-11-11 · 负责人：ane-compiler · 触发：coreai-export 建议在 pivot 前做算子级二分 · 全部 tiny/合成图，无完整模型、无推理、无性能跑分。

> **重要限定（红旗）**：向量化 blocked 的 ANE 结果**只在全尺寸图成立**（q=8192、ctx=8192、B=256/512/1024，以及整层 B=256）。tiny q=8/ctx=16/B=8（82 节点）**没有** ANE 区域。不得把本文件结论外推为“该 primitive 一定 ANE”；必须用真实权重全尺寸单层、4 层串联重复验证 manifest 判据后才能采用。
>
> 规模依赖的机制尚未证实；一次 q 阶梯探测（固定 ctx=8192/B=256，q=256→8192）被 team-lead 因与 Bidi 冷编译并行而停止，**未产生可用证据**，不得引用。需在 Bidi A/B 完成、收到 GO 后按顺序单独重跑。
>
> B=1024 的未融合 liveness 为 **606.6 MB**，超过 350 MB 门禁 → 候选排除；保留 B=256（202.4 MB）与 B=512（337.1 MB）。

## 结论

1. `BlockedSDPA` 的失败**不是** online-softmax 数学本身：把同样的精确 online-softmax 链（含 `maximum/full/exp/sum/div/p@v`）单独导出，**fully-placed on ANE**。
2. 失败与**每个 head 的 Python 展开循环 + 跨 block 递推/two-pass 全局 max** 的组合有关：
   - MHA per-head 循环 + 精确 online 递推 → ANECCompile 拓扑失败；
   - MHA per-head 循环 + 精确 two-pass（先全局 max，再 exp/sum/p@v）→ 仍失败；
   - MHA per-head 循环 + 每 block native `softmax`（**非精确**，跨 block 无统一归一化）→ fully ANE；
   - 去掉 per-head 循环、把 16 个 head 作为 bmm 的 batch 维、保留精确 online softmax → **fully ANE**（见下）。
3. 修复候选（**可选，不改变已定的 Bidi tiled A 裁决**）：全 head 向量化 blocked attention。它保持 full q=8192、key 分块、精确 online softmax、mask 布局仍为 `(1,S,1,1)`，但图只有 274–1042 节点，远小于 Bidi q256 tiling 的 11,739 节点。

## 证据：per-head 循环变体

| 变体（q8/ctx16/block8） | nodes | ANE 区域 | 说明 |
| --- | ---: | --- | --- |
| 纯 online-softmax 链（无 head 循环） | 63 | ✅ fully | 含 maximum/full/exp/sum/div/bmm |
| 1 head + 原始 Blocked 结构 + online | 103 | ❌ | 拓扑失败 |
| 16 head + 原始结构 + online | 1512 | ❌ | 拓扑失败 |
| 16 head + 去掉 tensor_split/mask cat/q cat + online | 1512 | ❌ | 拓扑失败 |
| 16 head + 原始结构 + native per-block softmax | 1160 | ✅ fully | 非精确 |
| 16 head + two-pass 精确全局 max（原始结构） | 1848 | ❌ | 拓扑失败 |
| 16 head + two-pass（去结构简化） | 1752 | ❌ | 拓扑失败 |

因此 `tensor_split`/`cat`/squeeze/slice 不是单独元凶；精确跨 block 归一化在 per-head 展开循环中才触发编译器问题。

## 证据：全 head 向量化 blocked attention

实现（`probe/vec_blocked_probe.py`、`probe/vec_blocked_matrix.py`）：

```
q,k,v (1,1024,1,S) -> 每 head (1,H,Q,D)/(1,H,ctx,D)
for key block B:
  s = qh @ kh_block^T + mask           # (1,H,Q,B)
  m_new = max(m, s.max(-1)); p = exp(s-m_new)*scale
  den = den*corr + p.sum(-1)
  o = (o*prev + p @ v_block)/den
```

实测（S=8192，H=16，D=64，q=8192，mask key-only `(1,S,1,1)`）：

| 变体 | nodes | 未融合 liveness | ANE manifest |
| --- | ---: | ---: | --- |
| vec-blocked B=1024 | **274** | **606.6 MB（>350 MB，排除）** | ✅ fullyPlacedOnANE / noGPUActivity / ANE_region |
| vec-blocked B=512 | **530** | 337.1 MB | ✅ fully |
| vec-blocked B=256 | **1042** | 202.4 MB | ✅ fully |
| vec-blocked 整层（LN+QKV+attention+O+MLP，B=256） | **1094** | 238.1 MB | ✅ fully |

对照：Bidi q256 tiling 整层 11,739 节点、liveness 252.8 MB、fully ANE；BlockedSDPA 单层 5504 节点但无 ANE。

- 向量化变体的分数块大小：q8192 × B × 16 heads × 2 B。B=256 → 67.1 MB；B=512 → 134 MB；B=1024 → 268 MB。与 Bidi q256 tile 的 67.1 MB 相同（B=256）。
- 精确性：跨 block 使用标准 online-softmax；无近似。数学上与 full softmax 等价（与 #8 的 BlockedSDPA 同一递推，只是 head 维从 Python 循环改为 bmm batch）。
- mask：仍是 `(1,ctx,1,1)`，不改变 #15 的 int32→`(1,S,1,1)` 契约；这是相对 Bidi 的一个优势。
- 注意：tiny q8/ctx16/b8 的向量化版本（82 节点）没有 ANE 区域；全尺寸 274–1042 节点才 fully ANE。说明该判据对极小图不稳定，结论只对全尺寸成立。

## 候选门禁（C；用户优先级 FULL ANE > 完整性能 > 速度）

延迟/cold 时间只作信息记录，**不再作为采用或拒绝门槛**。C 采用前必须满足：

1. **全 ANE**：真实权重单层、4 层串联、24 层 per-layer 重复 `fullyPlacedOnANE` / `noGPUActivity` / `ane.calleeName` / `ANE_region`，`ANERegionsHash[h13g]` 第二段非空；0 F32、0 拓扑错误；rank 4。单层 `c6b31983…` 已通过（cold 103.5 s、RSS 543 MB、1098 节点、liveness 238.1 MB）；4L/24L manifest 仍待重复。
2. **质量（最终判据待定）**：1L fp32 62.88 dB≥60、cosine 0.99999970 通过；fp16/4L 与 A 同基线（C 1L 59.62/4L 55.88；A 59.75/56.08；cosine 均 PASS）。**不单方面写“达标/不达标”**；最终以 #25/#36 的真实 HF parity 为准。C 是精确 online softmax + reauthored GELU；C vs F 待 parity 任务补齐。
3. **红旗与规模机制**：tiny 82 节点不 ANE 仍成立；结论只对全尺寸。规模依赖机制未证（q ladder 因并行被停止，不得引用 partial log；待 GO 后单独顺序重跑）。
4. **B 表**：B=256 202.4 MB/1042 节点；B=512 337.1 MB/530；B=1024 606.6 MB/274 → 超 350 MB 目标，排除。
5. **决策**：C 的结构证据为 full ANE + parity≈A；是否优先于 Q-B 由 team-lead/用户在最终 parity 判据后**显式选择**，当前不单方面判定。决定前 metadata 不改回 full_8192/blocked_vectorized，#15/A 语义不变。

参考实现：`probe/vec_blocked_reference.py`（自测 fp32/fp16 小形状、BC1S、mask `(1,S,1,1)`）；矩阵探针：`probe/vec_blocked_matrix.py`；真实 layer_00 单层探针与报告：`c_pilot/c_pilot_check.py`、`c_pilot/REPORT.md`。

## 建议（不改变 A 裁决）

- 维持 team-lead 最终裁决 A：Bidi tiled q256 为主契约，#34/#35/#37 继续。
- 若 #38 pilot 允许 A/B 之外再做一个低成本对照，建议把“vec-blocked q8192/B=256”加入：它是**精确**算法、full_8192、节点数少 10×、mask 布局不变；若真实权重单层冷 load + parity 通过，可能显著降低 24 层冷编译时间（预计远低于 ~12 min）。这需要新 primitive/包装与 #38 owner 决策，不由本任务实施。
- 若不做该对照，Bidi tiled 仍是已证 ANE 的路径，本文件只作为后续优化备选与失败归因记录。

## 未执行

- 未改生产 builder；未构建真实权重 vec-blocked 资产；未测其冷 load 时间；未做 parity/性能；未跑 8192 推理。
