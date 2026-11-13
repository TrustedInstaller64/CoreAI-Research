# Task #33：ANE delegate 攻坚与 BlockedSDPA 归因

日期：2026-11-11 · 负责人：ane-compiler · 范围：冷编译/load-only；未跑 8192 推理、未跑性能、未删缓存。

## 0. 结论（先看）

1. **当前真资产（int32 与 additive_f16 两个变体）都没有 ANE 区域，实际由 MPSGraph 承载。** 不得声称 ANE-first。
2. **判据修正**：Core AI 的 ANE 不是独立 `ANE` delegate 目录，而是嵌在 MPSGraph 包 manifest 中。正确标志是：
   - `Package Version/7.0.63/ANERegionsHash[h13g]` 的第二段不是空 SHA-256（空串 SHA = `E3B0C442…B855`）；
   - `Entry Function Attributes` 含 `mps.fullyPlacedOnANE`、`mps.noGPUActivity`、`mps.ane.calleeName`（`…_ANE_region_0_0`）。
   只检查 `main-this-delegates` 下有没有 `ANE/` 文件夹会误判。
3. **根因（最小复现）**：`BlockedSDPA` 的算子序列触发 `ANECCompile()` 失败：`Compiler internal error: Couldn't do topological sort`。
   - 即使缩到 **q=8、ctx=16、block=8**（1512 节点）或 **单 block ctx=16/block=16**（856 节点）、**0 条 F32 I/O 告警**，仍然失败，无 ANE 区域。
   - 因此与 8192 尺寸、B_k、int32 mask、F32 I/O、权重、层数均无关；是 BlockedSDPA 图模式的编译器问题。
4. **可行修复**：把 XLM-R attention 从 `BlockedSDPA` 换成 **`BidirectionalSDPA` + q256 图内 tiling**（32 tiles、全 K/V 8192）。
   - 合成单层（真实几何：1024 hidden、16×64、FFN4096、LN/GELU、S=8192）：11,739 节点、rank 4、未融合 liveness 252.8 MB、cold load **30.36 s**、**0 F32、0 拓扑错误**；
   - manifest **`fullyPlacedOnANE` + `noGPUActivity` + `ANE_region`**，ANERegionsHash 非空 → 该替代路径可 ANE。
   - 4 层 BidirectionalSDPA 串联（q256/k8192）同样 fully-placed，说明多 tile/多层不会破坏 ANE 放置。
5. 当前真资产需要由 #16/#18/#19 修改 builder 后重建，才能获得 ANE；#33 只给出可行路径与证据，不修改生产 builder。

## 1. 冷编译证据（additive_f16 变体）

构建命令（与 RUNBOOK 4 节一致，新输出目录）：

```bash
USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --weights-file downloads/bge-m3/model/pytorch_model.bin \
  --seq 8192 --layers 24 --block-size 1024 --distinct-layer-weights \
  --mask-mode additive_f16 \
  --output-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_additive \
  --overwrite
```

产物：

| 项 | 值 |
| --- | --- |
| bundle | `research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_additive` |
| asset | `…/bge_m3_encoder_fp16.aimodel`（629,744,107 B） |
| `main.mlirb` SHA-256 | `eba6ed1c8c6719e3596c02c9a4cdc8f3a6983769a1165dc1bb334da39034b6aa` |
| 构建 RSS | 2944.7 MB；构建成功 |
| 函数 | 27（embed、mask、layer_00..23、cls） |
| layer 图 | 5504 nodes、rank 4、dtypes 无 int32/F32（fp16 + int64 shape 标量） |
| mask 图 | 11 nodes、int32→f16 additive `(1,S,1,1)` |
| asset storage_types | Float16 311,235,592；Int32 251；UInt32 77；Float32 1；UInt64 1 |

冷 load-only（`check_full_asset.py --preferred ane`，全部 27 函数，无推理）：

- `total_s = 188.4`，进程 RSS `52.0 → 2489.3 MB`；
- `all_functions_load = true`、`function_wiring = true`；
- stderr：`F32 I/Os not supported` = **3**（int32 版为 72）；`Couldn't do topological sort` = **2**；
- `ANECCompile FAILED`（Code=1，底层 Code=22），临时路径 `mpsgraph-951-2026-11-11_18_47_53-...`。

缓存与 delegate：

```
/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434/org.python.python/
  eba6ed1c8c6719e3596c02c9a4cdc8f3a6983769a1165dc1bb334da39034b6aa/
  6C51FA6919A4F15EAE6B61542CD93C721749E1FF8027D62A8EFB22E6C74D4BC0/
  model.aimodelx/main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/
```

manifest：`fullyPlacedOnANE = 0`、`noGPUActivity = 0`、`ane.calleeName = 0`、`ANE_region = 0`；`aneAlignedIO = 27`；`ANERegionsHash` 第二段为空 SHA。

对照（int32 主资产，`main.mlirb` SHA `eeb08e9e…`）同样只有 `aneAlignedIO`，无 ANE 区域。

## 2. 判据：tiny smoke 是 ANE，真资产不是

| 资产 | 图 | nodes | manifest ANE 标志 | ANERegionsHash |
| --- | --- | ---: | --- | --- |
| `smoke`（conv+relu） | 10 | 10 | fullyPlacedOnANE / noGPUActivity / ANE_region | 非空 |
| `bidi_q256_k8192_keyonly` | BidirectionalSDPA | 370 | fullyPlacedOnANE / noGPUActivity / ANE_region | 非空 |
| `bidi_stack4_q256_k8192` | 4×Bidi 串联 | 1465 | fullyPlacedOnANE / noGPUActivity / ANE_region | 非空 |
| `ffn_s8192_exact` | Conv-GELU-Conv | 9 | fullyPlacedOnANE / noGPUActivity / ANE_region | 非空 |
| `norms_s256_const` | LN+GELU | 26 | fullyPlacedOnANE / noGPUActivity / ANE_region | 非空 |
| `blocked_q8_k16_b8_keyonly` | BlockedSDPA 最小 | 1512 | 无 | **空** |
| `blocked_q8_k16_b16_keyonly` | BlockedSDPA 单 block | 856 | 无 | **空** |
| `blocked_q512_k4096_b1024` | BlockedSDPA | 2824 | 无 | 空 |
| `blocked_q8192_k8192_b512/1024/2048` | BlockedSDPA | 10696/5448/2824 | 无 | 空 |
| `stack1/4/8/24` | BlockedSDPA 串联 | 1512…36173 | 无 | 空 |
| **Bidi 全 8192 单层** | LN+QKV+32×Bidi(q256)+cat+O+MLP | **11739** | **fullyPlacedOnANE / noGPUActivity / ANE_region** | **非空** |
| 真资产 int32 / additive | 26 / 27 函数 | 5512 / 5504 per layer | 无 | 空 |

BlockedSDPA 最小复现资产哈希：`0da9976c…`（q8/ctx16/b8）、`dc7466dd…`（q8/ctx16/b16）；两者 stderr 都有 ANECCompile 拓扑错误，F32 告警 0。

## 3. 可行修复：BidirectionalSDPA q256 tiling

探针脚本：`ane-compiler/probe/bidi_layer_probe.py`

结构：

```
hidden (1,1024,1,8192) + key-only mask (1,1,1,8192)
  LayerNorm -> Conv1x1 QKV (3072) -> split Q/K/V
  for tile in 0..31:  BidirectionalSDPA(q=256, key=8192)  # q≤576，不走 chunk
  cat(32 tiles) -> Conv1x1 O -> residual
  LayerNorm -> Conv1024->4096 -> gelu_ane -> Conv4096->1024 -> residual
```

实测：

- 导出：11,739 decomp nodes（raw 6,655）、rank 4、未融合 liveness 252.8 MB、导出 24.1 s、RSS 881 MB；
- 冷 load-only：30.36 s，`load_ok=true`，0 F32、0 拓扑错误；
- manifest：`fullyPlacedOnANE` + `noGPUActivity` + `mps.ane.calleeName` + `ANE_region`；ANERegionsHash 非空；
- 4 层 Bidi 串联：1,465 节点，同样 fully-placed。

代价与契约变化：

- attention 图 11.7k 节点/层（Blocked 5.5k），24 层若整图约 28 万节点；建议 per-layer 24 entrypoints。
- 峰值：单层 attention 序列 32 tiles，每 tile 分数 67.1 MB；#8 实测 Q-B q256/ctx8192 静态 liveness 151 MB（含 softmax），单层整图 252.8 MB。与 Blocked 的 87 MB attention/226.5 MB 层相比更高，但仍远低于 full-score 2.15 GB。
- mask 布局：Bidi 需要 `(1,1,1,S)` key-only；当前 additive mask entrypoint 输出 `(1,S,1,1)`（Blocked 布局）。二选一：
  1. 改 mask entrypoint 输出 Bidi 布局；
  2. 在 layer 内对 `(1,S,1,1)` 做一次 `permute(0,2,3,1)`（16 KiB，代价可忽略）。
- builder 修改点：`coreai-models/python/src/coreai_models/models/ios/xlmr_encoder.py:276`（`XLMRAttention` 的 `BlockedSDPA`）；需要新增 Bidi tiled attention 模式，保持其余 LN/MLP/权重布局不变。属于 #16/#18 的代码改动。
- 数值：Bidi 分块对双向 attention 是精确的（每行独立）；#8 实测 q256 key-only vs full-mask 的 fp16 PSNR 68.7 dB；真实权重 parity 仍需 #25。

## 4. 失败的参数变体（均无效）

| 变体 | 结果 |
| --- | --- |
| additive_f16 mask（去除 layer int32） | 27/27 load；F32 72→3；拓扑失败仍在；无 ANE |
| B_k = 512 / 1024 / 2048（q8192） | 节点 10696/5448/2824；全部无 ANE |
| 单 block（ctx=16/block=16） | 856 节点；仍无 ANE，拓扑失败 |
| 极小尺寸（q8/ctx16/b8） | 1512 节点、0 F32；仍无 ANE，拓扑失败 |
| 移除 int32 cast（additive） | 无效（同上） |
| per-layer / 4-layer / 24-layer 拆图 | 每个 BlockedSDPA 图都无 ANE；拆图不能修复 |

因此：**BlockedSDPA 在当前 runtime/compiler 下不可 ANE 化；不是 B_k、尺寸、cast 或图粒度问题。**

## 5. 给下游的结论

- **Gate C**：当前资产（int32 与 additive）只能以 MPSGraph 运行，不能宣称 ANE；若必须 ANE，需要 builder 改为 Bidi q256 tiling 并重建资产，然后重跑冷 load、parity、perf。
- **#16/#18**：建议新增 `mask_mode=bidi_tiled` / `attention_impl=bidi_tiled`，或直接在 `XLMRAttention` 中按 S 切 32×q256；mask 用 Bidi 布局或图内 permute。
- **#27**：现有 additive 资产（SHA `eba6ed…`）冷编译已被本次写热；独立冷测需新 SHA（builder 改动后的 Bidi 资产即可）。per-layer 图冷 load 约 30 s/层（Bidi 11.7k 节点），24 层需串行约 12 min（未实测）。
- **#25**：Bidi tiled 与 HF 的 parity 是重建后的必测项；本次仅结构/ANE 放置证据。
- **F32 归因**：int32 版 72 条 = 每层 3 条；additive 层图 0 条，剩余 3 条在 int32-input entrypoints（embed/mask）附近（按计数推断，未逐函数计时归因）。

## 6. 未执行

- 未修改生产 builder、未重建完整 Bidi 资产、未跑 8192 推理、未做性能/Instruments、未删除任何缓存。
- 未验证 24 层 Bidi 整图或 24 × per-layer 冷编译总时长。
- 未验证真实权重 Bidi layer 的 parity。
