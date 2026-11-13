# exact 8192 真实 token 质量结果（2026-11-12）

- 输入：重复 zh_long 文本，HF tokenizer 截断到**正好 8192 个有效 token**（BOS…EOS，无 padding；位置 2..8193）。
- 参考：`ref_exact8192.json`（query-blocked HF-identical forward；block=512；3752.7 s、peak RSS 3.96 GB）。
- 资产：4-role bundle，同一 ids；资产运行 529.06 s（冷特化）+ 随后 34.1 s 热运行（dense_norm 两次一致 1.0004857778549194）。
- 判分：`judge_samepad.json`、`judge_fp16stats.json`、`judge_hidden.json`。

## 结果：FAIL（vs HF-identical 参考）

| 指标 | exact 8192 真实 token | 512 valid + 8192 pad（对照） |
|---|---:|---:|
| dense cos | **0.9981171** | 0.9999611 |
| dense PSNR | 54.34 dB | 71.2 dB |
| sparse cos / common_max_abs | 0.999775 / **0.01373** | 0.999978 / 0.00096 |
| ColBERT mean / min | **0.994057 / 0.4193** | 0.9994117 / 0.9313 |
| ColBERT MaxSim diff | **0.00525** | 2.95e-4 |
| ColBERT PSNR | **49.35 dB** | 59.4 dB |
| hidden PSNR / cos_mean | **23.06 dB / 0.99631** | 32.96 dB / 0.99968 |

## 排除项与归因

- **不是 padding/上下文造假**：8192 个真实 id，无 pad；资产 embeddings 与 HF 在全部 8192 位置一致（PSNR 64.70 dB，前后半段相同）。
- **不是算子落 GPU**：ANE 放置与 512 对照相同；本次运行无新增 fallback 报告。
- **不是 layers 缓存损坏**：用当前缓存跑 512 对照，L20/L22/L23 的 HF(asset_input) vs asset 分别为 **57.72 / 56.85 / 55.76 dB**（正常）。
- **是 8192 真实 token 下的深度相关数值劣化**：同一局部归因在 8192 下为 L00 52.35、L11 54.25、L20 38.23、L22 33.63、L23 **26.08 dB**；且只比较资产层输出 vs HF 单层（输入相同），与参考链无关。
- 解释：512 有效 token 时 8192 个 key 中 7680 个被 mask 成 0，softmax/PV 实际只有 512 个非零项；8192 个真实 token 时全部 key 非零，fp16 attention 累加误差完全暴露，并在深层放大。属于**共享 fp16 实现/累积数值问题**，不是 ANE 放置特有（待 MPSGraph 对照确认是否 ANE 特有）。

## 结论与影响

- Gate C 的 “exact 8192 质量” 从 **UNVERIFIED 变为 FAIL（真实 token）**；不得声称 complete-8192 质量。
- 短上下文（≤512 有效 token，补零到 8192）仍通过 fp16-stats 7/7；检索侧应使用 `retrieval_chunks`（应用层分块）规避全长真实 token 的质量劣化，或另行研究更高精度 attention（可能牺牲 FULL ANE）。

## 证据

- `ref_exact8192.json`、`hidden4l_zh_exact8192.f16`
- `asset/{manifest.json,dense_zh_exact8192.f16,hidden_zh_exact8192.f16,candidate.json,judge_*.json}`
- `layers/`（emb + 24 层 valid-row dumps）、`asset_dump/`（热运行）
- `layer_impl_8192.json`、`layer_impl_8192b.json`
- `control512/`、`control512_layers/`
- `logs/ref_exact8192_retry.log`、`logs/exact8192_parity*.log`、`logs/exact8192_layer_attribution*.log`

## 2026-11-12 修复实验：C（vec-blocked exact online softmax）

### 单层真实权重探针（ANE，fully）
| 层 | Bidi vs HF | C vs HF | C 放置 |
|---|---:|---:|---|
| L00 | 52.35 dB | **58.85 dB** | fully=1/noGPU=1 |
| L11 | 54.25 dB | **57.80 dB** | fully=1/noGPU=1 |
| L23 | 26.08 dB | **54.70 dB** | fully=1/noGPU=1 |

C 单层图 1,098 节点、liveness 238.1 MB、冷加载 84–130 s、推理 0.8 s。

### 打包实验
- **25-function（mask+24L）C 资产**：编译后 **无任何 ANE 区域**（fully=0、region 空）；24L 跑出的质量（dense 0.999884、hidden 30.83 dB）实为 GPU/CPU 回退，不是 ANE。
- **4-layer C 资产**：manifest **fully=4/noGPU=4/region 非空**，但 `load_function` 报 `_GenericObjCError`。
- **单层 C 资产链**：同一进程约 **4 个 ANE 上下文后第 5 个加载失败**（layer_00–03 成功，layer_04 失败；layer_04 单独首次加载正常）。
- **最终可行形态：6 段 × 4 层单层 C 资产，每段独立进程**（`run_c_chain_phased.py`）。每段冷特化约 5.7 min，段间通过 BC1S hidden 文件传递；首段用已有 emb dump，phase 0 输出 vs Bidi layer_03 cos 0.99999。

### 真 ANE C24 exact 8192 结果（6 段链）
| 指标 | Bidi ANE | GPU（同 Bidi 图） | C24 合并（GPU/CPU 回退） | **C24 分段（真 ANE）** |
|---|---:|---:|---:|---:|
| dense cos | 0.998117 | 0.999897 | 0.999884 | **0.999801** |
| dense PSNR | 54.3 dB | 67.0 dB | 66.4 dB | **64.1 dB** |
| ColBERT mean | 0.99406 | 0.999225 | 0.999108 | **0.998734** |
| ColBERT MaxSim diff | 5.25e-3 | 3.28e-4 | 3.73e-4 | **6.80e-4** |
| hidden PSNR | 23.06 dB | 31.28 dB | 30.83 dB | **29.33 dB** |
| sparse common_max_abs | 0.0137 | 0.0234 | 0.0238 | **0.0222** |

### 结论
- C 把 ANE 特有的 attention 误差大幅修掉：exact8192 hidden **23.06→29.33 dB**、dense **0.9981→0.9998**、ColBERT mean **0.9941→0.9987**；与 GPU 的差距从约 8 dB 缩到约 2 dB。
- **仍未过硬门**：dense 0.999801<0.9999、ColBERT mean 0.998734<0.999、max_abs 0.118>0.06、sparse common_max_abs 0.0222>0.01。剩余为共享 fp16 图对 HF 的残差（GPU/合并 C24 也只差 1.6e-5 过 dense 门，且 sparse/ColBERT max_abs 同样超限）。
- 打包约束：C 不能作为单个 24-function 资产上 ANE；每进程约 4 个 ANE 上下文；线性链需要 6 段/24 资产，冷启动约 30–40 min。生产形态需 24 个单层资产+分段编排，或编译器修复。
- 证据：`asset_cchain_phased/{manifest.json,judge_*.json,hidden_*.f16}`、`c_pilot/{c_layers_probe.json,c_layer23_exact8192.json}`、`logs/c_phase_*.log`、`asset-build/bge_m3_layers24_vec_c_*`。

## 2026-11-13 fp16 内部压缩：exact GELU / 分块 LN

| L23 单层变体 | vs HF | ANE 放置 |
|---|---:|---|
| C + tanh GELU（原） | 54.70 dB | fully |
| **C + exact erf GELU** | **55.66 dB (+0.96)** | **fully（1,088 节点）** |
| C + 分块 LN（tanh） | 53.83 dB（-0.87） | fully |
| C + exact GELU + 分块 LN | 55.36 dB（-0.30） | fully |

结论：exact GELU 是净收益；8 段分块 LN 反而变差（编译器已有树形归约，额外拆分引入舍入），不采用。

### C-exact 24 层分段链（真 ANE，6×4）exact 8192

| 指标 | C-tanh 分段 ANE | **C-exact 分段 ANE** | 硬门 |
|---|---:|---:|---:|
| dense cos | 0.9998006 | **0.9998413** | ≥0.9999 |
| dense PSNR | 64.1 dB | 65.1 dB | — |
| sparse cos / common_max_abs | 0.999827 / 0.0222 | 0.999887 / **0.0232** | ≥0.999 / ≤0.01 |
| ColBERT mean | 0.998734 | **0.999146（PASS）** | ≥0.999 |
| ColBERT MaxSim diff | 6.80e-4 | **4.10e-4（PASS）** | ≤0.001 |
| ColBERT max_abs | 0.118 | 0.118 | ≤0.06 |
| hidden PSNR | 29.33 dB | **30.76 dB** | 诊断 |

- exact GELU 带来约 +1.4 dB hidden、dense +4.1e-5、ColBERT mean +4.1e-4；ColBERT mean/MaxSim 已过门。
- 仍失败：dense 差 5.9e-5、sparse common_max_abs 0.0232、ColBERT max_abs 0.118；这些是 worst-case/outlier 指标。GPU 版 C24（dense 0.999884、max_abs 0.118）同样过不了 max_abs，说明剩余是共享 fp16 图残差，不是 ANE 特有。
- 证据：`asset_cchain_exact/{manifest.json,judge_*.json,hidden_*.f16}`、`c_pilot/assets_exact/`、`logs/c_phase_c_phased_exact_*.log`。
