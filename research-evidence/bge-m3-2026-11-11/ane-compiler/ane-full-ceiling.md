# FULL ANE 上限：embedding gather 阻断（2026-11-11）

负责人：team-lead · 目标：验证“所有算子都在 ANE”是否可达 · 生产未改动，全部为 probe。

## 0. 结论

- **24 层 transformer、cls、f16-only mask 图已 full ANE**。
- **embedding word gather 无法 full ANE**：f16 外部表/常量表/2 MB 小表/`index_select` 全部 `fullyPlacedOnANE=0`；int8 fused gather 未能通过编译器。
- 因此整管线 100% ANE 在当前工具链下不可达；剩余唯一非 fully 函数是 `embed`（gather）。

## 1. 已 full ANE

| 对象 | manifest 证据 |
|---|---|
| layers 资产 `ba55af2c…`（24 层） | `fullyPlacedOnANE=24`、`noGPUActivity=24`、`ANERegionsHash` 非空 |
| prepost 中的 `cls` | prepost 2 函数中 1 个 fully；embed-only 单资产 fully=0 → fully 的是 cls |
| **mask-f16 探针**（纯 f16 图，输入 `(1,S)` f16） | `fullyPlacedOnANE=1`、`noGPUActivity=1`、region 非空；`assets/mask-f16_s8192.json` |

- 现网 `mask` entrypoint 是 int32 输入，25 函数中只有 24 个 fully，且 3 条 F32 I/O 告警；换成 f16 图后 fully，但需要 host 把 int32 mask 转 f16（8192 元素）或直接 CPU 构造 additive mask。

## 2. embedding gather 穷举（全部 fully=0）

| 变体 | 资产/图 | 结果 |
|---|---|---|
| f16 外部表（现网） | 27 节点 | region 有，fully=0 |
| f16 表作为常量（512 MB） | 25 节点、liveness 545.6 MB | fully=0 |
| 32k 行常量表（64 MB） | 6 节点 | fully=0 |
| 1024 行常量表（2 MB） | 6 节点 | fully=0 |
| `index_select` lowering | 10 节点 | fully=0 |
| int8 fused gather（原 composite） | 27 节点 | pre-compile 类型签名不匹配 |
| int8 直接 lowering（无约束） | 27 节点 | 可编译，fully=0 |
| int8 直接 lowering + IOSurface（rank-3 / rank-2） | — | `mps.gather_nd` 推断类型 `1x8192x8192` vs 期望 `1x8192x1024`，MPSGraph pass 失败 |
| int8 `iosurface_view` + 标准 `aten.embedding` lowering | 12 节点 | 同一 `mps.gather_nd` 类型错误 → IOSurface 编码与 gather 的 MPSGraph lowering 不兼容 |

关键：**1024×1024（2 MB）表仍 fully=0**，排除“表太大”；是 gather 算子本身无法整图放置。

int8 lowering 细节：
- `coreai-models/.../export/mlir_ops.py` 有 `coreai::fused_dequant_gather_reshape` 的 composite lowering，但默认 converter 未注册；注册后签名检查失败。
- 绕过 composite 直接 `gather_nd + blockwise_shift_scale`，无约束可编译但 fully=0；加 IOSurface/interleave=8（词表 pad 到 250008）后 gather_nd 类型推断错误。

## 3. 证据路径

- `probe/ane_full_probe.py`
- `probe/ane_full_{mask_f16,embed_const,embed_int8,embed_int8_simple,gather_const,gather_small,gather_tiny,gather_index_select}.log`
- `probe/assets/*_s8192.{aimodel,json}`

## 4. 可行动项

1. **embed 显式放 CPU**（推荐产品路径）：24 层 + cls + mask 保持 full ANE，embedding lookup 作为 host 预处理；避免部分放置时可能落到 GPU。
2. **编译器修复**：修正 int8 composite 调用类型或 `gather_nd` 形状推断；这是唯一有机会让 gather 上 ANE 的路径，但属 coreai-torch/MLIR 级工作。
3. **接受部分 embed ANE**：当前 prepost 的 embed 有 ANE region 但非 fully，不能宣称整管线 full ANE。

## 5. FP32 与 ANE 互斥（2026-11-12）

同一 Bidi q256 单层（S=8192、LN+QKV+Bidi+O+MLP）分别以 fp16 / fp32 导出并冷加载，解析 manifest：

| dtype | 节点 | cold load | fullyPlacedOnANE | noGPUActivity | ANERegionsHash |
|---|---:|---:|---:|---:|---|
| fp16 | 11,739 | 29.88 s | **1** | **1** | 非空（region=1、callee=1） |
| fp32 | 11,741 | **1.48 s** | **0** | **0** | **空**（region=0、callee=0） |

- 结论：**FP32 层图在当前工具链下完全没有 ANE 区域**，只能走 GPU/CPU；FP32 与 FULL ANE 互斥。fp32 冷加载 1.48 s 也说明未触发 ANE 编译。
- 外推：任何 fp32 计算算子进入层图都大概率破坏 fully/noGPUActivity；混合精度（fp32 LN/softmax）不是“免费”的精度提升，需要单独探针验证，默认视为会丢失 full ANE。
- 成本参照：编码器权重 fp16 ≈1.14 GB → fp32 ≈2.27 GB；embedding 表 512 MB → 1.02 GB；RSS 约翻倍。
- 现状选择（用户 2026-11-12 已批准）：保持 FP16 + FULL ANE，质量按 vs 官方 HF-fp16 的统计口径验收；FP32 仅作数值参考/诊断路径，不作交付。
- 证据：`probe/fp32_layer_probe.py`、`probe/fp32_layer_probe.json`、`probe/fp32_layer_probe.log`。

### prepost 逐函数 manifest（补充）

缓存 manifest 的 `Entry Function Attributes`：

- `cls_..._0`：`mps.fullyPlacedOnANE` + `mps.noGPUActivity` → full ANE。
- `embed_..._1`：仅 `mps.aneAlignedIO` + `mps.disablePreAllocate`，**无** fully、**无** noGPUActivity → 部分放置，GPU 活动未被排除。
- 因此“几乎全部 ANE、少量 GPU”对应：24 层 + cls + mask 完全 ANE；embed gather 是唯一非 full 函数。
