# #19 BGE-M3 FP16 完整资产 — 结果与证据索引

日期：2026-11-11 · owner：asset-build · 状态：资产构建完成；preferred-ANE load-only 完成；**ANE 驻留未获证**（缓存显示 MPSGraph delegate）。

## 1. 产物（`full_build_hf_fp16/`）

| 文件 | 大小 (B) | SHA-256 |
|---|---:|---|
| `bge_m3_encoder_fp16.aimodel/main.mlirb` | 629,754,162 | `eeb08e9ee406d0b0f68b8ea7c2214f74f6d9ef1dd18a04f5071812e238574c48` |
| `bge_m3_encoder_fp16.aimodel/main.hash` | 32 | `2e8007150e9db688478a91e8c3b3c5a416d2f97ac1d4636990783975d614ac4e` |
| `bge_m3_encoder_fp16.aimodel/metadata.json` | 1,593 | `d3b6687d7d3dddfd0996709521bee92eabd44caa68534a621b15b63f19a5138e` |
| `word_embeddings_fp16.bin`（250002×1×1024 f16） | **512,004,096** | `5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f` |
| `metadata.json`（bundle sidecar，含 tokenizer/weights/table SHA） | 5,166 | `852fdb5c8620fc63e08bdf15341e2838a3607212514eec14389141ecbecf07e7` |
| `tokenizer/tokenizer.json` | 17,098,108 | `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08` |
| `tokenizer/tokenizer_config.json` | 444 | `a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4` |
| `tokenizer/special_tokens_map.json` | 964 | `8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835` |
| `bundle_manifest.json`（19 files） | — | `46c0e20e217bd5bf58937c03803748f595b53f0852216dcc73b1eded88aa5083` |

- 资产目录 629,755,787 B（≈601 MiB）；bundle 合计 **1,158,968,423 B**（≈1.159 GB 十进制）。
- 权重来源：`downloads/bge-m3/model/pytorch_model.bin`，2,271,145,830 B，SHA-256 `b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38`，BAAI/bge-M3@5617a9f6…；391 keys = 389 预期 + `pooler.*` 2，missing/unexpected 均为 0。
- 24 层逐层 FP16 权重各 12,596,224 参数、SHA 互不相同；完整列表见 `full_build_hf_fp16/export_report.json` / `metadata.json`。
- `token_type_embeddings` 保留非零常量行：abs_max **0.1995849609375**，fp16 SHA `4f32d9dddd93ef85a6bc37db9451bf44d04cde8d3e33ccf097544c40fa01cbd7`；position 第 1 行全零；word 第 1 行非零但 pad 被 mask 排除。
- embed 图 int8 节点是 dead 标量 `p_gather_embeddings_zero_point`（shape `()`、users=0）；`embedding_table` 图输入为 **f16 (250002,1,1024)**（导出时断言），表大小 512,004,096 B。
- storage：Float16 311,243,783 / Int32 251 / UInt32 77 / Float32 1 / UInt64 1；三张图 dtypes 均无 Float32/UInt64 → 1×F32、1×UInt64 为 asset 级条目，不在计算图。

## 2. 构建运行事实

- 命令（默认 int32 mask 契约，26 entrypoints）：
  `export.py --weights-file downloads/bge-m3/model/pytorch_model.bin --seq 8192 --layers 24 --block-size 1024 --distinct-layer-weights --output-dir …/full_build_hf_fp16`
- 时间：18:26:23–18:30:44（**261 s**）；其中 mmap+词表 5.44 s、词表写入 3.72 s、convert 42.03 s、save 5.55 s。
- RSS：321 MB → **2489 MB**（ru_maxrss；采样峰值 2424.5 MB）；无 OOM/被杀。free 最低约 56 MB，compressor 峰值 6.25 GB，swap 峰值 3.45/4.00 GB。未并行其他重负载。
- 图统计与 #18 一致：layer 5512 节点、liveness 226.5 MB、rank 4、无 forbidden；embed 50.4 MB；cls 16.8 MB。

## 3. preferred-ANE load-only（26 函数）

- `logs/specialization_report.json`：preferred `Neural Engine`，allowed `[GPU, Neural Engine, CPU]`；**26/26 load_ok**；`total_s=217.8`；RSS 51.4 → **2190.3 MB**。
- stderr：**72×** `F32 I/Os not supported`；**1 个** `ANECCompile() FAILED` 块（块内 2 条 `Couldn't do topological sort` 文本）。该失败未带函数名，MPSGraph 临时目录已删除，无法归因到 embed/layer_XX/cls。
- 26 函数运行先出现的 `manifest_ok=false` 只涉及 3 个仍在追加的日志文件；资产/词表 SHA 当时即匹配，最终 manifest 已修复（见 `full_build_hf_fp16/logs/README.md` §2）。
- `logs/unified_ane.log` 只有 33 B（zsh 内建 `log` 抢占，报 `too many arguments`），这轮没有统一日志。

## 4. 单 entrypoint 常驻测试（Gate B 条件项）

- 命令（已在受控轻量运行中执行一次；可重复）：
  `check_full_asset.py --bundle-dir full_build_hf_fp16 --functions layer_00 --preferred ane --json-out logs/specialization_layer00.json`
- 结果：`load_ok=true`，`load_s=8.964`，RSS 51.8 → **1239.9 MB**，`specialization.total_s=9.02`；stderr 0×F32 / 0×拓扑 / 0×FAILED。
- 解读：per-layer entrypoint 相对 26 函数全载降低常驻约 **950 MB**（2190→1240 MB），但资产/运行时仍有 ~1.24 GB 下限。0 告警是 **OS 缓存命中**（同一 asset 缓存条目，`main-this.odix` mtime 仍为 18:34:39），不是冷 ANE 编译证据。
- `/usr/bin/log stream`（绝对路径，避免 zsh 内建）仅输出 147 B 过滤横幅，无 ANE 条目。

## 5. OS 特化缓存与 ANE 结论

- 缓存：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434/org.python.python/<main.mlirb SHA>/6C51…/model.aimodelx/`（631 MB），本轮新建于 18:31–18:34。
- delegate 产物只有 **`MPSGraph/mpsExecutable.mpsgraphpackage`**，没有 ANE delegate 文件。结合 1 次 ANECCompile 失败：本轮 preferred-ANE 请求最终由 MPSGraph 路径承载，**不能声称 ANE-first / 逐 region ANE 驻留**。
- 缓存按宿主进程命名空间（`org.python.python`、`llm-runner`、`llm-server`、`coreai`）；该 asset SHA 只出现在 `org.python.python` 下。Swift CLI 是否另建命名空间并复用未验证；217.8 s 只能当“Python 进程首次特化”基线，不能当 CLI 冷启动时间。
- 如需 region 级证据：`/usr/bin/log` 未捕获；需 #27 授权的 Instruments/powermetrics/OS trace。

## 6. 验收状态

| 项 | 状态 |
|---|---|
| 真实权重完整性（389/389，pooler 忽略） | ✅ |
| 24 层逐层权重不同、token_type 非零未折叠 | ✅ |
| word table f16 512,004,096 B + SHA | ✅ |
| tokenizer 三个文件打包并记 SHA | ✅ |
| manifest 完整性（最终 19 files） | ✅ |
| 26/26 preferred-ANE load-only | ✅（但见 ANE 边界） |
| F32 I/O 告警 0 | ❌ 72 条（int32 mask 契约已知）；additive_f16 变体未构建 |
| 拓扑排序失败 0 | ❌ 1 个失败块（2 条文本） |
| ANE 驻留/回退证明 | ❌ 缓存只有 MPSGraph delegate；不得声称 ANE-first |

## 7. 复跑/验证命令

```bash
# bundle 完整性（不 AIModel.load）
check_full_asset.py --bundle-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16 \
  --verify-bundle-only --expect-layers 24 --expect-context 8192

# 单 layer_00 preferred-ANE load-only
check_full_asset.py --bundle-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16 \
  --functions layer_00 --preferred ane --json-out …/logs/specialization_layer00.json

# 26 函数全载（重；已在 18:31–18:34 跑过一次）
check_full_asset.py --bundle-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16 \
  --expect-layers 24 --expect-context 8192
```

完整构建/裸 Terminal 回退见 `RUNBOOK.md`；日志逐项索引见 `full_build_hf_fp16/logs/README.md`。

## 8. 交接

- **parity (#25)**：资产 26 entrypoints（int32 mask；无 `mask` entrypoint）、外部 f16 表、position_ids 必须由 runtime 按 HF cumsum 生成；验收必须使用与 `ref-impl/results/bge_m3_reference_fp16.json` 完全相同的 input_ids/mask（FP16 padding 敏感）。
- **perf (#27)**：2190 MB / 217.8 s 是全载基线；layer_00-only 1240 MB / 8.96 s 是缓存命中；CLI 冷/暖未知。不要基于本轮声称 ANE 利用率/驻留。
- **Gate B/C**：若需要 ANE-first，需先消除拓扑排序失败（mask additive 变体、B_k/GELU 矩阵或 region 证据），并重新特化；本轮证据不支持。
