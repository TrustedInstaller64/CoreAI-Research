# BGE-M3 layers-only ANE bundle 设计（#40）

- 日期：2026-11-11
- 状态：**team-lead 批准作为 FULL ANE 交付路径**；A（Q-B）为主，C（vec-blocked）仅单层候选、暂不采用。
- 依据：`ANE_24L_SCALE_FINDING.md`；24L 全量单资产 `bae130bc…` 无 ANE 区域；24L layers-only `ba55af2c…` 24/24 fullyPlacedOnANE；4L 全量 `74cb65bc…` fully ANE；embed-only `c6b0982b…` 有 region 但非 fully。

## 1. 交付形态

```
bundle/
  metadata.json                 # contract 字段不变 + assets.roles
  bundle_manifest.json
  assets/
    layers.aimodel              # ba55af2c…: mask + layer_00..23（25 entrypoints，24/24 fully ANE）
    embed.aimodel               # embed entrypoint（embedding_table 为图输入；部分 ANE/GPU，用户接受）
    cls.aimodel                 # cls entrypoint；若与 embed 合并为同一资产也可接受
    mask.aimodel                # 可选：f16 (1,S) -> additive f16 (1,S,1,1)，fully ANE
  tokenizer/                    # 现有 3 文件
  word_embeddings_fp16.bin      # 512,004,096 B，SHA 5b33515c…
```

- `layers` 资产是 ANE 声明主体；`embed`/`cls` 资产的 ANE 状态各自记录，不并入“整管线 full ANE”。
- `assets.roles` 的值必须是存在的 `.aimodel` 路径；**runtime 不接受 `"host"`**。CLS 由 `cls` 资产的 `cls` entrypoint 执行；若 embed/cls 合并为同一资产，两个角色可指向同一路径。
- 单 `assets.main` 的旧 bundle 继续可用（向后兼容）。

## 2. metadata

```json
"assets": {
  "main": "bge_m3_encoder_fp16.aimodel",      // 旧单资产模式保留（可选）
  "roles": {
    "embed": "assets/embed.aimodel",
    "layers": "assets/layers.aimodel",
    "cls": "assets/cls.aimodel",
    "mask": "assets/mask.aimodel"
  }
}
```

- `mask` 为可选角色：输入 f16 `(1,S)`、输出 additive f16 `(1,S,1,1)`，manifest fully ANE；host 负责 int32→f16 的 8192 元素转换。缺失时回退到 layers 自带 mask，旧 bundle 兼容。用户已接受 `embed` 走 GPU；ANE 覆盖为 24 层 + cls + mask。**已真机验证（2026-11-12，zh_long）**：mask 输出与 CPU additive max_abs 0.0，全链 dense/hidden 与 3-role 逐字节相同；详见契约 §6。

- roles 值必须存在且为 `.aimodel`；embed 与 cls 允许复用同一资产（两个 entrypoint）。runtime 校验角色唯一、函数清单存在（embed 资产需 `embed`，cls 资产需 `cls`）。

- `contract` 字段不变：`attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、`query_tile_size=256`、`query_tiling=32`、`mask_layout`、`execution_contract=single_call_full_context`、`runtime_query_len=8192`、`graph_granularity=per_layer`。
- 各资产 SHA 写入 bundle_manifest；runtime 只校验 role 存在性/唯一性/函数清单，不硬编码 SHA。
- 不使用 `implementation.json`。

## 3. 运行时编排

- 顺序：`embed`（input_ids/position_ids/embedding_table）→ `mask`（int32→f16 (1,S,1,1)）→ `layer_00..23` → `cls`。
- 跨资产 NDArray 直接传递：hidden 为 contiguous f16 BC1S `(1,D,1,S)`；mask 为 f16 `(1,S,1,1)`；不做拷贝/隐式转换。
- 每个资产独立 preferred-ANE specialization；layers 的 24 层在同一资产内，保持 per-layer entrypoints。
- 失败 fail-closed：角色缺失、函数缺失、dtype/shape 不符、非 contiguous 均报错，不静默回退。

## 4. 验收

1. **ANE**：layers manifest `fullyPlacedOnANE=24`、`noGPUActivity`、`ANERegionsHash` 非空；embed/cls 资产各自记录，不得写整管线 full ANE（除非对应资产也 fully）。
2. **资产级数值**：layers-only 管线（S=8192）vs 24L 全量 `bae130bc…`（MPSGraph 参考），同 hidden/mask；PSNR≥60 dB、cos≥0.99999（同 primitive 参考，不是 HF parity）。
3. **HF parity**：≤512 cross-padding 由 #25/#36 守门；exact 8192 在生成参考前标 UNVERIFIED。
4. **真机**：`--bundle` 指向目录、roles 加载、一次完整推理成功；describe 输出 roles/函数数。
5. **边界**：速度只记录；不因延迟拒绝。

## 5. 分层质量阈值（team-lead 定稿）

- 1L fp32 kernel parity：PSNR≥60 dB + cosine≥0.99999。
- 1L fp16：≥55 dB + cosine≥0.99999；4L fp32/fp16：≥55/50 dB + cosine≥0.9999。
- C vs A/F 同 harness：ΔPSNR≤0.5 dB。
- 最终端到端（#25/#36 vs HF fp32）：CLS cosine≥0.9999、hidden PSNR≥50 dB，dense/sparse/ColBERT 指标单列。
- **验收口径修订（2026-11-12，用户批准）**：24 层 fp16 下 “hidden PSNR≥50 dB / ColBERT token-min≥0.999 vs fp32” 不可达——官方 HF-fp16 参考自身 vs HF-fp32 只有 hidden **43.04 dB**、ColBERT token min **0.9951**（7/511 <0.999）。最终端到端改为 **vs 官方 HF-fp16 参考**的统计口径：dense cos≥0.9999 / max_abs≤0.01 / PSNR≥50 dB；sparse cos≥0.999 / Jaccard≥0.98 / PSNR≥50 dB；ColBERT token-cos **mean≥0.999**、**MaxSim abs diff≤0.001**、max_abs≤0.06、PSNR≥50 dB；per-token min 与 hidden PSNR 仅记录、不作硬门。7 样本（empty/en_short/zh_short/control_chars/rare_han/mixed/zh_long）**全部 PASS**；zh_long ColBERT mean 0.99941、MaxSim diff 2.95e-4。证据 `parity/results/24l_final_hf_gate/judge_fp16_stats_all7.json`；判分命令 `judge.py --mode fp16-stats`。
- 60 dB 不再作为 4L fp16 绝对门槛；理由：F/Q-B/C 的 4L fp16 均 55.9–56.1 dB，属共享 FP16 累积，不是实现缺陷。

## 6. 未决/风险

- ~~独立 embed/cls 资产的 ANE 状态未测~~（2026-11-12 已测：prepost `076960b0…` 的 per-function manifest 显示 `cls` fully/noGPU、`embed` 部分放置；不使用 host CLS）。
- mask entrypoint 有 3 条 F32 I/O 告警（层图 0）；CPU 构造 additive mask 作为后续优化，需重新 cold/ANE 验证。
- 24L layers-only cold ≈635 s、RSS 2.27 GB；冷启动成本需在 CLI 中体现。
- 内部盘紧张时重编译会触发 `Failed to allocate memory for file backing`；构建/冷测前必须检查磁盘。
- A/C：A 已有 24L full ANE 证据；C 仅单层 full ANE，暂不集成。
