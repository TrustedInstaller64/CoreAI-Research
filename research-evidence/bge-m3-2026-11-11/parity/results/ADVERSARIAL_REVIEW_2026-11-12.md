# BGE-M3 交付包对抗性审查记录（2026-11-12）

- 任务：#29
- 方式：独立只读审查（复核 SHA、manifest、judge 数字、文档一致性；不加载模型/编译器）+ reviewer 复核告警。
- 结论：**无阻断性证据错误遗留**；1 个 High 已修复并重新校验，其余为文档口径或引用问题，已修正或标注为历史。

**2026-11-12 复核更正（addendum）**：656.2 s 属旧 sidecar `1db1aa7b…`，final sidecar post-change 为 cache-hit 0.0 s；测试为 39 passed + 2 skipped（`loadOnlyInterfaceCheck`、`dumpReferenceSamples`）；会话内 CLI embed 无 bundle/Release SHA 绑定，canonical #43 待裸跑；本结论不覆盖这些证据归因修正。

## 1. 审查发现与处置

| # | 级别 | 发现 | 处置 |
|---|---|---|---|
| 1 | High | bundle `role_assets.prepost.fully_placed_on_ane: true` 与 per-function manifest 矛盾（仅 `cls` fully/noGPU，`embed` 部分） | **已修复**：metadata 改 false，新增 `fully_placed_functions:[cls]` / `non_fully_placed_functions:[embed]`；资产二进制未改；metadata `1db1aa7b…`→`8fb081fb…`、manifest `9182e25f…`→`c951970e…`、total `1,158,117,487`→`1,158,117,781` B；静态校验重跑 **158 PASS / 0 FAIL**（`static_validation_42_aneclaimfix.json`） |
| 2 | Medium | contract §6 历史条目仍写 prepost fully / 156 PASS / 38/38 / Gate C pending，与后续记录矛盾 | 已标注为“历史记录/已被 2026-11-12 记录取代”，保留原数字并指向新记录 |
| 3 | Medium | “唯一非 full 是 embed” 未限定范围 | 已限定为**外部 mask role 路径实际使用的 entrypoints**；layers 自带 int32 mask entrypoint 仍非 full 但交付路径不使用 |
| 4 | Low | 合并候选 `candidate_all7.json` 标注“4-role outputs”，但 zh_long 来自 3-role 602 s 运行 | 已改为准确来源，并注明与 4-role 输出逐字节相同（`compare_vs_3role.json`） |
| 5 | Low | perf 记录两处引用来源不准（mask 0.53 s/408.6 MB、4L 534 MB、13.6 s） | 已改为 bundle metadata / `ANE_24L_SCALE_FINDING.md` / `parity/REPORT.md` 与逐层日志 |
| 6 | Low | “最差样本 zh_long” 对 dense 不成立（dense 最小是 control_chars 0.9999492） | 交付文档已限定为 sparse/ColBERT 最差样本 |
| 7 | Low | layers-only 设计文档 §6 说独立 embed/cls ANE 状态“未测” | 已更新为实测结果（cls fully / embed 部分） |
| 8 | — | 39/39 tests 只有二手记录 | 原始日志已生成：`parity/results/logs/swift_test_2026-11-12.log`（39 tests / 5 suites，**2 skipped：`loadOnlyInterfaceCheck`、`dumpReferenceSamples`**，exit 0；未绑定 Release SHA） |
| 9 | — | reviewer 告警：审查期间 sidecar 被改写（10:45），旧 SHA 证据失配 | 确认该改写为**权威修正**；静态校验已在新 bundle 重跑；活文档更新新 SHA；历史日志不改 |

## 2. 复核通过的关键证据

- Bundle：3 个唯一资产 SHA、roles、词表 SHA、tokenizer SHA、14 files 与总字节、manifest 逐文件 SHA 全部一致（新 sidecar）。
- 质量：`judge_fp16_stats_all7.json` 复算 7/7 PASS；zh_long dense 0.9999611、sparse 0.999978、ColBERT mean 0.99941165、MaxSim 2.9510e-4。
- padding：HF-512 与 HF-8192-padded 的 heads/hidden 逐比特一致（hidden SHA `40a751fa…`）；same-pad 与 cross-pad token-min 相同（0.9313445）。
- 逐层：emb 64.79 → L09 47.17 → L11 41.40 → L12 36.24 → L23 32.96 dB；GELU 变体贡献约 1–2 dB/层。
- fp16 噪声地板：HF-fp16 vs HF-fp32 final hidden 43.04 dB、ColBERT min 0.9951、MaxSim 1.24e-4。
- FP32 探针：fp32 单层 fully=0/noGPU=0/无 ANE region；fp16 fully=1/noGPU=1。
- 生产 CLI：**旧 sidecar `1db1aa7b…`** 的 `--check` 656.2 s（RSS 1.97 GB，历史）；final sidecar 的 post-change check 为**热缓存 0.0 s 特化、wall 0.09 s、RSS 21 MB**（load-only）；真实 embed 为**支持证据**（会话内、归档 mask 缓存后；未绑定 bundle/Release SHA；canonical #43 待裸跑），infer 16.93–23.85 s、compute=ANE、peak RSS ≈2.0 GB，与 HF en_short dense cos 0.9999864 / max_abs 0.0009766 / PSNR 75.76 dB。

## 3. 残余风险（不阻断交付，需在文档/后续跟踪）

1. **mask 特化缓存脆弱**：Python 与 Swift CLI 均出现过 `Foundation._GenericObjCError`；归档 mask 缓存（`coreai-cache-archive/`）并重新特化后恢复（冷 0.198 s / 热 0.012 s）。部署需保留该恢复步骤；不要删除缓存。
2. **exact 8192 有效 token 质量**：仍 UNVERIFIED；zh_long 仅验证 512 valid + 8192 pad（padding 效应为零）。
3. **byte 一致性异常未复现**：一次 CLI 运行报 tokens=5、向量 vs 参考 cos 0.775；随后两次同命令 tokens=4 且 cos 0.9999864。列为待观察。
4. embed 非 fully ANE（用户已接受）；sparse/ColBERT 头为 host CPU FP16。

## 4. 证据路径

- `parity/results/static_validation_42_aneclaimfix.json`
- `parity/results/24l_final_hf_gate/{judge_fp16_stats_all7,judge_samepad_8192,judge_hidden_samepad_8192,judge_vs_fp32,judge_hidden_vs_fp32}.json`
- `parity/results/padded_ref_8192/padding_effect.json`
- `parity/results/layer_dumps/{compare_layers,layer_impl_attribution,layer_impl_variants,hf_fp16_vs_fp32_layers}.json`
- `ane-compiler/probe/fp32_layer_probe.json`
- `parity/results/logs/swift_cli_embed_{live,live_retry,live_retry2}.log`、`cli_tok_{1,2}.{vec,meta}`、`swift_cli_embed_incident_2026-11-12.md`
- `parity/results/logs/swift_test_2026-11-12.log`（原始测试日志；39 tests / 5 suites，2 skipped，exit 0；未绑定 Release SHA）
