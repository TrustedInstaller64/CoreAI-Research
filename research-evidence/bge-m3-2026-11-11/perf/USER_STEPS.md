# BGE-M3 Q-B 测量：用户操作短版（2026-11-11 pivot）

目标资产：**#42 最终多资产 bundle**
`research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16/`
（roles: embed/cls→prepost，layers→layers，mask→mask；ANE manifest fullyPlaced 24/24；00:25:44 static preflight 已通过，未 load）。
F/BlockedSDPA 测量已暂停，只作 MPSGraph 参考。**当前不要运行**；等 team-lead GO。
Q-B 识别读 `metadata.json → contract` 的 query_tile 字段，不使用 implementation.json。

1. **准备**：完全退出 Claude Code Haha；接电源；确认 `/Volumes/ExternalCoreLibrary` 已挂载；开裸 Terminal。

2. **粘贴 Q-B 两行**：编辑 `research-evidence/bge-m3-2026-11-11/parity/run_bare_terminal.sh`，
   在 `# >>> PASTE PERF #27 COMMANDS HERE ... >>>` 处粘贴 team-lead 提供的两行（示意）：
   ```sh
   cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/perf
   BGE_BUNDLE=/Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16 \
     bash measure_bge_perf.sh --skip-a0
   ```
   然后运行：
   ```sh
   cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/parity
   bash run_bare_terminal.sh 2>&1 | tee results/logs/run_bare_terminal.log
   ```

3. **sudo 一次**：脚本开始提示一次密码，仅用于 powermetrics，不保存；不想采样则改用
   `BGE_BUNDLE=... bash measure_bge_perf.sh --skip-a0 --no-powermetrics`（ANE 证据标注不完整）。

4. **时长/资源**：#42 的 layers 冷编译在 Python 命名空间实测 **635.304 s**，RSS 峰值约 2.27 GB；
   CLI 命名空间尚无冷条目，预计首次运行也要接近 10 min 量级，再加 warm load 与重复推理。
   整个 #27 窗口预计 **20–45 分钟**（与 parity 合并约 30–65 分钟）；单进程串行、峰值约 2.5 GB+，
   可能写外置特化缓存；Ctrl-C 可停，脚本只终止自己的 coreai 子进程。
   每段 gate：coreai 退出、swap 回落、无 powermetrics。

5. **门槛与口径**：用户优先级 = **FULL ANE > 完整性能（full 8192 + FP16 + 质量）> 速度**。
   采用门槛 = **full ANE 结构 + 质量达标**（manifest `ANERegionsHash` +
   `fullyPlacedOnANE`/`noGPUActivity`/`ANE_region`；PSNR≥60 dB、cosine≥0.99999，由 #36 判定）。
   **速度只记录，不作为采用/拒绝条件**；不得为速度牺牲 full ANE。F/MPSGraph 仅在无 full-ANE
   路径时作 fallback；F 的延迟（int32 生产参考 `full_build_hf_fp16`）不是 ANE 基线；F/Q-B 不混算。
   启动前确认二进制时间戳 ≥**00:25:44** 且 strings 含 `external mask asset`/`query_tile`/`assets.roles`、
   #42 bundle/main SHA 与 parity 的 `PARITY_BUNDLE` 一致（都要指向同一 #42 bundle）；
   不使用 implementation.json。

结束后保留 `research-evidence/bge-m3-2026-11-11/perf/run-<ts>/` 与 `parity/results/`，不要删除。
