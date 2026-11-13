# #27 BGE-M3 ANE/内存/延迟测量 Runbook

日期：2026-11-11 · owner：perf · 状态：**最终多资产 bundle #42 已就绪；2026-11-12 生产 Swift CLI `--check` 与真实 embed 已 PASS（final sidecar；compute=ANE；infer 16.93–23.85 s、max RSS ≈2.0 GB；post-change `--check` 热缓存 0.09 s / 21 MB）。layers 24/24 fully ANE，prepost 仅 cls fully、embed 部分。正式 powermetrics 基准未跑，速度只记录。**
关联：Gate B 条件性通过（#20）；#19 资产；#32 layer_00 常驻（已完成）；#33 additive-mask/ANE delegate；#34/#38/#39 Bidi tiled Q-B；#36 parity；#37 ANE/perf；#25/#26 parity；#28 文档；#29 审查。

**当前证据（2026-11-11，asset-build/#32/#33；attention-design 基线裁定）**：
- **F 生产 fallback / 延迟参考 = `full_build_hf_fp16`（int32，26 entrypoints，无 mask entrypoint，
  layer 直接 int32 `(1,S)`，`mask_input_dtype=int32`，main SHA `eeb08e9e…`）**。
  `full_build_hf_fp16_additive`（27 entrypoints，mask entrypoint，`eba6ed1c…`）是 #33 冷编译
  **probe 变体，不是生产基线**。两者都无 ANE；报告写 `attention_impl=blocked_mpsgraph`，
  **不得标 ANE/ANE-first**；F 延迟仅作参考，不设硬门槛。
- 两个 F 资产的 delegate manifest 均为 `mpsgraph_only`：`ANERegionsHash[h13g]` 第二段是空串 SHA
  `E3B0C442…B855`，且无 `fullyPlacedOnANE`/`noGPUActivity`/calleeName 字段。两条路径都**不是 ANE**。
- additive 冷编译（#33）实测 27/27 load OK、188.4 s、RSS 52→2489 MB；F32=3、拓扑失败=2、
  ANECCompile FAILED=1。该 SHA 的缓存已被写热；独立冷测需要新 SHA（#35 Q-B 重建）。
- 单层 layer_00 的 8.964 s / RSS 51.8→1239.9 MB 是**缓存命中**；Python 命名空间的 217.8 s 不是
  Swift CLI 冷启动。delegate 归因优先，未出现 ANE region/delegate 前不得写 ANE-first。
- ANE 候选是 **Q-B（Bidi q256 图内 tiling）**：单层 11,739 节点、单层冷 load 30.36 s；24 层
  串行冷 load/特化约 12 min 是**上界估计，不是推理时间**。它由 #34/#35 构建，与当前 F 资产分开测量。
  热推理 8192 完全未测，不得引用 12 min 作为一次 embed 的延迟。

**sidecar freeze 修正（2026-11-12 10:45）**：bundle metadata/manifest 更新为 `8fb081fb…` / `c951970e…`（14 files / 1,158,117,781 B）。`role_assets.prepost.fully_placed_on_ane` true→false（per-function：cls fully/noGPU、embed 部分）；资产二进制未改；静态校验在当前 bundle 重跑 **158 PASS**（`parity/results/static_validation_42_aneclaimfix.json`）。**2026-11-12 10:45 前的 run 使用旧 sidecar SHA**（`1db1aa7b…` / `9182e25f…` / 1,158,117,487 B）；历史 run 日志不改。

本 runbook 只描述测量。它不授予下载、清缓存、Instruments 或扩大模型范围的权限。高负载必须在关闭 **Claude Code Haha** 的裸 Terminal 中运行；助手会话不代跑。

## 0. 会话前置条件

- 完全退出 Claude Code Haha（脚本会检查，发现即拒绝运行）。
- `/Volumes/ExternalCoreLibrary` 已挂载；`~/Library/Caches/coreai-cache` 指向外置盘。
- 接电源；关闭其他内存大户；同一时间只跑一个模型进程。
- 终端需能输入 sudo 密码（仅 powermetrics 使用；脚本不保存密码）。
- #42 的 CLI 首次运行预计明显更长：layers 冷编译上界约 635 s（Python 命名空间实测；CLI 命名空间
  冷条目尚不存在），再加 warm load 与重复推理。整个 #27 窗口预计约 20–45 分钟，以实际输出为准；
  A 阶段若 >300 s 仍会自动停止后续推理（如需要完整冷编译，请用 `--skip-a0` 并接受长时间）。
  与 parity 合并的整窗约 30–65 分钟（不含构建）。
- 2026-11-11 23:07 迁移后状态：`downloads/` 在内部；`deployment/qwen3-0.6b/{models,cache}` 指向外置
  `internal-offload/...`；`research-evidence/`、源码、venv、Release binary 未动；
  `~/Library/Caches/coreai-cache` 仍指外置。perf 只依赖 bundle/tokenizer/binary/cache，路径仍有效。
  内部盘约 6 GiB free、swap free 1.6 GB（核验时）；重负载仍只能裸 Terminal。

## 1. 建议的一次裸 Terminal 合并执行（#33 → parity 编译 → #27 → parity dump/judge）

parity 已提供合并脚本 `research-evidence/bge-m3-2026-11-11/parity/run_bare_terminal.sh`；
其内部顺序是：preflight → `swift build --build-tests`（编译，无模型 load）→ **粘贴的 #27 段** →
静态复核 → `swift test --skip-build --filter BgeParityDumpTests`（一次资产 load）→ host heads/judge。

```sh
cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/parity
# 编辑 run_bare_terminal.sh，把下面两行粘贴到 “# >>> PASTE PERF #27 COMMANDS HERE ... >>>”：
#   cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/perf
#   bash measure_bge_perf.sh
bash run_bare_terminal.sh 2>&1 | tee results/logs/run_bare_terminal.log
```

- A0 默认保留。若 team-lead 指定的是新 SHA（#35 Q-B 重建）且已有冷 layer_00/24 层结果，用
  `bash measure_bge_perf.sh --skip-a0` 避免重复冷特化；#33 实测单层冷编译已接近整资产
  （188.4 s / RSS 2.49 GB），不要在同一新 SHA 上重复 A0。
- 也可以不合并、单独运行 #27（见第 2 节）；但合并脚本提供了统一的编译前置与 gate。
- 每段结束的 gate：`pgrep -f 'coreai embed'` 为空、`sysctl vm.swapusage` 回落、`pgrep -fl powermetrics` 为空。
- 任一段失败即停止，不启动下一段；保留全部日志。
- parity 默认 `PARITY_COMPUTE=ane`、`PARITY_BOUNDARY8192=1`、`RUN_HEAVY_8192=0`、`RUN_CLI_SMOKE=0`；不要在 #27 测 F 资产的同时把 `PARITY_BUNDLE` 指向 #35 Q-B 变体，除非 #27 也对同一变体独立测量。
- parity 的 `run_bare_terminal.sh` 会强制 `PARITY_BUNDLE` 与 `BGE_BUNDLE` 一致（两者都设置且不同则拒绝执行）；合并窗口默认两者都指向同一 F 资产。F parity 结果只用于 MPSGraph 路径数值质量，Q-B parity 归 #36。

## 2. 命令

```sh
cd /Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/perf

# 可选：只做预检，不加载模型（约 5 s）
bash measure_bge_perf.sh --preflight-only

# 正式测量（#32 A0 + #27 A-D）
bash measure_bge_perf.sh

# additive #33 probe 变体（非生产基线；仅作对照）
BGE_BUNDLE=/Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_additive \
  bash measure_bge_perf.sh

# Q-B 新 SHA（等 #35 且 CLI descriptor 定稿后）；输出目录含该 bundle 的 SHA，绝不混算
BGE_BUNDLE=/path/to/qb_bundle bash measure_bge_perf.sh --skip-a0
```

可用参数：

| 参数 | 作用 |
|---|---|
| `--preflight-only` | 检查 app/磁盘/内存/资产/binary `--bundle`，不加载模型 |
| `--no-powermetrics` | 跳过 sudo 与 ANE/GPU/CPU 功耗采样；ANE 证据将不完整 |
| `--skip-a0` | 新 SHA/新命名空间已做过冷 layer_00 或 24 层冷编译时跳过 A0，避免重复冷特化 |
| `--force` | 跳过 CCHaha/内存阈值保护；不建议 |

## 3. 阶段、命令与资源预期

所有命令都由脚本执行；路径固定为 #19 资产：

- bundle：`research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16`
- 词表：`.../word_embeddings_fp16.bin`（512,004,096 B）
- tokenizer：`downloads/bge-m3/model`
- 输出：`research-evidence/bge-m3-2026-11-11/perf/run-<ts>/`

| 阶段 | 实际命令（要点） | 目的 | 预计耗时 | 内存/影响 |
|---|---|---|---|---|
| A0 | `check_full_asset.py --functions layer_00 --preferred ane` | layer_00 load-only；记录 load_s/RSS/编译日志（默认 int32 生产参考；additive probe 用 `BGE_BUNDLE`） | 同命名空间命中时数秒–30 s + 约 1.1 GB 校验；新 SHA 冷编译≈整资产 | #32 在 int32 上缓存命中 8.964 s / RSS 1.24 GB；additive 已有 #33 冷编译缓存 |
| A | `coreai embed --bundle <asset> --check` | CLI `AIModel(contentsOf:)` + descriptor + delegate 扫描；**`--check` 不调用 loadFunction**，是否整资产特化由框架决定 | 未知；可能便宜，也可能触发框架级编译 | 写 Core AI 外置缓存（Python 命名空间条目约 631 MB）；RSS 以 `time -l` 为准 |
| B | 短文本 ×3（每次独立进程） | B-1 是首次真实推理，CLI 在此加载 embed/cls/layer_00..23，`infer=` 可能包含首次 load/specialization；B-2/3 为暖推理 | 3 ×（load + 1 次推理）；B-1 可能明显更长 | 单进程约 2–3 GB（估计） |
| C | `--retrieval-chunks 256` 单块 + 约 5 块 | q256 应用层分块：每块仍是完整 8192 图 | 2 次 load + 约 6 次推理 | 同上；不是模型优化证据 |
| D | 8192 文本 ×3 | F 基线：full-context 单次推理；首跑叠加 60 s powermetrics | 3 ×（load + 1 次推理）+ 采样 | 同上；峰值以 `time -l` 与采样 CSV 为准 |
| 采样 | `powermetrics -i 500 -n 600 --samplers ane_power,gpu_power,cpu_power`（A）；`-i 200 -n 300`（B-1、D-1） | ANE/GPU/CPU 功耗随时间的活动 | A 随 load 结束即停；B-1/D-1 各约 60 s | 需 sudo；采样本身占用很小 |
| 日志/缓存 | `/usr/bin/log stream ... ANECCompile / ANECompilerService / F32 I/Os`；`cache_scan` 在 A0 前、A 后、B-1 后、D 后扫描 asset SHA 的缓存与 delegate 目录 | 编译告警计数、冷/热判定、ANE vs MPSGraph delegate 产物 | 随阶段 | 只读；不改缓存 |

说明：

- 第 A 阶段如果命中已有缓存，load 会明显短于 217.8 s；脚本按实际 `特化完成 Xs` 记录，**不把 217.8 s 当本次冷启动**。冷/热状态以 `cache_before_a0.txt`、`cache_after_check.txt` 的目录/时间差为准。asset-build 已确认 Swift CLI 使用独立宿主命名空间（`coreai`），当前该命名空间下没有本资产条目，所以 A 阶段大概率是 CLI 冷编译；以实测为准。
- delegate 证据：按 #33 更正，解析 `main-this-delegates/.../mpsExecutable.mpsgraphpackage/manifest.plist`，而不是找名为 ANE 的文件夹。脚本记录 `ANERegionsHash[h13g]` 第二段（空串 SHA `E3B0C442…B855` 表示无 ANE 区域）与 `fullyPlacedOnANE`/`noGPUActivity`/calleeName，并给出 `delegate_verdict`。已验证 int32 与 additive（`eba6ed1c…`）均为 `mpsgraph_only`。该证据是编译产物层面的回退迹象，不等同于逐 region 运行时 trace。
- A0 的缓存命中依赖宿主命名空间仍为 `org.python.python`（同一 venv Python）。新 SHA 上 A0 也会冷编译（#33 实测单层冷≈整资产 188.4 s / RSS 2.49 GB），因此新 SHA 用 `--skip-a0`；旧资产保留 A0 作为缓存命中对照。
- F32/拓扑告警：脚本在 A 后与结束时把 `72×F32 I/Os`、`Couldn't do topological sort`、`ANECCompile FAILED` 的计数写入 `warning_counts_*.txt`；应同时引用 A0/A/D 三份日志，不把单一计数外推到全部函数。
- per-function 冷编译归因尚未就绪：check_full_asset 的子集加载会命中 Python 缓存；真正的 per-layer 冷编译变体/归因由 #33（ane-compiler）负责。本脚本不声称“全局或局部回退”，只记录 CLI 冷编译的 delegate 总览。
- 每个阶段都是独立进程；短/q256/8192 的 load 时间分别记录，不混为一次进程内测量。
- **CLI 的 `load=` 只覆盖模型初始化/descriptor，`--check` 不调用 loadFunction**（runtime-cli 2026-11-11 确认）。首次真实推理 B-1 才会加载 embed/cls/layer_00..23；因此若 A 没有触发整资产特化，冷编译时间与内存会计入 B-1 的 `infer=`。报告必须把 B-1 与 B-2/3 分开，并用 `cache_after_check`/`cache_after_first_infer` 的差异判断编译发生在哪一步。
- bundle 内已有 tokenizer（runtime-cli 已加入并核对 SHA）；脚本仍显式传 `--tokenizer` 作为固定回退，两者等价。
- q256 是检索侧分块（应用层）；每个 chunk 仍右 pad 到 8192，因此 per-chunk 延迟预期接近 F，不能写成“整篇等价”或“q256 加速”。
- 脚本不删除、不清理共享缓存；首次访问可能触发新的特化缓存写入。外置盘当前约 111 GB 可用，脚本要求 ≥20 GB。
- 不做 `asitop` 交互界面；不做 Instruments（需另行授权）；不做 region 级驻留结论。

## 4. sudo 与系统影响

- `sudo -v` 只在开始时询问一次密码，用于 `powermetrics`；密码不写入日志/文件。
- `powermetrics` 以 root 运行固定时长；A 阶段窗口上限 5 分钟（load 结束后尝试停止），B-1/D-1 各约 60 秒。
- 内存 watchdog 只在 free <64 MB 连续 5 次时 TERM **脚本自己的 coreai 子进程**；不触碰其他进程。
- 若 sudo 不可用或拒绝，脚本自动降级为 `--no-powermetrics` 等价行为并继续推理测量；ANE 证据需标注缺失。

## 5. 产物与口径

`run-<ts>/` 下：

- `environment.txt`：OS/Xcode/binary SHA/资产/词表/tokenizer/磁盘/内存。
- `a0_layer00/report.json` + `logs/ane_compile_a0.log`：A0 load_s、RSS、编译日志。
- `phase_check.{stdout,stderr}` + `logs/ane_compile_check.log`：26 函数 load、`特化完成 Xs`。
- `phase_short_{1..3}`、`phase_q256_single`、`phase_q256_multi`、`phase_8192_{1..3}`：stdout 向量、stderr `tokens=/truncated=/padded=/load=/infer=/compute=` 或 `chunks=/infer_avg=`。
- `powermetrics_check_*.txt`、`powermetrics_infer_*.txt`：ANE/GPU/CPU 功耗时间序列（需与 `run.log` 的 START/END 时间对齐）。
- `monitor_*.csv`：系统 free/inactive/compressor/swap 与 coreai RSS（1 s 采样）。
- `cache_before_a0.txt`、`cache_after_check.txt`、`cache_after_first_infer.txt`、`cache_after_infer.txt`：asset SHA 的缓存目录、大小、`*.aimodelx`，以及 `main-this-delegates/.../manifest.plist` 中的 `ANERegionsHash`/`fullyPlacedOnANE`/`noGPUActivity`/calleeName 与 `delegate_verdict`（`mpsgraph_only` / `ane_fields_present`）。
- `warning_counts_after_check.txt`、`warning_counts_after_first_infer.txt`、`warning_counts_final.txt`：A/B-1/D 之后按来源统计的 F32/拓扑/ANECCompile 计数。
- `logs/infer_first.log`：B-1 的 coreai/ANE/MPSGraph 统一日志。
- 每个 phase 的 stderr 同时包含 `/usr/bin/time -l` 的 maximum resident set size。

报告口径：

- 延迟：CLI 内部 `load=` 与 `infer=`。**`load=` 不含 `loadFunctions`**；若 A `--check` 未触发整资产特化，则 B-1 的 `infer=` 会包含 embed/cls/layer_00..23 的首次加载/编译，不能当纯推理延迟。报告必须分列：
  - B-1：CLI 首个真实调用（可能 = 首次函数加载 + 首次推理）；
  - B-2/B-3：同输入的暖推理（首热/重复的代表值）；
  - C/D：各自进程的 load 与 infer；chunk 模式另有 `infer_avg`。
- 内存：单进程 `maximum resident set size` + 系统采样；不把子进程与系统编译器内存相加成“模型唯一占用”。A0 的缓存命中值（8.964 s / 1.24 GB）只作对照。
- ANE：`compute=ANE` 只是 **requested preferred**；必须结合 cache/delegate 产物、powermetrics 时间窗与统一日志。没有任何一条可以单独证明 ANE-first 或逐 region 驻留。

## 6. ANE 证据分级（报告必须标注等级）

| 等级 | 证据 | 可表达 | 不可表达 |
|---|---|---|---|
| E0 | CLI `compute=ANE` / preferred 选项 | 请求了 ANE 偏好 | 实际使用 ANE |
| E1 | 26 函数 load 成功 + ANECompilerService 编译日志/告警（含 `ANECCompile` 失败、`F32 I/Os`） | 系统尝试了 ANE 编译，且有明确失败项 | 推理在 ANE 上执行 |
| E1b | 缓存 `model.aimodelx`/delegate 目录中只有 MPSGraph 包、无 ANE delegate（或反之） | 该次编译产物层面存在/缺少 ANE delegate | region 驻留、运行时每个算子走 ANE |
| E2 | powermetrics 在推理窗口出现 ANE 功耗/活动相对 idle 的上升，且与进程时间对齐；同时记录 GPU/CPU 功耗 | 该采样窗口观察到 ANE 活动 | 算子占比、无 GPU/CPU 回退、所有输入一致 |
| E3 | OS trace / Instruments + 模型时间线逐 region 对应（**未授权，本次不做**） | 采样期间的设备落点 | 未来输入/版本永远相同 |

已知：`#19` 的 26/26 load 成功伴随 72 条 `F32 I/Os not supported` 与 2 条 `Couldn't do topological sort`/1 条 `ANECCompile FAILED`；#33 的 additive 冷编译也仍有 F32=3/拓扑=2/ANECCompile=1，且 delegate manifest 为 `mpsgraph_only`。因此 F 与 additive 资产的结论是“MPSGraph 路径”，不能声称 ANE-first；ANE 候选 Q-B 需等 #35 新 SHA 的冷编译与 delegate 扫描（#37）。

## 7. 基线与采用规则（2026-11-11 用户优先级裁定）

- **用户优先级：FULL ANE > 完整性能（full 8192 + FP16 + 质量；数学精确的图内 tiling 可接受）>
  速度。** 速度只记录，**不作为采用/拒绝门槛**；不得为速度牺牲 full ANE。F/MPSGraph 仅在没有
  full-ANE 路径时作 fallback。
- **F/BlockedSDPA 已确认无法 ANE；对 F 的 #27 测量暂停。** F 生产参考资产是 int32
  `full_build_hf_fp16`（`eeb08e9e…`，26 entrypoints）；additive `eba6ed1c…` 只是 #33 probe。
  F 实测延迟只在将来需要时作为 MPSGraph 参考，不作为 ANE 基线；不得用 F 的 MPSGraph 延迟
  冒充 ANE 基线。脚本默认指向 int32 生产参考资产，仅为保留参考能力，**当前不执行**。
- **目标资产 = #42 最终多资产 bundle**：
  `research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16/`
  - roles（4）：embed/cls→`assets/prepost.aimodel`，layers→`assets/layers.aimodel`，
    mask→`assets/mask.aimodel`；无 assets.main/host/implementation.json。unique paths=3；
    role_assets function counts 2/25/1。
  - main SHA：layers `ba55af2c…`（25 funcs，cold 635.304 s，RSS 51.8→2271.95 MB，3 F32/0 拓扑，
    manifest fullyPlacedOnANE=true/noGPUActivity=true，24/24）；prepost `076960b0…`（embed+cls，
    cold 0.784 s，RSS 51.8→103.5 MB，0 F32/0 拓扑；per-function：cls fully/noGPU、embed 部分，
    资产级 fully 标志来自 cls）；mask `defe278a…`（1052 B，entrypoint `attention_mask_f16`→`additive_mask`，
    manifest fullyPlaced ANE/noGPUActivity/region=1，probe load 0.53 s/RSS 408.6 MB）。
  - tokenizer 3 文件 SHA 已校验；词表 512,004,096 B / `5b33515c…`；manifest **14 files** /
    `c951970e…` / **1,158,117,781 B**；metadata SHA `8fb081fb…`；verification.json 全 true。
    2026-11-12 10:45 sidecar freeze 后，`role_assets.prepost.fully_placed_on_ane` 已修正为 false
    （per-function：cls fully、embed 部分；资产二进制未改）；10:45 前的 run 使用旧 sidecar SHA。
    独立 manifest 校验 14/14 SHA/大小全过（`perf/run-20261111-215013/manifest_verify_mask_role.json`；**旧 sidecar 历史**）。当前 bundle 以 `parity/results/static_validation_42_aneclaimfix.json` 的 **158 PASS** 为准；如需新 manifest verify 需另跑。
  - 新增 mask dtype 字段：`mask_entrypoint_input_dtype=int32`、
    `layer_mask_input_dtype=fp16_additive`（旧 `mask_input_dtype=fp16_additive` 保留）；资产未动。
    runtime-cli 自历史 Release 21:50:54（当前已被 00:25:44 替换）起这些字段为**纯信息**：parser 不读取，也不做加载期一致性校验；
    mask 行为完全由 asset descriptor 决定（mask entrypoint int32 `(1,S)` → f16 `(1,S,1,1)`，
    layer 输入 f16 `(1,S,1,1)`）。perf 只记录，不校验三者一致。
  - **静态 preflight（00:25:44 Release）已通过**：roles 4 键（embed/layers/cls/mask）、unique paths=3、
    role_assets 2/25/1；metadata `8fb081fb…`、manifest `c951970e…`（14 files / 1,158,117,781 B）、
    table/tokenizer 一致；独立 manifest 14/14 SHA/大小全过。未 load/describe。
    （历史）cache 命中当时只在 `org.python.python` 命名空间，CLI `coreai` 命名空间没有条目；
    后续真实 CLI 运行已建立 `coreai` 条目。
  - **真实 CLI 运行（2026-11-12，final sidecar `8fb081fb…`）**：
    - `--check`：旧 sidecar 冷特化 656.2 s / peak RSS 1.97 GB；**post-change（final sidecar）热缓存
      0.0 s 特化、wall 0.09 s、max RSS 21 MB（load-only）**。
    - 真实 `coreai embed --bundle <bundle> "Hello world"`：**PASS**；`compute=ANE`、`tokens=4
      padded=8192 dim=1024 layers=24 normalized=1`、load 0.0–0.1 s、infer **16.93–23.85 s（3 次）**、
      wall 21–24 s、max RSS ≈2.0 GB（2,036–2,056 MB）、peak footprint ≈1.0 GB；dense vs HF `en_short`
      **cos 0.9999864 / max_abs 0.0009766 / PSNR 75.76 dB**（两次运行逐位一致）。
    - 前两次真实 embed（554 s / 908 s）为 **mask 特化缓存损坏**（`Foundation._GenericObjCError`）；
      归档 `coreai-cache-archive/` 下 mask 条目并重新特化后恢复（冷 0.198 s / 热 0.012 s），**不要删除缓存**。
      一次 `tokens=5` / cos 0.775 异常未复现，待观察。证据：`parity/results/logs/swift_cli_embed*`、
      `cli_tok_{1,2}.*`、`swift_cli_check_postchange.log`、`swift_cli_embed_incident_2026-11-12.md`。
  - F（int32 生产参考）延迟仅作 MPSGraph 参考；**速度只记录，不作为采用/拒绝条件**。
  **metadata 裁决 A（team-lead 2026-11-11，B 已撤销）**：权威源 = bundle sidecar
  `metadata.json → contract`，写 `attention_impl=bidi_tiled`、`attention_query_mode=query_tile`、
  `query_tile_scope=in_graph`、`query_tile_size=256`、`query_tiling=32`、`runtime_query_len=8192`、
  `execution_contract=single_call_full_context`、`mask_layout`。其余契约：
  `graph_granularity=per_layer`、`mask=key_only_additive_f16`、
  `mask_layout=boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)`。
  `.aimodel` 内嵌 creator metadata 非权威镜像（可为旧 F full_8192），不因 mode 差异 fail closed；
  只交叉校验 name/kind/context/entrypoints。**parser 必须接受 query_tile**；runtime-cli
  tests→Release，启动前核对时间戳/strings。**不使用 `bundle/implementation.json`。**
  需分别测：
  1. **首次冷 load（含特化）**：per-layer 冷 30.36 s、24 层串行约 12 min 是**冷 load 上界**，
     不是推理时间；
  2. **warm-cache load**；
  3. **重复热运行**的端到端 8192 `infer`（2026-11-12 已有 3 次真实 CLI 运行：16.93 / 20.96 / 23.85 s；仍非正式 powermetrics 基准）。
  三段各自独立 powermetrics 窗口（正式基准未跑）；不得把 12 min 当一次 embed 的推理时长告知用户。
- **采用门槛（用户优先级 2026-11-11）**：**FULL ANE + 完整性能质量达标**。
  - ANE 结构：MPSGraph manifest 的 `ANERegionsHash`（非空 ANE 区域）与
    `mps.fullyPlacedOnANE`/`mps.noGPUActivity`/`ANE_region` 字段；不看 delegate 目录。
  - 质量：full 8192 + FP16 + PSNR ≥ 60 dB、cosine ≥ 0.99999（#36/#25）。
  - **Q-B A 与 C 均按“full ANE + 质量”评估**；C 修复后 parity 达标可优先于 Q-B。
  - **当前状态**：Q-B A 真权重**单层**已 fully ANE（保留）；4L vs HF fp16
    PSNR=56.08 dB / cosine=0.9999983，低于 60 dB 质量门槛；24L 未测。
  - **中间 parity（非最终）**：分进程 layer_00 资产对资产（layers-only `ba55af2c` vs full
    `bae130bc`）PSNR=58.88 dB / cos_mean=0.99999863 / max_abs=0.042969；严格 60/0.99999 FAIL
    （差 1.12 dB），50 dB PASS。parity 判定这是 ANE vs MPSGraph 引擎差异，**不是 HF parity，
    也不是最终 #42 管线结果**；不计入 #27 采用门槛。最终 parity 以 #36 对 #42 bundle 的结果为准。
  - **#27 不启动**，等 team-lead 对最终 #42 管线与 parity 的 GO。
  - **延迟只记录，不作为采用或拒绝条件**；不得为速度牺牲 full ANE。
- 应用层 q256 分块不是 q256 图优化，不能替代上述判定。

## 8. 与 #33 / #34 / #35 / #36 / #37 / #25 / #26 的顺序协调

- 优先级（architect-lead 2026-11-11）：delegate 归因优先，性能数字其次；未出现 ANE region/delegate 前
  不得写 ANE-first，也不得把 F/MPSGraph 延迟称为 ANE 基线。
- #33 已完成：additive 变体（`eba6ed1c…`）冷编译 188.4 s / RSS 2489 MB / 27/27 load，但
  delegate manifest 仍是 `mpsgraph_only`，且该 SHA 缓存已写热。独立冷测必须等 #35 的新 SHA。
- **固定顺序（metadata 裁决 A 2026-11-11）**：~~runtime-cli parser tests→Release~~ **已完成**
  （最新二进制 `.build/out/out/Products/Release/coreai`，2026-11-12 **00:25:44**，11,620,968 B；
  strings `external mask asset`×1、`assets.roles`×2、`query_tile`×8、`implementation.json`×0；
  mask dtype 字段 parser 不读取；suite 39/39（原始日志 `parity/results/logs/swift_test_2026-11-12.log`：
  39 tests / 5 suites passed，2 skipped，exit 0）。21:50:54 为历史 Release，
  已被 00:25:44 替换）→
  #42 多资产 bundle 已就绪并静态 preflight 通过 → #27 冷编译/延迟/内存（裸 Terminal）→
  #36 parity。Q-B 识别读 `metadata.json → contract` 的 `attention_impl=bidi_tiled`/
  `attention_query_mode=query_tile`/`query_tiling=32`；**不使用 implementation.json**。
  新 stderr 会提示“首次 infer 含 embed/cls/24 层串行加载”。
- **split bundle（#41 `assets.roles`）**：已按 runtime-cli 的预期 schema 扩好 preflight（合成
  layout 无 load 测试通过；真实 schema 到达后再复核）：
  - `assets.roles` 必须含 `{embed, layers, cls}`，可选 `mask`，不得有其它键；所有值必须是已存在的
    `.aimodel` 路径；**任何 role 的 `"host"` 一律拒绝**；允许 embed==cls（#42 prepost 复用）；
    存在 roles 时 `assets.main` 可缺省/被忽略。
  - 角色函数清单在顶层 `metadata.json.role_assets`（#42：layers=[mask,layer_00..23] count=25，
    prepost=[embed,cls] count=2）；顶层 `contract.entrypoints` 只覆盖 layers。
    `assets/*.aimodel/metadata.json` 是资产内嵌 full-8192 镜像，不是 entrypoint sidecar。
  - 词表：优先 `weights.embedding_table.file`（相对 bundle 根）→ `assets.embedding_table` →
    `word_embeddings_fp16.bin`/`embedding_table.f16`/`word_embedding.f16`/`embedding_table.bin`；
    校验 512,004,096 B、f16、shape `[250002,1,1024]`。
  - **A0 自动跳过**（`check_full_asset.py` 只接受单 `.aimodel`）；cache/delegate 扫描覆盖
    所有 `main.mlirb` SHA（embed、layers），不是只看一个。
  - 预期 describe（#42，runtime-cli 静态格式；descriptor 行需 load 后确认）：
    `roles: embed=prepost.aimodel layers=layers.aimodel cls=prepost.aimodel mask=mask.aimodel
    (unique resolved paths=3)`、`roles: embed[1], layers[25], cls[1], mask[1]`、
    `kind: embedding (BGE-M3 XLM-R)`、
    `contract: query_tile / single_call_full_context`、`graph: per_layer, layers=24, S=8192`、
    `dtype: fp16; token_type=constant_row_nonzero`、
    `compute: ANE (requested preferred; no explicit CPU fallback)`、
    `hidden: float16 [1,1024,1,8192]`、
    `layer mask: f16 additive via external mask asset (attention_mask_f16→additive_mask, 1,S,1,1)`、
    `cls output: cls_embedding float16 [1,1024]`。实际文本以裸 Terminal `--check` 为准。
  - 真实 split load 仍只在裸 Terminal 执行；单资产 F/Q-B 调用与 stderr 字段不受影响。
- 后续路径：
  1. #34/#38 实现 Bidi tiled q256 attention；#35/#39 用真实权重重建新 SHA 的 24 层资产。
     **Q-B 默认 A 形态**（27 entrypoints，mask entrypoint f16 `(1,S,1,1)`）；**C 候选**
     （`ane-compiler/probe/vec_blocked_matrix.py`，精确 full-8192 向量化 blocked、fully ANE）
     等 #34 对比/用户裁决，与 A 产物的测量分开记录，不混算。可复用探针（仅形状/判据参考，
     非真实权重）：`ane-compiler/probe/bidi_layer_probe.py`。
  2. **Q-B 测量前置**：#42 bundle 已就绪且静态 preflight 通过；真实 `--check`/describe 与推理
     仍需裸 Terminal + team-lead GO；不在助手会话内 load。preflight 已确认 roles/table/tokenizer；
     独立 manifest 校验 11/11 文件 SHA/大小全部匹配（metadata-only 修正后 total 1,158,115,895 B，
     manifest `4cdaeb59…`；`perf/run-20261111-215013/manifest_verify.json`）。#42 的 cls 用
     prepost（embed==cls 同资产），不使用 host；实际 describe 文本待裸 Terminal 输出。
     - mask entrypoint **不是阻塞**：A（27 entrypoints，mask f16 `(1,S,1,1)`）与 B（26 entrypoints，
       layer 直接 int32 `(1,S)` + 层内转换）都被现有 runtime 支持；只有混合形态不支持。A/B 由
       #34/#35 的 ANE 证据决定，mask 形态本身不需要 runtime 扩展。
     - **metadata parser 已就绪**：runtime-cli Release 19:08:06（11,552,136 B；strings
       `query_tile`/`query_tile_scope`/`in_graph`/`bidi_tiled`；33/33 tests）已接受最终 A
       的 Q-B contract；F legacy full_8192 仍合法。`.aimodel` creator metadata 非权威，
       仅交叉校验 context/name/kind/entrypoints；**不使用 implementation.json**。
  3. #37 对新 SHA 做冷 load（含特化）+ delegate manifest 扫描（`ANERegionsHash`/`fullyPlacedOnANE`），
     确认有 ANE 区域后再做 warm-cache load 与重复热运行；冷/热分开报告。
  4. #36 对 #42 final bundle 做 dense/sparse/colbert parity（PARITY_BUNDLE 与 #27 BGE_BUNDLE
     强一致）；采用门槛是 **FULL ANE 结构 + 质量（PSNR/cosine）达标**；速度只记录，不作采用/
     拒绝条件。中间的 layer_00 资产对资产 58.88 dB 结果不是最终 #42/HF parity，仅作引擎差异参考。
- **冷编译与缓存口径（architect-lead）**：整资产只做**一次冷跑**；新 SHA 的缓存目录在测量后
  一次性 rename 到外置归档（如 `/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache-archive/<SHA>/`），
  **不删除、不碰旧 F 缓存、不按层移动缓存**。逐函数 load 明确标注为 warm。冷编译的 powermetrics
  建议 60 s 短窗（脚本 A 阶段已改为 60 s）；完整 12 min 冷过程用 RSS/ps + 统一日志记录，不拉长
  powermetrics。测前按用户要求告知命令/时长/资源；Instruments 另行申请。
  5. **F/BlockedSDPA 测量已暂停**（用户 pivot）。仅在用户另行要求时，F 延迟才作为 MPSGraph
     参考单列；它不是 ANE 基线，也不与 Q-B 结果混算。
- 合并窗口（若 team-lead 选择现在跑 F 基线）仍按：parity 预编译 → #27（`BGE_BUNDLE` 指定 F 资产）→
  gate → parity dump/host heads/judge；Q-B 需要单独窗口（可能明显更长）。
- 每段 gate：`pgrep -f 'coreai embed'` 为空、`sysctl vm.swapusage` 回落、无遗留 powermetrics。
- parity 段预计 8–20 min；峰值 RSS 估计 2.2–3.0 GB；输出到
  `research-evidence/bge-m3-2026-11-11/parity/results/ane_dump/`、`results/candidate_full.json`、
  `results/judge_cross_pad.json`、`results/logs/`。parity 不用 sudo/powermetrics/asitop，不与 #27 采样重叠。
- 若资产在测量前再次变更，本 runbook 顺延；旧 run 目录保留但不作为新资产结论。

## 9. 失败处理

- 任何阶段非零退出：脚本停止后续阶段；保留 `run-<ts>/`。
- 内存 watchdog 触发：记录触发时间与 RSS，停止实验；不要在同一会话重试，先让用户确认系统稳定。
- powermetrics 启动失败：推理继续，报告标注 E2 不可用。
- 不删除缓存、不重试重负载、不并行启动 parity。
