# 47k teacher 任务的 NUMA 并行运行说明（Windows）

日期：2026-12-01  
适用脚本：`gen_teacher_hf_docs.py`（Windows HF FP32 full-8192 teacher）  
目标：不要让一个 PyTorch 进程只落在一个 NUMA 节点；改为**每个 NUMA 节点一个 worker**，各 worker 绑核、绑本地内存、处理互不重叠的文档分片。

> 这份说明只覆盖 teacher 生成。`train_pooler.py` 的 500 篇训练只有数秒到数十秒，不需要 NUMA 改造；Mac 上的 MPS chunk 编码也不适用。

## 1. 原则：不要用一个进程跨节点

对 8192-token 的 FP32 encoder 前向，瓶颈通常是内存带宽。让一个进程的线程跨 NUMA 节点、或让权重分配在节点 0 而线程跑在节点 1，会引入远程内存访问，可能比单节点更慢。

Windows 还会给进程一个 preferred NUMA node / ideal node；即使把 affinity 放宽到两个节点，调度器也可能继续把线程留在原节点。单纯“放宽 mask”不等于跨节点利用。每个节点一个进程、各自本地 first-touch，才是可靠做法。

正确做法：

```text
NUMA node 0 ── worker 0 ── 本地模型副本 + 本地激活 ── docs [0, N/2)
NUMA node 1 ── worker 1 ── 本地模型副本 + 本地激活 ── docs [N/2, N)
...
merge_teacher_shards.py ── teacher_dense_all.npz
```

每个 worker：

- 启动时先设置自己的 processor affinity，再启动 Python；Python 子进程继承该 mask；
- 只使用本节点的 CPU 和本地内存；
- 用 `--start/--limit` 处理自己的文档区间；
- 用不同的 `--final-tag` 写 `teacher_dense_N<node>.npz`；
- 逐篇 `.npy` checkpoint 共享同一 `vectors` 目录，文档 id 不重叠，可断点续跑。

## 2. 先诊断拓扑

在 Windows 上运行：

```powershell
cd Z:\CoreLibrary\CoreAI\docagg
powershell -NoProfile -ExecutionPolicy Bypass -File .\diagnose_numa.ps1
```

重点看：

- `Win32_ComputerSystem.NumberOfLogicalProcessors`：总逻辑 CPU；
- `Win32_NumaNode`：`NodeNumber`、`NumberOfProcessors`、`ProcessorMask`；
- `processor_groups` 与 `numa_node X: group=... mask=...`：kernel32 报告的 processor group 归属。若 `processor_groups > 1`，先停下来确认；
- 当前 Python 进程的 `affinity`：如果只有一个节点的位，说明被限制在一个节点/processor group；
- 计划任务 `CoreAI-Teacher47k` 的状态。

如果 `Win32_NumaNode` 不可用，或返回的 mask 与预期不符，可以在启动时显式传入 mask。

## 3. 先 dry-run

```powershell
cd Z:\CoreLibrary\CoreAI\docagg
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_teacher47k_numa.ps1 -TotalDocs 47412 -DryRun
```

它会打印每个节点的 `mask / threads / start / limit / tag`，不会启动任何进程。确认：

- worker 数等于 NUMA 节点数；
- 每个 `start/limit` 连续且不重叠；
- 每个节点的 mask 非 0；
- `threads` 不超过该节点逻辑 CPU 数。

## 4. 停止旧任务（保留 checkpoint）

先预览：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\stop_teacher47k.ps1 -WhatIf
```

再实际停止：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\stop_teacher47k.ps1
```

它会：

1. 停止计划任务 `CoreAI-Teacher47k`；
2. 读取 `teacher47k_fp32\teacher47k_numa_*.pid` 和旧的 `teacher47k_*.pid`；
3. 只停止 **PID 存在、进程名是 python、命令行包含 `gen_teacher_hf_docs.py` 和 `teacher47k`** 的进程；
4. 不按名称批量杀 python，不影响其他项目。

已完成的 `vectors\<id>.npy` 会保留；重启时脚本会跳过有效 checkpoint，损坏/半写的 `.npy` 会按 shape/finite 检查被删除并重算。

## 5. 启动新任务

### 方式 A：手动前台运行（推荐先这样验证）

```powershell
cd Z:\CoreLibrary\CoreAI\docagg
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_teacher47k_numa.ps1 -TotalDocs 47412
```

它会等待所有 worker 结束，然后自动调用 `merge_teacher_shards.py`。

### 方式 B：重新注册开机自启任务

`register_teacher47k_task.ps1` 现在默认使用 NUMA launcher：

```powershell
cd Z:\CoreLibrary\CoreAI\docagg
powershell -NoProfile -ExecutionPolicy Bypass -File .\register_teacher47k_task.ps1
```

如果想回到旧的单 worker：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\register_teacher47k_task.ps1 -Launcher run_teacher47k_service.ps1
```

任务运行中不能直接重注册；先执行第 4 步停止。

## 6. 监控

- 任务管理器 → 性能 → CPU：应看到 **每个 NUMA 节点都有负载**；
- `teacher47k_fp32\teacher47k_numa_launcher.log`：拓扑、分片、启动/退出；
- `teacher47k_fp32\teacher47k_numa_N<node>.log/.err`：每个 worker 的 Python 输出；
- `teacher47k_fp32\vectors`：`.npy` 数量逐步接近 47,412；
- `Get-CimInstance Win32_Process -Filter "Name='python.exe'"` 或 `diagnose_numa.ps1`：每个 python 的 affinity 应对应一个节点。

### 6.1 通过 SSH 启动，然后断开

不要直接这样跑完就断开：

```text
ssh user@host "powershell -File Z:\CoreLibrary\CoreAI\docagg\run_teacher47k_numa.ps1"
```

Windows OpenSSH 可能在会话结束时终止该会话的进程树；它不等同于 Linux 的 `nohup`。前台 launcher 和 Python 可能一起停止。已完成 `.npy` 不会丢，但任务会停。

可靠方式：让 **Task Scheduler** 持有进程。

```powershell
# SSH 内执行一次；等脚本打印 State=Running 后再断开
powershell -NoProfile -ExecutionPolicy Bypass -File .\register_teacher47k_task.ps1
```

任务已注册后，也可以用：

```powershell
schtasks /run /tn CoreAI-Teacher47k
```

Task Scheduler 在 session 0 运行任务，SSH 断开不影响它。重连后检查：

```powershell
Get-ScheduledTask -TaskName CoreAI-Teacher47k | Select-Object TaskName,State
Get-ScheduledTaskInfo -TaskName CoreAI-Teacher47k | Select-Object LastRunTime,LastTaskResult
Get-Content .\teacher47k_fp32\teacher47k_numa_launcher.log -Tail 20
```

如果旧任务仍指向 `run_teacher47k_service.ps1`，先按第 4 节停止，再重新注册；否则 `schtasks /run` 启动的还是单 worker 版本。

## 7. 合并

launcher 在所有 worker 退出码为 0 后自动合并：

```text
teacher_dense_N0.npz + teacher_dense_N1.npz + ... -> teacher_dense_all.npz
```

手工合并或排查：

```powershell
Z:\CoreLibrary\CoreAI\venv\Scripts\python.exe .\merge_teacher_shards.py `
  --inputs .\teacher47k_fp32\teacher_dense_N0.npz .\teacher47k_fp32\teacher_dense_N1.npz `
  --out .\teacher47k_fp32\teacher_dense_all.npz `
  --expected 47412 `
  --manifest .\teacher47k_fp32\teacher_dense_all_manifest.json
```

`--expected 47412` 会检查是否有缺口；有缺口时先重跑 worker（checkpoint 续跑），再合并。

## 8. 调参

| 参数 | 作用 |
|---|---|
| `-ThreadsPerNode 16` | 所有节点统一线程数；默认用 `Win32_NumaNode.NumberOfProcessors` |
| `-NodeThreads 16,16` | 每节点不同线程数 |
| `-NodeMasks "0x0000FFFF","0xFFFF0000"` | 自动检测不可用/不准确时，显式指定每节点 CPU mask |
| `-UseKmpAffinity` | 额外设置 `KMP_AFFINITY=granularity=fine,compact,1,0`；先测再决定 |
| `-NoAffinity` | 只分片、不绑核，用于对照或诊断 |
| `-TotalDocs 47412` | 跳过启动时的 948 MB JSONL 行数统计 |
| `-DryRun` | 只打印计划，不启动 |

线程数建议：先按每节点逻辑 CPU 数跑一次，记录每 worker 的 `forward=` 日志；如果 SMT 争用明显，再把 `-ThreadsPerNode` 降到物理核数。不要一次同时改 mask、线程数和批大小，否则无法归因。

## 9. 回退

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\stop_teacher47k.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\register_teacher47k_task.ps1 -Launcher run_teacher47k_service.ps1
```

旧的 `run_teacher47k_service.ps1`、`run_teacher47k_dual.ps1`、`run_teacher47k_fp32*.ps1` 均保留，未删除。

## 10. 已知限制

- **未在本机执行**：这些脚本在 macOS 上编写，无法验证 Windows 上的 `Win32_NumaNode`/`ProcessorAffinity` 行为。先在目标机跑 `diagnose_numa.ps1` 和 `-DryRun`，再正式启动。
- **>64 逻辑 CPU**：Windows 会分 processor group；`Process.ProcessorAffinity` 是 group 相对的，无法从当前 group 指向另一个 group。launcher 现在会在 `NumberOfLogicalProcessors > 64` 时**直接报错退出**，不再尝试。`diagnose_numa.ps1` 会报告 `processor_groups` 和每个 NUMA node 的 group/mask；若确实 >64，需要按 processor group 拆分 worker 或使用 group-aware launcher（当前脚本未实现 `STARTUPINFOEX` group affinity）。
- **源文件 id 唯一性**：worker 按行分片，`vectors/<id>.npy` 以文档 id 命名。若语料有重复 id，不同 worker 会写同一文件。当前 manifest 记录 `unique_ids=47,412`；替换语料时先确认。
- **S4U 与 Z:**：计划任务用 `S4U` 时可能看不到映射盘。现有任务已经在用 `Z:`；如果新任务启动即失败，先检查任务会话里 `Z:` 是否可见。
- **内存**：每个 worker 加载一份 FP32 BGE-M3（约 2.3 GB 量级，按模型实际为准），N 个节点约 N 份；确认每节点本地内存足够。
- **磁盘/页缓存**：多个 worker 读同一个 948 MB JSONL；通常由页缓存吸收，但首次冷读可能争用。必要时把 JSONL 放到本地 NVMe。
- **扩展性不是线性**：内存带宽、SMT、热降频、Windows 调度都会影响；用每 worker 的 `forward=` 和总耗时对比，不要只看 Task Manager 的占用率。
- **绑核 ≠ 一定本地内存**：Windows 还有 preferred NUMA node / ideal processor。当前脚本在 Python 启动前设置 process affinity，并让每个 worker 自己加载模型，目标是让 first-touch 落在本地；但这不是硬保证。若两个节点都有 CPU 负载但吞吐没有提升，下一步应显式设置 `SetThreadIdealProcessorEx` 或用 `start /node` 设置 preferred node，再对比远程/本地内存访问。
- **电源计划 / core parking**：如果绑核正确但部分核心仍空闲，检查 Windows 电源计划与 core parking。脚本不自动修改系统电源设置；这属于用户明确的系统变更范围。
- **优先级**：launcher 沿用 `BelowNormal`，避免影响机器上的其他工作。专用机器若确实要更高优先级，应作为一次明确的资源策略变更单独处理。
- **不要声称已完成**：只有实际跑完并合并出 47,412 条、norm≈1 的 `teacher_dense_all.npz`，才能写“47k teacher 完成”。

## 11. 本机实测（2026-12-01，Delta-me13）

- 机器：Inspur SA5212M5，2×Xeon Gold 6138，**80 逻辑 CPU**，2 个 **processor group ×40**。
- 节点映射：`group0 = NUMA0`、`group1 = NUMA1`，mask 均为 `0xFFFFFFFFFF`；`Win32_NumaNode` 在此系统上不可用，实际映射来自 kernel32 `GetNumaNodeProcessorMaskEx`。
- 因此 `run_teacher47k_numa.ps1` 的两道保护都会触发：先因 `Win32_NumaNode` 不可用而报错；即使手动传 `-NodeMasks`，也会因 `NumberOfLogicalProcessors > 64` 硬失败。**这台机器需要 group-aware 启动器**。
- 实测 `SetThreadGroupAffinity` + `Process.Start` 不能把子进程强制放进单个 processor group（子进程仍为 groups 0+1）；正确方向是 `CreateProcess` + `STARTUPINFOEX` 的 `PROC_THREAD_ATTRIBUTE_GROUP_AFFINITY`。
- 当前 47k teacher 是用户确认的例外：旧 `run_teacher47k_service.ps1` 在 Task Scheduler/session 0 中运行，47,412 篇已完成 43,555 篇（2026-12-01 12:55 +08）；**保持运行至完成，不停止、不重注册**。未来新任务再按上述 group-aware 规则部署。
