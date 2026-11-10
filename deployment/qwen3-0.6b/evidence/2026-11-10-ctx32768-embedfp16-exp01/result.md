# 2026-11-10 ctx32768 纯 FP16 embedding 首次加载实验

## 问题与范围

- 要回答的问题：完整 28 层 Qwen3-0.6B、FP16 计算、**纯 FP16 embedding**、`compression none`、ctx32768 的静态 bundle，能否在 M1/16 GiB 上完成导出并首次加载到 `/ready`。
- 当前任务允许的阶段：本地离线导出、首次加载、最小请求验证；用户接受极慢的编译/特化。
- 明确不在本次范围：40960/128k、权重量化、网页、CLI、性能跑分、ANE 算子级归因、长上下文正确性。
- 验收条件：导出 metadata 正确；服务达到 `/ready`；加载日志显示 52 个函数；最小短请求返回结构正确；ctx256 不受影响。

## 固定条件与变化

- 硬件：Apple M1，16 GiB（17,179,869,184 bytes）。
- 系统：macOS 27.0.1 build 26A434；Xcode 27.2 build 27B52。
- 依赖：coreai-core 1.0.0b3、coreai-torch 0.4.3、coreai-opt 0.3.0、coreai-models 0.1.0。
- 源模型：Qwen/Qwen3-0.6B，revision c1899de289a04d12100db370d81485cdf75e47ca。
- 唯一变化：`max_context_length=32768`，`--disable-embedding-quantization-ios`；其他保持 FP16、`--compression none`、iOS static shape。
- 导出线程：4（OMP/OpenBLAS/VECLIB 均为 4），`nice -n 10`。
- 导出输出名：`qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01`。
- 加载：直接运行现有 `llm-server`，`--variant static-shape --port 8766 --no-thinking --max-tokens 8 --temperature 0.0 --max-queue-depth 1 --verbose`。

## 预算与执行

- 新增下载：0；全部使用现有本地权重、wheel 与 HF 离线缓存。
- 导出开始：2026-11-10 10:36:02 +08:00。
- 导出完成：2026-11-10 10:38:47 +08:00；`Export complete`。
- 导出 dry-run 已确认 `disable_embedding_quantization: True`、`max_context_length: 32768`、`compression: none`、`compute_precision: float16`。
- 加载开始：约 2026-11-10 10:39:05 +08:00。
- 加载停止：约 2026-11-10 10:44:41 +08:00；总约 5 分 36 秒。
- 停止原因：达到计划保护阈值，而不是正常加载完成。

## 结果与证据

### 导出

- 墙钟时间：**157.91 s**。
- 最大 RSS：**4,799,774,720 bytes**（约 4.47 GiB）。
- 峰值 physical footprint：**7,835,065,304 bytes**（约 7.30 GiB）。
- swaps：**0**。
- 新 bundle 总字节：**1,243,107,821 bytes**。
- `main.mlirb`：1,231,679,356 bytes。
- 顶层 metadata：`max_context_length=32768`、`compression=null`、`embedded_tokenizer=true`。
- 与 ctx256 对比：ctx256 总字节 1,050,931,926，`main.mlirb` 1,039,503,499，均未被修改。

### 首次加载

- 加载日志先探测到 **52 个函数**，结构为 `chunkedStatic(batchSize: 16)`。
- 随后停在 `PreparedModelAsset: Preparing ...` 阶段；没有出现 `Model loaded`、`Parsed ... decoder functions`、`Static state`、`listening` 或 `/ready`。
- 日志出现 **6 条**重复 warning：`failed: ANE regionCall op not found`。该 warning 是否致命尚未诊断；本次没有依据断言它是失败根因。
- 观察到 `llm-server` 峰值 RSS 约 **8.96 GiB**（9,394,608 KB）；停止时 RSS 约 8.54 GiB（8,955,752 KB）。
- 观察到期 swap 总 5,120 MiB，已用峰值约 **4,237 MiB**；停止时约 4,205 MiB。
- 系统空闲百分比在加载期间从约 60% 到 80% 波动，但这是压缩/换页后的表观值，不能据此认为内存充足。
- 停止后：8766 无监听；无 `llm-server`；`ANECompilerService` PID 9166 为 0% CPU、累计 5.97 s，无证据表明仍有本实验的活跃编译；未执行管理员清理。

### 最小请求

- **未执行**：服务未达到 `/ready`，发送请求没有意义且可能增加风险。

## 决定与收尾

- 导出成功，说明 32768 + 纯 FP16 embedding 的静态 bundle 可以生成。
- 首次加载在 16 GiB 机器上没有完成：在约 5 分 36 秒内 RSS 接近 9 GiB、swap 使用超过 4 GiB，触发计划的保护阈值后停止。
- 不能据此断言 32768 永远无法加载；本次是受控停止，不是完整超时。也不能把 `ANE regionCall op not found` 直接判定为永久失败原因。
- 16 GB + 5 GB swap 对这次“52 函数、纯 FP16 embedding、32768”配置的首次加载**不宽裕**；继续运行有系统卡死/严重换页风险。
- ctx256 成品保留且未被修改；新 bundle 保留供后续诊断。
- 未实现 CLI；用户已明确本轮先放一边。

## 未验证项

- 32768 服务达到 `/ready`。
- 32768 bucket 的实际 K/V 分配、扩容和长上下文正确性。
- 性能、首 token 延迟、ANE 计算占比、无 GPU 回退。
- 40960/128k。
- `ANE regionCall op not found` 的具体含义与是否可由其他配置规避。

## 后续观察：缓存副作用与恢复

- 本次 32768 加载被中断后，随后启动 ctx256 曾立即失败，日志为 `Preparing AI asset ... Error: nilError`。
- `llm-server` 的 `--clear-coreai-cache` 清除 ctx256 的旧特化缓存后，ctx256 重新特化约 **212.6 秒**并成功达到 `/ready`；一次最小请求返回 `OK`，说明模型和 CLI 链路正常。
- 因此 `nilError` 更可能是中断的长上下文编译留下的特化缓存不一致，而不是模型文件损坏。32768 的 `tmp`/`sync` 残留仍在缓存目录中，未手动删除；它们是 0B/临时目录，未证明对 ctx256 有持续影响。
- 这次恢复没有验证 32768；32768 仍需在内存/缓存条件更干净时重新尝试。

## 下一步建议（不自动执行）

1. 优先尝试 **ctx4096 或 ctx8192**，确认多 bucket 加载链路和真实内存，再决定是否继续扩大。
2. 若必须 32768，先在更大内存的 Mac（如 32/64 GiB）或极度空闲的 16 GiB 环境重试，并保留同样的监控与停止阈值。
3. 若怀疑纯 FP16 embedding 增加峰值，可对照默认 INT8 embedding 的 ctx32768 导出/加载；但 embedding 只差约 148 MiB，预计不是主要变量。
4. 若要继续 16 GiB 上的 32768，应先取得更高空闲内存、更长观察窗口，并接受可能失败；不要在没有监控时无人值守运行。

## 证据文件

- `preflight-20261110-103059.txt`
- `export-qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01.dry-run.log`
- `export-qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01.log`
- `export-qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01.time.log`
- `server-qwen3-0.6b-static-fp16-ctx32768-embedfp16-exp01.log`
- `load-monitor.log`
