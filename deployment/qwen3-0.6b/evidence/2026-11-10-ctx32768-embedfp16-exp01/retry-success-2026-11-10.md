# Qwen3-0.6B ctx32768 + FP16 embedding 重试成功（短请求）

## 结论

2026-11-10 22:12:40，服务达到 `/ready`：

```json
{"model":"qwen3-0.6b-ctx32768","busy":false,"tool_calling":true,
 "status":"ready","max_context_length":32768,
 "cache":{"used_tokens":0,"max_tokens":32768,"utilization":0}}
```

随后最小请求返回了正文：

```json
{"choices":[{"finish_reason":"length","message":{
  "content":"我是AI助手，致力于帮助用户解决问题","role":"assistant"}}],
 "usage":{"completion_tokens":8,"total_tokens":32,"prompt_tokens":24}}
```

因此：**加载、32768 KV 分配、短请求推理成功**。但没有跑 32768-token 长 prompt，长上下文正确性仍未验证。

## 关键数据

| 项目 | 数值 |
|---|---:|
| 首次加载到 ready | 约 2224 秒（37 分钟） |
| 函数数 | 52（48 decoder + 3 gather + load） |
| 峰值 RSS | 12,803 MiB |
| 峰值 swap used | 3,223.56 MiB |
| 最低 swap free | 295.81 MiB |
| 内部盘最低剩余 | 28,754 MiB（约 28.1 GiB） |
| 缓存外部盘最低剩余 | 约 98.2 GiB |
| 当前 external coreai-cache | 54 GiB |
| 本次新增 llm-server 缓存 | 39 GiB（单个 `resources.bin`） |
| 请求 | 24 prompt tokens，8 completion tokens，约 12 秒 |

## 39 GiB 缓存从哪里来

导出配置使用 iOS static shape。`export_static_shape_configs` 会生成：

- cache length：256, 512, 1024, 2048, 4096, 8192, 16384, 32768（8 个桶）
- query length：8, 16, 64（3 种）
- 两种 transformer 图：`extend` 和 `prompt_opt`

即 8 × 3 × 2 = 48 个 decoder specialization，加上 3 个 gather 和 1 个 load，共 52 个函数。首次加载时 static-shape 引擎一次性编译全部函数，MPSGraph 可执行包写到：

```text
~/Library/Caches/coreai-cache/26A434/llm-server/<hash>/
  model.aimodelx/main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage/resources.bin
```

本次 `resources.bin` 为 **39 GiB**，约占模型权重的 31 倍。它不是模型权重，也不是泄漏；是 52 个静态函数共享/重复的编译产物。运行期间外部盘还产生过约 40 GiB 临时 scratch，服务停止后释放，所以峰值看起来接近 80–100 GiB，最终持久缓存是 39 GiB。

## 这是不是“编译方法错了”

不是导出损坏，也不是程序错误；是 iOS static-shape 的默认代价：

- 上下文桶和 query 长度是 `IOS_STATIC_MIN_CACHE_LEN`、`IOS_STATIC_QUERY_LENS` 的硬编码默认值；
- 引擎在加载时 eager 编译全部桶，即使短请求只用 `extend_256_64` / `extend_256_8`；
- 每个静态 specialization 生成独立的 MPSGraph 可执行资源，0.6B 小模型的 39 GiB 主要是重复的图资源。

可以优化，但需要改导出配方/源码，而不是当前 CLI 参数：

1. 只导出实际需要的 context 桶（例如 256 和 32768），去掉 512–16384；
2. 减少 query length（例如只保留 8 和 64）；
3. 或改用 lazy/dynamic 形状的运行时；
4. 或接受 39 GiB 缓存放在外置盘。

## 当前状态

- 服务已在测试后停止（`keep_server=0`）。
- 外部 `coreai-cache` 当前约 54 GiB，其中本次新增 39 GiB。
- 内部盘约 29 GiB 可用；内部仍有旧的 MPSGraph 临时残留约 6.5 GiB。
- 本次 `TMPDIR` 指向外置盘；内部盘最低仍有 28.1 GiB，没有再掉到几百 MiB。
- 30720/32768 长 prompt 未测试。

## 证据

- `deployment/qwen3-0.6b/logs/ctx32768-debug-20261110-213535/`
  - `monitor.log`
  - `server.log`
  - `response.json`
  - `summary.txt`
  - `resource-snapshot.txt`
- 缓存：`/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434/llm-server/19811c.../`
