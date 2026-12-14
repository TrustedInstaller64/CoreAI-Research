# Strata 引擎、专家 offload、LRU 与序列状态分析

日期：2026-11-10
任务：#3「分析 Strata 引擎、offload、LRU 与状态」
固定版本：`504b143342a9fe1aa8320a7b31e11f5c0ac265c3`（已用 `git rev-parse HEAD` 核对）
范围：`metal/src/engine/` 与共享主机侧接口（`src/core/verify.cpp`、`src/program/generate.cpp`、`src/platform/direct_file.cpp`、`src/ngram/ple_reader.cpp`），以及 Strata 自带 `docs/MAC.md` 中记录的实测数字。
方法边界：**只读源码，没有构建、没有运行、没有测量**。本报告没有复现 Strata 的任何速度数字；凡来自源码注释/文档的数字都单独标为 [M]。

证据标记：
- **[F] 事实**：在固定 commit 的源码中直接读出，给出文件与行号。
- **[M] 源码记录的测量**：Strata 仓库文档或注释中的历史测量数字，本次未复现。
- **[I] 推断**：由代码结构推导，未运行验证。
- **[U] 未验证**：需要新实验或缺失输入。

本地路径相对 `/Users/TrustedInstaller/Documents/CoreAI`；`Strata/` 是本地克隆。

---

## 0. 结论摘要（五问简答）

1. **驻留/路由/换入怎么工作**：常驻部分 = 全部 dense 权重（含 GDN/QSA/HC/PLE 投影、shared expert、head、embedding）与可选的 MTP 草稿层；可换部分 = 每层 512 个 routed expert。专家以「每个专家在 arena 里的一个 slot」存在，slot 按层尺寸分入少数 size class，每类一个 LRU。decode 的每个 token 在 GPU 上算出该层路由后，命令缓冲在该层专家 GEMM 前切段并等主机；主机按路由把缺失专家用 `pread(F_NOCACHE)` 读进 slot（`.experts` 旁路文件时为每专家一次请求），更新 `smap`，再放行 GPU；同时用「下一层 router 在当前层 FFN 输入上的预测」预取下一层专家，用一层之外的 LRU 尾部淘汰。[F]
2. **绑定 Qwen3.8-Flash-Next/MoE 几何的假设**：编译期几何（48 层、2560 hidden、640 专家宽、512 专家、top-10、QSA 每 4 层、GDN 36 层、HC=4/320、24/2 头、head_dim 256、indexer 4×128、top_k 2048）、`MAXT=8`、`GST_B/HIST_B` 等状态布局、kernel 里的固定常量、`geo.h` 只对 6 个宏做编译期覆盖、`geometry_checks.hpp` 的硬约束、`Window::init` 的 19 字段逐项比对；专家数允许 512 或 256，top-k 必须等于编译值 10。[F]
3. **可被 Core AI 主机调度器复用**：预算算术（`arena_budget.h` 是纯 C++/可单测）、按热度排序的初始驻留 + 分层 LRU + 当前/下一层钉住、基于 router 预测的预取与「未开始才可取消」、独立 fd 的 `F_NOCACHE`/旁路连续专家文件、分层内存守卫（keep-free/footprint cap/分步填充/提交前收缩/wired arena）、序列状态模型（递推状态 checkpoint + 位置化 KV 镜像 + 前缀字节拷贝）。不可直接复用的是 Metal 命令缓冲切段/主机回调、MSL kernel、统一内存 no-copy wrap 与 Qwen 专属状态布局。[F/I]
4. **边界**：GPU 命令缓冲提交后不可取消；取消只在窗口/分块边界生效；预取只能取消尚未开始的 job，已发出的 `pread` 不能中止。状态提交有「延迟 fold」窗口，checkpoint 会先强制 fold；K/V 是位置化的，不进入递推 checkpoint。资源释放没有显式 `munmap/munlock`，匿名 arena 在进程退出时归还；失败路径大量使用 `exit(3/5/6)`。I/O 上每个 decode 窗口有 48 次逐层主机握手，默认 6 个 I/O 线程、专家读取按 slice 拆分；吞吐主要受「逐层同步 + 命中率」限制，而不是纯顺序带宽。[F]
5. **与 Bonsai2/SSD 研究**：相同点是容量受限时「热集驻留 + 冷集 SSD 读 + 预取 + 状态连续 + 无缓冲读」这一套问题；差异是 Strata 只流式加载 **稀疏 MoE 路由专家**，dense 权重永远常驻；Bonsai2 27B 是 64 层 dense/hybrid、无 MoE，按项目既有报告，稠密冷权重每 token 全读的下界约 `W_cold/B`，不能用 Strata 的稀疏换入直接类比。Strata 的 Metal/几何/状态实现也不能直接成为 Core AI/ANE 后端。[F/I]


## 1. 引擎结构总览

### 1.1 两个执行层

- **共享主机代码**：decode 循环、MTP 控制、serve 协议、PLE 表读取、会话/批量管理都在共享的 PC 路径里，Metal 只实现一个后端钩子 `Verifier::init/run/commit`。[F] `Strata/metal/src/engine/window.cpp:1-13`
- **Metal window**：一个窗口（1..8 行，`MAXT=8`）被编码成一个 command buffer；resident 情形下整窗一次提交，streaming 情形下按「每层专家 GEMM 之前」切成 48 段，段间由 `MTLSharedEvent` 做 GPU↔主机握手。[F] `window.cpp:1-13, 540-543, 1611-1614`；`Strata/metal/src/mtl_rt.mm:1066-1105`

### 1.2 权重分两类

- **dense/常驻**：`W_` 是模型文件 mmap 后 no-copy wrap 的 MTLBuffer（resident），或 streaming 时把除 routed experts 与 PLE 表外的所有张量一次性读进一个共享 buffer（`load_dense`）。[F] `window.cpp:736-753, 907-921`；`Strata/metal/src/engine/stream.cpp:181-221`
- **routed experts**：不在 `W_` 中（streaming 时 `load_dense` 跳过 `_exps`），存在 arena 的 slot 中；slot 内保存该专家的 GGUF 原始字节（gate|up|down），kernel 用 `smap`（48×512 个 uint32）找到 slot 的 16 KiB 页。[F] `stream.cpp:181-195, 278-308, 461-472`；`Strata/metal/src/engine/stream.h:1-16, 57-61`

### 1.3 什么时候 streaming

`ExpertStream::wanted`：显式 `STRATA_METAL_STREAM=1/0` 优先；否则当「全部映射权重 + 12 GiB 其他占用」不满足常驻上限（GPU working set，或大 Mac 上 RAM 减去 30%）时启用。[F] `stream.cpp:34-49`；`Strata/metal/src/engine/arena_budget.h:92-97, 137-142`

> 说明：early 版本在 `Metal` 路径上还保留一层 `metal_compat` 把 CUDA runtime 调用映射到 Metal（`docs/MAC.md:273-282`），但本报告关注的 decode/流式路径是 `metal/src/engine` 自己的实现；共享主机侧的 GPU 权重上传在 Metal 上不被读取，启动时会用 `purge_device_allocations` 归还。[F] `window.cpp:1647-1651`；`Strata/metal/src/gpu/runtime.cpp:439-457`


## 2. 问题 1：权重驻留、专家路由、磁盘换入的实际流程

### 2.1 arena 的布局与预算

1. **预算是显式算术，不是拍脑袋**。`arena_budget.h` 定义：
   - `arena_keep`：留给 macOS 的 `max(7 GB, 15% RAM)`，可用 `STRATA_METAL_KEEP_FREE_GB` 覆盖；
   - `footprint_cap`：整个进程匿名内存（arena + Metal buffers + host memory）不得超过 `working_set` 与 `RAM-keep` 的较小者；大 Mac（≥64 GB）保留比例默认 40%；
   - `resident_cap`：常驻 pack 的映射字节 + 开销，默认保留 30%；
   - `arena_avail`：free + purgeable + 可丢弃的干净 file cache（inactive/speculative 但不超过 file-backed 页）；
   - `arena_budget`：`min(GPU 余量, RAM 余量, footprint 余量)`，下限 1 GB；
   - `arena_shrink` / `arena_grow`：提交前再问一次可用内存，填充按步长逐步问，不够就缩/停。
   [F] `arena_budget.h:75-158`

2. **arena 的建立**（`ExpertStream::make_arena`）：
   - 先读 `data/expert-profile.bin`（magic `STRP`，记录层数/专家数/条目数）得到热度排序；缺失时按「专家优先、层交错」铺满；
   - 把 48 层的 slot 页数合并成少数 size class（默认允许 `STRATA_METAL_CLASS_WASTE=0.15` 的浪费），每类一个 LRU；
   - 每个 class 至少 `min_slots` 个 slot（有 prompt GEMM 时 576，否则 64），然后按热度填到预算；
   - slot 被放进最多 4 个 MTLBuffer（每块 ≤ `maxBufferLength`，默认目标 8 GiB；`STRATA_METAL_ARENA_CHUNK_GB` 可改），因为专家 kernel 固定接收 buffer 0/7/8/9 共 4 块；
   - 实际分配是 `mmap(MAP_ANON|MAP_PRIVATE)` 后 `cx.wrap(...)`，即匿名内存 no-copy 包装；
   - `smap_` 初始化为 `0xFFFFFFFF`（全缺失）。
   [F] `stream.cpp:374-483`

3. **填充**：按热度分批（默认步长 1.5 GB），每批先按文件偏移排序（顺序 I/O），再提交给 I/O 线程；`done_cv_` 等全部完成。填充结束时 LRU 顺序 = 热度顺序（最好在前）。若某一步会跌破 macOS 保留线，停止填充；未填的 slot 变成 `retired`，永不进入 LRU，页也从未被触碰。[F] `stream.cpp:485-539, 548-572`

4. **wired**：Mac ≥64 GB 默认对填好的 arena 执行 `mlock`，避免 GPU 空闲时被压缩；填充提前停止时不 wire（避免锁住未用槽）；失败只打印计数。[F] `stream.cpp:548-572`

5. **启动流程中的时序**：arena 在 MTP 草稿层加载之后、第一次真正 run/prompt 之前建立（`stream_arena` 延迟调用）；建立前先 `purge_device_allocations(32 MiB)` 归还共享主机代码上传但 Metal 不读的设备权重副本。[F] `window.cpp:1478, 1638-1736, 2910, 3009`

### 2.2 路由与逐层握手（decode）

一个 decode 窗口的 GPU 图（简化）：

```
embedding(CPU) → PLE 投影(GPU) → layer0 … layer47 → final HC → head → argmax/sample
```

每层内部顺序是：HC read → GDN 或 QSA → HC read → router GEMV → shared expert GEMV → **cut** → routed gate/up → routed down → combine。[F] `window.cpp:1074-1343`

- router 在 GPU 上执行 `moe_route`，把 `T×topk` 的 expert id 和权重写进 `ids_/wts_/plan_`。[F] `window.cpp:1274-1278`
- 在 routed gate/up dispatch **之前**，编码器把当前 dispatch 下标压入 `cuts_`。[F] `window.cpp:1316`
- 运行时 `run_graph_seg` 把整张图编进一个 command buffer，但每段之间编码 `signal(base+2s+1)` / `wait(base+2s+2)`；主机自旋等 `signaledValue`，调用 `at_cut(s)`，然后直接写 `ev.signaledValue` 放行 GPU。[F] `mtl_rt.mm:1066-1105`
- `at_cut(s)` = `st_->at_layer(s, seg_T_, TOPK, ids_, predL_+..., predL2_+...)`。[F] `window.cpp:540-543`
- `at_layer`：
  1. `stamp_++`（本层 pin 代号）；
  2. 从 `ids` 去重得到本层需要的专家集合；
  3. 丢弃「本层或更老、尚未开始、且本层不需要」的预取 job（`cancel_slot`，只对 state==1）；
  4. 第一遍把已驻留/在途的专家 `pin=stamp_`，防止后续 miss 把它们淘汰；
  5. 第二遍逐个解析：命中则 pin+移到 LRU 前（prompt 的预取专家除外，保持在 LRU 尾）；在途则 `promote_slot` 把排队 job 提到 urgent 队列并等；缺失则 `victim` 淘汰一个同类 LRU 尾部未 pin 槽，`submit` urgent 读；
  6. 等待所有 wanted slot 的 `state==0`（`done_cv_`）。
  [F] `stream.cpp:620-692`

- LRU 淘汰时会把 `where_[layer*512+e]` 置 -1，并把 `smap` 对应项写 `0xFFFFFFFF`；槽随后被新专家覆盖。[F] `stream.cpp:259-273`
- 命中统计区分普通命中、预取命中、迟到（预取已发出但未完成）、miss；prompt chunk（T>8）单独统计。[F] `stream.cpp:620-718, 806-825`

### 2.3 预取（read-ahead）

- 预测来源：在**当前层**的 FFN 输入 `XF_` 上，额外跑下一层（和可选的再下一层）router 的 GEMV，结果放进 `predL_`/`predL2_`（48×MAXT×512 floats）。这是 GPU 上的一次小 GEMV，和本层 router 并行（`nb_=true`）。[F] `window.cpp:1213-1223`；默认 `STRATA_METAL_PREFETCH>0` 时启用，`predL2_` 仅当 `STRATA_METAL_PREFETCH2>0`。[F] `window.cpp:912-921`
- `ahead(ln, T, pred, K)`：对窗口内每个 token 取预测 router 的前 K 个专家，按最大 logit 合并去重排序；已驻留的移到 LRU 前；缺失的用 `victim` 拿槽、`submit(...urgent=false)`、`pin=stamp_`，并按 `STRATA_METAL_PREFETCH_MRU` 决定放 LRU 前或尾。[F] `stream.cpp:577-618`
- 预取深度默认：专家平均 >1.5 MB 时 top-6，否则 top-10（源码注释给出 M4 上 Q2_0 与 IQ3_XXS 的对照测量）。[F/M] `stream.cpp:154-163`
- prompt chunk（T>8）：不使用 top-k 预测，而是把**下一层所有不在 arena 的专家**作为 prefetch 丢进 LRU 尾（prompt 会用到几乎整层），与当前层计算重叠。[F] `stream.cpp:693-710`

### 2.4 读盘细节

- 打开模型文件 `O_RDONLY`，立即 `fcntl(F_NOCACHE,1)` 且 `fcntl(F_RDAHEAD,0)`；旁路 `.experts` 文件同样处理。[F] `stream.cpp:61-65, 113-116`
- 可选 `<model>.experts`（`STRATA_METAL_CONTIG` 默认 1）：头 64 字节 `STRX` + 版本/层数/专家数/源文件大小 + 每层偏移表；打开时校验头、每层 gate/up/down 行大小，并抽查第 0 层第一个与第 47 层最后一个专家的全部字节是否与 GGUF 一致；一致才使用，否则回退 GGUF。文件由 `metal/tools/stream_experts.py` 生成。[F] `stream.cpp:79-124`
- 一个专家的读取被切成 `parts = (cfd_>=0 ? split_ : 3*split_)` 个 job；`split_` 默认 1（env 可到 8），即 GGUF 三切片时默认 3 个请求、`.experts` 时默认 1 个请求；不同 job 可由不同 I/O 线程并行，以此隐藏单次预读延迟。[F] `stream.cpp:152-153, 278-308, 338-349`
- `pread` 遇到短读会循环补齐，直到 `len` 或返回 0；单次切 64 MiB 上限。[F] `stream.cpp:169-179`
- 读失败直接 `exit(6)`；找不到可淘汰槽也 `exit(6)`（fail-fast）。[F] `stream.cpp:288-291, 303-306, 675-677`

### 2.5 dense 路径与 PLE 表

- streaming 时 dense 权重由 4 个线程用同一个 `F_NOCACHE` fd 读进一个共享 buffer；读入后把 GGUF tensor 的 offset 改写为 buffer 内偏移（“重定位”）。[F] `stream.cpp:181-221`
- PLE（n-gram）表不常驻：`PleReader` 用 `DirectFile` 每次读 4 KiB 页（16 行/token），进程内只保留一个 8-way、有界的行缓存；`DirectFile` 在 macOS 上用 `F_NOCACHE`，在 Linux 上用 `O_DIRECT`，读取由小型线程池并行执行。[F] `Strata/include/strata/ngram/ple_reader.hpp:1-18, 62-70`；`Strata/src/platform/direct_file.cpp:264-315`；`Strata/src/ngram/ple_reader.cpp:30-96`
- resident 路径对模型文件 `madvise(MADV_WILLNEED)`，但如果文件里含 28.8 GB 的 `per_layer_token_embd.weight`（Gyro 单文件），会**跳过这段**，避免把 PLE 表灌进 page cache。[F] `window.cpp:724-735`
- PLE 表的读取可以 `issue()` 提前发起、在 layer 1 之前 `collect()`，把 I/O 藏在 embedding + layer 0 里；这是另一条与专家流式独立的 I/O 流水线。[F] `ple_reader.hpp:1-18, 68-78`


## 3. 问题 2：哪些假设绑定 Qwen3.8-Flash-Next / MoE 几何

### 3.1 编译期几何（硬绑定）

`ModelGeometry` 默认值就是 Qwen3.8-Flash-Next（qwen4exp）的尺寸；`kCompiledGeometry` 在缺省时取 `geometries/flash_next.hpp`。[F] `Strata/include/strata/core/geometry.hpp:20-66, 72-86`

| 项 | 默认值 | 备注 |
|---|---:|---|
| n_embd | 2560 | hidden |
| n_layers | 48 | trunk |
| qsa_interval | 4 | 12 层 full attention、36 层 GDN |
| n_vocab | 248320 | 但 head/embedding 取张量形状，vocab 被声明为“free” |
| ssm_state_size | 128 | GDN key/value head 宽 |
| ssm_k_heads / v_heads | 16 / 48 | |
| ssm_d_conv | 4 | conv 4-tap |
| ssm_conv_channels / value_dim | 10240 / 6144 | 派生 |
| n_head / n_head_kv / head_dim | 24 / 2 / 256 | QSA |
| n_rot | 64 | RoPE |
| idx_q_heads / idx_key_dim / idx_block / idx_top_k | 4 / 128 / 4 / 2048 | indexer |
| hc / hc_lr | 4 / 320 | hyper-connection |
| n_expert / n_expert_used / n_ff | 512 / 10 / 640 | MoE，专家宽=shared 宽 |
| n_ff_shexp | 640 | 必须等于 n_ff |

这些值被 `geometry_checks.hpp` 固化成 `static_assert`：例如 `ssm_state_size==128`、`head_dim==256`、`qsa_interval==4`、`hc==4`、`idx 4×128`、`n_embd%256==0 且在 1024..4096`、`n_ff%64==0 且在 256..1100`、`n_expert%32==0 且在 32..512`、`n_expert_used 1..16` 等。[F] `Strata/include/strata/core/geometry_checks.hpp:12-46`

`Window::init` 再对 19 个元数据字段 + `rms_eps` 逐项比对编译几何；专家数允许 `512` 或（编译为 512 时）`256`，`n_expert_used` 必须等于编译值 `TOPK`；否则直接返回 `"metal window: the geometry differs from Qwen3.8-Flash-Next's"`。[F] `window.cpp:699-708`；`Strata/include/strata/artifact/gguf_reader.hpp:805-845`

> [I] `geo.h` 的注释说明 kernel 对 6 个宏（QH/QKV/BUD/TOPK/NJ/GRU_NU）支持「只在本 build 与 Flash-Next 不同时定义」的编译期覆盖；其余形状通过运行参数传入或属于“family 固定常量”（state 128、head 宽 256、4 条 HC、indexer 4×128）。因此理论上可以用 `-DSTRATA_GEOMETRY/…_FILE` 重新编译另一套满足 checks 的几何，但**本仓库默认发行路径与本地 commit 的实际二进制目标就是 Flash-Next**；不能把“可改编译选项”当作运行时兼容。[F] `Strata/metal/src/engine/geo.h:1-73`

### 3.2 代码里超出 `ModelGeometry` 的固定假设

- `MAXT=8`：窗口最多 8 行；`set_batch_slots` 把合并 big-buffer 的 slot 预留截到 8（`NSET=1+g_slot_cap`）；`slots_init` 收到更多 session 时把 `bigs_ok_` 置 false，`run_slots` 退化为逐 slot 的 1 行窗口。[F] `window.cpp:123, 785-798, 2120-2132, 3448`；`Strata/src/program/generate.cpp:4585`
- `NE=512`：stream.cpp 的 `where_`/`smap` 行宽固定 512；即使模型是 256 专家，也按 512 行 stride 处理；metadata 里 logits 行也保持 512 float stride。[F] `stream.cpp:25, 67-68`；`window.cpp:707`
- `GST_B=4*128*48*128`、`HIST_B=4*10240*3`、`PLEH_B=4*9*10240`、`TAIL_B=4*4*128`、`DEAD_B=4*128`：状态 buffer 大小直接由几何常量拼出，并决定 `alloc_set`/checkpoint 大小。[F] `window.cpp:128-135, 437-444, 2246-2317`
- QSA 层判定 `l % 4 != 3` 在 prompt chunk 里是字面量 4，在 decode 里用 `G_QI`（来自几何）。[F] `window.cpp:1078, 3108`
- PLE 依赖 `per_layer_token_embd.weight`、`blk.1.ple_*` 张量、`NG_HIST=9`、`NG_HC_DIM=10240`；缺表时 PLE 关闭。[F] `window.cpp:923-932, 1360-1405`；`Strata/include/strata/kernels/ngram.hpp:37-43`
- MTP 草稿层从单独的 GGUF 读取，张量名形如 `mtp.layers.0.*`、`mtp.fc_embedding.weight` 等；这是一个 Qwen3.8-Flash-Next 专用的草稿包，不是任意模型都有的结构。[F] `window.cpp:2358-2503, 2537-2658`
- 专家旁路文件 `<model>.experts` 的 `STRX` 格式绑定当前 48 层 × 512 专家 × 三切片布局；换模型必须重新生成。[F] `stream.cpp:79-124`
- 量化路径：`kq_down_prelude` 按 `ffn_down_exps.weight` 的 ggml 类型决定是否编译 K-quant/IQ down kernel；Gyro 的 trellis 类型（≥144）走另一条路径；这些是 Qwen/GGUF 生态专属。[F] `window.cpp:108-120, 755, 1251-1272`
- 状态布局：GDN recurrence `[S][HV][S]`、conv history `[C][3]`、QSA K/V INT8 + scale + pooled indexer keys、indexer 4 行环；这些由 kernel 和 `conversation_state.cpp` 共享契约固定。[F] `Strata/docs/GDN_CONTRACT.md:5-46`；`window.cpp:255-263, 2246-2273`
- macOS 专属：`F_NOCACHE`、`mlock`、`mach` 统计、`MTLSharedEvent`、统一内存 no-copy wrap；没有 Windows/Linux 等价实现（`DirectFile` 在非 Apple 平台用 O_DIRECT，但 window.cpp 的 budget 逻辑使用 mach API）。[F] `arena_budget.h` 注释；`window.cpp:1616-1675`；`direct_file.cpp:264-315`

### 3.3 结论

- **事实**：本 commit 的 Metal 引擎只接受 Qwen3.8-Flash-Next（qwen4exp）几何；Qwen3.6-35B-A3B 在 Mac 引擎上明确“不运行”。[F] `Strata/docs/MAC.md:237`
- **事实**：Qwen3.6 有独立引擎路径 `src/qwen35`，与本报告的 Metal window 不是同一实现。[F] `Strata/docs/QWEN36.md:8`
- **推断**：把 `Window::init` 的检查删掉不会得到可运行的其他模型；kernel 的 `static_assert`、tensor 命名、状态布局、MTP 包、专家文件都仍绑定。项目既有结论与此一致。[F/I] `PROJECT_HANDOFF.md:487-500`


## 4. 问题 3：哪些机制可被 Core AI 主机调度器复用

以下按「可复用 / 需重写 / 不可复用」分层；这里说的“复用”是设计与主机侧策略层面，不是复制 Metal kernel。

### 4.1 可直接借鉴（策略/算术级）

1. **可单测的内存预算算术**
   `arena_budget.h` 不依赖 Metal：输入物理内存、working set、已分配、可用、PLE 预留、进程 footprint、file-cache 下限，输出 keep/cap/budget/shrink/grow。它把“给系统留多少”“整个进程匿名内存上限”“常驻 pack 上限”分开，并有纯函数测试（`metal/tests/arena_budget_test.cpp`）。Core AI 的主机调度器如果要在 macOS 上管理 `.aimodel` 常驻/换入，这套算术可以直接移植或按同样口径重写（Strata 为 MIT 许可，复制代码需保留版权声明）。[F] `arena_budget.h:1-28, 75-175`；`Strata/LICENSE:1-6`

2. **按热度排序的初始驻留 + size-class LRU**
   加载时用离线 profile 排序（或层交错回退），运行时用每类独立 LRU 淘汰；大小不同的层合并成少数 class，控制内部碎片（默认允许 15% 浪费）。这解决的是「不同层专家大小不一致导致固定槽浪费」的问题，与后端无关。[F] `stream.cpp:125-151, 374-416`

3. **分层 pin / 预测 / 可取消的排队预取**
   当前层 pin 到下一个 handshake 前；下一层按 router 预测预取；未开始的预取可取消、已被请求的预取可提优先级；预取槽只保护一层。这个「钉住当前 + 预取下一层 + 撤销无用预取」的状态机可以独立于 Metal 复用。[F] `stream.cpp:351-372, 577-618, 620-692`

4. **无缓冲 I/O + 旁路连续文件**
   专用 fd + `F_NOCACHE`/`O_DIRECT`，避免把模型/专家读入 page cache 挤压热数据；旁路文件把「每专家三次小读」变成「一次较大读」（源码记录 M4 上约 +17% decode、+30% prompt，未复现）。这是通用的 I/O 排布技巧。[F/M] `stream.cpp:61-65, 79-124`；`Strata/docs/MAC.md:294-305`

5. **内存守卫与渐进式提交**
   keep-free 下限、footprint cap、按步长填充并在每步重新询问可用内存、提交前 `arena_shrink`、填充停止后把未用槽标记 retired（从不进入 LRU）、大 Mac 上 `mlock`。这套防护直接对应「大内存进程 + 开发工具并行」的故障模式（源码注释记录了 M5 Max 上 89–100 GB arena 触发 watchdog panic 的事故），其思路可复用。[F/M] `arena_budget.h:49-78`；`stream.cpp:485-539, 548-572`

6. **序列状态模型**
   - 每条序列拥有独立的递推状态（GDN recurrence + conv history + PLE history + indexer tail/dead），K/V 是位置化缓存；
   - checkpoint 只保存递推状态 + tail/dead（K/V 由主机另存为位置化镜像）；
   - batch slot 是同一组 buffer 的分块视图，切换时交换 buffer 句柄（不搬内容），准入/迁出时按前缀做字节拷贝；
   - 每个窗口的每行各自提交，不需要全局 commit。
   这套「状态所有权 + 位置化 KV + 前缀拷贝」可以直接映射到 Core AI 主机调度器的会话管理。[F] `window.cpp:255-263, 437-477, 2065-2211, 2246-2354`

7. **可观测性**
   命中/预取命中/迟到/miss/预取发出/取消、每窗口 host ms 与等待 ms、填充 GB/s、每 slot 状态字节数。对任何换入调度器都是最小可诊断集合。[F] `stream.cpp:797-825`；`window.cpp:2146-2148`

### 4.2 需要针对 Core AI 重写（接口级）

1. **逐层切段 + 主机回调**
   Strata 的关键能力是「一个 Metal command buffer 内，在指定 dispatch 前切段、GPU 等主机、主机读写共享 buffer 后放行」。Core AI 当前公开接口是 `InferenceFunction`（函数级），项目核查没有发现函数内主机回调/多段图 API。[F] `mtl_rt.mm:1066-1105`；`CoreAI-ANE-Feasibility.md:89`
   在 Core AI 上要实现同样效果，只能：
   - 把模型拆成多个 function（例如每若干层一个），主机在函数之间调度；或
   - 用 Core AI 的图/状态接口在函数内部预置所有可能专家（不可行）；或
   - 若未来提供 stateful graph / host callback，再映射。
   这会引入函数间固定开销、状态交接和编译单元数量问题；是否可接受需要实测。[I/U]

2. **`smap` 间接寻址的槽位模型**
   Strata kernel 通过 `smap` + 最多 4 个 arena buffer 间接读取专家；Core AI 的权重是编译/加载进 `.aimodel` 的，没有等价的“运行期把字节写进某个 tensor 地址并改指针表”的公开接口（按当前项目核查）。[I] 这意味着「槽位 + 指针表」在 Core AI 上要么不成立，要么需要把专家作为动态输入张量传入，代价和可行性未验证。[U]

3. **预算与 wired 的具体实现**
   `mlock`、`vm_statistics64`、`task_vm_info`、`vm.vm_page_filecache_min` 是 macOS 专有；算术可复用，系统调用要按 Core AI runner 的进程模型重写（尤其如果 ANE 编译/运行在系统服务进程中，`phys_footprint` 的归属不同）。[F/I] `window.cpp:1616-1675`

### 4.3 不可复用

- MSL kernel 与 kernel 级 tile/常量（本报告不涉及 kernel 细节）。
- 统一内存 `MTLBuffer` no-copy wrap、`MTLSharedEvent` 握手、单 command buffer 分段编码。
- Qwen 专属几何、GDN/QSA/PLE/HC 状态布局、GGUF 量化解码、MTP 草稿包格式。
- macOS Metal 之外的平台路径（Strata 的 CUDA/HIP 引擎是另一套，本报告未展开）。


## 5. 问题 4：状态连续、取消、资源释放、I/O 带宽的边界

### 5.1 状态连续

**（a）提交语义（speculative decode 的核心）**

- 一个 T 行窗口先在 GPU 上完整跑完，主机拿到 logits/采样结果后决定接受前缀 `n_keep`，再调用 `commit(n_keep)`。[F] `window.cpp:2319-2354`
- 对 GDN 层，`commit` 只把接受前缀的输入（`qkvL_/alL_/beL_/zL_`，每层每行预先保存）通过 `gdn_step(commit=1)` 折进状态；默认**延迟到下一个窗口的 command buffer 开头**执行（`pend_fold_`，`STRATA_METAL_LAZY_FOLD`），因为窗口之间没有别的读者。[F] `window.cpp:474-477, 2041-2063, 2319-2338`
- K/V 和 indexer cell 超出接受前缀的部分不立即回滚；注释说明「当这些位置再次运行时会在任何读者之前被重写」。[F] `window.cpp:2322-2326`
- 单行窗口（T==1）在 `finish()` 里直接翻转 conv history 的 parity（`hp_ = 1-hp_`），相当于在 step 内提交。[F] `window.cpp:2021`
- `checkpoint_save` 若发现 `pend_fold_ > 0`，会先执行 fold 再保存，保证 checkpoint 是「提交后的状态」。[F] `window.cpp:2246-2254`

**（b）checkpoint 的边界**

- `ConversationCheckpoint` 保存：每个 GDN 层的 recurrence（`GST_B`）+ 已提交 parity 的 conv history（`HIST_B`）、PLE history（`PLEH_B`）、每 QSA 层 indexer tail 的前 3 行（第 4 行由完成 block 的 cell 在读取前写入）、dead key。[F] `window.cpp:2246-2273`
- **不保存** K/V、scale、pooled keys：它们是位置化的，由共享主机代码通过绑定到窗口 buffer 的 `QsaState` 另存/恢复（`bind_session`，`conversation_kv_save/restore`）。[F] `window.cpp:255-263, 2213-2244`；`Strata/src/program/generate.cpp:14412-14480`
- 草稿层有自己独立的 K/V 环和状态，不在 trunk checkpoint 里；`bind_draft` 只把它的 `QsaState` 指向窗口的草稿 buffer。[F] `window.cpp:593-598, 2240-2244, 2414-2428`
- PLE 表本身是模型级共享只读数据，`main_ss_` 持有，所有 batch slot 都读它；每序列只保存 `ple_prev[2]` 和 PLE history。[F] `window.cpp:375-376, 1421-1431, 1589-1608`

**（c）batch slot 的状态连续**

- 每个 slot 是独立 `SeqSet`：一组指向大 buffer 的视图（`gstBig_`、`hbBig_`、`kqBig_`、…），每个 slot 的 `hp`、`pend_fold`、`last_T`、`last_tokens`、`ple_prev` 分开。[F] `window.cpp:437-477, 785-798, 2079-2118`
- 激活一个 slot 时只交换 buffer 句柄和标量（`swap_state`），不搬 GPU 内容；同一时刻只有一个 slot 的视图是“live”。[F] `window.cpp:2065-2077, 2151-2157`
- `run_slots` 默认（`STRATA_METAL_BATCH_ROWS=1` 且 `bigs_ok_`）把所有活跃 slot 放进**一个窗口**，每行一个 slot；否则串行地逐 slot 跑 1 行窗口并逐个 `commit`。[F] `window.cpp:2159-2176`；`Strata/src/core/verify.cpp:4671-4686`
- slot 准入/迁出 `slot_copy`：GPU 必须空闲（文档明确），`pend_fold_` 必须为 0；非 `kv_only` 时 memcpy 全部状态（GDN/conv/PLE/tail/dead），始终 memcpy 前 `upto` 个 cell 的 K/V/scale/pooled；`kv_only` 只拷 K/V。[F] `window.cpp:2178-2211`
- 失败模式：`slot_copy` 在 fold pending 时返回错误；`run_slots` 拒绝重复行/越界 slot。[F] `window.cpp:2182, 1568-1570, 2168`

**（d）reset 的边界**

`reset()` 清零 GDN state、两种 parity 的 conv history、PLE history、indexer tail/dead（包括草稿层的 tail/dead）；**不清零 K/V、scale、pooled**。[F] `window.cpp:2276-2294`
[I] 这是安全的，因为 QSA 只读取 `[0, 当前 cell)` 的 K/V，而新序列的位置重写会覆盖旧值；但任何跳过位置直接读旧 cell 的路径都会读到上一条序列的数据；当前代码没有这种路径。该假设未通过单独测试验证。[U]

### 5.2 取消

- **GPU 命令缓冲不可取消**：`run_graph_seg` 没有取消参数，段间主机回调总是被调用；命令缓冲失败时进程 `exit(5)`。主机自旋等待事件，没有 sleep/超时。[F] `mtl_rt.mm:1066-1105`
- **主机侧取消是窗口级/分块级的**：solo 请求通过 `stop_req` 在窗口之间、prompt chunk 之间检查；批量请求用 `BSTOP <slot>`，在该 slot 的下一个窗口结束后返回 `cancel`。[F] `Strata/src/program/generate.cpp:13778-13823, 16894, 16970, 19441, 15447-15451, 14774`
- **预取取消只对“未开始”的 job**：`at_layer` 丢弃队列中 state==1 的预取；`cancel_slot` 只处理排队项，不中断已发出的 `pread`；已在 state==2 的读会继续完成并占用 slot。[F] `stream.cpp:351-363, 643-650, 310-336`
- **prompt scratch 的 hold**：`hold_region(true)` 先取消排队预取，再等 `outstanding_==0`（在途读必须完成），然后清空并占用这些 slot；`hold_region(false)` 归还给 LRU（retired 槽除外）。[F] `stream.cpp:767-795`
- [I] 因此 SSD 读延迟与每 token 的 SSD 等待（源码记录 31.5 ms/token、单次 1.75 MB 读 2.97 GB/s）会直接推迟取消的生效；长窗口（8 行）或 prompt chunk 期间的取消延迟按窗口/chunk 计。

### 5.3 资源释放

- `ExpertStream` 析构：置 `stop_`、唤醒并 join 所有 I/O 线程、关闭 fd；**没有 `munmap`，也没有 `munlock`**。[F] `stream.cpp:51-59`
- arena 是 `mmap(MAP_ANON)` 的匿名页，包装成 MTLBuffer；进程退出时由系统回收；`mlock` 的页同样在退出时释放。[F] `stream.cpp:461-466, 548-572`
- prompt 的独立 region 也是匿名 `mmap`，同样没有显式 `munmap`。[F] `stream.cpp:755-765`
- `Window::~Window` 只做 `df2_free`、关闭 logpos、打印 profile；真正的 MTLBuffer/Context 释放依赖对象析构。[F] `window.cpp:1957-1961`
- 启动时 `purge_device_allocations(32 MiB)` 把共享主机代码上传但 Metal 不读的设备权重副本设为 purgeable-empty 并移出 residency set。[F] `window.cpp:1647-1651`；`runtime.cpp:439-457`
- 会话层：parked conversation 有独立预算和 slot 数上限，`make_room` 淘汰最久未用；被 `pinned` 的共享前缀不会被淘汰；超出预算时拒绝 parking 而不是无限增长。[F] `Strata/include/strata/core/conversation_cache.hpp:249-260, 383-410, 519-521`
- 失败路径：arena 超过 4 个 buffer → 返回错误；读/无槽/命令缓冲/编译失败 → `exit(6/5/3)`；没有热恢复/降级机制。[F] `stream.cpp:450, 288-291, 675-677`；`mtl_rt.mm:1099-1102`；`mtl_rt.mm:332-342`

### 5.4 I/O 带宽与延迟边界

- **默认并发**：6 个 I/O 线程（`STRATA_METAL_IO_THREADS`），专家读取按 `split_`（默认 1）切分；GGUF 三切片时每专家 3 个请求，`.experts` 时 1 个请求。不同专家的 job 可以在多个线程并行，但**同一层的完成等待是集合 barrier**：`at_layer` 要等本层所有 wanted 专家全部 `state==0`。[F] `stream.cpp:152-153, 278-308, 683-692`
- **同步成本按层计**：一个 decode 窗口 48 次 handshake（每层一次），每次都要等主机查表 +（可能的）SSD 读；源码文档明确写「成本是每层固定的 handshake，不是 SSD」，并记录 M5 Max UD-Q5 story 在 `--spec 3` 下 46–51 tok/s（无 MTP 28）。[F/M] `Strata/docs/MAC.md:190-192`
- **源码记录的 SSD 数字**（未复现）：M4 Mac mini 32 GB、IQ3_XXS、arena 12 GB、6K prompt 后：`.experts` 一读/专家 decode 8.62 tok/s、SSD 等待 31.5 ms/token；GGUF 三读/专家 7.37 tok/s、46.6 ms/token；单次 1.75 MB 读 2.97 GB/s，三次 0.58 MB 读 2.30 GB/s。[M] `Strata/docs/MAC.md:294-305`
- **预取能隐藏的量**：默认 top-6/top-10 的下一层专家；miss 的读延迟只部分被当前层计算覆盖。任何 `at_layer` 的 miss 都会让 GPU 停在段边界等待。[F] `stream.cpp:577-618, 683-692`
- **prompt chunk 更大**：streaming Mac 上 prompt chunk 默认 4096（≥96 GB）或 1024（更小），源码记录 4K prompt 在 1024/2048/4096 chunk 下 700/920/1100 tok/s（M5 Max UD-Q5）。prompt chunk 会预取**下一层全部专家**，因此 I/O 峰值远高于 decode。[F/M] `window.cpp:2913-2920`；`Strata/docs/MAC.md:307-310`
- **没有自适应限流**：没有基于带宽/队列深度的反馈；预取深度是环境变量常数。队列是无界 deque（受 slot 数和 victim 可用性约束）。[F] `stream.cpp:113-121, 338-349`
- **PLE 表是另一条独立 I/O 流**：16 行/token、4 KiB 页、行缓存 + 去重 + 按偏移排序；源码注释记录冻结语料上 1M 行缓存可服务约 82% 读、长 prompt 内 20–34% 行重复。[M] `ple_reader.hpp:11-18`；`ple_reader.cpp:30-96`
- **resident 路径**：模型 mmap + `MADV_WILLNEED`，没有 SSD 流式；`wanted` 只在映射权重放不下时才切换。[F] `stream.cpp:34-49`；`window.cpp:724-753`

### 5.5 边界清单（可直接引用的硬限制）

| 边界 | 行为 | 证据 |
|---|---|---|
| 上下文 | `pos0 + T + 1 >= max_cells_` 直接拒绝 | `window.cpp:1410` |
| 窗口 | `Tn ∈ [1, MAXT=8]`；batch 行数同 | `window.cpp:1409, 1563` |
| batch slot | 合并窗口最多 8 行；更多 slot 时 `bigs_ok_=false`，逐 slot 串行窗口 | `window.cpp:3448, 2130-2132, 2159-2176` |
| arena buffer | 最多 4 个 MTLBuffer | `stream.cpp:423-450` |
| 专家缺失且无空闲槽 | `exit(6)` | `stream.cpp:675-677` |
| 读失败 | `exit(6)` | `stream.cpp:288-291, 303-306` |
| 编译失败 | `exit(3)` | `mtl_rt.mm:332-342` |
| command buffer 失败 | `exit(5)` | `mtl_rt.mm:1030-1033, 1099-1102` |
| 取消 | 窗口/分块边界；在途 SSD 读不可中止 | 5.2 节 |
| checkpoint | `checkpoint_save` 会先执行 pending fold；`slot_copy` 在 pending fold 时拒绝；checkpoint 不含 K/V | `window.cpp:2248-2254, 2182, 255-263` |
| 释放 | 无显式 munmap/munlock；进程退出回收 | `stream.cpp:51-59, 461-466` |
| 状态预算 | 每序列状态随 max_cells 线性增长（见附录） | 计算 |


## 6. 问题 5：与本项目 Bonsai2 / SSD 研究的相同点与差异

项目既有结论（固定来源）：
- Bonsai2 27B 是 64 层 dense/hybrid，hidden 5120、FFN 17408，**没有 MoE 专家**；Strata Mac 主路径是 48 层、2560 hidden、640 专家宽、512 experts top-10。[F] `CoreAI-LLM-Bonsai2-Feasibility.md:64-86`；`PROJECT_HANDOFF.md:487-500`
- 项目对稠密 SSD 分层的下界：`I/O 时间 ≈ W_cold / B`，吞吐上界 `B / W_cold`；示例每 token 6 GB、3 GB/s → 约 2 s/token（示例假设，不是本机测量）。[F/计算] `CoreAI-LLM-Bonsai2-Feasibility.md:140-144`
- Core AI 当前公开路径没有通用的逐层权重换入；ANE 约束下 SSD 分层只解决容量，不解决算子落点。[F] `CoreAI-ANE-Feasibility.md:85-91`；`PROJECT_HANDOFF.md:42-43`

| 维度 | Strata Metal（本 commit） | Bonsai2 27B / 本项目 SSD 研究 |
|---|---|---|
| 后端 | Metal（GPU），非 Core AI/ANE | 目标 Core AI/ANE；官方 MLX/Prism 仅作参考 |
| 模型结构 | MoE 48L/2560/640，512 experts top-10，GDN+QSA hybrid，PLE/HC | dense hybrid 64L/5120/17408，无 MoE，linear+full attention |
| 换出对象 | routed experts（稀疏，每 token 每层约 10 个专家） | 若做分层，只能换 dense block/层权重（每 token 需要全部冷权重） |
| 常驻集 | 全部 dense + shared expert + head + embedding（+ 可选 MTP） | 没有“路由稀疏”可依赖；必须显式选择常驻块 |
| 状态 | GDN recurrence + conv history + PLE history + INT8 QSA K/V + indexer；每序列独立 | GatedDeltaNet 递推（源码显式 FP32）+ attention KV；Bonsai2 KV 预算项目已按 FP16/BF16 估算 |
| 调度接口 | 一个 command buffer 内 48 段 + `MTLSharedEvent` 主机回调 | 只有函数级调用；没有发现函数内主机回调 |
| I/O 技巧 | 专用 fd、`F_NOCACHE`、`.experts` 一读/专家、预取下一层 | 同样的无缓冲读/预取思路可借鉴；但每 token 字节数大得多 |
| 内存守卫 | keep-free/footprint cap/分步填充/shrink/wired arena | 需要另做；项目已有 16 GiB 容量研究，但未实现调度器 |
| 实测 | [M] M4 32 GB 上 7.7–14.1 tok/s（streaming），M5 Max 上 UD-Q5/Q6 28–51 tok/s | 无本机实测；不能把 Strata 成绩当 Bonsai2 成绩 |
| 兼容性 | 几何 19 项 + `MAXT`/状态布局/专家文件全部绑定 Flash-Next | 需要新模型图、Hadamard、混合状态、Core AI 后端（项目既有结论） |

**相同点**（可迁移的问题意识）：
1. 容量不足时“热集驻留 + 冷集按需读 + 预取重叠”是可行方向；Strata 证明在 MoE 稀疏访问下可以做得很细。
2. 无缓冲 I/O、专用 fd、旁路连续文件、按热度铺初始集，这些手段与模型无关。
3. 状态连续性（递推状态 vs 位置化 KV）和 batch slot 复制，是任何多序列调度器都要解决的问题；Strata 给出了一个可工作的具体分解。
4. 大规模常驻 + 开发工具并行的 macOS 风险是真实的：源码记录了大 arena 触发 watchdog panic，并因此引入 keep-free/footprint cap/wired 策略。[M] `arena_budget.h:49-78`

**差异（不能直接类比的原因）**：
1. **稀疏性**：Strata 的容量收益来自「每 token 只读路由到的专家」，dense 部分是常驻的；Bonsai2 没有专家，若换出 dense 权重，每 token 的冷字节数是数量级差异。项目既有 I/O 下界分析仍然成立。[F/I]
2. **执行接口**：Strata 的逐层 handshake 依赖 Metal command buffer 的事件切段；Core AI 当前函数级接口没有等价物。把 Strata 代码搬过去不能得到同样的流水线。[F/I]
3. **几何/状态**：48L/2560/512 experts/GDN+QSA/PLE/HC 与 64L/5120/17408/dense hybrid 完全不同；kernel、状态布局、checkpoint 契约都要重写。[F]
4. **后端目标**：Strata 是 Metal GPU 引擎，不提供 ANE 路径；项目要求 ANE 为主。SSD 换入与算子落点是两个独立问题（项目既有结论）。[F] `CoreAI-ANE-Feasibility.md:85-91`
5. **平台实现**：Strata 的预算/内存守卫依赖 macOS VM 统计和 `mlock`；这些在 Core AI runner 的进程模型下需要重新验证（尤其 ANE 编译/执行可能发生在系统服务进程）。[F/U]


## 7. 对 integration-architect 的直接输入（不替代综合方案）

可以作为候选复用的模块/设计（按价值排序）：

1. **预算算术 + 内存守卫**：`arena_budget.h` 的口径（keep-free、footprint cap、avail 只算可无代价回收的页、分步填充、提交前 shrink）在任何 macOS 主机调度器里都适用，且是纯函数、可单测。
2. **分层热度驻留 + 可取消预取**：适用于「专家/块」粒度的任何后端；关键设计是「当前层钉住、下一层预取、未开始才可取消、已开始必须完成」。
3. **状态模型**：递推状态 checkpoint（小、必须精确）+ 位置化 KV 镜像（大、可按前缀拷贝）+ batch slot 字节前缀复制。这个分解可以独立于 Metal 复用。
4. **无缓冲 I/O 与旁路连续文件**：对任何 SSD 换入都适用；是否值得做取决于冷读的粒度。
5. **观测口径**：命中/预取/迟到/取消/等待时间/填充带宽，作为最小诊断集合。

明确不可作为 Core AI 方案直接使用：

- Metal 逐层切段/主机回调（Core AI 无等价接口，需函数拆分或等待新 API）。
- Qwen3.8-Flash-Next 的 kernel/几何/状态布局/`.experts` 格式/MTP 包。
- 「专家槽位 + `smap` 间接寻址」在 Core AI 权重模型下的等价性未验证。


## 8. 未验证项与建议的最小验证

| 项 | 状态 | 建议验证 |
|---|---|---|
| Core AI 是否支持函数内主机回调/多段图 | [U] 本次只读源码，未查 Core AI runtime 内部 | 查 `coreai-models`/`coreai-optimization` 的 API 与文档；最小实验：两个 function 串联并测函数间固定开销 |
| Core AI 是否允许运行期替换权重/动态专家输入 | [U] 未找到公开接口 | 用最小 `.aimodel` 测试输入张量/权重更新路径；若只能整模型重载，则槽位模型不可行 |
| Strata 的 SSD 数字在本机（M1 16 GiB）是否成立 | [U] 未运行，且机型不同 | 若用户批准，另起实验：小模型/合成读测 SSD 带宽与 `pread(F_NOCACHE)` 延迟；不要直接搬 M4/M5 数字 |
| 每序列状态 174 MiB（4K）/563 MiB（32K）是否与真实分配一致 | [C] 由常量计算，未读运行日志 | 用 Strata 启动日志的 `batch slots ... GB each` 对照；或按公式复核 |
| `reset` 不清 KV 的安全性 | [I] 依赖“QSA 只读当前 cell 之前”的设计 | 代码审计 QSA kernel 的读取边界；或写单测（但本次不运行） |
| wired arena 在 ANE/Core AI 进程模型下的效果 | [U] 完全未验证 | 需要新实验；不要在文档中声称可迁移 |

本次**没有**：构建 Strata、运行任何二进制、下载模型、测量 I/O、修改源码。所有 Strata 速度数字均为源码/文档记录 [M]，不是本机结果。


## 9. 关键代码索引（供复核）

### 9.1 offload / arena

- `Strata/metal/src/engine/stream.h:1-16` — 设计总览（dense 常驻、arena、F_NOCACHE、逐层握手、profile 填充）
- `stream.h:34-72` — ExpertStream 接口；`stream.h:77` — Slot 状态 0/1/2/3
- `stream.h:120-130` — 默认 I/O 线程/预取深度、`ne_=512`
- `stream.cpp:34-49` — streaming 判定
- `stream.cpp:51-59` — 析构（无 munmap/munlock）
- `stream.cpp:61-65, 113-116` — `F_NOCACHE`/`F_RDAHEAD`
- `stream.cpp:79-124` — `.experts` 头校验与抽查
- `stream.cpp:125-151` — size class 合并
- `stream.cpp:152-163` — I/O 线程、split、预取深度/位置的默认值
- `stream.cpp:169-179` — `pread` 循环
- `stream.cpp:181-221` — dense 读取与 offset 重写
- `stream.cpp:229-273` — LRU unlink/front/back/victim
- `stream.cpp:278-308` — 专家分片读取
- `stream.cpp:310-336` — I/O 线程主循环
- `stream.cpp:338-349` — submit（urgent/prefetch）
- `stream.cpp:351-372` — cancel_slot / promote_slot
- `stream.cpp:374-483` — make_arena 布局（profile、class、min_slots、4 buffer、recheck、mmap）
- `stream.cpp:485-539` — 分步填充与 retired
- `stream.cpp:548-572` — mlock
- `stream.cpp:577-618` — ahead（预测预取）
- `stream.cpp:620-718` — at_layer（pin、miss、等待、prompt 全层预取、decode 预取）
- `stream.cpp:722-795` — prompt region / hold_region
- `stream.cpp:806-825` — 统计输出

### 9.2 引擎 / 状态

- `Strata/metal/src/engine/window.cpp:1-13` — 引擎总览
- `window.cpp:122-135` — MAXT/状态字节常量
- `window.cpp:437-477` — 状态 buffer、batch big-buffer 视图、SeqSet
- `window.cpp:693-708` — 几何检查
- `window.cpp:715-753` — streaming/常驻分支、mmap、MADV_WILLNEED
- `window.cpp:785-798` — NSET 与 per-set stride
- `window.cpp:839-853` — GDN/QSA 状态分配
- `window.cpp:907-921` — load_dense、预测 buffer
- `window.cpp:1074-1343` — 单层：GDN/QSA、router、cut、routed experts、combine
- `window.cpp:1213-1223` — 下一层/下下层 router 预测 GEMV
- `window.cpp:1236-1240` — 专家 slot 内偏移
- `window.cpp:1310-1317` — arena 参数与 cut 插入
- `window.cpp:1407-1558` — run（窗口缓存、PLE、层循环、head）
- `window.cpp:1611-1614` — run_ds / run_graph_seg
- `window.cpp:1638-1736` — stream_arena（预算、purge、shrink、fill、footprint 打印）
- `window.cpp:2021` — 单行窗口在 step 内提交
- `window.cpp:2041-2063` — fold
- `window.cpp:2065-2211` — swap/alloc/slots_init/run_slots/slot_copy
- `window.cpp:2246-2317` — checkpoint_save/reset/checkpoint_restore
- `window.cpp:2319-2354` — commit（延迟 fold、PLE、token pair）
- `window.cpp:2855-3345` — prompt chunk（矩阵单元路径、流式 cuts、region）
- `window.cpp:3448-3552` — 导出 API（`window_run_slots`、`window_slot_copy_main`、`window_commit` 等）

### 9.3 主机 / 调度

- `Strata/metal/src/mtl_rt.mm:1066-1105` — `run_graph_seg`（分段、事件信号/等待、主机自旋）
- `Strata/metal/src/mtl_rt.h:133` — 接口声明
- `Strata/src/core/verify.cpp:3245-3265` — Metal run
- `verify.cpp:3870-3880` — Metal commit
- `verify.cpp:3951-3975` — init_slots
- `verify.cpp:4671-4700` — run_slot_rows（Metal：每行在自己的 slot 状态里运行并提交）
- `verify.cpp:4808-4820` — commit_slot_prefixes（Metal 无额外工作）
- `Strata/src/program/generate.cpp:14279-14302` — BSlot 定义
- `generate.cpp:14372-14480` — slot 拷贝（Metal 走 `window_slot_copy_main`）
- `generate.cpp:14577-14740` — batch_step（窗口组装、run_slot_rows、commit）
- `generate.cpp:15447-15540` — BSTOP/BCO/BGEN 协议
- `generate.cpp:13778-13823` — solo stop_req
- `Strata/src/platform/direct_file.cpp:264-315` — POSIX 线程池 + F_NOCACHE/O_DIRECT
- `Strata/src/ngram/ple_reader.cpp:30-96` — 行缓存（8-way、有界）
- `Strata/include/strata/ngram/ple_reader.hpp:1-18, 62-100` — PLE 表 I/O 设计
- `Strata/include/strata/core/conversation_cache.hpp:249-260, 383-410, 519-521` — 会话预算/淘汰
- `Strata/include/strata/core/geometry.hpp:20-66` — 几何默认值
- `Strata/include/strata/core/geometry_checks.hpp:12-46` — 编译期硬约束
- `Strata/include/strata/artifact/gguf_reader.hpp:805-845` — 19 字段运行时比对
- `Strata/metal/src/engine/geo.h:1-73` — kernel 宏覆盖与固定“family”常量
- `Strata/metal/src/engine/arena_budget.h:75-175` — 预算算术
- `Strata/docs/MAC.md:57-78, 180-193, 294-310` — 官方设计说明与历史测量 [M]
- `Strata/docs/GDN_CONTRACT.md:5-46` — GDN 状态/提交语义（CUDA 参考，与 Metal 同构）
- `Strata/docs/BATCHING.md:1-12, 143-166` — 批量 slot 的通用说明（CUDA 侧为主）

### 9.4 项目对照材料

- `CoreAI-LLM-Bonsai2-Feasibility.md:64-86, 140-144, 150-151` — Bonsai2 几何/SSD 下界/建议
- `PROJECT_HANDOFF.md:487-500` — Strata vs Bonsai2 兼容性表
- `CoreAI-ANE-Feasibility.md:85-91` — ANE 目标下 SSD 分层的边界


## 附录 A：每序列状态大小的计算估计 [C]

公式来自 `window.cpp:128-135, 766, 785-798` 与几何默认值。`MAXC = max(4096, (max_cells+64)/4*4+64)`；`max_context` 默认 4096（`generate.cpp:606`），所以 4096 ctx → `MAXC=4224`；32768 ctx → `MAXC=32896`。

| 组成 | 公式 | 4096 ctx | 32768 ctx（MAXC=32896） |
|---|---:|---:|---:|
| GDN recurrence（36 层） | 36 × 4×128×48×128 | 113,246,208 B | 113,246,208 B |
| conv history（36 层 × 2 parity） | 36 × 2 × 4×10240×3 | 8,847,360 B | 8,847,360 B |
| PLE history | 4×9×10240 | 368,640 B | 368,640 B |
| QSA K/V + scales + pooled + tail/dead（12 层） | 见下 | 60,057,600 B | 467,429,376 B |
| **合计** | | **182,519,808 B ≈ 174 MiB** | **589,891,584 B ≈ 563 MiB** |

QSA 每层：`2 × MAXC×512`（K/V）+ `2 × 16×MAXC`（scales）+ `4×(MAXC/4+2)×128`（pooled）+ 2,560（tail/dead）。

- 这是 **Metal 窗口自身**的状态，不含 `SessionState` 的其他 host 侧数组、草稿层、logits/scratch、MTP 包和其它进程内存。[C]
- 与 `docs/BATCHING.md:143-147` 中 CUDA 侧「32K、8-bit KV 每 slot 0.56 GiB」的数量级一致，可作为交叉检查；但不是本机实测。[C]
- `slots_init` 会打印每 slot 的实际字节数（`window.cpp:2146-2148`），可用真实启动日志替换本估算。[U]

## 附录 B：一次 decode 窗口的因果链（便于画时序）

```
host: run(T, tokens, pos0)
  ├─ embedding/PLE rows (host)
  ├─ encode graph (48 layers + head), cuts_ = [每层 expert GEMM 前]
  └─ run_graph_seg
       for s = 0..47:
         GPU 执行 segment s（到本层 router/shared expert 为止）
         GPU signal ev(2s+1); wait ev(2s+2)
         host 自旋等到 signal
         host: at_cut(s) = at_layer(s, ids, pred)
            ├─ 取消无用预取（仅排队）
            ├─ pin 已驻留/在途
            ├─ miss -> victim -> submit urgent pread
            ├─ 等本层 wanted 全部读完
            └─ 预测并预取下一层（decode）或整层（prompt chunk）
         host: ev.signaledValue = 2s+2  → GPU 继续
       GPU: 剩余 segment（combine/head/argmax）
host: finish()/sample、commit(n_keep)（GDN fold 延迟到下一窗口）
```

证据：`window.cpp:1407-1558, 1611-1614, 540-543, 1316`；`stream.cpp:620-718`；`mtl_rt.mm:1066-1105`。[F/I]
