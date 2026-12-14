# BGE-M3 自研代码镜像（`coreai-models-overlay/`）

## 1. 为什么存在本目录

顶层仓库的 `.gitignore` 将嵌套仓库 `/coreai-models/` 整目录忽略（其自身是独立 `.git` 仓库），因此直接放入 `coreai-models/` 内的自研源码与测试无法随顶层仓库提交并推送到 GitHub。

为确保异地重新 Clone 本仓库后仍能完整复现 BGE-M3 / XLM-R FP16 ANE 导出路径与单元测试，本目录按 `1:1` 原相对路径无损镜像保存了这 **4 个自研文件**，并附纯 Python 标准库同步工具 [sync_overlay.py](sync_overlay.py)。

## 2. 固定上游基线

- 上游仓库：`https://github.com/apple/coreai-models.git`
- 固定 Commit：`7fd2063f3ceeba2df21f22eb844e920673aaa1fa`

## 3. 镜像文件清单（4 个）

| 相对路径 | 作用 |
| --- | --- |
| [models/bge_m3/export.py](models/bge_m3/export.py) | BGE-M3 / XLM-R FP16 iOS 静态图导出脚本（支持 `bidi_tiled` q256、`additive_f16` mask 与 mmap 权重加载） |
| [models/bge_m3/README.md](models/bge_m3/README.md) | BGE-M3 导出器参数、输入输出契约与已知限制说明 |
| [python/src/coreai_models/models/ios/xlmr_encoder.py](python/src/coreai_models/models/ios/xlmr_encoder.py) | BC1S 布局 XLM-R / BGE-M3 编码器重实现（含外部词表 `GatherEmbeddings`、query-tiled `BidirectionalSDPA` 与独立 `XLMRobertaMaskForiOS`） |
| [python/tests/test_model_units/test_models/test_ios_layers/test_xlmr_encoder.py](python/tests/test_model_units/test_models/test_ios_layers/test_xlmr_encoder.py) | Tiny-config 数值精度、padding 不变性、导出图规范与 `TorchConverter` 冒烟单元测试 |

## 4. 异地 Clone 后的恢复与校验步骤

1. 按固定 commit 浅克隆上游 `apple/coreai-models` 到仓库根目录的 `coreai-models/`：

```bash
git init coreai-models
git -C coreai-models remote add origin https://github.com/apple/coreai-models.git
git -C coreai-models fetch --depth 1 origin 7fd2063f3ceeba2df21f22eb844e920673aaa1fa
git -C coreai-models checkout FETCH_HEAD
```

2. 使用 `sync_overlay.py` 将 4 个自研文件应用到 `coreai-models/` 并做 SHA-256 校验：

```bash
# 先预览将被覆盖/复制的文件
python3 coreai-models-overlay/sync_overlay.py --apply --dry-run

# 应用镜像文件到 ./coreai-models
python3 coreai-models-overlay/sync_overlay.py --apply

# 校验 SHA-256（期望输出 4/4 MATCH 且退出码为 0）
python3 coreai-models-overlay/sync_overlay.py --check
```

3. 若在本机 `coreai-models/` 中更新了上述 4 个文件，可通过 `--pull` 将改动回拉到 `coreai-models-overlay/` 后提交：

```bash
python3 coreai-models-overlay/sync_overlay.py --pull --dry-run
python3 coreai-models-overlay/sync_overlay.py --pull
```
