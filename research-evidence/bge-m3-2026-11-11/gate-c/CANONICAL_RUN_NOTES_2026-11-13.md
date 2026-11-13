# Canonical Gate C 运行记录（2026-11-13）

## 1. 第一次脚本运行（evidence-20261113T011934Z）—— 脚本 bug

`run_timed:6: read-only variable: status`：zsh 中 `status` 是只读特殊变量。  
修复：局部变量改名为 `rc`；新脚本 SHA `2ebe6d75c5d2f8fb5eb620f4919bbe2c247ef330820d9ee761cc1c699dda29b3`。  
未加载模型。

## 2. 第二次脚本运行（evidence-20261113T013203Z）—— 冷编译后 mask 首载失败

- `embed_cold` exit=1（488.25 s），`Foundation._GenericObjCError`；RSS 1.31 GB。
- `check` exit=0（0 s，只读 descriptor，不执行 mask）。
- `embed_warm` exit=1（2 s，同一错误）。
- `swift test` exit=0，**39 tests / 5 suites passed**，Release `fd4f6ebd…`、metadata `8fb081fb…`、manifest `c951970e…` 绑定正确。
- 结论：**24 层冷编译之后，紧接着加载外部 mask 资产会失败**；不是 mask 数值/资产问题。

## 3. CLI 探针（会话内）

- 冷探测（layers 重新特化）：585.58 s 后同一 `_GenericObjCError`，确认可重复。
- 归档 mask 缓存（`coreai-cache-archive/pre_canonical_warm_2026-11-13/`）后，在 **layers 热缓存**上重试：**成功**。
  - `tokens=4 truncated=0 padded=8192 dim=1024 layers=24 normalized=1 load=0.2s infer=21.45s compute=ANE`
  - vector dim 1024、L2 norm 1.000067949295044（与之前成功运行逐位一致）。
- 机制判断：mask 在“层冷编译后”首载失败；在“层热缓存后”首载正常。属运行时/编译器顺序问题，非资产缺陷。

## 4. 下一步

- 当前 layers + mask 缓存均为热且有效。重跑 canonical 脚本，`embed_cold` 是 GO 后第一进程但使用热磁盘缓存（脚本定义如此），应快速通过；`--check` 0 s、`embed_warm`、`swift test` 39。
- 证据需如实标注：第 2 次冷尝试失败；最终 canonical 使用热化 layers 缓存 + 干净 mask 缓存完成真实推理。
- 若未来要获得“真正冷编译 + 真实推理”的单一进程证据，需要修复运行时的 mask-after-cold-layers 顺序问题，或在 CLI 加载顺序上把 mask 提前/预热。

## 5. 成功的 canonical 运行（evidence-20261113T015952Z）

- 脚本 SHA：`2ebe6d75c5d2f8fb5eb620f4919bbe2c247ef330820d9ee761cc1c699dda29b3`（修复 `status` 后的版本）。
- 绑定：Release `fd4f6ebd…`（11,620,968 B）、metadata `8fb081fb…`、manifest `c951970e…`。
- `embed_cold` exit 0：`load=0.0s infer=15.23s compute=ANE`，tokens=14、padded=8192、dim=1024；max RSS **2.06 GB**。
- `--check` exit 0（0.0 s；roles unique=3、layers[24+mask]、cls[1]、mask[1]、query_tile tile=256、S=8192、hidden f16）。
- `embed_warm` exit 0：`load=0.0s infer=14.51s compute=ANE`。
- cold/warm 向量**逐字节相同**：dim 1024、L2 norm 1.0000015461529466、finite。
- `swift test`：**39 tests / 5 suites passed**（2 skipped：loadOnlyInterfaceCheck、dumpReferenceSamples），exit 0。
- 无错误/告警（stderr 无 `_GenericObjCError`、无 F32/topology 告警）。
- **缓存状态**：该 canonical 的 `embed_cold` 是 GO 后第一进程，但使用**热磁盘特化缓存**（layers/mask 已由前一次失败冷尝试与成功探针预热），load 0.0 s。纯冷尝试仍是 `evidence-20261113T013203Z`（mask-after-cold-layers 失败）。证据如实标注 warm-disk-cache cold。
