# run_gate_c.sh 修复记录（2026-11-13）

## 问题

首次 bare-Terminal 运行在 `== embed_cold ==` 处中止：

```
run_timed:6: read-only variable: status
```

原因：zsh 中 `status` 是只读特殊变量（`$?` 的别名），`run_timed()` 里 `local start end status` 直接报错。脚本在真正加载模型之前就退出，未执行任何推理。

## 修复

`run_timed()` 内把局部变量 `status` 改名为 `rc`（第 96/99/101-103 行），文件键名 `status=` 保留不变。未改任何模型/命令/guard 逻辑。

- 旧脚本 SHA（#43 曾绑定，作废）：`cbbfb877780bcbb014285a1ffefcb1918610f95cccf28dfb725b6b790125260c`（8,086 B）
- **新脚本 SHA：`2ebe6d75c5d2f8fb5eb620f4919bbe2c247ef330820d9ee761cc1c699dda29b3`（8,066 B）**
- `zsh -n` 通过；`run_timed` 用 `/bin/echo` 做了隔离 smoke test：exit 0、status 文件正确。

## 运行状态

- 中止的证据目录保留为历史：`gate-c/evidence-20261113T011934Z/`（仅环境/前几步，无模型加载）。
- 重新运行会创建新的 `evidence-<UTC>/`；不需要删除旧目录。
- 用户的 `cd /Users/TrustedInstaller/Documents/CoreAIG` 是笔误，正确路径是 `/Users/TrustedInstaller/Documents/CoreAI`；脚本内部使用绝对路径，cd 到正确根目录即可。
