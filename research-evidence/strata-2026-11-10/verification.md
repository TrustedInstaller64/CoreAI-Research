# T10 安全与完整性审计（提交前门禁）

- 日期：2026-11-10（Asia/Shanghai）
- 执行者：security-verifier
- 范围：Git 快照 82be2fb 的已跟踪文件；未提交的 README / PROJECT_HANDOFF 改动；未跟踪报告 `CoreAI-Strata-Integration-Feasibility.md`；本地研究目录 `research-evidence/strata-2026-11-10/`；`.gitignore` 与 `.git/info/exclude`；Strata 克隆与下载预算。
- 方法：`git ls-files -s`、`git ls-tree -r -l`、`git status --porcelain -uall`、`git check-ignore -v`、`git grep`（仅输出文件/计数，不打印凭据值）、受限 `grep -RIl`、Python `os.walk` 体积核算、`du -sk`、进程与日志时间检查。未修改任何研究结论、模型或 Strata 源码。
- 结论：**PASS（可提交/可交付）**。未发现真实密钥、Cookie、私钥、完整环境变量、对话正文或可重构 token ID；无大文件进入 Git；要求的 ignore 规则全部经 `git check-ignore` 实测生效；Strata 克隆字节已计入预算且累计 1,925,983,727 B < 3,000,000,000 B。存在少量低风险备注（见第 9 节），均不阻塞。

---

## 1. 密钥与凭据扫描

扫描模式（12 组）：OpenAI/Anthropic/GitHub/Hugging Face/AWS/Google/Slack token 前缀；PEM 私钥头；`api_key/client_secret/access_token/auth_token/password/private_key` 赋值；`Bearer`；`Cookie`；`Authorization` 头；大写环境变量赋值行；`token_ids/input_ids/output_ids` 数组；长整数 token 数组；`user:/assistant:/human:` 对话标记；URL 内嵌凭据。

结果：

| 检查项 | 结果 | 说明 |
| --- | --- | --- |
| 真实 token 前缀（sk-、sk-ant-、ghp_、hf_、AKIA、AIza、xox*） | 0 命中 | 已跟踪、未提交报告、研究目录均无 |
| PEM/OpenSSH 私钥块 | 0 命中 | — |
| 凭据赋值（引号值 ≥8 字符） | 0 命中 | — |
| `Bearer` / `Cookie` / `Authorization:` 带值 | 0 命中 | `runtime-model.md:120` 仅为 API 文档措辞，无值 |
| URL 内嵌用户名:密码 | 0 命中 | 仅公开 HTTPS/SSH 仓库 URL |
| 完整环境变量转储 | 未发现 | 仅示例脚本中的 4–6 个非敏感变量：`HF_HOME`、`HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE`、`OMP_NUM_THREADS` 等（`PROJECT_HANDOFF.md:340-343`）；`ClaudeCode-Cost-Config-Snapshot-2026-11-04.json` 明确只记录非敏感设置且注明未复制 API key |
| 对话正文 | 未发现 | `startup-sample.txt` 无 prompt/messages 命中；`role:user/assistant` 命中仅出现在代码/文档（`coreai_cli.py`、`measure_request.py`、`web/README.md`） |
| 可重构 token ID 数组 | 0 命中 | 无 `token_ids/input_ids/output_ids` 或长整数序列 |

**已知占位符（非凭据）**：`research-evidence/ClaudeCode-CoreAI-Integration-2026-11-04.md:21-22` 的 shell 示例含 `ANTHROPIC_AUTH_TOKEN` 本地占位串（14 字符、非 `sk-ant-` 前缀）与空 `ANTHROPIC_API_KEY=''`；这是 Ollama 接法示例，不是真实密钥，无需处置，但不应替换为真实 token。

结论：**无真实密钥或凭据进入快照**。

---

## 2. 隐私与数据边界

- 未发现把项目数据、研究内容或对话上传到外部服务的记录；仓库无 remote（`git remote -v` 为空），快照仅本地。
- 报告与 clone-record 含本地绝对路径（含用户名）与本地目录名；另有 12 个已跟踪文件本就含 `/Users/...` 路径。属低风险 PII，仅本地可见；未发现密码、token 或机器指纹之外的敏感凭据。
- Git 提交元数据含本机作者名/邮箱（正常提交行为；本报告不复述其值）。
- Strata 克隆记录保留 HTTPS/SSH 偏差说明（`clone-record.json:47-68`），未包含任何认证信息。

---

## 3. 大文件与文件类型

| 项 | 结果 |
| --- | --- |
| 已跟踪文件数 | 47（HEAD 82be2fb） |
| 最大已跟踪 blob | 239,211 B（`deployment/qwen3-0.6b/evidence/startup-sample.txt`） |
| 仓库对象大小 | 约 864 KiB（`git count-objects -vH`：56 objects / 388 KiB loose；任务记录 864K） |
| 最大未跟踪非忽略文件 | 38,602 B（`CoreAI-Strata-Integration-Feasibility.md`） |
| 研究目录总量 | 172 KiB（6 个文件，本审计后为 7 个含本文件） |
| 非普通文件（symlink/子模块/可执行位异常） | 0（`git ls-files -s` 仅 100644/100755） |
| 二进制/归档/权重误入 | 0（`file` 检查无二进制；无 `*.gguf/*.safetensors/*.bin` 等） |

结论：**无大文件或二进制进入 Git**；未发现未跟踪巨型文件。

---

## 4. .gitignore 与本地排除实测（git check-ignore）

以下均以仓库内真实存在的文件或代表性路径调用 `git check-ignore -q`，全部命中：

| 类别 | 代表性测试路径 | 命中规则 |
| --- | --- | --- |
| 下载缓存 | `downloads/.DS_Store` | `.gitignore:8:/downloads/` |
| 上游克隆 | `coreai-torch/…`、`coreai-optimization/…`、`coreai-models/…` | `.gitignore:9-11` |
| Strata 克隆 | `Strata/research/.../session_pressure_test.py` | `.gitignore:12:/Strata/`、`:13:/strata/`（macOS 大小写不敏感，两条均可命中） |
| 部署运行时 | `deployment/qwen3-0.6b/venv/…`、`cache/…`、`models/…` | `.gitignore:16-19` |
| 日志与工作区 | `deployment/qwen3-0.6b/logs/…`、`swift-workspace/…`、`swift-deps/…` | `.gitignore:20-22` |
| Python 缓存 | `deployment/qwen3-0.6b/__pycache__/*.pyc` | `.gitignore:23-24` |
| 模型/构建产物 | `*.aimodel`、`*.mlirb`、`*.safetensors`、`*.gguf`、`*.bin`、`*.onnx`、`*.ckpt`、`*.pt`、`*.pth` | `.gitignore:27-36` |
| 归档/安装包 | `*.whl`、`*.tar`、`*.tar.gz`、`*.tgz`、`*.zip`、`*.7z`、`*.dmg`、`*.pkg` | `.gitignore:39-46` |
| 日志/PID/临时 | `*.log`、`*.pid`、`*.tmp`、`*.bak`、`*.orig`、`*.rej`、`*.swp`、`.DS_Store`、`._*` | `.gitignore:49-55` |
| 凭据文件 | `.env`、`.env.local`、`*.pem`、`*.key`、`*.p12`、`*.pfx`、`*.jks`、`*.keystore`、`id_rsa*`、`id_ed25519*`、`.netrc`、`.npmrc`、`.pypirc`、`.git-credentials`、`secrets.*` | `.gitignore:58-68` |

正向对照（必须不被忽略）：`README.md`、`PROJECT_HANDOFF.md`、`.gitignore`、`docs/DEVELOPMENT.md`、`deployment/qwen3-0.6b/coreai`、`deployment/qwen3-0.6b/web/server.py`、`research-evidence/bonsai2-27b-config.json`、未跟踪报告——全部 `NOT-IGNORED`，符合预期。

本地排除：`.git/info/exclude:9` 排除 `/research-evidence/strata-2026-11-10/`（注释“Team research pending review (local-only exclude, not committed)”）。因此该目录（含本 verification.md）**不会进入 Git**，与“研究文件保持未提交、等待用户决定”的要求一致。注意该排除规则不被版本化，换工作副本时需重新确认。

特例：`CoreAI-Strata-Integration-Feasibility.md` 目前是未跟踪但**未忽略**；若有人执行 `git add -A`，它会被暂存。按当前“研究产物保持未提交”的决定，建议保持现状或另行明确处理；本审计未做任何修改。

---

## 5. Strata 克隆与下载预算

**克隆完整性**：

- `git -C Strata rev-parse HEAD` = `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`，与固定 commit 一致。
- `git -C Strata status --porcelain` 为空（工作树干净）；detached、shallow；`Strata/.gitmodules` 不存在；未检出 LFS pointer；无 build 目录。
- 父仓库未跟踪 `Strata/`（`git ls-files --error-unmatch Strata` 报 pathspec 不存在），且被 `.gitignore` 实测忽略。

**预算核算**（`clone-record.json:37-46`）：

| 项 | 值（bytes） |
| --- | ---: |
| 累计上限 | 3,000,000,000 |
| 克隆前已用 | 1,787,622,034 |
| 本次克隆（apparent 保守口径） | 138,361,693 |
| 累计 = 已用 + 克隆 | **1,925,983,727** |
| 剩余（计算值） | **1,074,016,273** |
| 剩余（记录值） | 1,074,016,273（一致） |
| 距上限余量 | 1,074,016,273 < 3,000,000,000，未超 |

- 记录把克隆字节明确计入预算（`used_before + clone_bytes`，并按较大 apparent 口径扣减；pack-only 口径另列为 1,176,463,214 B，仅作参考）。
- 本次实测 on-disk apparent：`downloads/` = 1,778,771,143 B（比记录已用少 8,850,891 B）；`Strata/` = 138,100,445 B（比记录少 261,248 B）；`du -sk Strata` = 148,512 KiB，与记录 allocated 完全一致。记录值均**不小于**实测值，属保守口径，不存在低估或重复计算。
- 今日 `downloads/` 无新增文件；本次研究轮未产生新下载。

**结论：strata 克隆字节已计入累计预算，1,925,983,727 B ≤ 3,000,000,000 B，合规。**

---

## 6. 仓库快照状态

- 提交：`82be2fb`（master），提交信息 `chore: initial local snapshot of CoreAI project`，提交时间 2026-11-10T11:44:46+08:00。
- `git rev-list --count HEAD` = 1；`git reflog` 仅一条 `commit (initial)`，无 amend/rebase 痕迹；无 remote，未 push。
- 工作树仅含预期改动：`M README.md`、`M PROJECT_HANDOFF.md`、`?? CoreAI-Strata-Integration-Feasibility.md`；研究目录经 `.git/info/exclude` 本地排除。无意外未跟踪文件。
- `README.md` / `PROJECT_HANDOFF.md` 的改动仅为 Strata 报告索引与阅读顺序说明，已扫描无凭据。

---

## 7. 未运行重型任务的检查

- clone-record 的 `not_performed` 明确列出未构建、未运行、未安装依赖、未下载模型、未拉全历史、未下载 LFS、未调用 GitHub API（`clone-record.json:83-91`）。
- 进程检查：未发现 `strata`、`coreai`、`ANECompilerService` 相关运行进程。
- 文件检查：研究开始（11:37 本地）后，`deployment/qwen3-0.6b/logs`、`models` 无新增文件；`downloads/` 今日无新增；`Strata/` 无 build 目录。
- 报告第 6 节把 E1–E3 列为需用户授权后另起任务，与项目验证/资源规则一致。

---

## 8. T8 报告边界审计（供 integration-architect）

针对 `CoreAI-Strata-Integration-Feasibility.md`（398 行）：

1. **许可**：`Strata/LICENSE:1-3` 为 MIT；`Strata/third_party/` 下至少存在 ggml、strata-ggml、antirez-ds4、sfnx、project-maya 等独立 LICENSE，另有 `sycl/third_party/ggml` 与 `data/dflash2-tuned/LICENSE`。报告第 4.3 节（:237）“主体 MIT、third_party 各自许可、复制代码需逐项审查并保留版权”与 `runtime-model.md:227` 一致，对“只借鉴方法、不引入代码”的 C 路线**足够**。建议（非阻塞）：在第 4.3 节风险句后补一句“不得直接复制第三方 kernel；模型权重许可需单独审查”，与证据原句完全对齐；由作者决定，本审计未改稿。
2. **下载预算**：第 1.2 节（:59-67）与第 0/4 节数字均对应 `clone-record.json:37-46`：1,787,622,034 + 138,361,693 = 1,925,983,727 ≤ 3,000,000,000，剩余 1,074,016,273 B；报告明确“任何 Strata 官方模型在本机现有授权下都不可下载”，未把“已批准下载”暗示成存在；本次未下载任何模型。
3. **运行边界**：第 6-9 行、第 74 行、第 283 行、第 301-302 行、第 331 行、第 358-359 行反复声明未构建/未运行 Strata、未导出/加载 Core AI、未跑 ComputePlan/Instruments；E1–E3 需用户授权，符合项目规则。
4. **数据/隐私**：报告不含凭据、无外部上传；含本地绝对路径与用户名（低风险，仅本地）；clone-record 的 HTTPS/SSH 偏差说明保留。
5. **结论边界**：未发现“Strata 已在本机运行”或“Core AI 已能加载”的错误声称；相反多处明确否认，并标注 [M]/[I]/[U]。
6. **第 67 行引用**：已修正。实测 `PROJECT_HANDOFF.md:81` 为 16 GiB（`grep -n` 证实），`Mac-16GiB-Model-Capacity.md:42-55` 为 5–8 GiB 模型进程预算，`coreai-model.md:242` 为汇总引用；报告 11 个本地链接 0 缺失。

---

## 9. 残差风险与建议

| 级别 | 项 | 建议 |
| --- | --- | --- |
| 低 | 未跟踪报告未被忽略，`git add -A` 可能误暂存 | 按用户“研究文件保持未提交”的决定保持现状；如需防误加，可加本地 exclude（需另行确认） |
| 低 | `.git/info/exclude` 是本地、不版本化 | 交接时说明：研究目录仅在当前工作副本被排除 |
| 低 | 文档含本地用户名/绝对路径；提交含作者邮箱 | 仅本地项目，可接受；若未来公开仓库需再做一次脱敏 |
| 低 | `.gitignore` 未覆盖 `*.jsonl/*.db/*.sqlite/*.png/*.pdf/*.mp4/*.wav` 等 | 当前仓库无此类文件；未来新增时补充规则即可 |
| 低 | 记录 `used_before` 比当前 `downloads/` 实测大 8,850,891 B | 记录为保守口径，不影响合规；无需调整 |

---

## 10. 关键命令（可复现）

```sh
git ls-files -s
git ls-tree -r -l HEAD | sort -k4 -nr | head
git status --porcelain -uall
git ls-files -o --exclude-standard
git ls-files -o -i --exclude-standard --directory
git check-ignore -q -- <path> && echo IGNORED || echo NOT-IGNORED
git check-ignore -v <path>
git grep -I -l -E -e '<pattern>' -- .
grep -RIlE -e '<pattern>' CoreAI-Strata-Integration-Feasibility.md research-evidence/strata-2026-11-10/
du -sk Strata
git -C Strata rev-parse HEAD && git -C Strata status --porcelain
python3  # os.walk apparent-size 核算 downloads/ 与 Strata/
```

敏感扫描只输出文件名/计数或掩码后的变量名，未打印任何凭据值。

---

## 11. 未执行项

- 未修改 `.gitignore`、`.git/info/exclude`、报告、README、PROJECT_HANDOFF、模型或 Strata 源码。
- 未运行 Strata、未构建/加载 Core AI、未下载模型、未做网络请求或 GitHub API 查询。
- 未对 Git 历史做 amend/rebase/push。
- 未打印真实密钥或提交作者邮箱。

---

## 12. T12 最终独立验证（2026-11-10T12:04:14+0800）

在 T10 完成后对交付状态做独立复核，结果 **PASS**：

| 检查项 | 实测结果 |
| --- | --- |
| HEAD 与提交数 | `82be2fb6964e7f5a9ef36b23e0b3d0b5fed6a6b6`（短 82be2fb），`git rev-list --count HEAD` = 1，分支 master |
| 历史改写 | `git reflog` 仅一条 `commit (initial)`；无 amend/rebase；无 remote、未 push |
| 工作树 | 仅预期状态：`M PROJECT_HANDOFF.md`、`M README.md`、`?? CoreAI-Strata-Integration-Feasibility.md`（38,702 B）；研究目录经 `.git/info/exclude:9` 本地排除 |
| tracked 体积 | 47 files，累计 769,263 B；最大 blob 239,211 B；无 symlink/子模块/二进制 |
| Strata | HEAD `504b143342a9fe1aa8320a7b31e11f5c0ac265c3`，工作树干净（0 行），父仓库已忽略；`du -sk` = 148,512 KiB |
| 预算 | 1,787,622,034 + 138,361,693 = 1,925,983,727 ≤ 3,000,000,000；剩余 1,074,016,273 B |
| 文档链接 | 报告 11、README 21、PROJECT_HANDOFF 63 个本地链接，缺失 0 |
| 重型任务 | 无 strata/coreai/ANECompilerService 进程；11:37 后 logs/models/downloads 无新增文件 |
| 报告改动复扫 | 作者于 12:04 仅在第 237 行补充第三方 kernel/权重许可限制；复扫无密钥模式；第 67 行引用仍正确（PROJECT_HANDOFF.md:81）；结论未变 |

**最终结论：T10 + T12 均通过；82be2fb 未被改写；研究产物按用户决定保持未提交。**
