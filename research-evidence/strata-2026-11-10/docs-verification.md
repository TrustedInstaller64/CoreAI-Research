# Strata 文档接入与验证记录（T9）

- 日期：2026-11-10（Asia/Shanghai）
- 任务：#9「更新 README/交接索引并验证文档」（docs-verifier）
- 范围：`CoreAI-Strata-Integration-Feasibility.md` 的索引接入与文档检查。
- 边界：本记录只做静态文档检查；未构建/运行 Strata，未下载模型，未导出/加载 Core AI 资产，未修改研究结论或证据等级，未执行 Git 操作。

## 1. 改动文件

| 文件 | 位置 | 改动 |
| --- | --- | --- |
| `README.md` | :24 | 研究资料表新增一行，链接新报告；状态注明“静态研究，未运行 Strata” |
| `PROJECT_HANDOFF.md` | :577 | 第 10 节目录树新增报告条目 |
| `PROJECT_HANDOFF.md` | :684 | 第 12 节阅读顺序第 5 条追加一句：新报告以本地 `504b1433…` 复核、未运行、未接入；旧提交 `5e8a4cca…` 的行号不可互套 |
| `research-evidence/strata-2026-11-10/docs-verification.md` | — | 新建本记录 |

未修改：

- `CoreAI-Strata-Integration-Feasibility.md` 正文、结论与证据等级。
- `PROJECT_HANDOFF.md:489,500` 与 `CoreAI-LLM-Bonsai2-Feasibility.md`（:74、:84、:86、:161）中的旧提交 `5e8a4cca…` 引用；这些是历史记录，按开发规范保留原样。
- `Strata/` 研究克隆及任何上游源码。

## 2. 实际执行的检查

1. **相对链接**（脚本扫描 Markdown 链接 + `os.path.exists`）：
   - `CoreAI-Strata-Integration-Feasibility.md`：11 个相对链接，0 缺失。
   - `README.md`：21 个相对链接，0 缺失。
   - `PROJECT_HANDOFF.md`：75 个相对链接，0 缺失。
2. **标题与结构**：新报告 39 个标题，层级无跳跃；文件 398 行，与作者报告一致。
3. **代码围栏**：新报告无围栏代码块（0 对），不存在未闭合围栏；命令均以 inline code 或 API 名出现，表中 `git init` 为方法描述，未执行。
4. **表格语法**：README 新增行与原表同列（每行 3 个 `|`，2 列），列数一致。
5. **引用抽样核对**（行号与内容）：
   - `clone-record.json:1-25,37-46,74,83-91`：提交、预算、旧版本、未执行项均一致。
   - Strata 源码：`docs/MAC.md:39-53,126-129,234,294-310`、`include/strata/core/geometry.hpp:23-60`、`metal/src/engine/window.cpp:699-708`、`src/split/src/model.hpp:22-42`、`LICENSE:1-3`、`docs/MODELS.md:144`：与报告陈述一致；速度/内存数字确为 [M] 并声明未复现。
   - 同目录证据：`coreai-runtime.md:9-15,28-34`、`coreai-model.md:232-244,265-278`、`engine-offload.md:1-10`：一致。
   - 项目文件：`PROJECT_HANDOFF.md:36-39,181-200,393-417,487-500,542-562`、`CoreAI-ANE-Feasibility.md:85-91`、`CoreAI-LLM-Bonsai2-Feasibility.md:140-144`、`Mac-16GiB-Model-Capacity.md:42-55`：内容匹配；本次插入在 577/684 行，未影响上述被引行号。
6. **证据等级抽查**：第 2.2 节 Strata 吞吐/SSD 等待为 [M] 且注明未复现；第 5.3 节把运行、加载、ANE 落点、释放后内存等列为 [U]；未发现把 [M] 写成 [P] 本机事实。
7. **边界一致性**：下载上限 3,000,000,000 B、克隆后剩余 1,074,016,273 B（≈1.00 GiB）、16 GiB 内存、约 29 GiB 磁盘、ctx256 基线与 `CLAUDE.md`/`PROJECT_HANDOFF.md` 一致；报告明确“Strata 未在本机运行、Core AI 未加载它”。
8. **单一维护位置**（`docs/DEVELOPMENT.md` §2）：README 与交接只保留链接和一行状态；方案矩阵、证据与未验证项仅维护在报告中，未复制正文。

## 3. 发现（未直接修改）

1. **轻微引用偏差（已修正并复核）**：`CoreAI-Strata-Integration-Feasibility.md:67` 曾将“16 GiB / 模型进程 5–8 GiB 预算”引到 `PROJECT_HANDOFF.md:84-89`；实际 16 GiB 在 `PROJECT_HANDOFF.md:81`，5–8 GiB 预算在 `Mac-16GiB-Model-Capacity.md:42-55`。2026-11-10 由 integration-architect 按 team-lead 转达修正（只改引用，未改结论）：16 GiB 改引 `PROJECT_HANDOFF.md:81`，预算改引 `Mac-16GiB-Model-Capacity.md:42-55`，保留 `coreai-model.md:242` 作为汇总引用。docs-verifier 复核：报告内 `PROJECT_HANDOFF.md:84-89` 残余 0 处；11 个本地 Markdown 链接 0 缺失；398 行、39 个标题无跳级、无围栏代码块。
2. **既存问题（非本次引入）**：`PROJECT_HANDOFF.md` 第 12 节有两个“9.”编号（第 688、689 行）。不影响链接与阅读，本次未改。
3. **后续变更复核（T9 完成后）**：按 security-verifier 的非阻塞建议，integration-architect 在 `CoreAI-Strata-Integration-Feasibility.md:237` 增补许可限制：“即使采用 C 路线，也不得直接复制第三方 kernel；模型权重许可需单独审查。”仅补充措辞，结论与证据等级未变。docs-verifier 复核：报告仍 398 行、11 个本地链接 0 缺失、39 个标题无跳级、无围栏代码块；第 67 行引用与 README/交接索引链接不受影响。

## 4. 未验证项

- 未运行 Markdown 渲染器或链接检查工具，仅用脚本与人工阅读核对；未发现但可能存在渲染器特有的显示差异。
- Strata 源码引用为抽样核对（上述文件与范围），未逐行复核报告中全部源码行号。
- 未复现任何 Strata 的 [M] 性能/内存数字；本记录不构成运行验证。
- 未验证新报告 A–E 方案矩阵的技术可行性；本记录只检查文档一致性、证据分层与边界表述。
- 未对 Strata `third_party/` 各组件及模型权重的具体许可条款做法律核验；报告中的许可限制为范围提示，不构成许可结论。
- 未执行任何构建、推理、特化、Instruments、基准或内存测量；未改变系统状态。
