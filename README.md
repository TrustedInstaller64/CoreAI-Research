# Core AI / ANE 本地 LLM 研究与部署

**当前交接：2026-11-04。完整 Qwen3-0.6B 已通过 Core AI 在本机运行并完成对话，用户使用 asitop 确认 ANE 参与。** 当前为 256 tokens 短上下文验证版本；尚未证明全模型只在 ANE 执行。Bonsai2 和 SSD 分层方案尚未实现。

从 [完整项目交接文档：PROJECT_HANDOFF.md](PROJECT_HANDOFF.md) 开始阅读。它包含全部研究结论、证据边界、固定版本、当前架构、启停与重建命令、失败处理、下载预算、迁移事项和后续路线。

继续开发前阅读 [CLAUDE.md](CLAUDE.md)。详细规则按任务分为开发流程、验证标准和实验资源三份文档；[AGENTS.md](AGENTS.md) 指向同一规则入口。

| 资料 | 内容 |
| --- | --- |
| [CLAUDE.md](CLAUDE.md) | Agent 协作入口、关键约束与按需阅读规则 |
| [开发流程与约束](docs/DEVELOPMENT.md) | 修改范围、版本控制、代码规则、依赖与文档维护 |
| [验证与证据规范](docs/VALIDATION.md) | 各类变更的最小检查、ANE 证据与完成标准 |
| [实验与资源规则](docs/EXPERIMENTS.md) | 累计下载预算、阶段边界、资源安排和实验模板 |
| [项目交接](PROJECT_HANDOFF.md) | 当前状态与完整接手指南 |
| [16 GiB 容量补充研究](Mac-16GiB-Model-Capacity.md) | wired limit、swap、日常应用与 Agent 内存预算 |
| [Coding API 降费研究](CoreAI-Coding-API-Cost-Reduction.md) | Core AI encoder 检索/压缩、缓存与任务总费用 |
| [代码小模型选型](research-evidence/Small-Coding-Models-2026-11-04.md) | 编码能力优先的 Coder-7B 候选、ANE 适配与内存边界 |
| [部署使用说明](deployment/qwen3-0.6b/README.md) | 本地聊天、模型配置、日志与限制 |
| [网页说明](deployment/qwen3-0.6b/web/README.md) | 页面、代理、接口与行为 |
| [Apple Core AI 总览](Apple-Core-AI-Research.md) | 三个官方开源项目、Core ML/MLX 边界 |
| [ANE 专项研究](CoreAI-ANE-Feasibility.md) | 调度控制、静态图、CPU 工作与证据方法 |
| [Bonsai2 / AirLLM / Strata 研究](CoreAI-LLM-Bonsai2-Feasibility.md) | 源码兼容性、容量与 SSD 分层 |
| [Strata 结合可行性复核（2026-11-10）](CoreAI-Strata-Integration-Feasibility.md) | 固定 commit 504b1433、A–E 方案矩阵、预算边界；静态研究，未运行 Strata |
| [BGE-M3 Core AI / ANE 交付说明](docs/research/bge-m3-delivery.md) | BGE-M3 FP16 4-role ANE bundle 契约、导出、特化与 Gate C 验收证据 |
| [BGE-M3 自研源码镜像说明](coreai-models-overlay/README.md) | 4 个自研 `coreai-models` 文件 1:1 镜像与 `sync_overlay.py` 恢复/校验指南 |
| 下载准备记录（`downloads/qwen3-0.6b/README.md`） | 119 个文件、哈希与约 1.788 GB 预算 |
| [交接状态快照](deployment/qwen3-0.6b/evidence/handoff-state-2026-11-04.json) | 服务、模型大小与三次手动对话统计 |

聊天入口：[http://127.0.0.1:8765/](http://127.0.0.1:8765/)。未启动时双击 [启动聊天.command](deployment/qwen3-0.6b/启动聊天.command)，结束后使用 [停止聊天.command](deployment/qwen3-0.6b/停止聊天.command) 或启动终端 Ctrl+C。关闭页面不会卸载模型。

用户已取消本轮跑分和 Instruments；不要因接手项目自动启动重编译、推理或扩模。3 GB 下载上限仍需遵守。历史报告按原研究日期保留，当前状态以项目交接文档为准。
