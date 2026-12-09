# 归档文档索引（Archive）

本目录存放 **v1（v0.4.x 及以前）** 的历史设计方案、已移除子系统的文档、阶段性验收记录与历史版本发布说明，仅供回溯参考，**不再作为当前 v2（原生 ComfyUI 统一架构）的实施与运维依据**。

当前架构文档请直接查阅仓库根目录的 [README.md](../../README.md) 以及 `docs/` 顶层文档。

---

## 目录结构

### 1. `v1-design/` — 已废除或已重构的 v1 设计文档与示例

v2 已全面统一至 **原生 ComfyUI 架构**，移除了旧版托管创作模式（Creation Mode）、创作 API（Creation API）、五步工作流审核/冒烟/发布流、跨域名实例转移（Domain Transfer）、多项目管理（Projects）与旧版 Studio 本地作品库。以下文档为对应历史设计稿：

| 归档文件 | 原用途 / 废除原因 | v2 替代文档 |
| --- | --- | --- |
| [CREATION_API.md](v1-design/CREATION_API.md) | 旧版托管创作 API（已移除） | [原生 ComfyUI 指南](../NATIVE_COMFYUI.md) |
| [colab-comfy-studio-api-redesign.md](v1-design/colab-comfy-studio-api-redesign.md) | 旧版创作 API 改造稿（已移除） | [API 调用文档](../API调用文档.md) |
| [WORKFLOW_REVIEW.md](v1-design/WORKFLOW_REVIEW.md) | 旧版五步审核 / 真实冒烟 / 发布流程（已移除） | [内置原生预设工作流](../BUILTIN_WORKFLOWS.md) |
| [MODEL_ONBOARDING.md](v1-design/MODEL_ONBOARDING.md) | 旧版 Manifest 封装工作流导入说明（已移除） | [统一模型库指南](../MODEL_LIBRARY.md) |
| [runtime-gpu-and-png-import.md](v1-design/runtime-gpu-and-png-import.md) | 旧版托管创作页 GPU 选择与 PNG Manifest 导入 | [原生 ComfyUI 指南](../NATIVE_COMFYUI.md) |
| [model-library-phase3.md](v1-design/model-library-phase3.md) | 第三阶段交付文档（含大量旧版审核与托管绑定接口） | [统一模型库指南](../MODEL_LIBRARY.md) |
| [cu-accounting-and-fuse-redesign.md](v1-design/cu-accounting-and-fuse-redesign.md) | v1 改造提案稿（含旧版 `save`/`smart`/`retain` 托管池设计） | [CU 账本与两道熔断](../CU_ACCOUNTING_AND_FUSES.md) |
| [CREATION_STARTUP_OPTIMIZATION.md](v1-design/CREATION_STARTUP_OPTIMIZATION.md) | 旧版创作模式启动优化（已移除） | [启动优化 V1](../specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION.md) · [V2](../specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION_V2.md) |
| [GPU_INSTANCE_DOMAIN_TRANSFER.md](v1-design/GPU_INSTANCE_DOMAIN_TRANSFER.md) | 旧版 `native ↔ creation` 显式跨域名转移（已移除） | — |
| [GPU_INSTANCE_ISOLATION_AND_REUSE.md](v1-design/GPU_INSTANCE_ISOLATION_AND_REUSE.md) | 旧版三域隔离与创作池复用（已移除） | — |
| [GPU_Studio_v0.2.0.md](v1-design/GPU_Studio_v0.2.0.md) | v0.2.0 单次版本实施规格（历史） | — |
| [TRUSTED_EXECUTOR_PLUGIN_CONTRACT.md](v1-design/TRUSTED_EXECUTOR_PLUGIN_CONTRACT.md) | 历史 `#12` 可信执行器插件契约 | — |
| [sillytavern-creation.nginx.conf.example](v1-design/sillytavern-creation.nginx.conf.example) | 旧版创作 API 的 SillyTavern Nginx 示例 | [原生中继 Nginx 示例](../deploy/sillytavern-comfy.nginx.conf.example) |
| [examples/](v1-design/examples/) | v0.1.31-dev.8 批次/项目 API 示例脚本与离线验证脚本 | [Agent CLI 指南](../AGENT_CLI.md) · [API 调用文档](../API调用文档.md) |

### 2. `history/` — 历史版本验收、审计、回归记录与早期前端笔记

包含 `v0.1.x`–`v0.2.x` 期间的阶段交付记录、离线验收基线快照、上游只读演示说明（`DEMO.md` 与 `demo/`）、`v0.1.31-dev.8` OpenAPI 证据（`api-evidence/`）与历史离线验收证据（`offline-evidence/`），以及早期根目录的 `UI_REWRITE_NOTES.md`、`更新说明_main_2026-11-05.md`。

### 3. `releases/` — 历史 v0.1.31–v0.4.4 版本发布说明

保留 `RELEASE_NOTES_0.1.31-dev.8.md` 至 `RELEASE_NOTES_0.4.4.md` 与 `RELEASE_SHA256_0.2.13.txt` 作为历史演进记录。
