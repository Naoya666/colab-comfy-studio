# v0.6.0 更新说明

本版完成 R1–R5 全阶段渐进式架构重构，将后端原生路由、工作区规则与缓存、生命周期与调度器、跨账号 Google Drive 搬家及 Web 前端请求层、页面状态与模型库样式解耦至边界清晰、可独立验证的模块，并修复若干 Drive 迁移鉴权恢复、远端引导分发与前端类型推导问题。

## 升级前说明

**升级前请先确认活跃原生实例的文件已同步到 Drive，正常停止实例并备份数据库。**

- 本版未新增 Alembic 数据库迁移，版本基线维持 `0021_drive_account_migration`（若从 v0.5.4 或更早版本跨版本升级，请务必执行 `alembic upgrade head`）。
- 本次重构保持单体部署形态、公开 HTTP 接口、数据库结构、`.cgsenc` 磁盘加密格式与 CLI/MCP 协议向后兼容。

## 主要变化

- **原生路由、工作区规则与空闲时间解耦（R1 / R3a / R3b）**：将 `native_routes.py` 拆分为 setup、workspace、workflow/preset 与 create 独立子路由，并将路径校验、插件依赖解析与缓存失效抽离至 `native_workspace_rules` / `native_workspace_cache`；统一空闲截止时间纯计算（`native_idle`）与启动准入判定（`native_admission`），收口内部冗余转发。
- **原生生命周期与调度器模块化（R3c / R3d / R5e / R5f）**：分离保活、健康探测与停机排空（`native_keepalive` / `native_health` / `native_drain`）并共享租约边界规则（`native_lease_rules`）；将调度器拆分为规格分配、执行流转与失败清理模块（`scheduler_allocation` / `scheduler_execution` / `scheduler_cleanup`），统一任务谓词与借用客户端生命周期管理。
- **跨账号 Google Drive 迁移重构与故障恢复修复（R4a / R4b / R5a / R5c / R5g）**：将本地暂存预算、断点上传、暂停/恢复/重试/取消控制及切流前目标残留清理拆分至独立模块；修复源端流式下载与回读在末次尝试遇到 401/403 时未按 `DRIVE_ACCOUNT_REAUTH_REQUIRED` 暂停与错误归类偏差问题，消除复制与切流子模块的独立导入循环，并强化物理账号防错护栏。
- **Web 前端请求层、页面状态与样式模块拆分（R2 / R5h）**：抽出单向依赖的 `api-client` 与 `reverse-api`，从 `App.tsx` 分离概览轮询、详情刷新与历史游标分页 hooks，将模型库相关样式迁移至相邻 CSS Modules；收敛 `gpu-api` 兼容导出并修复旧版反推提交入口丢失 `GpuJob` 返回类型推导的问题。
- **远端引导分发校验与独立客户端（R4c / R5i）**：统一 Native 引导脚本清单并补齐默认本地存储模式下的远端依赖分发，扩充离线分发与 MCP 脱敏回归测试；独立客户端同步升级到 `0.6.0`（版本对齐，无接口破坏性变更）。

## 安装与升级

使用 Docker Compose 的用户请在现有 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.6.0`，确认 Compose 使用该变量，再执行以下命令。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

从源码构建镜像时，检出 `v0.6.0`，用 `docker compose build` 替代拉取步骤。直接运行生产环境 API 且未使用一体化启动器的用户，请先运行 `python scripts/build_prompt_index.py`，或配置 `PROMPT_LIBRARY_SQLITE_PATH` 指向已构建的索引。

如需更新独立 CLI/MCP 客户端，下载本次发布的 wheel 后执行以下命令。

```bash
uv tool install --force ./colab_studio_client-0.6.0-py3-none-any.whl
```
