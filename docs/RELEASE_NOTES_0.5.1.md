# v0.5.1 更新说明

`v0.5.1` 是在 v2 原生 ComfyUI 统一架构上的重要功能增强与稳定性加固版本：新增 **Google Drive 存储空间治理中心（1–4 期完整闭环）**、**MiniMax H3 多关键帧/续写与 SeedVR2 视频控制及 15 套内置预设**、**免落盘远程虚拟模型引用（`remote_only`）**、**Civitai.red 搜索/筛选与 Hash 反查**、**未登记 Colab 运行时对账告警**、**监控与任务页签统一及滑出详情抽屉**、**独立 CLI / MCP 客户端全链路扩展（33 个 MCP 工具）**，并完成全量发布前安全与可靠性审计修复。

> **升级提示**：本次更新新增 Alembic 数据库迁移 `0016_drive_storage_governance`（新增 Google Drive 治理预演/作业/明细、图床托管作品及重定向映射 5 张表），拉取新镜像或更新源码后请务必执行 `alembic upgrade head`。

---

## 核心更新

### 1. Google Drive 存储空间治理中心（Phases 1–4）
- **配额全景与分类拆解（`设置 → 存储治理 → Drive 存储`）**：支持多 Drive 账号切换、配额水位告警、按模型权重 / 原生作品 / 工作区缓存 / 回收站 / 其他目录分项统计，并支持作品页与状态浮窗直达深链。
- **预演锁单与安全清理工作流**：引入带 10 分钟 TTL 倒计时的 `preview_id` 强绑定预演、`Idempotency-Key` 幂等执行、默认移入回收站（可选永久删除）、>30 项自动后台异步作业与对账恢复（`reconcile`），严格守卫非托管文件、工作流引用与跨账号边界。
- **作品图床托管释放与幂等拉回**：支持校验通过后将已上传 CloudFlare-ImgBed 的作品释放 Drive 原图（`drive_offloaded` 状态与本地常驻缩略图，默认隔离去元数据 `stripped` 副本），随时可幂等拉回 Google Drive 并自动迁移收藏/归因/图床元数据与旧 ID 重定向。
- **模型一键转云端引用（`remote_only`）与杂项回收**：模型详情抽屉支持在 Drive 物理文件与云端引用间切换（卸载前自动核验外部直链/HF/Civitai 可达性与文件大小），同时提供 Drive 回收站归属核验清理/恢复、`models/` 未索引文件、`native-comfy/input/` 及杂项文件清理。

### 2. 视频创作增强与 15 套内置原生预设
- **MiniMax H3 与 SeedVR2 视频控件**：快捷创作工作台支持 `LoadVideo` 源视频上传、`SaveVideo` H.264 CRF 画质控制、MiniMax H3 1–9 张多关键帧/参考图、尾段惯性续写重叠帧、`32px` 与 `17k+5` 帧数约束自动对齐，以及 SeedVR2 视频 Tiled VAE 同步控制。
- **内置预设扩充至 15 套（核心 8 套 + 进阶 7 套）**：新增 **MiniMax H3 视频尾段惯性续写** 与 **SeedVR2 视频扩散超分修复** 零插件预设（详见 [内置原生预设说明](BUILTIN_WORKFLOWS.md)）。
- **创作与导入体验打磨**：快捷创作结果区新增动态取景器空态；原生工作流导入新增前置模型依赖检查步骤；图片/工作流拖放区新增一键清空 URL 与剪贴板输入快捷操作。

### 3. 统一模型库、Civitai.red 与远端虚拟引用
- **免 Drive 下载远程虚拟引用（`remote_only`）**：支持直接登记 HF / Civitai / 直链外部模型并参与工作流依赖盘点与 Colab 本地 SSD 直拉，无需先占用 Google Drive 空间；支持随时转为 Drive 缓存，取消或失败时自动回退保留 `remote_only` 可用状态。
- **Civitai.red 搜索、底模筛选与 Hash 反查**：支持在模型库检索与工作流依赖反查中启用 `civitai.red` 与 `base_model` 过滤、按 SHA-256 精确反查，并自动通过父模型接口（含 `civitai.red` 回退）恢复 Civitai NSFW 混淆文件名（如 `LoRA.safetensors`）。

### 4. 监控统一视图与未登记 Colab 运行时对账告警
- **监控与任务页签融合（`#monitor`）**：将原「任务」与「算力」页签整合为统一的「监控」页签（保留 `#tasks` / `#jobs` / `#compute` 历史锚点兼容），任务列表改用全宽卡片 + 按需滑出详情抽屉。
- **未登记 Colab 运行时对账（只读告警）**：新增两阶段只读运行时盘点与对账机制，自动识别账号下未由 Studio 托管的外部/历史遗留 Colab 运行时，在余额页与 Telegram 分级告警中提示异常消耗，绝不自动终止未知实例。

### 5. `colab-studio-client`（`ccs` / `ccs-mcp`）同步升级至 `0.5.1`
- **全链路扩展（33 个 MCP 工具 / 7 个资源）**：补齐快捷创作、离线/在线工作流管理、15 套内置预设、存储与工作区维护、模型库 CRUD、中继 API Key 管理与 `native:<file_id>` 资产引用；默认 `generate` 档位覆盖 16 个高频工具。
- **严格宿主兼容与实用增强**：全部 33 个 MCP 工具 Schema 完成单可空 `anyOf` 扁平化与零 `$ref`/`$defs`；为含删除/回收/吊销动作的工具精确标注 `destructiveHint=true`；新增 `native_restart --wait` / `--wait-plugins-durable`、在线 ComfyUI-Manager 插件装卸、`COMFY_AUTOGROW_V3` 画布槽位展开、酒馆模板 `include_nl` / `prompt_placeholder` 及 CLI 长 JSON / `BrokenPipeError` / 预算裁剪加固。

### 6. 发布前全量审计修复
- **后端可靠性**：修复图床释放后未清持久化 `native_outputs` 快照导致首次加载误删托管记录、跨账号模型卸载/删除未阻断导致 404 误判成功、活跃异步清理作业并发 `/reconcile` 竞态、图床拉回失败卡死 `restoring`、直链探测对 `405/416/501` 及 HTML 放行、拉回重定向 ID 未传播至图床删除/工作流提取、插件重启依赖缓存命中未清旧 `plugin-errors.json`、以及 `lifespan` 启动同步 Drive 对账阻塞等问题。
- **客户端与前端修复**：修复 `native_restart(wait=True)` 轮询响应键不匹配与 `on_progress` 回调签名冲突、`native_workflows_push` 误吞 `409` 覆盖冲突、`ConfirmDialog.busy` 导致过期预演/`stripped` 释放弹窗死锁、多账号清理环境缓存/孤立归档未传 `account_id`、图床拉回后看图器 ID 替换未刷新，以及多处刷新/切换账号/键盘导航异步竞态。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.5.1`（或同步更新 `docker-compose.yml` 默认镜像标签）。
2. 拉取镜像、重启服务并执行数据库迁移（应用 `0016_drive_storage_governance`）：

```bash
docker compose pull
docker compose up -d --no-build
docker compose exec api alembic upgrade head
```

### 源码构建升级

```bash
git pull
docker compose up -d --build
docker compose exec api alembic upgrade head
```

### 独立客户端升级（`ccs` / `ccs-mcp`）

```bash
uv tool upgrade colab-studio-client
# 或从 Release 资产离线安装：
uv tool install colab_studio_client-0.5.1-py3-none-any.whl
```
