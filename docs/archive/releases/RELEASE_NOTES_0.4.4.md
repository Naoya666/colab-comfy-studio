# v0.4.4 更新说明

`v0.4.4` 带来 **内置 LLM 提示词助手与免 GPU 视觉反推**、**GPU 实例巡检接口与运维工作台**、**实例增量续期与会话上限顺延**、**全局工作流/图片剪贴板粘贴**，以及 **Agent 工作流接入 P0–P2 体验优化**、**Native 降级隧道诊断与 SSH 冷却重试** 和 **全链路发布前审计加固**。

> **升级提示**：本版本新增数据库迁移 `0012_llm_assistant`（新增内置 LLM 提示词助手与预设数据表）。拉取镜像并启动服务后，请务必执行 `docker compose exec api alembic upgrade head`（源码部署执行 `uv run alembic upgrade head`）完成表结构升级。

---

## 核心更新

### 1. 内置 LLM 提示词助手与视觉反推（免 GPU）
- 新增 OpenAI 兼容多渠道设置（`/api/settings/llm/*`），支持按账号配置多个文本/视觉渠道、自定义 Header、模型列表发现与连通性测试，默认强制 SSRF 防护（公网单播 + DNS/IP Pinning + 重定向阻断），并可通过 `LLM_ALLOW_PRIVATE_ENDPOINTS` / `LLM_ALLOWED_PRIVATE_HOSTS` / `LLM_HTTP_PROXY` / `LLM_TRUST_ENV_PROXY` 按需接入本机 Ollama/vLLM 或代理服务。
- 新增酒馆式消息块提示词预设编排器（支持创作与反推双场景、内置只读预设 + 自定义克隆/导入/导出、Dry-Run 预览、采样与后处理正则提取）与流式 SSE 提示词助手抽屉（支持工作流上下文与方言自动识别、多图附图/参考槽复用、后台持续落库、历史记录与多轮微调、正向/负向/结构化 JSON 回填）。
- 「图片反推」新增 **LLM 视觉 API（免 GPU · 0 CU）** 来源，支持最长边自动压限（最高 1344px）、思考过程与 Token 用量展示、原图用完即物理销毁，并在「任务」页新增独立「提示词」标签页及本地存储治理中的 `llm_thumbs` / `llm_history` 清理项。

### 2. GPU 实例运维工作台与增量续期
- 新增实例巡检接口 `GET /api/gpu/instances/{instance_id}/inspector` 与重构版「实例工作台」，一站式展示实例实时遥测（显存/内存/磁盘/队列）、CU 会话账单、跨域名转移轨迹、关联任务、事件日志筛选复制，以及本地缓存/环境治理入口。
- 新增实例增量续期（`extend_mode="extend"`）与可选会话硬上限顺延（`extend_hard_deadline`），支持在实例卡片与工作台按分钟叠加续期，实时预览顺延后的空闲截止时间与会话上限，并同步更新 Native 看门狗期限与 Creation 租约 `deadline_epoch`。

### 3. 工作流与图片统一剪贴板粘贴及界面优化
- 新增统一剪贴板解析与 DOM 焦点守卫（`clipboard-paste`），在工作流导入、依赖检查、图片反推与创作参考图上传区域支持直接 `Ctrl+V` / `Cmd+V` 粘贴图片文件、URL 与工作流 JSON，并补充无名剪贴板图片兜底文件名与 PNG 元数据错误提示。
- 优化工作流管理页布局、隐藏空实例行，并明确「停止全部」确认弹窗文案及展示实际取消任务数。

### 4. Agent 工作流接入（P0–P2）与 Native 隧道韧性
- 完善 `ccs` CLI / `ccs-mcp` 与后端工作流接入能力：新增批量链接核验 `resolve-batch`、Hugging Face 仓库内权重检索 `search-hf-files`、工作流脚手架参数预设（`param_preset`）、紧凑摘要输出、`--max-attempts` 透传与恢复命令补全。
- Native ComfyUI 降级隧道错误透传至界面并保留现有会话视图，为就绪实例的 403/404 终态错误引入 45 秒冷却重试（自动强制刷新代理凭据），修复 Native 启动校验顺序与租约保护竞态。

### 5. 发布前审计加固
- 修复前端单测打包本地模块依赖、MCP `creation_test` 省略 `seed`/`width`/`height` 崩溃、LLM 工作流上下文读取 `api_graph` 与方言正则、渠道测试误增版本号、生成取消与 SSE 流式重放竞态、ReDoS AST 校验、中文反推字节上限、Native `protect_lease` 与实例续期锁/状态守卫、本地存储 `llm-stage` Fail-closed 与宽限期保护、Windows 反斜杠模型路径分类以及多项前端交互竞态与空状态问题。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.4`（如使用默认 `docker-compose.example.yml`，请同步更新本地 `docker-compose.yml`）。
2. 拉取镜像、重启服务并执行数据库迁移：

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
