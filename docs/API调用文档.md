# Colab GPU Studio API 调用文档（v2 原生统一架构）

面向自动化脚本、后端集成与 AI Agent 的 HTTP API 参考文档。实时完整 Schema 可直接访问运行中实例的 `GET /openapi.json` 或交互文档 `/docs`。

> **推荐使用官方客户端**：如使用 Python / 终端 / AI Agent（T3 Code、Codex CLI、Claude Desktop、Cursor 等）对接，建议直接安装独立轻量客户端包 [`colab-studio-client`](../packages/studio-client/README.md)（提供 `ccs` CLI 与 `ccs-mcp` MCP Server），无需手写 HTTP 轮询与签名逻辑。详见 [Agent CLI 指南](AGENT_CLI.md) · [Agent MCP 指南](AGENT_MCP.md)。

> **v1 → v2 接口变更说明**：v2 已移除旧版托管创作模式与多项目管理，以下旧路径均已下线：`/api/gpu/projects*`、`/api/gpu/batches*`、`/api/gpu/workflows*`、`/api/gpu/models*`（旧托管注册表）、`/api/gpu/creation-api/*`、`/api/gpu/instances/*/transfer`。所有生成、工作流与作品管理均已统一至 `/api/gpu/native/*` 与 `/api/gpu/model-library/*`。

---

## 1. 基础地址与鉴权

### 1.1 服务地址

- 本地默认：`http://127.0.0.1:8788`
- 公网反代：`https://your-studio.example.com`
- 下文 `$BASE` 表示站点根地址（末尾不带 `/`）。

### 1.2 鉴权方式

| 方式 | 用法 | 适用场景 |
| --- | --- | --- |
| **静态管理员 Token（推荐脚本 / 后端）** | 请求头 `Authorization: Bearer <STUDIO_API_TOKEN>` | 服务端脚本、`ccs` CLI、`ccs-mcp`；映射为 `owner` 管理员权限，严禁暴露给前端公开页面 |
| **密码登录会话** | `POST /api/auth/login` 传入 `{"password": "<STUDIO_PASSWORD>"}` | 返回 `{"access_token", "token_type", "expires_in"}` 并下发 `studio_session` Cookie；**Cookie 仅允许用于 GET/HEAD**，写请求必须携带 Bearer Token |
| **OIDC SSO** | `/api/auth/oidc/*` | 可选 Authentik 等 OIDC 单点登录 |
| **Agent 专用入口 Token** | `GPU_AGENT_TOKEN` 仅可用于 `GET /api/gpu/agent/tools` 与 `POST /api/gpu/agent/invoke` | 受限 Agent 工具网关 |
| **原生 ComfyUI 专用 API** | 强 Key（Bearer）/ 弱短码（`/comfy/n/<短码>`）/ 本机免鉴权 | SillyTavern 等外部 ComfyUI 推理客户端（详见第 3.5 节与 [NATIVE_COMFYUI.md](NATIVE_COMFYUI.md#专用-api-接入)） |

### 1.3 统一响应外壳、错误与幂等

除 `/api/health`、`/api/auth/login`、`/api/me`、二进制下载与原生 ComfyUI 透传接口外，业务 JSON 接口统一返回：

```json
{
  "data": { "...": "..." },
  "error": null,
  "request_id": "req-..."
}
```

失败时返回非 2xx 状态码与结构化 `error`（含 `code`、`message`、`retryable`）及响应头 `X-Request-ID`。

启动实例（`POST /api/gpu/native/start`）与提交反推任务（`POST /api/gpu/reverse/jobs`）等具有算力副作用的请求应携带：

```http
Idempotency-Key: <单次业务请求唯一标识，建议 UUID，长度 ≤ 200>
```

同 Key 同参数网络重试返回原记录，同 Key 不同参数返回 `409 IDEMPOTENCY_CONFLICT`。

---

## 2. 系统健康与认证

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查与版本号（无需鉴权） |
| `GET` | `/api/auth/config` | 返回密码登录 / OIDC 配置状态 |
| `POST` | `/api/auth/login` | 密码登录，换取 Bearer `access_token` |
| `POST` | `/api/auth/logout` | 退出并撤销当前会话 |
| `GET` | `/api/me` | 查询当前已鉴权用户信息 |
| `GET` | `/api/gpu/settings` | 查询工作台基础运行配置（是否开启真实 GPU、存储模式、时区等） |
| `GET` | `/api/gpu/overview` | 查询活动任务、实例数量、原生就绪状态及最近更新的摘要，`recent_limit` 默认 20 |
| `GET` | `/api/gpu/overview/usage` | 查询今日 CU、账户余额与熔断状态，适合定期轮询 |
| `GET` | `/api/gpu/history/jobs` · `/api/gpu/history/instances` | 按创建时间倒序分页。保持筛选条件不变，将返回的 `next_cursor` 作为下一页的 `cursor`，为空时结束 |
| `GET` | `/api/gpu/usage` | 查询全局用量摘要、在线实例与最近原生工作流归因 |

---

## 3. 原生 ComfyUI 会话、配置与离线工作区

统一前缀：`/api/gpu/native`

### 3.1 连接配置与会话生命周期

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` / `PUT` / `DELETE` | `/api/gpu/native/setup` | 查看、保存或清空原生连接配置（`native_ssh` / `cloudflare_tunnel`、`NATIVE_COMFY_COMMIT`、`NATIVE_COMFY_URL` 等） |
| `POST` | `/api/gpu/native/setup/diagnose` | 免开机连通性与配置预检 |
| `GET` | `/api/gpu/native/status` | 查询原生会话运行状态、连接通道、公网入口、在线实例与探针状态（含 `NATIVE_COMFY_TIMEOUT` 识别） |
| `POST` | `/api/gpu/native/start` | 启动或复用原生 ComfyUI 实例（支持 `account_id`、`spec`、`model_storage_mode`、`retain_idle_minutes`、`max_runtime_minutes`、`plugin_generation`） |
| `POST` | `/api/gpu/native/restart` | 不释放 GPU 实例，检查队列和 Drive 同步状态后原地重启 ComfyUI 进程 |
| `GET` | `/api/gpu/native/telemetry` | 查询运行中实例的 VRAM、RAM、Drive 同步状态、本地 SSD 余量与队列状态 |
| `POST` | `/api/gpu/native/free-memory` | 触发 ComfyUI `/free` 卸载驻留模型并清理节点缓存 |
| `GET` / `POST` | `/api/gpu/native/storage` · `/storage/cleanup` | 查询或按 LRU 清理 Colab 本地 SSD 已下载模型 |
| `POST` | `/api/gpu/native/ticket` | 签发跨独立域名登录官方节点编辑器的 60 秒一次性票据 |

### 3.2 原生工作流、内置预设与模型预热

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/native/workflows` | 列出 Google Drive 原生工作流（支持 `?refresh=true` 强制刷新） |
| `GET` | `/api/gpu/native/workflows/content` | 读取工作流 JSON 内容（在线优先直读 ComfyUI，离线回退 Drive） |
| `POST` | `/api/gpu/native/workflows` | 保存工作流 JSON 至 Drive |
| `DELETE` | `/api/gpu/native/workflows` | 删除指定 Drive 工作流 |
| `POST` | `/api/gpu/native/workflows/fetch-url` | 从远程 URL 抓取 ComfyUI 工作流 JSON / PNG |
| `POST` | `/api/gpu/native/workflows/import` | 导入工作流（支持在线推送与离线写 Drive，自动兼容 API 与画布格式） |
| `GET` / `PATCH` | `/api/gpu/native/workflow-prefs` | 读写工作流可视化元数据（显示名、架构分类、封面、描述、收藏、归档、LLM 提示词备注等） |
| `GET` | `/api/gpu/native/presets` | 列出 15 套内置原生 ComfyUI 预设工作流（核心 8 套 + 进阶 7 套，含局部重绘、视频续写与视频放大预设） |
| `POST` | `/api/gpu/native/presets/{preset_id}/import` | 一键导入指定内置预设到 Drive 工作流目录 |
| `POST` / `DELETE` | `/api/gpu/native/workflows/bind-api` | 绑定 / 解绑工作流的 API 版本快照（支持直传 JSON、捕获运行、或 `source_asset_id` 从历史 PNG 提取并可选 `set_cover_if_empty` 补全空封面） |
| `GET` | `/api/gpu/native/workflows/export-tavern` | 导出 SillyTavern 原生中继模板（含占位符与固定提示词） |
| `POST` | `/api/gpu/native/model-preparation` | 触发本地模式工作流模型预热（传 `workflow_ref` 或内联 `workflow` 与可选 `dependencies`） |
| `GET` | `/api/gpu/native/model-preparation/{ident}` | 查询预热进度与明细（`ident` 可传任务 ID 或 `latest`） |

### 3.3 原生快捷创作（Quick-Create）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/native/create/schema` | 解析指定原生工作流的可编辑表单 Schema（提示词、尺寸、采样器、视频参数、参考图、LoRA、前置放大开关、模型选项） |
| `POST` | `/api/gpu/native/create/upload-image` | 上传参考图至在线原生 ComfyUI `input/` 目录（支持本地文件或 `native:<file_id>`） |
| `POST` | `/api/gpu/native/create/upload-video` | 上传源视频至在线原生 ComfyUI `input/` 目录（用于 `LoadVideo` / MiniMax H3 续写与 SeedVR2 视频修复） |
| `POST` | `/api/gpu/native/create/prepare` | 一键校验并预热当前快捷创作工作流所需模型 |
| `POST` | `/api/gpu/native/create/submit` | 注入表单参数并直接向在线原生 ComfyUI 提交生图/视频任务 |
| `GET` | `/api/gpu/native/create/status` | 查询指定 `prompt_id` 的实时排队、执行进度与产物列表 |
| `GET` | `/api/gpu/native/create/view` | 代理获取在线 ComfyUI 刚生成的预览/结果图像 |
| `POST` | `/api/gpu/native/create/interrupt` | 中断当前运行中的原生 ComfyUI 推理任务 |
| `PUT` | `/api/gpu/native/create/fixed-prompts` | 保存按工作流维度绑定的前后缀固定提示词 |
| `POST` / `PATCH` / `DELETE` | `/api/gpu/native/create/presets` | 增删改工作流级参数预设 |

### 3.4 离线工作区与自定义节点管理

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/native/plugins` | 获取自定义节点 `head` / `pending` 清单与最近 20 版历史快照 |
| `GET` | `/api/gpu/native/workspace/overview` | 获取工作流索引、跨工作流插件依赖图、`env-cache` 与孤立归档总览（SQLite 缓存 + 增量同步） |
| `POST` | `/api/gpu/native/workspace/workflows/action` | 批量归档、收藏、删除工作流及联动清理独占插件 |
| `POST` | `/api/gpu/native/workspace/plugins/action` | 离线停用/启用/删除自定义插件 |
| `POST` | `/api/gpu/native/workspace/plugins/rollback` | 回滚插件清单至指定历史 `generation` |
| `DELETE` | `/api/gpu/native/workspace/env-cache` | 清理 Drive 中的 Python `env-cache` 构建缓存 |
| `POST` | `/api/gpu/native/workspace/orphan-objects/cleanup` | 回收未被引用的孤立插件归档对象 |

### 3.5 原生中继 API 配置

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` / `PUT` | `/api/gpu/native/api-settings` | 查询与保存原生中继 API 设置（三档鉴权、独立端口、自动开机、工作流切换自动释放显存） |
| `POST` | `/api/gpu/native/api-settings/reset-code` | 重置弱鉴权 URL 路径短码 |
| `POST` / `PATCH` / `DELETE` | `/api/gpu/native/api-keys` | 创建、更新授权范围或撤销专用 Bearer API Key |
| `POST` | `/api/gpu/native/api-check` | 使用指定 Key/模板离线校验一份 ComfyUI API JSON 是否通过授权匹配 |

---

## 4. 原生作品库（Drive `native-comfy/output`）

统一前缀：`/api/gpu/native/outputs`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/native/outputs` | 分页检索 Drive 原生作品，支持关键词、媒体类型、收藏、存储态（`storage`）、排序（`sort`）、来源工作流、多选入口（`quick-create`/`canvas`/`relay`）以及按 Studio 时区的 `start_date`/`end_date`（`YYYY-MM-DD`）日期范围筛选（响应含 `local_date`） |
| `GET` | `/api/gpu/native/outputs/{file_id}/workflow` | 通过 HTTP Range 快速提取 Drive PNG 原图内嵌的 ComfyUI API Prompt / UI 画布工作流元数据 |
| `PATCH` | `/api/gpu/native/outputs/{file_id}` | 更新收藏状态或归因标签 |
| `GET` | `/api/gpu/native/outputs/{file_id}/thumbnail` | 获取缩略图 |
| `GET` | `/api/gpu/native/outputs/{file_id}/content` | 下载原图/视频（支持去元数据隐私下载参数） |
| `DELETE` | `/api/gpu/native/outputs/{file_id}` | 从 Google Drive 删除指定作品 |
| `POST` | `/api/gpu/native/outputs/backfill-attribution` | 流式回填历史 PNG 作品的工作流归因与缺失封面 |
| `POST` / `GET` | `/api/gpu/native/outputs/batch-download` · `/{ticket_id}` | 批量打包 ZIP 导出（带解压与条目安全护栏） |
| `POST` | `/api/gpu/native/outputs/{file_id}/import-reference` | 将原生作品导入为参考图素材（`/api/assets`） |
| `POST` / `DELETE` | `/api/gpu/native/outputs/{file_id}/imgbed/*` · `/batch-imgbed-*` | 单个或批量上传/迁移/删除 CloudFlare-ImgBed 图床外链 |
| `POST` | `/api/gpu/native/outputs/{file_id}/offload-drive` · `/restore-drive` | 将已上云图床的作品释放 Drive 原图（`drive_offloaded`），或从图床幂等拉回 Google Drive 并维护旧 ID 重定向 |

---

## 5. 统一模型库（Model Library）

统一前缀：`/api/gpu/model-library`

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/model-library` | 查询模型索引列表与分类统计（支持 `q`、`model_type`、`architecture`、`state`） |
| `POST` | `/api/gpu/model-library/resolve` · `/resolve-batch` | 解析 HF / Civitai / HTTPS 链接或 SHA-256 候选文件 |
| `POST` | `/api/gpu/model-library/search-hf-files` | 在指定 HF 仓库中按文件名检索权重 |
| `GET` | `/api/gpu/model-library/search` | 在 HF / Civitai / `civitai_red` 搜索模型候选（支持 `include_civitai_red`、`base_model`、`model_type`） |
| `POST` | `/api/gpu/model-library/inspect-workflow` | 静态解析工作流 JSON 的全部模型依赖并比对库内命中/缺失状态 |
| `POST` | `/api/gpu/model-library/deduplicate` | 库内精确哈希与疑似同款去重检查 |
| `POST` | `/api/gpu/model-library` | 登记模型入库（支持 `remote_only=true` 仅绑定外部云端引用而不落盘 Drive） |
| `GET` / `PATCH` / `DELETE` | `/api/gpu/model-library/{model_id}` | 查询详情、编辑路径/标签/外链或删除索引 |
| `POST` | `/api/gpu/model-library/{model_id}/offload-remote` | 校验外部源可达后卸载 Drive 物理文件并转为 `remote_only` 云端引用 |
| `POST` | `/api/gpu/model-library/{model_id}/prepare` · `/check` | 触发后台流式/云端入库任务，或核验远端 Drive 文件完整性 |
| `GET` / `POST` | `/api/gpu/model-library/tasks` · `/{task_id}/cancel` | 查询模型传输队列进度或取消任务 |
| `POST` | `/api/gpu/model-library/upload-session` | 建立浏览器分块直传 Drive 会话 |
| `GET` | `/api/gpu/model-library/drive-usage` | 查询 `drive.file` 全量空间占用明细 |
| `GET` / `PUT` | `/api/gpu/model-library/storage-settings` | 配置长期绑定的 Drive 存储账号 |
| `GET` / `PUT` | `/api/gpu/model-library/transfer-settings` | 开启/配置可选 Colab CPU 云端下载 |
| `GET` / `POST` | `/api/gpu/model-library/transfer-instance` · `/stop` | 查询或停止当前 Colab CPU 传输实例 |
| `GET` / `PUT` | `/api/gpu/model-library/source-settings` · `/{source}` | 加密配置 Hugging Face Token / Civitai API Key |

---

## 6. 图片反推、内置 LLM 助手与提示词库

### 6.1 图片提示词反推（`/api/gpu/reverse`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/gpu/reverse/catalog` | 获取可用反推引擎目录（HF Space WD14、LLM Vision API、自部署 Colab WD14 v3 / JoyCaption / Qwen-VL） |
| `POST` / `DELETE` | `/api/gpu/reverse/stage` · `/{stage_id}` | 暂存待反推图片（反推完成后原图立即物理销毁，仅保留去元数据低清缩略图） |
| `POST` | `/api/gpu/reverse/preview` | 零算力二次微调 WD14 标签置信度阈值与筛选规则 |
| `POST` | `/api/gpu/reverse/jobs` | 提交图片反推任务（支持 `provider`: `hf_space` / `llm_api` / `colab`） |
| `GET` | `/api/gpu/reverse/jobs/{job_id}/thumbnail` | 获取反推任务缩略图 |
| `GET` | `/api/gpu/reverse/jobs/{job_id}/native-session` | 检查可复用的空闲原生实例用于反推 |

### 6.2 内置 LLM 提示词助手（`/api/settings/llm` & `/api/llm`）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` / `PATCH` | `/api/settings/llm/config` · `/defaults` | 读取配置与默认模型/参数 |
| `POST` / `PATCH` / `DELETE` | `/api/settings/llm/providers*` | 管理 OpenAI 兼容 LLM 供应商、拉取模型列表与连通性测试 |
| `GET` / `POST` / `PATCH` / `DELETE` | `/api/settings/llm/presets*` | 管理、导入导出与试运行提示词扩写/反推预设（含内置 `builtin:creation_moss_layout` 坐标排版预设与 `{{moss_layout_context}}` 宏） |
| `POST` / `GET` / `DELETE` | `/api/llm/generations*` | 发起流式提示词生成（SSE `/stream`）、取消与管理历史记录 |

### 6.3 提示词库、Danbooru、PoseWear 与 Wildcards（`/api/prompt-library`）

提供 `/suggest`、`/translate`、`/favorites*`、`/posewear/*`、`/danbooru/*`（全量中英词典自动补全与快捷标签）以及 `/wildcards/*`（动态展开、卡片与封面管理）。

---

## 7. Colab LoRA 炼丹工作台（`/api/gpu/train`）

需要服务端开启 `LORA_TRAINING_ENABLED=1`（默认开启）；完整使用说明见 [LORA_TRAINING.md](LORA_TRAINING.md)。

| 分类 | 主要路径 | 说明 |
| --- | --- | --- |
| **槽位、配方与底模预设** | `GET /api/gpu/train/slot` · `GET /api/gpu/train/recipes` · `POST /api/gpu/train/presets/{arch}/bind-models` | 查询单用户训练槽位与热复用状态、6 套内置配方与 `arch × gpu` 能力矩阵（含 `T4`/`L4`/`A100`/`G4`/`H100`）、一键绑定/缓存架构底模预设 |
| **数据集与分片导入导出** | `GET/POST /api/gpu/train/datasets` · `GET/PATCH/DELETE /datasets/{id}` · `POST .../import/files` · `POST .../import/gallery/{preview,}` · `POST .../import/zip/init` · `PUT .../import/zip/{import_id}/chunks/{idx}` · `POST .../complete` · `POST .../export-zip` | 数据集 CRUD、本地多图/作品库导入、64 MiB 分片可恢复 ZIP 异步导入、标准同目录 ZIP + `dataset.toml` 导出 |
| **条目与批量标签编辑** | `PATCH/DELETE /datasets/{id}/items/{item_id}` · `GET .../thumb` · `POST .../items/batch-caption-edit` | 单图标签/启用状态乐观锁编辑（`expected_version`）、缩略图读取、批量前置触发词/移除标签/查找替换 |
| **多引擎批量打标** | `POST /datasets/{id}/caption/{preview,jobs}` · `GET /datasets/{id}/caption/runs` · `GET /caption/runs/{run_id}` · `POST .../resolve-conflicts` · `POST /caption/jobs/{job_id}/cancel` | 免 GPU（HF Space / 视觉 LLM）或 Colab（CPU WD14 / T4 Qwen3-VL / `anima-dual`）批量打标、增量落库与乐观锁冲突二选一解决（提交需 `Idempotency-Key`） |
| **轻炼丹、续训与挑丹入库** | `POST /runs/preview` · `GET/POST /runs` · `GET /runs/{id}` · `POST /runs/{id}/{stop,resume,cleanup-artifacts}` · `GET /runs/{id}/samples/{ckpt_id}/{prompt_idx}/thumb` · `POST /runs/{id}/checkpoints/{ckpt_id}/promote` | 三层配方预检/提交/续训（支持槽位自定义底模覆盖与 `Idempotency-Key`）、早停、样图缩略图、两段式仅复制入库模型库与产物清理 |
| **原生 Fizgig 配置与会话** | `GET/PUT/DELETE /fizgig/setup` · `POST /fizgig/setup/diagnose` · `POST /fizgig/sessions/preview` · `GET/POST /fizgig/sessions` · `GET /fizgig/sessions/{active,id}` · `POST /fizgig/sessions/{id}/{handoff,close}` | 网页端动态配置 Fizgig 独立域名或热启本地端口（含免开机预检）、自由挂载模型库文件（`extra_model_ids`）、同机热切与一次性免密 Handoff（仅管理员，仅走 Native SSH） |

---

## 8. 多账号、实例、任务、CU 账本与熔断

| 分类 | 主要路径 | 说明 |
| --- | --- | --- |
| **Google 账号与 OAuth** | `/api/gpu/accounts/*`、`/api/gpu/auth/google/config` | 网页内置 Colab CLI OAuth 授权（`/auth/colab-cli/{start,complete,import}`）、Drive Web OAuth、健康探测（`/auth/check`）、归档折叠（`/archive`）、一键换号迁移（`/replace`） |
| **实例与历史** | `/api/gpu/instances*` | 实例列表、详情、事件、观测面板（`/inspector`）、保活策略调整、手动停止（`/stop`）、历史清理 |
| **任务队列** | `/api/gpu/jobs*` | 查询原生启动/反推/打标/炼丹等异步任务状态、事件流、取消与清理历史 |
| **CU 账本与熔断** | `/api/gpu/compute/cu-balance`、`/api/gpu/cu/{guard,sessions,daily,breakdown,rates*}` | 余额采样、两道熔断设置（今日上限 + 余额底线）、动态小时费率、每日双轴趋势与多维度下钻 |
| **算力调度策略** | `/api/gpu/settings/{gpu-order,allocation-retry,model-download-priority}` | GPU 档位顺序表与自动探测、自动排队抢卡、下载源优先级热切换 |
| **L3 自动恢复** | `/api/gpu/recovery/status`、`POST /api/gpu/recovery/{plan_id}/cancel` | 查询或取消正在进行的跨机自动重建计划 |

---

## 9. 运维、通知、图床与本地存储治理

| 分类 | 主要路径 | 说明 |
| --- | --- | --- |
| **Google Drive 存储治理** | `GET /api/gpu/storage/drive/{accounts,overview,trash,models,outputs/summary,misc}` · `POST /api/gpu/storage/drive/cleanup/{preview,execute}` · `GET /api/gpu/storage/drive/cleanup/jobs/{job_id}` · `POST .../reconcile` | 多 Drive 账号配额全景、回收站/模型/作品/杂项治理预演（`preview_id` TTL 锁单）、幂等清理执行与中断对账恢复 |
| **本地存储治理** | `POST /api/gpu/storage/local/cleanup/{preview,}` · `/vacuum` · `/snapshot` | 预览/清理宿主机临时与遗留文件、SQLite `VACUUM`、导出快照 |
| **Telegram Bot** | `POST /api/settings/telegram/test`、`GET /api/settings/telegram/deliveries` | P0 / P1 / P2 分级告警测试与投递日志 |
| **CloudFlare-ImgBed** | `GET/PUT /api/settings/imgbed`、`POST /api/settings/imgbed/test` | 图床通道配置与连通性测试 |
| **参考图本地素材** | `/api/assets*` | 临时参考图上传、缩略图、预览与删除 |

---

## 10. 快速调用示例（curl）

```bash
export BASE="https://your-studio.example.com"
export STUDIO_API_TOKEN="your-studio-api-token"

# 1. 查看健康与当前原生 ComfyUI 状态
curl -fsS "$BASE/api/gpu/native/status" \
  -H "Authorization: Bearer $STUDIO_API_TOKEN"

# 2. 启动原生 ComfyUI（本地 SSD 模式，L4，空闲 120 分钟）
curl -fsS -X POST "$BASE/api/gpu/native/start" \
  -H "Authorization: Bearer $STUDIO_API_TOKEN" \
  -H "Idempotency-Key: $(uuidgen)" \
  -H "Content-Type: application/json" \
  -d '{
    "model_storage_mode": "local",
    "retain_idle_minutes": 120,
    "max_runtime_minutes": 720,
    "spec": {"key": {"variant": "GPU", "accelerator": "L4", "shape": "STANDARD"}}
  }'

# 3. 列出 Drive 原生作品（按快捷创作来源筛选）
curl -fsS "$BASE/api/gpu/native/outputs?origin=quick-create&limit=20" \
  -H "Authorization: Bearer $STUDIO_API_TOKEN"
```
