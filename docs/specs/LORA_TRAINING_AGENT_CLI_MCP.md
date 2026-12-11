# Colab LoRA 炼丹工作台 Agent CLI (`ccs train`) 与 MCP (`train` Toolset) 设计与实施文档

> **基线版本**：本文档基于 `main` 分支（`colab-studio-client v0.5.2`，LoRA 炼丹工作台 Stage 1–3 已合入，Alembic 基线 `0018`）编写，作为 **Agent 炼丹 CLI / MCP / Skill 补齐工程** 的正式设计与分批次实施定稿。
>
> 本文档承袭 [LORA_TRAINING_STUDIO.md](LORA_TRAINING_STUDIO.md) 的后端安全边界与单实例槽位不变量，以及 [AGENT_CLI.md](../AGENT_CLI.md) / [AGENT_MCP.md](../AGENT_MCP.md) 确立的纯客户端分层规范（`StudioClient` → `service.py` → `cli.py` + `mcp_server.py` + `payload_guard.py` + `.agents/skills/`）。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

LoRA 炼丹工作台（[train_routes.py](../../api/app/train_routes.py)）已在服务端与 Web 前端完成三阶段闭环，覆盖 **数据集管理与分片 ZIP 导/出、多引擎批量打标、三层配方轻炼丹（Anima / Krea-2 RAW / MOSS-Image Base）、断点续训、Checkpoint 挑丹入库、产物清理与原生 Fizgig/Repair Studio 同机热切**。

但在 Agent 侧（`ccs` CLI 与 `ccs-mcp` MCP Server），目前仅支持生图（`generate`）、原生 ComfyUI 运维（`native`）与工作流上架（`onboarding`），尚未接入炼丹能力。本工程目标是为 Coding Agent / 多模态 Agent 补齐**安全、可控、上下文友好、可视觉挑丹**的端到端炼丹 CLI、MCP 工具组与配套 Skill，并与现有 `studio-generate` 形成 **「备数 → 打标 → 炼丹 → 对比拼图挑丹 → 零下载入库 → 快捷创作盲测 → 续训/修丹」** 全链路闭环。

### 1.2 已确认核心决策

| 维度 | 已确认决策 |
| :--- | :--- |
| **权限档位（Profile）** | **继续复用现有三档 `readonly` / `generate` / `admin`**，不新增独立 profile，确保现有用户 `mcp_config.json` 零破坏升级；通过档位分级 + `ToolAnnotations` 区分只读、常规炼丹与破坏性/运维操作。 |
| **MCP 工具组（Toolset）** | 新增独立工具组 **`train`**，纳入 `ALL_TOOLSETS = ("generate", "native", "onboarding", "train")`。**默认不启用**（保持默认 `--toolsets generate` 轻量化），按需通过 `--toolsets generate,train` 或 `--toolsets all` 启用。 |
| **工具粒度** | 沿用动作聚合范式，将 35 个 `/api/gpu/train/*` 端点收敛为 **9 个高内聚 MCP 工具 + 2 个只读 Resources + 2 个内置 Prompts**，避免工具清单膨胀。 |
| **一期高阶能力范围** | **一期全量纳入**两项关键体验能力，并按 **Batch 1 → Batch 4** 分批次交付：<br>1. **本地目录自动打包 ZIP 分片导入**（自动配对同名 `.txt` 标签、64 MiB 分片 + SHA-256 校验 + 断点续传）；<br>2. **多 Checkpoint × Prompt 对比拼图（Contact Sheet）**（在 `MAX_INLINE_IMAGES=4` 限制下让多模态 Agent 一次横向对比所有 Epoch 样图）。 |
| **鉴权与后端改动边界** | `/api/gpu/train/*` 已全部走 `current_user`，而 [common.py:39](../../api/app/common.py) 中 `STUDIO_API_TOKEN` 直接返回 `owner` + `admin`，无需修改鉴权模型。服务端仅补齐 **1 个只读端点 `GET /api/gpu/train/caption/catalog`**，避免客户端硬编码打标引擎与去偏模板。 |
| **原生 Fizgig 边界** | MCP/CLI 仅开放原生 Fizgig 的预检、启动/热切（如预挂待修 LoRA）、状态查询、关闭与配置诊断；**严禁暴露 `POST /fizgig/sessions/{id}/handoff` 签发的一次性 `ticket`**，仅返回 `public_url` 供人类在浏览器打开。 |

---

## 2. 总体架构与职责分层

### 2.1 系统分层拓扑

```mermaid
flowchart TB
    subgraph Agent["终端 / 多模态 Agent (T3 Code / AGY / Codex / Claude)"]
        Skill[".agents/skills/studio-lora-train/SKILL.md\n三道防烧卡门禁 + 挑丹联动 SOP"]
        MCPClient["MCP Client (stdio)"]
        Shell["Shell / Terminal"]
    end

    subgraph Pkg["packages/studio-client (纯轻量客户端，仅 httpx + pillow + mcp)"]
        MCP["mcp_server.py\n--toolsets train (9 Tools / 2 Resources / 2 Prompts)"]
        CLI["cli.py\nccs train ... (JSON stdout + stderr 进度)"]
        Guard["payload_guard.py\n12KB 预算护栏 + 炼丹优先键 + spill-to-file"]
        Svc["service.py\n炼丹摘要器 / Loss降采样 / 确认表 / Contact Sheet拼图 / 目录打ZIP"]
        HTTP["client.py (StudioClient)\nHTTPS + Bearer Token + 自动 Idempotency-Key + 分片上传 + 分层轮询"]
    end

    subgraph API["VPS 控制面 (api/app)"]
        TrainRoutes["train_routes.py (/api/gpu/train/*)\n新增 GET /caption/catalog"]
        InstRoutes["instance_routes.py\nPATCH /instances/{id}/retention"]
        NativeCreate["native_routes.py\n快捷创作挂载新入库 LoRA 盲测出图"]
    end

    Skill -.-> MCPClient
    Skill -.-> Shell
    MCPClient <--> MCP
    Shell <--> CLI
    MCP --> Guard
    MCP --> Svc
    CLI --> Svc
    Svc --> HTTP
    HTTP -->|"HTTPS + STUDIO_API_TOKEN"| TrainRoutes
    HTTP -->|"HTTPS + STUDIO_API_TOKEN"| InstRoutes
    HTTP -.->|"复用现有生图能力"| NativeCreate
```

### 2.2 模块职责不变量

1. **单一事实源**：所有 HTTP 请求组装、幂等键注入、分片上传、响应摘要、Loss 降采样、对比拼图均沉淀在 `packages/studio-client/src/colab_studio_client/` 中（[api/app/cli.py](../../api/app/cli.py) 与 [api/app/mcp_server.py](../../api/app/mcp_server.py) 保持薄透传层不变）。
2. **严禁耦合远端执行适配层**：与 [api/app/gpu/mcp.py](../../api/app/gpu/mcp.py)（Colab 出站客户端）和旧版 [api/app/agent_routes.py](../../api/app/agent_routes.py)（`/agent/invoke` 白名单）保持完全独立。
3. **无源码机器开箱即用**：`packages/studio-client` 不引入任何 FastAPI / SQLAlchemy / Torch 依赖，继续保持仅依赖 `httpx` / `pillow` / `mcp`，支持 `uv tool install` 远程 VPS 独立安装。

### 2.3 服务端最小补齐：`GET /api/gpu/train/caption/catalog`

在 [train_routes.py](../../api/app/train_routes.py) 与 [caption_service.py](../../api/app/gpu/caption_service.py) 新增只读目录端点，供 CLI/MCP 动态获取可用引擎、推荐算力、去偏 Prompt 模板及当前已配置的视觉 LLM 渠道：

- **路径**：`GET /api/gpu/train/caption/catalog`
- **鉴权**：`Depends(current_user)` + `_require_lora_training_enabled()`
- **返回结构**：
  ```json
  {
    "engines": [
      {
        "engine": "wd14-swinv2-v3",
        "label": "WD14 SwinV2 v3",
        "kind": "wd14",
        "min_compute": "cpu",
        "min_vram_gb": 0,
        "recommended_spec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        "target_arches": ["anima"],
        "est_seconds_per_image": 1.2,
        "description": "..."
      }
    ],
    "prompt_templates": [
      {"id": "style_debias", "label": "画风去偏（炼画风推荐）", "system_prompt": "...", "user_prompt": "..."}
    ],
    "llm_vision_providers": [
      {"id": "prov_xxx", "name": "OpenAI Vision", "model": "gpt-4o-mini", "is_default": true}
    ],
    "borrow_max_images": 80,
    "defaults": {
      "wd14_general_threshold": 0.35,
      "wd14_character_threshold": 0.85
    }
  }
  ```
- **脱敏要求**：`llm_vision_providers` 仅返回 `id / name / model / is_default`，严禁包含 `api_key`、`base_url` 凭证或请求头密钥。

---

## 3. 权限矩阵与安全不变量

### 3.1 Profile 权限分级与 `ToolAnnotations`

沿用 `PROFILE_LEVELS = {"readonly": 0, "generate": 1, "admin": 2}`：

| MCP 工具名 | 最低注册 Profile | 按 Action 细分权限 | `ToolAnnotations` |
| :--- | :---: | :--- | :--- |
| `train_status` | `readonly` | 全部 `readonly` | `_RO_LOCAL` (`readOnly=True, destructive=False, idempotent=True, openWorld=False`) |
| `train_dataset_read` | `readonly` | `list` / `detail` / `item_thumbs` / `imports` 均 `readonly` | `_RO_LOCAL` |
| `train_dataset_manage` | `generate` | `create` / `update` / `import_files` / `import_dir` / `import_gallery` / `import_zip` / `export_zip` / `update_item` / `batch_caption_edit` / `cancel_import` → `generate`<br>`delete_item` / `delete` → **`admin`** | `_MUTATE_DESTRUCTIVE` (`destructive=True`，因包含删除与批量改写) |
| `train_caption` | `readonly` | `catalog` / `preview` / `list` / `status` → `readonly`<br>`submit` / `resolve_conflicts` / `cancel` → **`generate`** | `_MUTATE_CLOUD` (`openWorld=True`，因可能启动 Colab 实例或调用外部 HF/LLM) |
| `train_run_plan` | `readonly` | `recipes` / `preview` 均 `readonly` | `_RO_LOCAL` |
| `train_run_start` | `generate` | `submit` / `resume` → `generate` | `_MUTATE_CLOUD_DESTRUCTIVE` (`destructive=True, openWorld=True`，触发 GPU 开机与 CU 消耗，提示客户端确认) |
| `train_run_inspect` | `readonly` | `list` / `detail` / `samples` / `logs` 均 `readonly` | `_RO_LOCAL` |
| `train_run_manage` | `generate` | `stop(mode="save_and_stop")` / `promote` / `extend_retention` → `generate`<br>`stop(mode="force_abort")` / `cleanup_artifacts` / `bind_preset_models` → **`admin`** | `_MUTATE_CLOUD_DESTRUCTIVE` |
| `train_fizgig` | `readonly` | `status` / `preview` / `setup_get` → `readonly`<br>`start` / `close` / `setup_diagnose` → **`admin`** | `_MUTATE_CLOUD_DESTRUCTIVE` |

> **细粒度防越权校验**：对于同一个聚合工具内存在混合权限的 action（如 `train_dataset_manage(action="delete")`、`train_run_manage(action="cleanup_artifacts")`、`train_caption(action="submit")`、`train_fizgig(action="start")`），必须在工具函数入口再次检查 `profile_level < PROFILE_LEVELS[required]`，越权立即返回 `StudioClientError(..., code="MCP_PROFILE_FORBIDDEN", status_code=403)`，与现有 `gallery_manage` 保持完全一致。

### 3.2 五条核心安全不变量

1. **零票据泄漏**：客户端与 MCP 绝不实现或暴露 `/api/gpu/train/fizgig/sessions/{id}/handoff`；`service.py` 摘要器对返回中任何意外出现的 `ticket` / `fizgig_session` / `password` / `access_token` 字段统一脱敏。
2. **强制幂等键保底**：以下 6 个写接口在 `StudioClient` 层支持显式传入 `idempotency_key`，未传时自动生成 `ccs-<op>-<uuid4.hex[:16]>` 并在超时/成功响应中回传使用过的键：
   - `POST /datasets/{id}/import/zip/init`
   - `POST /datasets/{id}/caption/jobs`
   - `POST /runs`
   - `POST /runs/{id}/resume`（后端强制要求）
   - `POST /runs/{id}/checkpoints/{ckpt_id}/promote`（后端强制要求）
   - `POST /fizgig/sessions`（后端强制要求）
3. **版本乐观锁保护**：`PATCH /datasets/{id}/items/{item_id}` 必须携带 `expected_version`。当调用方省略 `version` 时，客户端允许自动查询该条目当前 `version` 填入（仅单条快捷改标场景）；若服务端返回 `409`，不静默覆盖，原样透出冲突详情引导人工或 Agent 复核。
4. **本地临时文件安全清理**：自动打包本地目录生成的临时 ZIP 放在系统安全临时目录（权限 `0o600`），无论上传成功、取消还是异常中断，均在 `finally` 中强制删除临时文件。
5. **优雅处理关闭开关**：当服务端设置 `LORA_TRAINING_ENABLED=0`（返回 `403 LORA_TRAINING_DISABLED`）或 `LORA_FIZGIG_NATIVE_ENABLED=0`（返回 `403 FIZGIG_NATIVE_DISABLED`）时，CLI/MCP 清晰透传原始错误码与中文提示，不触发重试。

---

## 4. 客户端与共享服务层设计

### 4.1 `StudioClient` 新增方法清单（[client.py](../../packages/studio-client/src/colab_studio_client/client.py)）

按领域分组新增同步 HTTP 方法与高层编排方法：

1. **全局与配方**
   - `train_slot()` → `GET /api/gpu/train/slot`
   - `train_recipes(gpu: str | None = None)` → `GET /api/gpu/train/recipes`
   - `train_bind_preset_models(arch, *, mode="remote_only", include_optional=False, roles=None)` → `POST /api/gpu/train/presets/{arch}/bind-models`
2. **数据集**
   - `train_list_datasets()` / `train_create_dataset(...)` / `train_get_dataset(dataset_id, *, page=1, page_size=48, q="", tag="", included=None, captioned=None, warning="")` / `train_update_dataset(...)` / `train_delete_dataset(dataset_id)`
   - `train_import_dataset_files(dataset_id, file_paths, *, inherit_prompt=False)` → `POST /datasets/{id}/import/files`（支持自动分批，单批默认 ≤ 20 张且总字节 ≤ 48 MiB，绕开反代请求体限制）
   - `train_preview_gallery_import(dataset_id, file_ids)` / `train_import_gallery(dataset_id, file_ids, *, inherit_prompt=False)`（自动兼容 `native:<file_id>` 与裸 `<file_id>`）
   - `train_update_dataset_item(dataset_id, item_id, *, expected_version, caption=None, included=None)` / `train_delete_dataset_item(dataset_id, item_id)`
   - `train_batch_caption_edit(dataset_id, body)`（支持 `prepend_trigger | remove_tags | find_replace | append_prefix | append_suffix | set_included`）
   - `train_download_dataset_item_thumb(dataset_id, item_id)` → `bytes` (`image/webp`)
   - `train_init_zip_import(...)` / `train_upload_zip_chunk(...)` / `train_complete_zip_import(...)` / `train_list_zip_imports(...)` / `train_get_zip_import(...)` / `train_cancel_zip_import(...)`
   - **高层封装** `train_upload_dataset_zip(dataset_id, zip_path, *, inherit_prompt=False, chunk_size_bytes=None, resume_import_id=None, idempotency_key=None, wait=True, timeout=300.0, on_progress=None)`
   - **高层封装** `train_export_dataset_zip(dataset_id, out_path, *, include_excluded=False)` → 流式写盘（`client.stream("POST", ...)`），返回 `saved_to / bytes / sha256`，防止大 ZIP 撑爆内存
3. **批量打标**
   - `train_caption_catalog()` → `GET /api/gpu/train/caption/catalog`
   - `train_caption_preview(dataset_id, body)` / `train_caption_submit(dataset_id, body, *, idempotency_key=None)`
   - `train_caption_list_runs(dataset_id, *, limit=20)` / `train_caption_get_run(run_id)`
   - `train_caption_resolve_conflicts(run_id, resolutions)` / `train_caption_cancel_job(job_id)`
   - `train_wait_caption_run(run_id, *, timeout=180.0, poll_interval=2.5, on_progress=None)`
4. **轻炼丹运行**
   - `train_preview_run(body)` / `train_submit_run(body, *, idempotency_key=None)`
   - `train_list_runs(*, dataset_id=None, limit=50)` / `train_get_run(run_id)`
   - `train_stop_run(run_id, *, mode="save_and_stop")` / `train_resume_run(run_id, body, *, idempotency_key=None)`
   - `train_download_sample_thumb(run_id, checkpoint_id, prompt_idx)` → `bytes` (`image/webp`)
   - `train_promote_checkpoint(run_id, checkpoint_id, body=None, *, idempotency_key=None)`
   - `train_cleanup_artifacts(run_id, *, delete_unpromoted_checkpoints=True, delete_state=True)`
   - `train_wait_run(run_id, *, wait_until="running", timeout=180.0, poll_interval=3.0, on_progress=None)`
   - `update_instance_retention(instance_id, body)` → `PATCH /api/gpu/instances/{id}/retention`（用于训练中/完成后保留热机与 `extend_hard_deadline`）
5. **原生 Fizgig**
   - `train_fizgig_setup_get()` / `train_fizgig_setup_diagnose()`
   - `train_fizgig_preview(body)` / `train_fizgig_start(body, *, idempotency_key=None)`
   - `train_fizgig_active_session()` / `train_fizgig_get_session(session_id)` / `train_fizgig_close_session(session_id, *, force=False)`
   - `train_wait_fizgig_session(session_id, *, timeout=180.0, poll_interval=3.0, on_progress=None)`

---

### 4.2 本地目录自动打包 ZIP + 64 MiB 分片可恢复上传设计

现实中 Agent 操作本地素材文件夹时，常见形态是「一个目录内含 20–500 张 PNG/JPG/WebP，以及与图片同名的 `.txt` 标签文件」。直接走 `POST /import/files` 有两个痛点：① 无法携带 `.txt` 标签；② 大批量易触发前置反代 100 MiB 请求体上限。

#### 统一入口：`import_local_directory_to_dataset(...)`（位于 `service.py`）

1. **目录扫描与预检**：
   - 支持传入单个目录路径、文件列表或目录递归标志（`recursive: bool = False`）。
   - 仅收录合法静态图扩展名（`.png / .jpg / .jpeg / .webp`），自动跳过隐藏文件（`.` 开头）、符号链接指向目录外文件与动图扩展名（`.gif`），并在返回的 `skipped_local_files` 中明确报告跳过原因。
   - 扫描每张图片同目录的同名 `.txt`（如 `001.png` ↔ `001.txt`，UTF-8 解码，支持 `strip`）；统计 `matched_txt_count`。
   - 校验本地总图数不超过 500、单图不超过 32 MiB，提前拦截无效传输。
2. **传输通道自动决策**：
   - **快速直传通道**（`POST /import/files`）：当 `matched_txt_count == 0` 且图片数 ≤ 20 且总字节 ≤ 32 MiB 且未显式强制 `force_zip=True` 时，直接分批上传，零打包开销。
   - **自动打包分片 ZIP 通道**（默认兜底）：凡满足以下任一条件，自动在安全临时文件打标准扁平/子目录 ZIP（采用 `ZIP_STORED` 零压缩——图片已自带压缩，打包耗时仅毫秒级且避免 CPU 浪费），随后调用 `train_upload_dataset_zip`：
     - 存在任意同名 `.txt` 标签文件；
     - 图片总数 > 20 或总字节 > 32 MiB；
     - 调用方显式传入 `force_zip=True`。
3. **分片可恢复上传状态机（`train_upload_dataset_zip`）**：
   - **断点续传**：
     - 若传入 `resume_import_id`：先调用 `GET /datasets/{id}/imports/{import_id}` 读取 `uploaded_chunks`、`chunk_size_bytes`、`total_chunks`；
     - 否则调用 `POST /datasets/{id}/import/zip/init`（携带 `Idempotency-Key`，若用同一 key 重试服务端自动返回既有 `import_id` 与已完成分片集合）。
   - **分片流式上传**：
     - 以 `chunk_size_bytes`（取服务端回传值，默认 64 MiB）按顺序读取 ZIP，逐片计算 `sha256`、`offset`、`size`；
     - 已在 `uploaded_chunks` 中的分片直接跳过；
     - 单片走 `PUT /datasets/{id}/import/zip/{import_id}/chunks/{idx}`（Header 携带 `X-Chunk-Offset` / `X-Chunk-Size` / `X-Chunk-Sha256`，`Content-Type: application/octet-stream`），网络抖动或 `5xx/429` 自动退避重试最多 3 次；
     - 每完成一片通过 `on_progress` 上报 `{stage: "uploading_chunks", done: k, total: N, bytes_sent, total_bytes}`。
   - **触发异步解包与轮询**：
     - 全部上传后调用 `POST /datasets/{id}/import/zip/{import_id}/complete`；
     - 当 `wait=True` 时轮询 `GET /datasets/{id}/imports/{import_id}` 直至状态进入 `TERMINAL_IMPORT_STATES = {"completed", "failed", "cancelled", "expired"}` 或达到 `wait_seconds`（超时返回 `still_running: true` + `import_id` + `resume_hint`，不抛错）。
   - **结果返回**：汇总 `transport_mode ("files" | "zip_chunks")`、`import_id`、`local_image_count`、`matched_txt_count`、`imported_count`、`duplicate_count`、`skipped_count`、`failed_files`。

---

### 4.3 多 Checkpoint × Prompt 对比拼图（Contact Sheet）设计

#### 解决的核心问题
[mcp_server.py:84](../../packages/studio-client/src/colab_studio_client/mcp_server.py) 规定单次 MCP 响应最多内联 `MAX_INLINE_IMAGES = 4` 张图片。轻炼丹一次常产生 4–6 个 Checkpoint（如 `epoch-4 / 8 / 12 / 16`），每个 Checkpoint 含 2–4 条验证 Prompt，共 8–24 张样图。如果逐张拉取，Agent 要调 4–6 次工具且难以横向比对过拟合拐点。

#### 生成算法：`build_sample_contact_sheets(...)`（位于 `service.py`）

1. **输入与布局模式**：
   - 支持 `layout: Literal["auto", "grid", "individual"] = "auto"`：
     - `individual`：直接逐张返回（最多 4 张），适合用户指定单张放大细看（例如只看 `epoch-12` 的 `prompt_idx=0`）；
     - `grid`：强制按网格拼接对比图；
     - `auto`（默认）：选中的有效样图总数 ≤ 4 时直接返回原样缩略图；> 4 时自动切换为 `grid` 模式。
2. **网格排布规则**：
   - **行（Rows）= 验证 Prompt**（按 `prompt_index` 升序），**列（Columns）= Checkpoint**（按 `epoch / step` 升序，清晰呈现从早到晚的演化趋势）。
   - 当 Checkpoint 列数超过 5 列或单张拼图超过最大画布尺寸（长边默认 `1600px`，可通过 `grid_max_dim` 配置）时，按 Prompt 行拆分为多张拼图（最多 4 张，对应 `MAX_INLINE_IMAGES = 4`，覆盖最多 `4 × 12 = 48` 张样图对照）。
3. **单格渲染与标注（纯 Pillow，零系统字体硬依赖）**：
   - 每个格子等比缩放到固定单元边长（默认 `cell_size = 320px`，可根据列数自适应 `256..384px`），居中贴在深灰底板（`#18181B`）上，格子间留 `8px` 间距。
   - **列头标签条（顶部 `28px`）**：标明 `Ep {epoch} · {step}st`（若已入库附加 `[PROMOTED]` 标记，若为最新标 `[LATEST]`）。
   - **行头标签条（每行顶或左侧）**：标明 `P{prompt_index}: {prompt 摘要前 42 字符}`。
   - **缺失占位**：若某 Checkpoint 缺少某个 `prompt_idx` 样图，绘制暗灰占位格并标注 `N/A`，不报错中断。
   - **字体回退**：优先尝试常见无衬线字体（`DejaVuSans.ttf` / 系统字体），找不到则无缝回退 `ImageFont.load_default()`（ASCII 标签永不乱码）。
4. **编码与输出**：
   - 输出 WebP（`quality=85`），单张体积控制在 ~80–220 KB；若指定 `out_dir`，同时将原始单张样图和/或拼图落盘并返回 `saved_files` 路径清单；
   - `structuredContent` 同步返回 `matrix_meta`（列出每张返回图对应的 `checkpoints`、`prompt_indices`、`prompt_texts` 和格子坐标说明），让多模态 Agent 精确指认「第 2 行第 3 列（`epoch-12`, `P1`）画风还原最好且未出现过拟合伪影」。

---

### 4.4 响应摘要器（`service.py`）与 `payload_guard.py` 适配

#### 为什么必须做炼丹专属摘要器？
后端实测体量上限（见 [train_repository.py](../../api/app/gpu/train_repository.py)）：
- `loss_history` 最多 `1000` 个数据点；
- `tail_log` 最多 `200` 行 × `512` bytes ≈ `100 KB`；
- `manifest.items` 最多 `500` 张图元数据；
- `get_run_detail` 还将 `run + checkpoints + job + instance` 全部摊平返回。

若直接透传给 MCP（默认 `12_000` bytes 预算），99% 会被 `payload_guard` 粗暴截断并 spill 到磁盘。

#### 5 个核心摘要函数（`service.py`）

1. **`summarize_train_slot(slot_payload)`**
   - 保留 `occupied`、`hot_reusable_for_headless`、`hot_reusable_for_fizgig`、`fizgig_native_enabled`、`live_cu_spent`；
   - `active_instance` 精简为 `{id, account_id, state, active_mode, spec, actual_spec, hard_deadline_at, idle_deadline_at}`；
   - `active_run` / `active_session` 仅保留核心进度头字段。
2. **`summarize_dataset_detail(detail)`**
   - 保留数据集元信息（`id, name, target_arch, concept_type, trigger_word, keep_tokens, rgba_bg_color`）+ 聚合统计（`total_count, included_count, captioned_count, uncaptioned_count, warning_counts, top_tags[:20]`）+ 分页信息（`page, page_size, total, has_more`）；
   - `items` 每条精简为 `{id, filename, width, height, version, included, has_alpha, warnings, caption}`（剥离 Drive 内部冗余字段）。
3. **`summarize_train_preview(preview)`**（专为 Gate 2 人工确认表服务）
   - 置顶输出：`dataset` 摘要、`arch`、`recipe_id`、`requested_spec`、`can_hot_reuse`、`requires_suspend_webui`、`hot_reuse_reason`；
   - 提炼 `runtime_summary`：`precision_mode / block_swap / resolution / network_type / dim / alpha / lr / epochs / num_repeats / batch_size / steps_per_epoch / total_steps`；
   - 提炼 `cu_and_timing`：`est_cu_min / est_cu_max / hourly_rate / est_total_minutes / est_single_epoch_seconds / exceeds_graceful_window_warning`；
   - 精简 `base_models` 为 `[{role, filename, source_kind, size_gb, ready_in_library}]` 及 `warnings / blockers`。
4. **`summarize_train_run(detail, *, tail_lines=25, loss_points=12)`**
   - 核心进度：`run_id, name, state, stage, arch, recipe_id, dataset_id, parent_run_id, current_epoch, max_train_epochs, current_step, total_steps, progress_pct, live_cu_spent, resumable, latest_verified_state_epoch`；
   - **`loss_summary`（替代 1000 点原始数组）**：
     ```json
     {
       "total_points": 420,
       "first": {"step": 1, "loss": 0.412},
       "latest": {"step": 420, "loss": 0.089},
       "min": {"step": 395, "loss": 0.081},
       "ema_recent": 0.091,
       "trend": "decreasing",
       "sampled_curve": [{"step": 1, "loss": 0.412}, "... (最多 12 个等距代表点)"]
     }
     ```
   - `telemetry`：精简 GPU 型号、显存占用/总量、SSD 余量、step/s 步速；
   - `checkpoints`：每条精简为 `{id, epoch, step, state, filename, size_bytes, promoted_model_id, sample_prompt_indices}`；
   - `tail_log`：仅保留最后 `tail_lines` 行（完整 200 行可通过 `train_run_inspect(action="logs")` 单独按需拉取）；
   - `manifest_summary`：仅保留 `{included_count, sha256}`，彻底剥离 `items` 大数组。
5. **`summarize_caption_run(run)` & `summarize_fizgig_session(session)`**
   - 打标进度突出 `state, engine, done_count, total_count, failed_count, conflict_count, pending_conflicts[:20], cu_spent`；
   - Fizgig 会话突出 `session_id, state, stage, public_url, arch_list, requested_spec, mounted_datasets_count, mounted_loras, synced_outputs, idle_deadline_at, hard_deadline_at`（严格剔除任何内部凭据字段）。

#### `payload_guard.py` 键表扩充（[payload_guard.py:30](../../packages/studio-client/src/colab_studio_client/payload_guard.py)）
- `_PRIORITY_KEYS` 追加：`run_id`, `dataset_id`, `caption_run_id`, `import_id`, `session_id`, `checkpoint_id`, `idempotency_key`, `arch`, `recipe_id`, `current_epoch`, `max_train_epochs`, `current_step`, `total_steps`, `progress_pct`, `resumable`, `can_hot_reuse`, `live_cu_spent`, `loss_summary`, `cu_and_timing`, `slot`, `public_url`；
- `_PRIMARY_PAGINATED_LIST_KEYS` 追加：`datasets`, `runs`, `checkpoints`, `imports`, `conflicts`, `recipes`；
- `_TRIMMABLE_LIST_KEYS` 追加：`tail_log`, `samples`, `base_models`, `mounted_loras`, `synced_outputs`。

---

### 4.5 长耗时分层等待与 MCP 进度通知

炼丹任务具有明显的「阶段化长耗时」特征（开机 1–3 分钟，训练 20–180 分钟）。在 `StudioClient.train_wait_run` 与 MCP 工具间建立统一契约：

| `wait_until` 模式 | 结束条件 | 默认适用场景 |
| :--- | :--- | :--- |
| `"none"` | 不等待，提交后立即返回 | 后台发单、脚本编排 |
| `"running"`（**`train_run_start` 默认**） | 状态离开 `queued` 且进入 `running` 的实际训练阶段（或提前进入终态） | 提交/续训后确认抢卡成功、依赖安装完毕、正常开跑即把控制权交回 Agent |
| `"state_change"` | `state` 或 `stage` 或 `checkpoints` 数量发生任意变化（或进入终态） | 巡检等待下一阶段推进 |
| `"next_checkpoint"` | `len(ready_checkpoints)` 相比开始等待时增加 ≥ 1（或进入终态） | 等待下一轮验证样图产出以便挑丹 |
| `"terminal"` | 状态进入 `TERMINAL_TRAIN_RUN_STATES` | CLI 挂机等完，或训练临近尾声收口 |

- **超时不抛错**：达到 `wait_seconds`（MCP 默认 `120s`，上限遵循 `STUDIO_MCP_MAX_WAIT_SECONDS` 默认 `300s`）仍未满足条件时，返回 `ok: true, timed_out: true, still_running: true, effective_wait_seconds, idempotency_key, resume_hint`（例如 `"Training is active at epoch 3/16 (step 72/384). Call train_run_inspect(action='detail', run_id='trn_xxx', wait_seconds=120, wait_until='next_checkpoint') to continue monitoring — do NOT re-submit."`）。
- **MCP 进度通知**：扩展 `_make_progress_callback` 签名字段，纳入 `current_epoch / max_train_epochs / current_step / total_steps / latest_loss / live_cu_spent / checkpoints_count / done_count`，避免心跳刷屏的同时每阶段或每 5 秒稳定推送进度。

---

## 5. MCP Server 详细契约（`--toolsets train`）

### 5.1 9 个聚合工具规格

1. **`train_status`** (`readonly`)
   - 参数：`include_recipes: bool = True`, `gpu: str | None = None`
   - 行为：并发/顺序拉取 `GET /slot` +（可选）`GET /recipes?gpu=...`，返回精简槽位、活跃任务、CU 增量及可用配方一览。
2. **`train_dataset_read`** (`readonly`)
   - 参数：`action: Literal["list", "detail", "item_thumbs", "imports"]`, `dataset_id: str | None`, `page: int = 1`, `page_size: int = 48`, `q: str = ""`, `tag: str = ""`, `included: bool | None = None`, `captioned: bool | None = None`, `warning: str = ""`, `item_ids: list[str] | None = None`, `import_id: str | None = None`
   - 行为：`item_thumbs` 最多取 4 张条目 WebP 缩略图内联为 `ImageContent`（若未传 `item_ids`，默认抽样前 4 张，或优先抽样带 `warning` 的条目以便质检）。
3. **`train_dataset_manage`** (`generate`；`delete` / `delete_item` 需 `admin`)
   - 参数：`action: Literal["create", "update", "delete", "import_files", "import_dir", "import_gallery", "import_zip", "cancel_import", "export_zip", "update_item", "delete_item", "batch_caption_edit"]` 及对应业务参数（`dataset_id`, `name`, `target_arch`, `concept_type`, `trigger_word`, `keep_tokens`, `rgba_bg_color`, `file_paths`, `directory`, `recursive`, `force_zip`, `gallery_file_ids`, `preview_only`, `zip_path`, `resume_import_id`, `inherit_prompt`, `out_path`, `include_excluded`, `item_id`, `caption`, `included`, `expected_version`, `batch_action`, `tags`, `find`, `replace`, `text`, `case_sensitive`, `item_ids`, `wait_seconds`, `idempotency_key`）。
   - 亮点：`import_dir` 自动执行 §4.2 打包分片导入逻辑；`import_gallery` 支持 `preview_only=True` 预检同/跨 Drive 账号成本。
4. **`train_caption`** (`readonly` 读/预检，`generate` 写/提交)
   - 参数：`action: Literal["catalog", "preview", "submit", "list", "status", "resolve_conflicts", "cancel"]`, `dataset_id`, `caption_run_id`, `job_id`, `engine`, `prompt_template`, `overwrite_mode`, `target_mode`, `target_instance_id`, `account_id`, `gpu`, `llm_provider_id`, `custom_system_prompt`, `custom_user_prompt`, `prepend_trigger`, `wd14_general_threshold`, `wd14_character_threshold`, `item_ids`, `resolutions`, `wait_seconds`, `idempotency_key`。
5. **`train_run_plan`** (`readonly`)
   - 参数：`action: Literal["recipes", "preview"]`, `dataset_id`, `recipe_id`, `arch`, `gpu`, `account_id`, `download_priority`, `config`（或常用顶层超参：`network_type`, `network_dim`, `network_alpha`, `learning_rate`, `max_train_epochs`, `num_repeats`, `batch_size`, `resolution`, `save_every_n_epochs`, `sample_every_n_epochs`, `sample_prompts`, `precision_mode`, `block_swap`, `enable_dop`, `use_speed_lora_preview`, `post_idle_minutes`, `max_cu_budget`, `max_runtime_minutes`）。
   - 行为：输出 `summarize_train_preview` 结构化确认表，直接给 Agent 呈报用户拍板。
6. **`train_run_start`** (`generate`)
   - 参数：`action: Literal["submit", "resume"]`；`submit` 接受与 `preview` 对齐的参数 + `name`, `trigger_word`, `allow_hot_reuse`；`resume` 接受 `run_id`（父任务）, `max_train_epochs`, `gpu`, `account_id`, `max_cu_budget`, `post_idle_minutes`, `sample_every_n_epochs`, `sample_prompts`；共享 `wait_until="running"`, `wait_seconds`, `idempotency_key`。
7. **`train_run_inspect`** (`readonly`)
   - 参数：`action: Literal["list", "detail", "samples", "logs"]`, `run_id`, `dataset_id`, `limit`, `wait_until="none"`, `wait_seconds`, `checkpoint_ids: list[str] | None`, `prompt_indices: list[int] | None`, `layout: Literal["auto", "grid", "individual"] = "auto"`, `out_dir: str | None`, `tail_lines: int = 80`。
   - 行为：`samples` 走 §4.3 对比拼图或单图 `ImageContent` 返回，原生支持多模态看图挑丹。
8. **`train_run_manage`** (`generate`；`force_abort` / `cleanup_artifacts` / `bind_preset_models` 需 `admin`)
   - 参数：`action: Literal["stop", "promote", "cleanup_artifacts", "bind_preset_models", "extend_retention"]`, `run_id`, `mode` (`save_and_stop` | `force_abort`), `checkpoint_id`, `filename`, `display_name`, `relative_path`, `trigger_words`, `delete_unpromoted_checkpoints`, `delete_state`, `arch`, `bind_mode` (`remote_only` | `import_drive`), `include_optional`, `roles`, `instance_id`, `retention_mode`, `idle_minutes`, `extend_hard_deadline_minutes`, `idempotency_key`。
9. **`train_fizgig`** (`readonly` 查/预检，`admin` 启停与诊断)
   - 参数：`action: Literal["status", "preview", "start", "close", "setup_get", "setup_diagnose"]`, `session_id`, `arch_list`, `gpu`, `account_id`, `mounted_dataset_ids`, `mounted_loras`, `extra_model_ids`, `include_optional_roles`, `download_priority`, `sync_state_enabled`, `retain_idle_minutes`, `max_runtime_minutes`, `max_cu_budget`, `allow_hot_reuse`, `force`, `wait_seconds`, `idempotency_key`。

### 5.2 MCP Resources 与 Prompts

- **Resources（只读上下文）**：
  - `studio://train/status`：当前训练槽位、活跃 run / fizgig 会话与实时 CU 消耗。
  - `studio://train/recipes`：6 套内置官方炼丹配方、最低显存门槛与底模绑定状态。
- **Prompts（内置 SOP 模板）**：
  - `studio_lora_dataset_prep`：素材导入（目录自动打包分片 ZIP）→ 画质与告警抽检 → 去偏模板选型与批量打标 → 冲突解决与触发词前置。
  - `studio_lora_train_and_eval`：槽位预检 → `train_run_plan` 预算确认表（Gate 2）→ 轻炼丹启动与分阶段观测 → Contact Sheet 拼图挑丹 → 零下载入库 → 快捷创作挂载 LoRA 盲测 → 清理与关机。

### 5.3 Schema 兼容性约束
所有新增工具的 JSON Schema 自动经过现有 `_flatten_mcp_tool_schemas` 处理，确保 `anyOf / $ref` 扁平化，兼容 Codex CLI / AGY CLI / Cursor / Claude Desktop；参数默认值保持纯基础类型，避免深层嵌套 Pydantic 模型引发宿主校验失败。

---

## 6. CLI (`ccs train ...`) 详细命令树设计

所有子命令沿用 [cli.py](../../packages/studio-client/src/colab_studio_client/cli.py) 规范：
- **stdout**：仅输出结构化 JSON（默认美化输出，便于 `jq` 与 Agent 直接解析）；
- **stderr**：仅输出分片上传进度、轮询状态变化与耗时；
- **退出码**：`0` 成功、`1` 业务/参数错误、`124` 轮询超时（`timed_out: true`，方便脚本区分「仍在运行」与「任务失败」）。

```bash
# 1. 全局状态、配方与底模绑定
ccs train status
ccs train recipes [--gpu T4|L4|A100|H100]
ccs train presets bind <anima|krea2|moss> [--mode remote_only|import_drive] [--include-optional] [--role dit --role text_encoder]

# 2. 数据集生命周期
ccs train datasets list
ccs train datasets create --name "..." --arch anima|krea2|moss --concept character|style|concept [--trigger "sks_girl"] [--keep-tokens 1] [--rgba-bg "#FFFFFF"]
ccs train datasets get <dataset_id> [--page 1] [--page-size 48] [--q "..."] [--tag "..."] [--included true|false] [--captioned true|false] [--warning low_resolution|extreme_aspect_ratio|has_alpha]
ccs train datasets update <dataset_id> [--name ...] [--trigger ...] [--keep-tokens ...] [--rgba-bg ...]
ccs train datasets delete <dataset_id>
ccs train datasets import-files <dataset_id> <file1> [file2 ...] [--inherit-prompt]
ccs train datasets import-dir <dataset_id> <dir_path> [--recursive] [--force-zip] [--inherit-prompt] [--no-wait] [--timeout 300]
ccs train datasets import-gallery <dataset_id> <native:id1> [native:id2 ...] [--preview] [--inherit-prompt]
ccs train datasets import-zip <dataset_id> <archive.zip> [--inherit-prompt] [--resume-import-id <id>] [--no-wait] [--timeout 300]
ccs train datasets imports <dataset_id> [--import-id <id>] [--cancel]
ccs train datasets export-zip <dataset_id> -o ./dataset-backup.zip [--include-excluded]
ccs train datasets item update <dataset_id> <item_id> [--caption "..."] [--included true|false] [--version N]
ccs train datasets item delete <dataset_id> <item_id>
ccs train datasets item thumb <dataset_id> <item_id> -o ./thumb.webp
ccs train datasets batch-caption <dataset_id> --action prepend_trigger|remove_tags|find_replace|append_prefix|append_suffix|set_included [--trigger ...] [--tag ...] [--find ...] [--replace ...] [--text ...] [--included true|false] [--item-id ...]

# 3. 批量打标
ccs train caption catalog
ccs train caption preview <dataset_id> --engine <engine> [--gpu CPU|T4|L4] [--overwrite uncaptioned_only|all] [--llm-provider-id <id>]
ccs train caption run <dataset_id> --engine <engine> [--template style_debias|character_debias|objective_full] [--target-mode create_new|borrow_native] [--target-instance <id>] [--prepend-trigger] [--wait] [--timeout 300]
ccs train caption list <dataset_id> [--limit 20]
ccs train caption status <caption_run_id> [--wait] [--timeout 300]
ccs train caption resolve-conflicts <caption_run_id> --decision accept_new|keep_manual [--item-id <id> ...]
ccs train caption cancel <job_id>

# 4. 轻炼丹（Headless）
ccs train preview --dataset <id> [--recipe anima-character] [--arch anima] [--gpu L4] [--set learning_rate=5e-5 --set max_train_epochs=16 ...] [--sample-prompt "..." ...] [--keep-minutes 0]
ccs train run --dataset <id> [--recipe anima-character] [--arch anima] [--gpu L4] [--name "..."] [--trigger "..."] [--set k=v ...] [--sample-prompt "..." ...] [--keep-minutes 15] [--wait-until none|running|next_checkpoint|terminal] [--timeout 300]
ccs train runs list [--dataset <id>] [--limit 20]
ccs train runs status <run_id> [--wait-until none|state_change|next_checkpoint|terminal] [--timeout 300] [--raw]
ccs train runs logs <run_id> [--tail 100]
ccs train runs samples <run_id> [--ckpt <ckpt_id> ...] [--prompt-idx 0 ...] [--layout auto|grid|individual] --out ./tmp-samples/
ccs train runs stop <run_id> [--force]
ccs train runs resume <run_id> --max-epochs 24 [--gpu L4] [--keep-minutes 15] [--wait-until running|terminal] [--timeout 300]
ccs train runs promote <run_id> <ckpt_id> [--filename "..."] [--display-name "..."] [--trigger "..."]
ccs train runs cleanup <run_id> [--keep-checkpoints] [--keep-state]
ccs train retention <instance_id> [--idle-minutes 30] [--extend-hard-minutes 60]

# 5. 原生 Fizgig（预挂载/热切/Repair Studio）
ccs train fizgig setup get|diagnose
ccs train fizgig preview --arch anima [--arch krea2] [--gpu L4] [--dataset <id> ...] [--lora ckpt:<id>|model:<id> ...]
ccs train fizgig start --arch anima [--gpu L4] [--dataset <id> ...] [--lora ckpt:<id>|model:<id> ...] [--wait] [--timeout 300]
ccs train fizgig status [session_id] [--wait]
ccs train fizgig close <session_id> [--force]
```

> 说明：`ccs train preview` / `ccs train run` 复用现有 `parse_key_value_overrides` 解析 `--set k=v`（支持 int/float/bool/JSON 自动类型转换），同时为高频参数提供直觉化的顶层 flag。

---

## 7. 配套 Skill 设计（`.agents/skills/studio-lora-train/SKILL.md`）

新增第三份通用 Skill（支持 CLI 与 MCP 双路径描述），固化 **3 道防烧卡人工门禁**：

1. **Gate 1 — 数据集质检与打标确认**：
   - 导入本地目录后检查 `warnings`（`low_resolution` / `extreme_aspect_ratio` / `has_alpha`）和缺标数；
   - 抽看最多 4 张缩略图确认无水印/错图；
   - 展示拟用打标引擎与去偏模板（角色用 `character_debias`、画风用 `style_debias`、Anima 优先 `wd14-swinv2-v3` / `anima-dual`、Krea-2/MOSS 优先 `qwen3-vl` 或零 CU `llm_api`），**若需启动 GPU 打标须先确认再提交**。
2. **Gate 2 — 轻炼丹开机预算表（强制停下等确认）**：
   - 必须先调 `train_run_plan(preview)`（或 `ccs train preview`）；
   - 向用户呈现结构化确认表：**数据集名与启用张数、配方/架构、GPU 规格与选号、解析后的量化/`block_swap`、单 Epoch 步数与预计耗时（显式标注是否超过 240s 优雅早停窗口）、总步数与预计 CU 区间、是否命中热复用、完成后保留策略**；
   - **未经用户明确确认严禁调用 `train_run_start` / `ccs train run`**。
3. **Gate 3 — 视觉挑丹、生图盲测与收尾止损**：
   - 训练产出 Checkpoint 后调用 `train_run_inspect(action="samples", layout="grid")` 查看 Contact Sheet 对比拼图，结合 `loss_summary` 给出客观选点建议（指出欠拟合/最佳平衡/过拟合分界点）；
   - 用户确认后执行 `promote` 零下载入库；
   - 可选联动 `studio-generate`（`native_create_run`）挂载新入库 LoRA 跑 2–4 张盲测图验证泛化能力；
   - 任务结束后提醒用户按需 `cleanup_artifacts`（确认不再续训后再清 `state/`）并检查 `retained_idle` 实例避免空烧 CU。

---

## 8. 分批次实施计划与验收标准（Batch 1 → Batch 4）

为控制每次变更体积与回归风险，按以下 4 个可独立合入、可独立测试的批次推进：

### Batch 1：服务端最小补齐 + 客户端基础 HTTP 层 + 摘要器与 `payload_guard` 适配

- **改动文件**：
  - [api/app/gpu/caption_service.py](../../api/app/gpu/caption_service.py)：新增 `CaptionService.catalog()` 方法（脱敏读取可用视觉 LLM 渠道 + 引擎与去偏模板目录）。
  - [api/app/train_routes.py](../../api/app/train_routes.py)：新增 `GET /api/gpu/train/caption/catalog`。
  - [packages/studio-client/src/colab_studio_client/client.py](../../packages/studio-client/src/colab_studio_client/client.py)：补全 §4.1 全部炼丹基础 REST 方法、自动 `Idempotency-Key` 注入、流式 `export_zip` 与分层轮询（`train_wait_caption_run`、`train_wait_run`、`train_wait_fizgig_session`）。
  - [packages/studio-client/src/colab_studio_client/service.py](../../packages/studio-client/src/colab_studio_client/service.py)：新增 5 个炼丹摘要器（含 `loss_history` 降采样与敏感字段脱敏）与 `parse_mounted_lora_spec`。
  - [packages/studio-client/src/colab_studio_client/payload_guard.py](../../packages/studio-client/src/colab_studio_client/payload_guard.py)：扩充 `_PRIORITY_KEYS` / `_PRIMARY_PAGINATED_LIST_KEYS` / `_TRIMMABLE_LIST_KEYS`。
- **新增测试**：
  - `tests/test_train_caption_catalog.py`（测试 `/caption/catalog` 脱敏、`LORA_TRAINING_ENABLED=0` 返回 403、`STUDIO_API_TOKEN` 访问全链路）。
  - `tests/test_studio_client_train_core.py`（mock HTTP 覆盖所有 REST 方法、自动幂等键、分层等待与超时不抛错、`loss_history` 降采样、12KB `payload_guard` 裁剪保留优先键）。
- **验收标准（DoD）**：`uv run pytest tests/test_train_caption_catalog.py tests/test_studio_client_train_core.py` 全绿；既有测试无回归。

---

### Batch 2：本地目录自动打包 ZIP 分片上传 + 多 Checkpoint 对比拼图（Contact Sheet）

- **改动文件**：
  - [packages/studio-client/src/colab_studio_client/client.py](../../packages/studio-client/src/colab_studio_client/client.py)：实现 `train_upload_dataset_zip`（64 MiB 分片流式 SHA-256、断点续传跳过已传分片、单片 3 次退避重试、进度回调、`complete` + 异步解包等待）。
  - [packages/studio-client/src/colab_studio_client/service.py](../../packages/studio-client/src/colab_studio_client/service.py)：
    - 实现 `import_local_directory_to_dataset`（目录扫描、静态图过滤、同名 `.txt` 配对、自动直传 vs `ZIP_STORED` 临时打包路由、`0o600` 临时文件 `finally` 必清理）；
    - 实现 `build_sample_contact_sheets`（`auto / grid / individual` 布局、行列排布、Pillow 标注与字体回退、缺失格 `N/A` 占位、单张与多张拆分遵循 `MAX_INLINE_IMAGES=4`、可选本地落盘）。
- **新增测试**：
  - `tests/test_studio_client_train_media.py`：
    - 构造临时目录（图片 + 同名 `.txt` + 应跳过的 `.gif`/隐藏文件），验证自动走 ZIP 分片通道且打包后无残留临时文件；
    - 构造纯少量图片目录，验证走直传通道；
    - 注入分片上传中途失败与 `resume_import_id` 续传，验证已传分片不被重传、SHA-256 严格一致；
    - 用 Pillow 生成 6 Checkpoint × 3 Prompt = 18 张虚拟 WebP 样图（含 1 处缺失），验证 `auto` 自动生成可读 WebP Contact Sheet、页数 ≤ 4、标注与 `matrix_meta` 完整准确。
- **验收标准（DoD）**：`uv run pytest tests/test_studio_client_train_media.py` 全绿，并与后端真实 `DatasetService` 分片 ZIP 路由跑通一份集成测试（通过 FastAPI `TestClient` 端到端验证目录打包 → 分片上传 → 解包落库 + `.txt` 正确配对）。

---

### Batch 3：`ccs train` CLI 与 `ccs-mcp --toolsets train` 全量接入 + 离线测试矩阵

- **改动文件**：
  - [packages/studio-client/src/colab_studio_client/cli.py](../../packages/studio-client/src/colab_studio_client/cli.py)：挂载 `_cmd_train` 及 §6 完整子命令树、stderr 进度 logger、超时退出码 `124`。
  - [packages/studio-client/src/colab_studio_client/mcp_server.py](../../packages/studio-client/src/colab_studio_client/mcp_server.py)：
    - `ALL_TOOLSETS` 增补 `"train"`；
    - 注册 §5.1 9 个聚合工具、§5.2 2 个 Resources 与 2 个 Prompts；
    - 扩展 `_make_progress_callback` 支持炼丹进度字段；
    - 严格实施 action 级 Profile 校验与 `handoff` 零暴露。
- **新增测试**：
  - `tests/test_studio_client_train_cli.py`（覆盖 `ccs train` 全子命令解析、JSON stdout / stderr 隔离、超时退出码 `124`、`--set` 类型转换）。
  - `tests/test_mcp_server_train.py`（覆盖 `--toolsets generate` 默认不含 train、`--toolsets train` / `all` 准确注册 9 工具、3 档 Profile 权限矩阵与越权 `403`、Schema 扁平化无 `$ref`/`anyOf` 残留、`samples` 返回多模态 `ImageContent`、脱敏与零 `ticket` 泄漏）。
- **验收标准（DoD）**：既有 `tests/test_mcp_server.py`、`tests/test_studio_client_cli.py` 及新增测试全部通过，`ruff check` 零告警。

---

### Batch 4：配套 Skill、用户文档与包版本发布准备

- **新增 / 更新文件**：
  - 新增 `.agents/skills/studio-lora-train/SKILL.md`（§7 完整 SOP + CLI/MCP 双速查 + 三道防烧卡门禁 + 联动 `studio-generate` 挑丹盲测）。
  - 更新 [docs/AGENT_CLI.md](../AGENT_CLI.md)：增补 `studio-lora-train` Skill 索引与 `ccs train ...` 速查表。
  - 更新 [docs/AGENT_MCP.md](../AGENT_MCP.md)：更新 `train` 工具组说明、工具清单（33 → 42 工具）、新增 2 Resources 与 2 Prompts。
  - 更新 [docs/LORA_TRAINING.md](../LORA_TRAINING.md)：补充 Agent CLI / MCP 接入小节（替代原设计稿中「首版暂不接入 CLI/MCP」的历史说明）。
  - 更新 [packages/studio-client/README.md](../../packages/studio-client/README.md) 与 [packages/studio-client/pyproject.toml](../../packages/studio-client/pyproject.toml)（版本号升至 `0.5.3` 或随下次发版统一升级）。
- **验收标准（DoD）**：
  - 全量 `uv run pytest` 通过；
  - `uv run ruff check api packages/studio-client tests` 通过；
  - 验证 `uv build --package colab-studio-client` 可成功打出独立纯客户端 wheel 且不引入后端依赖。

---

## 9. 风险与应对清单

| 风险 | 影响 | 缓解措施 |
| :--- | :--- | :--- |
| **Agent 未经预算确认盲目提交大算力训练** | 高 CU 异常消耗 | Skill 强约束 Gate 2 + MCP `train_run_start` 标 `destructiveHint=True, openWorldHint=True` 触发宿主确认 + 服务端既有 CU 两道熔断兜底 |
| **网络超时导致 Agent 重复提交训练/续训** | 撞 `409` 或重复建单 | 客户端自动生成并在超时响应回传 `idempotency_key` + 超时返回 `still_running: true` 而非错误 |
| **大目录打包临时 ZIP 撑满客户端磁盘或泄漏** | 磁盘满 / 隐私残留 | 打包前校验 500 张上限，采用 `0o600` 临时文件，`try...finally` 必删 |
| **多模态样图过大导致 MCP 载荷超限** | 宿主拒绝响应 | 严格遵守 `MAX_INLINE_IMAGES=4`，Contact Sheet 限制长边与 WebP 压缩（单张 < 250 KB），并按需落盘本地供外部分析 |
| **大 run detail 触发截断丢失关键进度** | Agent 读不到状态与 `resume_hint` | `summarize_train_run` 主动降采样 `loss_history` 并剥离 `manifest.items` + `payload_guard.py` 置顶炼丹高优字段 |
