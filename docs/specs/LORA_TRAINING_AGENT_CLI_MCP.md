# Colab LoRA 炼丹工作台 Agent CLI (`ccs train`) 与 MCP (`train` Toolset) 设计与实施文档

> **文档状态**：**v1.1 实施前定稿**（已吸纳首轮源码逐项审计的全部 P1/P2 修订）。
> **基线版本**：基于 `main` 分支（`colab-studio-client v0.5.2`，LoRA 炼丹工作台 Stage 1–3 已合入，Alembic 基线 `0018`）。
>
> 本文档承袭 [LORA_TRAINING_STUDIO.md](LORA_TRAINING_STUDIO.md) 的后端安全边界与单实例槽位不变量，以及 [AGENT_CLI.md](../AGENT_CLI.md) / [AGENT_MCP.md](../AGENT_MCP.md) 确立的纯客户端分层规范（`StudioClient` → `service.py` → `cli.py` + `mcp_server.py` + `payload_guard.py` + `.agents/skills/`）。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

LoRA 炼丹工作台（[train_routes.py](../../api/app/train_routes.py)）已在服务端与 Web 前端完成三阶段闭环，覆盖 **数据集管理与分片 ZIP 导/出、多引擎批量打标、三层配方轻炼丹（Anima / Krea-2 RAW / MOSS-Image Base）、断点续训、Checkpoint 挑丹入库、产物清理与原生 Fizgig / Repair Studio 同机热切**。

本工程目标是为 Coding Agent / 多模态 Agent 补齐**安全、可审计、上下文友好、支持视觉挑丹**的端到端炼丹 CLI（`ccs train ...`）、MCP 工具组（`--toolsets train`）与配套 Skill（`studio-lora-train`），并与现有 `studio-generate` 形成 **「备数 → 打标 → 预算确认 → 炼丹 → 对比拼图挑丹 → 零下载入库 → 快捷创作盲测 → 续训/修丹」** 全链路闭环。

### 1.2 已确认核心决策

| 维度 | 已确认决策 |
| :--- | :--- |
| **权限档位（Profile）** | **继续复用现有三档 `readonly` / `generate` / `admin`**，不新增独立 profile，确保现有用户 `mcp_config.json` 零破坏升级；通过档位分级 + action 级入口拦截 + `ToolAnnotations` 区分只读、常规炼丹与高危/运维操作。 |
| **MCP 工具组（Toolset）** | 新增独立工具组 **`train`**，纳入 `ALL_TOOLSETS = ("generate", "native", "onboarding", "train")`。**默认不启用**（保持默认 `--toolsets generate` 轻量化），按需通过 `--toolsets generate,train` 或 `--toolsets all` 启用。 |
| **工具粒度** | 沿用动作聚合范式，将 35 个 `/api/gpu/train/*` 端点与实例续期端点收敛为 **9 个高内聚 MCP 工具 + 2 个只读 Resources + 2 个内置 Prompts**。 |
| **一期高阶能力范围** | **一期全量纳入**两项关键能力，并按 **Batch 1 → Batch 4** 分批次交付：<br>1. **本地目录确定性打包 ZIP 分片导入**（自动配对同名 `.txt` 标签、64 MiB 分片 + 逐片偏移/长度/SHA-256 校验 + 跨进程断点续传）；<br>2. **多 Checkpoint × Prompt 二维分页对比拼图（Contact Sheet）**（在 `MAX_INLINE_IMAGES=4` 与单图字节上限内支持多模态 Agent 横向对比挑丹）。 |
| **Gate 2 预算执行层防漂移** | 采用**零后端改动的客户端 `plan_digest` 校验**：`train_run_plan`（覆盖 `submit` 与 `resume` 预检）生成确定性预算摘要 `plan_digest`；MCP `train_run_start` 强校验 `confirmed_plan_digest`，提交前重检若 GPU 规格、热复用状态、CU 区间或核心超参漂移则拦截并要求重新确认；CLI 提供 `--confirm-digest` 与人工脚本逃生口 `--yes`。 |
| **鉴权与后端改动边界** | `/api/gpu/train/*` 已全部走 `current_user`，且 [common.py:39](../../api/app/common.py) 中 `STUDIO_API_TOKEN` 映射为 `owner` + `admin`。服务端仅补齐 **1 个只读端点 `GET /api/gpu/train/caption/catalog`**（严格白名单投影视觉 LLM 渠道字段）。 |
| **原生 Fizgig 边界** | `setup_get` 与 `setup_diagnose` 均与后端对齐为 **`admin`**；严禁暴露 `POST /fizgig/sessions/{id}/handoff` 签发的一次性 `ticket`；就绪后明确返回 **`studio_entry_url`（`{base_url}/#/train/fizgig`）** 引导人类从 Studio Web 端进入（不可无会话冷直连 `public_url`，否则 401）。 |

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
        Guard["payload_guard.py\n12KB 预算护栏 + 炼丹优先键 + 脱敏 spill-to-file"]
        Svc["service.py\n脱敏器 / 摘要器 / plan_digest / Loss降采样 / 二维拼图 / 确定性目录打ZIP"]
        HTTP["client.py (StudioClient)\nHTTPS + Bearer Token + 幂等键 + 分片校验续传 + 分层轮询"]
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

1. **单一事实源**：所有 HTTP 请求映射、幂等键注入、`plan_digest` 校验、确定性目录打包与分片续传、脱敏、响应摘要、Loss 降采样、二维对比拼图均沉淀在 `packages/studio-client/src/colab_studio_client/` 中（[api/app/cli.py](../../api/app/cli.py) 与 [api/app/mcp_server.py](../../api/app/mcp_server.py) 保持薄透传层不变）。
2. **严禁耦合远端执行适配层**：与 [api/app/gpu/mcp.py](../../api/app/gpu/mcp.py)（Colab 出站客户端）和旧版 [api/app/agent_routes.py](../../api/app/agent_routes.py) 保持完全独立。
3. **无源码机器开箱即用**：`packages/studio-client` 不引入 FastAPI / SQLAlchemy / Torch 依赖，继续保持仅依赖 `httpx` / `pillow` / `mcp`，支持 `uv tool install` 远程独立安装。

### 2.3 服务端最小补齐：`GET /api/gpu/train/caption/catalog`

在 [caption_service.py](../../api/app/gpu/caption_service.py) 新增 `CaptionService.catalog()`，在 [train_routes.py](../../api/app/train_routes.py) 挂载只读路由：

- **路径**：`GET /api/gpu/train/caption/catalog`
- **鉴权**：`Depends(current_user)` + `_require_lora_training_enabled()`
- **脱敏投影红线**：[openai_compat.py:1016](../../api/app/integrations/openai_compat.py) 的 `public_provider()` 会返回 `base_url`、`api_key_hint`、`extra_headers_keys` 等敏感/配置字段。`CaptionService.catalog()` **严禁直接透传 `public_provider()`**，必须仅筛选 `state == "enabled"` 且 `supports_vision == True` 的渠道，并严格白名单投影为：
  ```json
  {"id": "prov_xxx", "name": "OpenAI Vision", "model": "gpt-4o-mini", "is_default": true}
  ```
- **完整返回结构**：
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

---

## 3. 权限矩阵、脱敏规范与预算防漂移护栏

### 3.1 Profile 权限分级与 `ToolAnnotations`

沿用 `PROFILE_LEVELS = {"readonly": 0, "generate": 1, "admin": 2}`：

| MCP 工具名 | 最低注册 Profile | 按 Action 细分权限 | `ToolAnnotations` |
| :--- | :---: | :--- | :--- |
| `train_status` | `readonly` | 全部 `readonly` | `_RO_LOCAL` |
| `train_dataset_read` | `readonly` | `list` / `detail` / `item_thumbs` / `imports` 均 `readonly` | `_RO_LOCAL` |
| `train_dataset_manage` | `generate` | `create` / `update` / `import_files` / `import_dir` / `import_gallery` / `import_zip` / `cancel_import` / `export_zip` / `update_item` / `batch_caption_edit` → `generate`<br>`delete_item` / `delete` → **`admin`** | `_MUTATE_DESTRUCTIVE` |
| `train_caption` | `readonly` | `catalog` / `preview` / `list` / `status` → `readonly`<br>`submit` / `resolve_conflicts` / `cancel` → **`generate`** | `_MUTATE_CLOUD` |
| `train_run_plan` | `readonly` | `recipes` / `preview` / `resume_preview` 均 `readonly` | `_RO_LOCAL` |
| `train_run_start` | `generate` | `submit` / `resume` → `generate` | `_MUTATE_CLOUD_DESTRUCTIVE` |
| `train_run_inspect` | `readonly` | `list` / `detail` / `samples` / `logs` 均 `readonly` | `_RO_LOCAL` |
| `train_run_manage` | `generate` | `stop(mode="save_and_stop")` / `promote` / `extend_retention` → `generate`<br>`stop(mode="force_abort")` / `cleanup_artifacts` / `bind_preset_models` → **`admin`** | `_MUTATE_CLOUD_DESTRUCTIVE` |
| `train_fizgig` | `readonly` | `status` / `preview` → `readonly`<br>`start` / `close` / `setup_get` / `setup_diagnose` → **`admin`**（与 [train_routes.py:948](../../api/app/train_routes.py) 严格对齐） | `_MUTATE_CLOUD_DESTRUCTIVE` |

> **细粒度防越权校验**：混合权限工具（`train_dataset_manage`、`train_caption`、`train_run_manage`、`train_fizgig`）在入口按 action 二次检查 `profile_level < PROFILE_LEVELS[required]`，越权立即返回 `StudioClientError(..., code="MCP_PROFILE_FORBIDDEN", status_code=403)`。

### 3.2 全出口统一脱敏不变量

在 `service.py` 新增公共脱敏函数 `sanitize_train_payload(obj)`，**必须在以下全部 4 个出口强制执行**：
1. 所有 MCP / CLI 摘要返回对象；
2. CLI `--raw` 原始输出；
3. `StudioClientError.detail` 与 MCP `_format_err` 错误载体；
4. `payload_guard.py` 写入本地磁盘的 spill 文件（在落盘之前执行，确保即使本地 `0o600` spill 文件也不含敏感字段）。

**脱敏规则**：递归剔除或掩码以下键名（不区分大小写）：`ticket`、`fizgig_session`、`encrypted_web_session_key`、`encrypted_fizgig_password`、`access_token`、`refresh_token`、`connection_token`、`signed_url`、`api_key`、`api_key_encrypted`、`authorization`、`cookie`、`password`、`secret`。且客户端绝不封装或暴露 `POST /api/gpu/train/fizgig/sessions/{id}/handoff`。

### 3.3 Gate 2 执行层预算确认与防漂移校验（覆盖 `submit` 与 `resume`）

仅靠 Skill 文本约束不足以防止 Agent 跳过预算确认或在热机过期后按旧预估盲目开机。本方案在**客户端 / MCP 执行层**实现零后端改动的确定性摘要校验：

1. **预算摘要生成（`compute_train_plan_digest`）**：
   - **`submit` 预检**（`train_run_plan(action="preview")` / `ccs train preview`）：调用 `POST /api/gpu/train/runs/preview`，按规范化后的关键决策字段计算 `plan_digest = sha256(canonical_json)[:12]`：
     - `kind: "submit"`、`dataset_id`、`dataset.included_count`、`arch`、`recipe_id`、`requested_spec`、`can_hot_reuse`、`requires_suspend_webui`、`estimate.estimated_cu_range`、`estimate.estimated_seconds_per_epoch`、`config`（`network_type / network_dim / network_alpha / learning_rate / max_train_epochs / num_repeats / batch_size / resolution / precision_mode / block_swap / post_completion_retention / max_cu_budget / max_runtime_minutes`）。
   - **`resume` 预检**（`train_run_plan(action="resume_preview", run_id=...)` / `ccs train runs resume <id> --preview`）：客户端拉取 `GET /runs/{run_id}` + `GET /slot` + `GET /recipes?gpu=...`，核验父任务处于可续训态且存在 `latest_verified_state_folder_id`，计算追加 epoch 范围（`remaining_epochs = target_max_epochs - latest_verified_state_epoch`）、是否命中同规格热复用、参考 CU 区间与目标 GPU，生成 `kind: "resume"` 的 `plan_digest`。
   - **明确区分两个时间概念**：预算确认表必须同时、分别呈现：
     - `estimated_seconds_per_epoch` 与 **`epoch_warning_threshold_seconds: 240`**（来自 [train_recipes.py:639](../../api/app/gpu/train_recipes.py)）；
     - **`graceful_upload_window_seconds: 360`**（服务端默认 `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS`，早停/熔断后等待当前 Epoch 结束并存盘上传的总时间窗口）。

2. **执行层拦截与漂移检测**：
   - **MCP `train_run_start`（`submit` / `resume`）**：参数 `confirmed_plan_digest: str` 为**必填**（缺省即返回 `422 PLAN_CONFIRMATION_REQUIRED`，附引导先调 `train_run_plan` 并经用户确认）。
   - **CLI `ccs train run` / `ccs train runs resume`**：必须提供 `--confirm-digest <digest>` 或人工显式确认标志 `--yes`（两者皆未提供时仅输出本次预检结果与 `plan_digest` 并以退出码 `2` 暂停等待确认）。
   - **提交前实时防漂移重检**：当传入 `confirmed_plan_digest` 时，客户端在真正调用 `POST /runs` 或 `POST /runs/{id}/resume` 前，先静默执行一次实时预检并重算 `current_digest`；若 `current_digest != confirmed_plan_digest`（例如保留热机刚过期导致 `can_hot_reuse: true → false`，或数据集张数/GPU 规格/CU 区间/超参变动），**立即中止提交**并返回 `code: "PLAN_DRIFT_RECONFIRM_REQUIRED"` 及 `diff`（变更字段前后对照）与新的 `plan_digest`，强制重新确认！

---

## 4. 逐 Action 的 CLI / MCP → REST 契约映射表

所有写命令（CLI 与 MCP）统一支持显式幂等键（CLI `--idempotency-key`，MCP `idempotency_key`），未传时由 `StudioClient` 自动生成 `ccs-<op>-<uuid4.hex[:16]>`。

### 4.1 后端强制幂等键清单（7 处）

| REST 端点 | 传递位置 | 服务端缺失时行为 |
| :--- | :--- | :--- |
| `POST /api/gpu/train/datasets/{id}/import/zip/init` | Header `Idempotency-Key` | 可选（客户端默认生成以支持重放） |
| `POST /api/gpu/train/datasets/{id}/caption/jobs` | Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_REQUIRED`**（同键不同参 `409`） |
| `POST /api/gpu/train/runs` | Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_KEY_REQUIRED`** |
| `POST /api/gpu/train/runs/{id}/resume` | Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_KEY_REQUIRED`** |
| `POST /api/gpu/train/runs/{id}/checkpoints/{ckpt_id}/promote` | Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_KEY_REQUIRED`** |
| `POST /api/gpu/train/fizgig/sessions` | Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_KEY_REQUIRED`** |
| `PATCH /api/gpu/instances/{id}/retention` | Body `key` 或 Header `Idempotency-Key` | **强制 422 `IDEMPOTENCY_REQUIRED`** |

### 4.2 逐 Action 精确请求映射表

| MCP 工具 / Action | CLI 子命令 | REST 端点 | 真实字段映射、别名、必填与冲突约束 |
| :--- | :--- | :--- | :--- |
| `train_status` | `ccs train status` | `GET /slot`<br>`GET /recipes` | 可选 `gpu`（透传 `?gpu=L4`）；`include_recipes` 默认 `true`。 |
| `train_dataset_read(list)` | `ccs train datasets list` | `GET /datasets` | 无必填参数。 |
| `train_dataset_read(detail)` | `ccs train datasets get <id>` | `GET /datasets/{id}` | 必填 `dataset_id`；查询参数 `page(>=1)`, `page_size(1..200)`, `q`, `tag`, `included(bool)`, `captioned(bool)`, `warning`。 |
| `train_dataset_read(item_thumbs)` | `ccs train datasets item thumb <ds> <item>` | `GET /datasets/{id}/items/{item_id}/thumb` | 必填 `dataset_id`；MCP 支持 `item_ids`（最多 4 张，未传则优先抽样带 `warning` 条目，再补前序条目）。 |
| `train_dataset_read(imports)` | `ccs train datasets imports <ds>` | `GET /datasets/{id}/imports`<br>`GET /datasets/{id}/imports/{import_id}` | 传 `import_id` 查单条（返回 `received_chunks` / `expected_chunk_count`），否则列最近 `limit(1..100)` 条。 |
| `train_dataset_manage(create)` | `ccs train datasets create` | `POST /datasets` | 必填 `name`；`target_arch` 默认 `"anima"`（`anima\|krea2\|moss`），`concept_type` 默认 `"style"`（`character\|style\|concept`），`trigger_word`, `keep_tokens(0..20)`, `default_caption_prompt`, `rgba_bg_color("#FFFFFF")`。 |
| `train_dataset_manage(update)` | `ccs train datasets update <ds>` | `PATCH /datasets/{id}` | 仅透传显式提供的字段（`exclude_unset`）。 |
| `train_dataset_manage(delete)` | `ccs train datasets delete <ds>` | `DELETE /datasets/{id}` | 需 **`admin`**。 |
| `train_dataset_manage(import_files)` | `ccs train datasets import-files <ds> <files...>` | `POST /datasets/{id}/import/files` | Multipart `files` + Form `inherit_prompt(bool)`；单批上限 ≤ 20 张且 ≤ 32 MiB，超限自动分批。 |
| `train_dataset_manage(import_dir)` | `ccs train datasets import-dir <ds> <dir>` | 自动路由至 `import/files` 或 `import/zip/*` | 必填 `dataset_id`, `directory`；可选 `recursive(false)`, `force_zip(false)`, `inherit_prompt(false)`, `resume_import_id`, `idempotency_key`, `wait_seconds`。详见 §5.1。 |
| `train_dataset_manage(import_gallery)` | `ccs train datasets import-gallery <ds> <ids...>` | `POST /datasets/{id}/import/gallery/preview` 或 `POST /datasets/{id}/import/gallery` | `gallery_file_ids` 必填（1..100 条），自动剥离 `native:` 前缀转裸 `file_id`；`preview_only=true` 走 preview 端点（此时忽略 `inherit_prompt`）。 |
| `train_dataset_manage(import_zip)` | `ccs train datasets import-zip <ds> <zip>` | `init` → `PUT chunks/{idx}` → `complete` → `GET imports/{id}` | 必填 `dataset_id`, `zip_path`；可选 `inherit_prompt`, `resume_import_id`, `idempotency_key`, `wait_seconds`。详见 §5.1。 |
| `train_dataset_manage(cancel_import)` | `ccs train datasets imports <ds> --import-id <id> --cancel` | `DELETE /datasets/{id}/imports/{import_id}` | 必填 `dataset_id` 与 **`import_id`**。 |
| `train_dataset_manage(export_zip)` | `ccs train datasets export-zip <ds> -o <path>` | `POST /datasets/{id}/export-zip` | 必填 `dataset_id`, `out_path`；body `{"include_excluded": bool}`；流式写盘。 |
| `train_dataset_manage(update_item)` | `ccs train datasets item update <ds> <item>` | `PATCH /datasets/{id}/items/{item_id}` | 必填 `dataset_id`, `item_id`，`caption` 与 `included` 至少填一个；`expected_version` 省略时自动查询条目当前 `version` 填入，遇 `409` 直接报错不覆盖。 |
| `train_dataset_manage(delete_item)` | `ccs train datasets item delete <ds> <item>` | `DELETE /datasets/{id}/items/{item_id}` | 需 **`admin`**。 |
| `train_dataset_manage(batch_caption_edit)` | `ccs train datasets batch-caption <ds>` | `POST /datasets/{id}/items/batch-caption-edit` | `batch_action` 映射为 body `action`（`prepend_trigger \| remove_tags \| find_replace \| append_prefix \| append_suffix \| set_included`）；各动作必填校验：`remove_tags` 需 `tags`、`find_replace` 需 `find`、`append_prefix/suffix` 需 `text`、`set_included` 需 `included`。 |
| `train_caption(catalog)` | `ccs train caption catalog` | `GET /caption/catalog` | 无参数，只读。 |
| `train_caption(preview)` | `ccs train caption preview <ds>` | `POST /datasets/{id}/caption/preview` | `overwrite_mode` 真实值 `uncaptioned_only \| overwrite_all`（客户端兼容别名 `all → overwrite_all`）；`gpu` 映射为 `compute_spec`（`CPU`→`VARIANT_CPU/NONE`，`T4/L4/...`→`VARIANT_GPU/<GPU>`）；可选 `engine`, `provider`, `account_id`, `lifecycle(save\|retain)`, `retain_idle_minutes(0..15)`, `item_ids`, `resume_from_run_id`, `retry_failed`, `llm_provider_id`。 |
| `train_caption(submit)` | `ccs train caption run <ds>` | `POST /datasets/{id}/caption/jobs` | 继承 `preview` 全部字段 + Header `Idempotency-Key`；`target_mode` 真实值 `create_new \| reuse_instance`（客户端兼容别名 `borrow_native → reuse_instance`）；**约束**：`target_mode="reuse_instance"` 与 `target_instance_id` 必须成对出现（否则客户端前置报 `422`）；支持 `confirm_lifetime_shortening: bool`（借机缩短保留时间遇 `409 CAPTION_LIFETIME_CONFIRMATION_REQUIRED` 时透出提示，不得静默置 `true`）；支持 `prompt_template(style_debias\|character_debias\|objective_full)`, `custom_system_prompt`, `custom_user_prompt`, `save_prompt_to_dataset`, `prepend_trigger`, `wd14_*`, `max_runtime_minutes(10..240)`。 |
| `train_caption(list / status / resolve_conflicts / cancel)` | `ccs train caption list / status / resolve-conflicts / cancel` | `GET /datasets/{id}/caption/runs`<br>`GET /caption/runs/{run_id}`<br>`POST /caption/runs/{run_id}/resolve-conflicts`<br>`POST /caption/jobs/{job_id}/cancel` | `resolve_conflicts` 传 `resolutions: [{item_id, decision: "accept_new"\|"keep_manual", expected_version?}]`（1..500 项）；`cancel` 必填 `job_id`。 |
| `train_run_plan(recipes / preview / resume_preview)` | `ccs train recipes`<br>`ccs train preview`<br>`ccs train runs resume <id> --preview` | `GET /recipes`<br>`POST /runs/preview`<br>（`resume_preview` 组合只读 `GET` 计算） | `gpu` 映射 `requested_spec`；`post_idle_minutes > 0` 自动映射 `post_completion_retention: {"mode": "retain", "idle_minutes": N}`，为 `0` 映射 `{"mode": "save", "idle_minutes": 0}`（若同时显式传 `post_completion_retention` 且冲突则报 `422`）；统一返回 `plan_digest`。 |
| `train_run_start(submit)` | `ccs train run` | `POST /runs` | 需通过 §3.3 `confirmed_plan_digest`（或 CLI `--yes`）校验 + Header `Idempotency-Key`；透传 `preview` 字段 + `name`, `trigger_word`, `allow_hot_reuse(true)`；轮询参数 `wait_until="running"`（默认）。 |
| `train_run_start(resume)` | `ccs train runs resume <id>` | `POST /runs/{id}/resume` | 必填 `run_id` + §3.3 确认校验 + Header `Idempotency-Key`；body 字段：`name`, `account_id`, `requested_spec`（由 `gpu` 映射）, `max_train_epochs(1..200)`, `max_cu_budget`, `post_completion_retention`, `use_speed_lora_preview`, `sample_every_n_epochs(0..200)`, `sample_prompts`, `moss_lownoise_schedule`。 |
| `train_run_inspect(list / detail / samples / logs)` | `ccs train runs list / status / samples / logs` | `GET /runs`<br>`GET /runs/{id}`<br>`GET /runs/{id}/samples/{ckpt_id}/{prompt_idx}/thumb` | `detail` 支持 `wait_until="none\|state_change\|next_checkpoint\|next_sample\|terminal"`；`samples` 支持二维分页拼图（见 §5.2）。 |
| `train_run_manage(stop)` | `ccs train runs stop <id> [--force]` | `POST /runs/{id}/stop` | `mode: "save_and_stop" \| "force_abort"`（`force_abort` 需 **`admin`**）。 |
| `train_run_manage(promote)` | `ccs train runs promote <run> <ckpt>` | `POST /runs/{id}/checkpoints/{ckpt_id}/promote` | Header `Idempotency-Key`；可选 `filename`, `display_name`, `relative_path`, `trigger_words`。 |
| `train_run_manage(cleanup_artifacts)` | `ccs train runs cleanup <id>` | `POST /runs/{id}/cleanup-artifacts` | 需 **`admin`**；`delete_unpromoted_checkpoints(bool=true)`, `delete_state(bool=true)`（CLI `--keep-checkpoints` / `--keep-state` 取反）。 |
| `train_run_manage(bind_preset_models)` | `ccs train presets bind <arch>` | `POST /presets/{arch}/bind-models` | 需 **`admin`**；`mode: "remote_only" \| "import_drive"`（MCP 参数名 `bind_mode` 映射为 body `mode`）, `include_optional(bool=false)`, `roles: list[str]\|null`。 |
| `train_run_manage(extend_retention)` | `ccs train retention <instance_id>` | `PATCH /api/gpu/instances/{id}/retention` | **严格匹配 [RetentionInput](../../api/app/instance_routes.py)（`extra="forbid"`）**：必填 `instance_id`、`retention_mode("save"\|"smart"\|"retain")`；可选 `idle_minutes(int>=0)`、`extend_mode("reset"\|"extend", 默认"reset")`、`extend_hard_deadline(bool, 默认false)`、`expected_version(int>=0)`；幂等键同时写入 body `key` 与 Header `Idempotency-Key`（严禁传多余未知字段）。 |
| `train_fizgig(status / preview / start / close / setup_get / setup_diagnose)` | `ccs train fizgig status / preview / start / close / setup get\|diagnose` | `GET /fizgig/sessions/active` 或 `GET /fizgig/sessions/{id}`<br>`POST /fizgig/sessions/preview`<br>`POST /fizgig/sessions`<br>`POST /fizgig/sessions/{id}/close`<br>`GET /fizgig/setup`<br>`POST /fizgig/setup/diagnose` | `start / close / setup_get / setup_diagnose` 均需 **`admin`**；`mounted_loras` CLI 支持便捷格式 `ckpt:<id>` / `model:<id>` 自动转为 `{"source_kind": "checkpoint"\|"model_library", "id": "<id>"}`；`gpu` 映射 `requested_spec`；`start` 强制 Header `Idempotency-Key`；**绝不调用 `/handoff`**。 |

---

## 5. 核心高阶能力与轮询状态机设计

### 5.1 确定性本地目录打包 ZIP 与防混片分片续传

#### A. 目录扫描与确定性打包（`import_local_directory_to_dataset`）
1. **文件扫描与校验**：
   - 支持单目录路径（`recursive=False` 默认仅扫顶层，开启递归时保留 POSIX 相对路径防止同名覆盖）；
   - 仅收录静态图扩展名（`.png / .jpg / .jpeg / .webp`，不区分大小写）；显式跳过隐藏文件、指向根目录外的符号链接、`.gif` 与非图片文件，全部记录到 `skipped_local_files`；
   - 按同目录同 stem 配对 `.txt`（如 `a/001.png` ↔ `a/001.txt`），统计 `matched_txt_count`；
   - 前置校验：图片总数 `1..500`，单图 `<= 32 MiB`。
2. **传输通道决策**：
   - 当 `matched_txt_count == 0` 且图片数 `<= 20` 且总字节 `<= 32 MiB` 且未传 `force_zip=True` 且未传 `resume_import_id` → 走 `POST /import/files` 直传；
   - 否则 → 自动走**确定性 ZIP 打包 + 分片上传**。
3. **确定性 ZIP 规范（支持跨进程恢复）**：
   - 归档内所有条目按规范化 POSIX 相对路径字典序排列；
   - 每个 `ZipInfo` 强制设置 `date_time = (2020, 1, 1, 0, 0, 0)`、`compress_type = zipfile.ZIP_STORED`、`external_attr = 0o644 << 16`；
   - 保证只要本地目录内图片和 `.txt` 未改动，任意时刻重新打包产生的 ZIP **逐字节与全片 SHA-256 100% 相同**，从而支持跨进程传 `resume_import_id` 续传！
   - 临时 ZIP 写入系统临时目录（权限 `0o600`），`try ... finally` 必删，绝不残留垃圾大文件。

#### B. 分片校验与三类故障恢复（`train_upload_dataset_zip`）
严格按 [train_repository.py:1449-1508](../../api/app/gpu/train_repository.py) 真实字段工作：

1. **会话初始化 / 恢复**：
   - 若传 `resume_import_id`：调用 `GET /datasets/{id}/imports/{import_id}`：
     - 若状态已在 `{"queued", "processing", "completed"}`（即上次 `complete` 响应丢失场景）：**直接跳过上传与 `complete`**，按 `wait` 参数进入轮询或直接返回终态！
     - 若状态为 `uploading_chunks`：校验 `record["total_bytes"] == local_file_size`（不相等直接报错 `ZIP_RESUME_SIZE_MISMATCH`）；读取 `chunk_size_bytes`、`expected_chunk_count` 与 `received_chunks`（dict：`{str(idx): {"offset", "size", "sha256", ...}}`）。
   - 否则：调用 `POST /datasets/{id}/import/zip/init`（携带 `Idempotency-Key`，若用同键重放服务端直接返回既有会话）。
2. **逐片内容核验 + 防混片护栏**：
   - 遍历 `chunk_idx in range(expected_chunk_count)`，顺序读取本地分片计算 `local_offset`、`local_size`、`local_sha256`：
     - 若 `str(chunk_idx)` 已存在于 `received_chunks`：
       - **必须全部满足**：`meta["offset"] == local_offset` **AND** `meta["size"] == local_size` **AND** `meta["sha256"].lower() == local_sha256`；
       - 全部一致 → 安全跳过，不重传；
       - **任意一项不一致（同大小不同内容 / 目录已改动）** → 立即中止并抛出 `StudioClientError(code="ZIP_RESUME_CHUNK_MISMATCH", status_code=409)`，明确提示不要复用旧 `import_id`，请重新发起导入！
     - 若未上传 → 调用 `PUT /datasets/{id}/import/zip/{import_id}/chunks/{chunk_idx}`（带 `X-Chunk-Offset` / `X-Chunk-Size` / `X-Chunk-Sha256`），对网络超时与 `429/5xx` 做最多 3 次指数退避重试。
3. **提交解包与 `complete` 响应丢失恢复**：
   - 全部分片确认后调用 `POST /datasets/{id}/import/zip/{import_id}/complete`；
   - 若 `complete` 请求发生网络超时：先查一次 `GET /datasets/{id}/imports/{import_id}`；若仍为 `uploading_chunks` 则重放 `complete`（最多 2 次），若已进入 `queued/processing/completed` 则无缝衔接到解包轮询，绝不误报失败。

---

### 5.2 多 Checkpoint × Prompt 二维分页对比拼图（Contact Sheet）

鉴于 [scheduler_train.py:881-940](../../api/app/gpu/scheduler_train.py) 中 Checkpoint 可先进入 `state="ready"` 而样图缩略图稍后异步追加，以及长训练可能产生 8–12 个 Checkpoint 导致单行过宽，定义如下精确规范（`build_sample_contact_sheets`）：

1. **可用样图矩阵收集**：
   - 仅收集 `ckpt.samples` 中带有有效 `thumb_relpath` 的条目；同时在返回 JSON 的 `pending_sample_checkpoints` 中列出「已 `ready` 但样图尚未同步完成」的 Checkpoint ID，避免 Agent 误判为无样图。
2. **布局模式（`layout: Literal["auto", "grid", "individual"] = "auto"`）**：
   - `individual`：按 `(checkpoint_order, prompt_idx)` 顺序分页，每页最多 4 张独立图（受 `MAX_INLINE_IMAGES = 4` 约束）；
   - `grid`：强制二维网格拼接；
   - `auto`（默认）：选中的有效样图总数 `<= 4` 时走 `individual`；`> 4` 时自动切换 `grid`。
3. **二维分块分页规则（防超宽与防超限）**：
   - 每张网格图最多 **`max_cols = 4` 列（Checkpoint 按 `epoch/step` 升序）× `max_rows = 3` 行（Prompt 按 `prompt_index` 升序）**，即单张网格图至多 12 个对照格；
   - 若 Checkpoint 超过 4 列或 Prompt 超过 3 行，按 **先沿列块（Epoch 演进段）切分、再沿行块（Prompt 组）切分** 的确定性顺序生成网格页列表 `tiles = [(col_slice, row_slice), ...]`；
   - 每次调用最多返回 `max_images = 4` 张网格图（单次最多同时展示 `4 × 12 = 48` 格样图），超出部分通过 **`page: int = 1`** 续页（每页最多 4 张），并在 JSON 返回 `page / total_pages / has_more / next_page` 及每张图精确的 `grid_map`（`tile_index -> checkpoints[] × prompt_indices[]`）。
4. **渲染、缺失占位与单图字节预算**：
   - 单元格默认 `cell_size = 320px`，间距 `8px`，深灰底板 `#18181B`，顶栏标 `Ep {epoch} · {step}st`（附加 `[PROMOTED]` / `[LATEST]`），行头标 `P{idx}: {prompt[:42]}`；缺失样图的格子绘制暗灰 `N/A` 占位，不报错；
   - 字体优先系统无衬线字体，缺失自动回退 `ImageFont.load_default()`；
   - **单图字节上限（`max_image_bytes = 300_000`，300 KB）**：编码 WebP（初值 `quality=85`），若超上限则按 `quality=75 → 65` 降质；仍超限则等比缩放 `cell_size` 至 `256 → 200` 重渲染，确保 MCP 载荷绝不爆窗；
   - 若传入 `out_dir`，同时将本次生成的网格图（及可选原样缩略图）落盘并返回 `saved_files`。

---

### 5.3 提交超时、轮询超时与终态失败的严格契约

彻底区分「**提交结果未知**」「**已拿到任务 ID 的轮询超时**」「**任务失败终态**」三种状态：

| 场景 | JSON 返回关键字段 | MCP `isError` | CLI 退出码 | 后续引导（`resume_hint`） |
| :--- | :--- | :---: | :---: | :--- |
| **成功完成 / 满足 `wait_until`** | `ok: true, timed_out: false, still_running: <bool>, <id>, idempotency_key` | `false` | `0` | 视当前状态提示下一步（如挑丹/入库） |
| **提交请求本身网络超时**（无任务 ID，结果未知） | `ok: false, code: "SUBMISSION_TIMEOUT", submission_uncertain: true, retryable: true, idempotency_key: "<used_key>"` | `true` | `124` | 引导先查 `train_status`，或**携带同一 `idempotency_key` 与完全相同参数安全重放**（绝不换新键重提） |
| **已获任务 ID 后轮询超时** | `ok: true, timed_out: true, still_running: true, effective_wait_seconds, <id>, idempotency_key, state, stage` | `false` | `124` | 引导调用 `train_run_inspect` / `train_caption(status)` / `train_fizgig(status)` 按 ID 续等，**明确禁止重提交** |
| **任务进入失败终态**（`failed` / `cancelled` / `expired`） | `ok: false, terminal_failure: true, state, error_code, error_message, <id>, resumable, latest_verified_state_epoch` | `true` | `1` | 若 `resumable: true`，提示可用 `train_run_plan(resume_preview)` 续训；否则提示查 `logs` |

#### `train_wait_run` 的 5 种 `wait_until` 模式
1. `"none"`：不等待立即返回；
2. `"running"`（**`train_run_start` 默认**）：离开 `queued` 进入 `running` 的实际训练阶段（或提前进入终态）；
3. `"state_change"`：`state`、`stage`、就绪 Checkpoint 数或就绪样图数任一变化（或进入终态）；
4. `"next_checkpoint"`：就绪 Checkpoint（`state in {"ready", "promoted"}`）数量相比等待开始时增加 ≥ 1（或进入终态）；
5. `"next_sample"`：**带有有效 `thumb_relpath` 的样图总数**相比等待开始时增加 ≥ 1（或进入终态）——专门应对 [scheduler_train.py:881-940](../../api/app/gpu/scheduler_train.py) 中权重先到、样图后到的异步窗口。
6. `"terminal"`：进入 `TERMINAL_TRAIN_RUN_STATES = {"completed", "stopped_early", "interrupted_resumable", "failed", "cancelled"}`。

---

### 5.4 摘要器（`service.py`）与 `payload_guard.py` 适配

1. **`summarize_train_slot(slot)`**：精简 `active_instance / active_run / active_session / live_cu_spent / hot_reusable_*`。
2. **`summarize_dataset_detail(detail)`**：保留元信息、统计指标（`total/included/captioned/uncaptioned/warning_counts/top_tags[:20]`）与分页后的紧凑条目视图（`id, filename, w, h, version, included, has_alpha, warnings, caption`）。
3. **`summarize_train_preview(preview, *, plan_digest)`**：置顶 `plan_digest`、`dataset`、`arch`、`recipe_id`、`requested_spec`、`can_hot_reuse`、`requires_suspend_webui`、`runtime_summary`、`cu_and_timing`（显式分开标明 `epoch_warning_threshold_seconds: 240` 与 `graceful_upload_window_seconds: 360`）、精简 `base_models` 与 `warnings / blockers`。
4. **`summarize_train_run(detail, *, tail_lines=25, loss_points=12)`**：
   - 将最多 1000 点 `loss_history` 降采样为 `loss_summary`（`total_points / first / latest / min / ema_recent / trend / sampled_curve[:12]`）；
   - 剥离最多 500 项的 `manifest.items`，仅保留 `manifest_summary: {included_count, sha256}`；
   - `checkpoints` 精简为 `{id, epoch, step, state, filename, size_bytes, promoted_model_id, sample_prompt_indices, sample_ready_count}`；
   - `tail_log` 裁剪为最近 `tail_lines` 行（完整 200 行按需走 `action="logs"`）。
5. **`summarize_caption_run(run)`** & **`summarize_fizgig_session(session, *, studio_base_url)`**：
   - Fizgig 摘要注入 **`studio_entry_url = f"{studio_base_url.rstrip('/')}/#/train/fizgig"`**，并附 `browser_open_note: "请通过 Studio 网页端炼丹 → 原生 Fizgig 入口打开以完成安全会话交接，切勿无会话直接打开 public_url"`；同时全程经过 `sanitize_train_payload`。
6. **`payload_guard.py` 扩充**：
   - 在写 spill 文件前强制调用 `sanitize_train_payload`；
   - `_PRIORITY_KEYS` 追加：`run_id`, `dataset_id`, `caption_run_id`, `import_id`, `session_id`, `checkpoint_id`, `idempotency_key`, `plan_digest`, `submission_uncertain`, `terminal_failure`, `arch`, `recipe_id`, `current_epoch`, `max_train_epochs`, `current_step`, `total_steps`, `progress_pct`, `resumable`, `can_hot_reuse`, `live_cu_spent`, `loss_summary`, `cu_and_timing`, `slot`, `studio_entry_url`, `public_url`, `page`, `total_pages`, `next_page`；
   - `_PRIMARY_PAGINATED_LIST_KEYS` 追加：`datasets`, `runs`, `checkpoints`, `imports`, `conflicts`, `recipes`；
   - `_TRIMMABLE_LIST_KEYS` 追加：`tail_log`, `samples`, `base_models`, `mounted_loras`, `synced_outputs`。

---

## 6. MCP Server 与 CLI 概要接口清单

### 6.1 MCP 新增资源与 Prompt

- **Tools（9 个，`--toolsets train`）**：`train_status`、`train_dataset_read`、`train_dataset_manage`、`train_caption`、`train_run_plan`、`train_run_start`、`train_run_inspect`、`train_run_manage`、`train_fizgig`（具体 action 与映射见 §3.1 与 §4.2）。
- **Resources（2 个）**：`studio://train/status`、`studio://train/recipes`。
- **Prompts（2 个）**：
  - `studio_lora_dataset_prep`：目录自动打包分片导入 → 画质/告警抽检 → 去偏模板打标 → 冲突解决与触发词前置；
  - `studio_lora_train_and_eval`：槽位预检 → `train_run_plan` 展示预算确认表（含 240s 预警与 360s 存盘窗口）并获 `plan_digest` → 获人工确认后带 `confirmed_plan_digest` 启动 → 分层观测 → 二维拼图挑丹 → 零下载入库 → 联动 `native_create_run` 盲测 → 清理与止损。
- **Schema 兼容性**：全部新工具自动经过 `_flatten_mcp_tool_schemas` 扁平化校验（无 `$ref` / `anyOf` 残留）。

### 6.2 CLI（`ccs train ...`）命令树

```bash
# 1. 全局状态、配方与底模绑定
ccs train status [--gpu L4]
ccs train recipes [--gpu T4|L4|A100|H100]
ccs train presets bind <anima|krea2|moss> [--mode remote_only|import_drive] [--include-optional] [--role dit ...]

# 2. 数据集生命周期
ccs train datasets list
ccs train datasets create --name "..." --arch anima|krea2|moss --concept character|style|concept [--trigger "..."] [--keep-tokens 1] [--rgba-bg "#FFFFFF"]
ccs train datasets get <dataset_id> [--page 1] [--page-size 48] [--q "..."] [--tag "..."] [--included true|false] [--captioned true|false] [--warning ...]
ccs train datasets update <dataset_id> [--name ...] [--trigger ...] [--keep-tokens ...] [--rgba-bg ...]
ccs train datasets delete <dataset_id>
ccs train datasets import-files <dataset_id> <file1> [file2 ...] [--inherit-prompt]
ccs train datasets import-dir <dataset_id> <dir_path> [--recursive] [--force-zip] [--inherit-prompt] [--resume-import-id <id>] [--idempotency-key <key>] [--no-wait] [--timeout 300]
ccs train datasets import-gallery <dataset_id> <native:id1> [native:id2 ...] [--preview] [--inherit-prompt]
ccs train datasets import-zip <dataset_id> <archive.zip> [--inherit-prompt] [--resume-import-id <id>] [--idempotency-key <key>] [--no-wait] [--timeout 300]
ccs train datasets imports <dataset_id> [--import-id <id>] [--cancel]
ccs train datasets export-zip <dataset_id> -o ./dataset-backup.zip [--include-excluded]
ccs train datasets item update <dataset_id> <item_id> [--caption "..."] [--included true|false] [--version N]
ccs train datasets item delete <dataset_id> <item_id>
ccs train datasets item thumb <dataset_id> <item_id> -o ./thumb.webp
ccs train datasets batch-caption <dataset_id> --action prepend_trigger|remove_tags|find_replace|append_prefix|append_suffix|set_included [--trigger ...] [--tag ...] [--find ...] [--replace ...] [--text ...] [--included true|false] [--item-id ...]

# 3. 批量打标
ccs train caption catalog
ccs train caption preview <dataset_id> --engine <engine> [--gpu CPU|T4|L4] [--overwrite uncaptioned_only|overwrite_all] [--llm-provider-id <id>]
ccs train caption run <dataset_id> --engine <engine> [--template style_debias|character_debias|objective_full] [--overwrite uncaptioned_only|overwrite_all] [--target-mode create_new|reuse_instance] [--target-instance <id>] [--confirm-lifetime-shortening] [--prepend-trigger] [--idempotency-key <key>] [--wait] [--timeout 300]
ccs train caption list <dataset_id> [--limit 20]
ccs train caption status <caption_run_id> [--wait] [--timeout 300]
ccs train caption resolve-conflicts <caption_run_id> --decision accept_new|keep_manual [--item-id <id> ...]
ccs train caption cancel <job_id>

# 4. 轻炼丹（Headless）与实例续期
ccs train preview --dataset <id> [--recipe anima-character] [--arch anima] [--gpu L4] [--set k=v ...] [--sample-prompt "..." ...] [--keep-minutes 0]
ccs train run --dataset <id> [--recipe anima-character] [--arch anima] [--gpu L4] [--name "..."] [--trigger "..."] [--set k=v ...] [--sample-prompt "..." ...] [--keep-minutes 15] [--confirm-digest <digest> | --yes] [--idempotency-key <key>] [--wait-until none|running|state_change|next_checkpoint|next_sample|terminal] [--timeout 300]
ccs train runs list [--dataset <id>] [--limit 20]
ccs train runs status <run_id> [--wait-until none|state_change|next_checkpoint|next_sample|terminal] [--timeout 300] [--raw]
ccs train runs logs <run_id> [--tail 100]
ccs train runs samples <run_id> [--ckpt <ckpt_id> ...] [--prompt-idx 0 ...] [--layout auto|grid|individual] [--page 1] --out ./tmp-samples/
ccs train runs stop <run_id> [--force]
ccs train runs resume <run_id> --max-epochs 24 [--gpu L4] [--keep-minutes 15] [--preview | --confirm-digest <digest> | --yes] [--idempotency-key <key>] [--wait-until none|running|state_change|next_checkpoint|next_sample|terminal] [--timeout 300]
ccs train runs promote <run_id> <ckpt_id> [--filename "..."] [--display-name "..."] [--trigger "..."] [--idempotency-key <key>]
ccs train runs cleanup <run_id> [--keep-checkpoints] [--keep-state]
ccs train retention <instance_id> --mode save|smart|retain [--idle-minutes 30] [--extend-mode reset|extend] [--extend-hard-deadline] [--expected-version N] [--idempotency-key <key>]

# 5. 原生 Fizgig
ccs train fizgig setup get|diagnose
ccs train fizgig preview --arch anima [--arch krea2] [--gpu L4] [--dataset <id> ...] [--lora ckpt:<id>|model:<id> ...]
ccs train fizgig start --arch anima [--gpu L4] [--dataset <id> ...] [--lora ckpt:<id>|model:<id> ...] [--idempotency-key <key>] [--wait] [--timeout 300]
ccs train fizgig status [session_id] [--wait]
ccs train fizgig close <session_id> [--force]
```

---

## 7. 配套 Skill 设计（`.agents/skills/studio-lora-train/SKILL.md`）

新增第三份通用 Skill（兼顾 CLI 与 MCP），固化 **三道防烧卡门禁**：

1. **Gate 1 — 数据质检与打标确认**：导入后检查 `warnings` 与缺标数 → 抽看最多 4 张缩略图确认无水印/脏图 → 选去偏模板与引擎（需要 GPU 打标须先汇报 `caption preview` 并获用户确认）。
2. **Gate 2 — 预算确认表 + `plan_digest` 绑定（强制执行层校验）**：必须先跑 `train_run_plan(preview / resume_preview)`，向用户展示**数据集启用张数、配方/架构、GPU 规格、量化/`block_swap`、单 Epoch 预计耗时（对照 240s 预警阈值与 360s 默认优雅存盘窗口）、预计 CU 区间、热复用状态与 `plan_digest`**；获用户明确同意后才可携带该 `confirmed_plan_digest` 调用 `train_run_start`；若触发 `PLAN_DRIFT_RECONFIRM_REQUIRED`，必须把漂移差异汇报用户重新拍板。
3. **Gate 3 — 视觉挑丹、生图盲测与收尾止损**：使用 `train_run_inspect(action="samples", layout="grid")` 看二维对比拼图 + `loss_summary` 选出最佳 Checkpoint → `promote` 零下载入库 → 可选联动 `studio-generate`（`native_create_run`）跑盲测图验证 → 提醒清理未入库产物与检查 `retained_idle` 实例防止空烧 CU。

---

## 8. 分批次实施计划与验收标准（Batch 1 → Batch 4）

### Batch 1：服务端只读目录 + `StudioClient` 基础 REST / 幂等 / 分层轮询 + 脱敏/摘要/`plan_digest`/`payload_guard`

- **改动文件**：
  - [api/app/gpu/caption_service.py](../../api/app/gpu/caption_service.py)：新增 `CaptionService.catalog()`，严格白名单投影启用且支持视觉的 LLM 渠道（`id / name / model / is_default`），绝不直接返回 `openai_compat.public_provider()`。
  - [api/app/train_routes.py](../../api/app/train_routes.py)：新增 `GET /api/gpu/train/caption/catalog`。
  - [packages/studio-client/src/colab_studio_client/client.py](../../packages/studio-client/src/colab_studio_client/client.py)：补全炼丹基础 HTTP 方法、7 处写接口自动/显式 `Idempotency-Key`、提交超时 vs 轮询超时 vs 失败终态区分、流式 `export_zip`、`PATCH /instances/{id}/retention`（严格 `RetentionInput` 映射）、以及 `train_wait_run`（5 种 `wait_until` 含 `next_sample`）、`train_wait_caption_run`、`train_wait_fizgig_session`。
  - [packages/studio-client/src/colab_studio_client/service.py](../../packages/studio-client/src/colab_studio_client/service.py)：新增 `sanitize_train_payload`、5 个炼丹摘要器（含 `loss_history` 降采样、Fizgig `studio_entry_url` 提示、240s/360s 明确分列）及 `compute_train_plan_digest` / `verify_train_plan_digest`（覆盖 `submit` 与 `resume`）。
  - [packages/studio-client/src/colab_studio_client/payload_guard.py](../../packages/studio-client/src/colab_studio_client/payload_guard.py)：扩充炼丹优先键与可裁剪列表键，spill 落盘前强制脱敏。
- **新增测试**：
  - `tests/test_train_caption_catalog.py`（验证白名单投影不含 `base_url`/`api_key_hint`/`extra_headers_keys`、`LORA_TRAINING_ENABLED=0` 返回 403、`STUDIO_API_TOKEN` 鉴权）。
  - `tests/test_studio_client_train_core.py`（通过真实 FastAPI `TestClient` + mock 覆盖 REST 请求体校验、`RetentionInput` 无多余字段、`overwrite_all`/`reuse_instance`/`confirm_lifetime_shortening` 映射、提交超时 `SUBMISSION_TIMEOUT` vs 轮询超时 vs 终态失败、`plan_digest` 漂移拦截、`loss_history` 降采样、`payload_guard` 裁剪与 spill 脱敏、`next_checkpoint` vs `next_sample` 等待差异）。
- **验收标准（DoD）**：`uv run pytest tests/test_train_caption_catalog.py tests/test_studio_client_train_core.py` 全绿，既有离线测试零回归。

---

### Batch 2：确定性目录打包 ZIP 分片续传 + 二维分页对比拼图（Contact Sheet）

- **改动文件**：
  - [packages/studio-client/src/colab_studio_client/client.py](../../packages/studio-client/src/colab_studio_client/client.py)：实现 `train_upload_dataset_zip`（按 `received_chunks` / `expected_chunk_count` 读取、逐片比对 `offset + size + sha256` 防混片、单片重试、`complete` 丢失幂等恢复、解包轮询）。
  - [packages/studio-client/src/colab_studio_client/service.py](../../packages/studio-client/src/colab_studio_client/service.py)：
    - 实现 `import_local_directory_to_dataset`（静态图过滤、同名 `.txt` 配对、直传 vs 确定性 `ZIP_STORED` 路由、`0o600` 临时文件 `finally` 必删、支持 `resume_import_id` 跨进程恢复）；
    - 实现 `build_sample_contact_sheets`（`auto / grid / individual`、二维分页 `max_cols=4 × max_rows=3` + `page` 续页、`N/A` 缺图占位、单图 300 KB 字节上限自适应降质/缩格、可选本地落盘）。
- **新增测试**：
  - `tests/test_studio_client_train_media.py`：
    - 端到端对接 FastAPI `TestClient` + 真实 `DatasetService` 分片路由：验证本地目录含图片 + 同名 `.txt` + 跳过 `.gif`/隐藏文件 → 确定性 ZIP 打包 → 分片上传 → 解包落库与 `.txt` 正确配对，且无临时文件残留；
    - 故障注入三大续传场景：① 同大小不同内容触发 `ZIP_RESUME_CHUNK_MISMATCH` 拒绝混片；② 中途断网后重跑同目录带 `resume_import_id` 跳过已传分片；③ `complete` 响应丢失时自动查询/重放恢复；
    - 拼图测试：构造 6 Checkpoint × 4 Prompt = 24 张 WebP 样图（含缺失格与超大图），验证二维分页（`page=1/2`）、列宽不越界、单张字节 ≤ 上限、缺图 `N/A` 占位、`pending_sample_checkpoints` 与 `grid_map` 准确无误。
- **验收标准（DoD）**：`uv run pytest tests/test_studio_client_train_media.py` 全绿。

---

### Batch 3：`ccs train` CLI 与 `ccs-mcp --toolsets train` 全量接入 + 离线测试矩阵

- **改动文件**：
  - [packages/studio-client/src/colab_studio_client/cli.py](../../packages/studio-client/src/colab_studio_client/cli.py)：实现 `_cmd_train` 与 §6.2 完整子命令树、stderr 进度 logger、退出码 `0 / 1 / 2(需确认) / 124(超时)`、`--raw` 脱敏。
  - [packages/studio-client/src/colab_studio_client/mcp_server.py](../../packages/studio-client/src/colab_studio_client/mcp_server.py)：
    - `ALL_TOOLSETS = ("generate", "native", "onboarding", "train")`；
    - 注册 9 个聚合工具、2 个 Resources、2 个 Prompts；
    - 扩展 `_make_progress_callback` 支持炼丹进度字段；
    - 执行 action 级 Profile 校验（含 `setup_get` 收紧为 `admin`）、`confirmed_plan_digest` 校验、脱敏出口与 `handoff` 零暴露。
  - [tests/test_mcp_server.py](../../tests/test_mcp_server.py)：同步更新 `parse_toolsets("all")` 与 33 → 42 工具集合断言，并按 `readonly / generate / admin` 三档分别校验注册集合。
- **新增测试**：
  - `tests/test_studio_client_train_cli.py`（覆盖 `ccs train` 全子命令解析、JSON stdout / stderr 隔离、`--confirm-digest`/`--yes`、退出码 `0/1/2/124`、`--idempotency-key`、`--raw` 脱敏）。
  - `tests/test_mcp_server_train.py`（覆盖 `--toolsets generate` 默认不含 `train`、`--toolsets train` 精确注册 9 工具、3 档 Profile 权限矩阵与 `setup_get`/`delete`/`force_abort`/`cleanup` 越权 `403`、Schema 扁平化无 `$ref`/`anyOf`、`samples` 返回多模态 `ImageContent` + 续页、`confirmed_plan_digest` 缺失与漂移拦截、零 `ticket` 泄漏）。
- **验收标准（DoD）**：`tests/test_mcp_server.py`、`tests/test_studio_client_cli.py`、`tests/test_studio_client_train_cli.py`、`tests/test_mcp_server_train.py` 全部通过；`uv run ruff check` 零告警。

---

### Batch 4：配套 Skill、用户文档与独立包构建验收

- **新增 / 更新文件**：
  - 新增 `.agents/skills/studio-lora-train/SKILL.md`（§7 完整 SOP + CLI/MCP 双速查 + 三道防烧卡门禁 + 联动 `studio-generate` 盲测）。
  - 更新 [docs/AGENT_CLI.md](../AGENT_CLI.md)、[docs/AGENT_MCP.md](../AGENT_MCP.md)、[docs/LORA_TRAINING.md](../LORA_TRAINING.md)、[packages/studio-client/README.md](../../packages/studio-client/README.md) 与 [packages/studio-client/pyproject.toml](../../packages/studio-client/pyproject.toml)。
- **验收标准（DoD）**：
  - 全量离线 `uv run pytest` 通过；
  - `uv run ruff check api packages/studio-client tests` 零告警；
  - `uv build --package colab-studio-client` 成功产出独立纯客户端 wheel 且零后端依赖泄漏。

---

## 9. 风险与应对清单

| 风险 | 影响 | 缓解措施 |
| :--- | :--- | :--- |
| **Agent 跳过确认或热机过期后盲目开机** | 高 CU 异常消耗 | `plan_digest` 执行层防漂移校验（覆盖 `submit` & `resume`）+ `ToolAnnotations` + 服务端 CU 两道熔断 |
| **提交超时误当成运行中或盲目重提** | 撞 `409` 或重复建单 | 区分 `SUBMISSION_TIMEOUT`（回传原 `idempotency_key` 安全重放）与轮询超时 `still_running: true` |
| **目录改动或错误 `import_id` 导致分片混拼** | 损坏数据集归档 | 按 `received_chunks` 逐片核验 `offset + size + sha256`，不匹配直接 `ZIP_RESUME_CHUNK_MISMATCH` 拦截 |
| **浏览器冷直连 `public_url` 遇到 401** | 人类打不开原生 Fizgig | 响应主推 `studio_entry_url`（`#/train/fizgig`）经 Studio 完成安全会话交接，绝不暴露 `handoff` `ticket` |
| **多图/长日志撑爆 MCP 上下文或溢出敏感字段** | 截断失真或凭据泄漏 | `summarize_train_run` 降采样 + 二维分页 Contact Sheet（单图 ≤ 300 KB）+ 全出口 `sanitize_train_payload` |
