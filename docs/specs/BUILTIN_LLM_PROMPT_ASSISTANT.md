# 内置 LLM 大模型 API 接入（创作提示词助手与视觉反推）技术设计方案

> **基线版本**：本文档基于提交 `c6f2ca7` 编写（**v2 审计修订稿**），已吸纳全部 6 项 P1 与 4 项 P2 静态审计意见。方案遵循项目既有的自托管安全边界（`ENCRYPTION_KEY` 加密落库、DNS+IP Pinning SSRF 防护、凭据目标绑定、零 GPU 越界、原图用完即物理销毁）与 [创作页图片反推方案](IMAGE_PROMPT_REVERSE.md) 的架构约定。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

Colab GPU Studio 当前已具备完整的提示词词库（Danbooru / PoseWear / 提示词库 / Wildcards / 双语胶囊）、工作流方言识别（[prompt-dialect.ts](../../web/src/lib/prompt-dialect.ts)）、结构化 JSON 编辑器（[JsonPromptEditor.tsx](../../web/src/components/JsonPromptEditor.tsx)）与自部署 Colab / HF Space 图片反推链路。但在日常创作中仍存在三类高频痛点：

1. **跨工具复制上下文割裂**：在外部聊天网页写提示词时，模型不知道当前工作流的底模、CLIP / Text Encoder 类型、已启用的 LoRA 触发词、固定提示词、有效正负向槽位或结构化 JSON Schema，反复复制与手工改格式成本高。
2. **酒馆级提示词编排缺失**：单一的 System Prompt 难以发挥不同大模型的全部潜力，进阶用户需要类似 SillyTavern 的有序消息块（`system / user / assistant`）、few-shot 示例、末尾预填（Prefill）、宏替换、采样参数与标签/正则提取能力。
3. **视觉分析门槛高且意图单一**：当前 VLM 反推需申请 ≥15GB 显存的 Colab GPU（等待开机且消耗 CU）；此外用户往往不需要完整反推，而只是想“上传一张参考图或刚跑崩的图，让模型模仿构图、提取人物特征或直接帮我改词”。

本方案在 **Web 端创作台** 内置 OpenAI 兼容协议的 LLM/VLM API 接入，围绕「**工作流感知 + 酒馆式编排 + 自由附图 + 流式防丢持久化**」提供开箱即用且高度可定制的提示词辅助与视觉反推体验。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **功能范围** | 1. **创作页提示词助手**（纯文本扩写 / 局部改写 / 方言转换 / 结构化 JSON 填充 / 自由附图看图写词）；<br>2. **视觉图片反推**（作为 `llm_api` Provider 接入现有 [reverse_routes.py](../../api/app/reverse_routes.py) 反推体系）。 |
| **产品边界与鉴权口径** | **产品集成边界仅限 Web 端创作台**（创作页、结果/作品快捷入口、反推弹窗、任务页、设置页），**不**接入 `creation_api` / `native_api` 外部中转转发，**不**内置可自动申请 GPU / 提交付费任务 / 修改工作流的自主 Agent。<br>接口鉴权沿用仓库既有 `current_user`（渠道配置与默认设置写操作额外要求 `admin`；逐路由权限见 §8）。 |
| **模型协议** | 首批仅支持 **OpenAI 兼容协议**（`POST /chat/completions`、`GET /models`），覆盖 OpenAI、DeepSeek、OpenRouter、Gemini OpenAI 端点、中转站及本地 Ollama/vLLM；支持按用户维护多配置档并区分默认文本 / 默认视觉渠道。 |
| **工作流上下文** | 后端统一计算单一权威的 **`effective_slots`** 并提炼紧凑 **`{{workflow_context}}`**（底模/编码器/LoRA 与触发词/有效正负向或 JSON Schema 槽位/参考图槽位/画幅与 CFG/内置底模特征库/工作流自定义备注），同时提供默认不启用的 `{{workflow_raw_json}}` 宏供按需引用。 |
| **提示词编辑能力** | 提供**两层渐进式体验**：日常使用层极简选预设生成；调教层提供类 SillyTavern 的完整消息块编排器（`system / user / assistant` 自由增删/排序/开关、few-shot、末尾预填及回拼、宏芯片、独立采样参数、Dry-Run 预览、JSON 导入/导出）+ **内置只读多套默认预设**（可一键复制魔改）。 |
| **多模态附图与压缩** | 创作页助手支持在任意工作流（含纯文生图）自由附带多张图片：**临时上传/拖拽/粘贴**、**从作品库或刚生成结果选图**、**可选勾选工作流参考图**；仅发给视觉 LLM，绝不污染工作流参考槽位。<br>后端统一去 EXIF 与可控缩放压缩（创作页附图支持 `1024 / 1536(默认) / 2048 / 原图`；视觉反推复用 `reverse_stage.py` 现有 `1344px` 暂存上限，配置超过 `1344px` 时按 `1344px` 执行并在 UI 明示）。 |
| **交互与回填模式** | **单轮为主 + 快捷追问改词**（支持直接基于用户在预览框手工编辑后的底稿发起新一轮追问）；支持 **正向 + 负向双字段** 以及 **结构化 JSON** 预览微调与按字段勾选「替换 / 追加 / 合并」回填。 |
| **实时交付与防丢持久化** | **创作页提示词助手**采用「先建库 + 后台执行器 + **可重放游标 SSE 流**」，写入独立 `llm_generations` 表，浏览器断连后端仍跑完落库、进程重启按启动收敛规则保留已刷盘部分产出、主动取消保留半截产出，在**助手抽屉内历史**与**任务页独立「提示词」Tab**双入口可查。<br>**视觉图片反推（`llm_api`）**复用现有 [ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx) 与 [JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 的**任务轮询生命周期**，写入 `GpuJobRow`（`job_kind="image_reverse"`, `provider="llm_api"`，零 CU），完成或取消时持久记录结果、`thinking` 与 `usage`。 |

---

## 2. 总体架构与核心不变量

### 2.1 系统协作与数据流

```mermaid
flowchart TB
    subgraph FE["前端 (web/src)"]
        SetUI["SettingsPage (通知与外部服务)<br/>LlmApiSettings 多渠道管理 + 默认指派 + 压缩配置"]
        CreateUI["CreatePage 提示词区 + CreateResults / GalleryViewer<br/>「AI 助手」按钮 / 「发给提示词助手」快捷入口"]
        Drawer["LlmPromptAssistantDrawer<br/>预设选择 + 发送目标明示 + 自由附图 + 游标SSE预览 + 双字段回填 + 快捷追问 + 历史Tab"]
        PresetEd["LlmPresetEditorModal (酒馆式编排器)<br/>system/user/assistant 块 + 宏芯片 + 采样 + 提取规则 + Dry-Run"]
        RevModal["ImageReverseModal<br/>新增「LLM 视觉 API（免 GPU）」来源 + 反推预设 (沿用任务轮询)"]
        JobsUI["JobsPage<br/>全部 / 创作 / 反推 / 提示词 筛选 + Token 明细 + 批量清理"]
    end

    subgraph CP["控制面后端 (api/app)"]
        LlmRoutes["llm_routes.py<br/>渠道CRUD / 拉取模型 / 测试模型 / 预设CRUD / Dry-Run / 附图暂存 / 幂等生成与游标SSE"]
        CtxBuilder["llm_workflow_context.py<br/>单一权威 effective_slots + {{workflow_context}} + 底模特征库 + 工作流备注"]
        PresetEng["llm_presets.py<br/>内置模板 + 宏渲染 + 多图挂载 + 输出清洗/双字段与JSON校验"]
        ImgPrep["llm_image_prep.py<br/>Pillow 64MP硬校验 + 去EXIF + 缩放JPEG + 整包12MiB上限 + 400px隐私缩略图"]
        LlmClient["integrations/openai_compat.py<br/>统一出站层：DNS+IP Pinning+SNI / 显式代理 / 凭据目标绑定 / 脱敏"]
        Runner["llm_runner.py<br/>有界线程池 + 定期Checkpoint刷盘 + 启动收敛 + 游标SSE缓冲"]
        RevLlm["reverse_llm_runner.py + scheduler.py<br/>独立 llm_api 路由/预检/推进/取消分支 + clean_result 字段映射 (零GPU/零CU)"]
    end

    subgraph Store["持久化与清理"]
        DB[("SQLite / Postgres<br/>llm_providers / llm_presets / llm_generations / llm_stages<br/>jobs (reverse+llm_api) / settings (per-owner)")]
        FS["本地私有存储 (纳入存储治理)<br/>llm-stage/ (未绑定30m / 绑定1h兜底 / 终态即删)<br/>llm-thumbs/ & reverse-thumbs/ (400px去EXIF缩略图)"]
    end

    SetUI --> LlmRoutes
    CreateUI --> Drawer
    Drawer --> PresetEd
    Drawer --> LlmRoutes
    RevModal --> RevLlm
    JobsUI --> LlmRoutes

    LlmRoutes --> CtxBuilder
    LlmRoutes --> PresetEng
    LlmRoutes --> ImgPrep
    LlmRoutes --> Runner
    RevLlm --> PresetEng
    RevLlm --> ImgPrep
    RevLlm --> LlmClient
    Runner --> LlmClient
    Runner --> DB
    RevLlm --> DB
    ImgPrep --> FS
```

### 2.2 核心系统不变量

1. **零算力与零账本越界**：LLM 提示词助手与 `llm_api` 视觉反推绝不调用 Colab 算力申请、实例复用、租约分配或 CU 记账；在 `GPU_REAL_ENABLED=0` 且未绑定任何 Google 账号的环境下全部功能照常可用。所有产出必须经用户确认后手动回填表单。
2. **凭据目标绑定且永不出后端**：API Key 与加密自定义 Header 均以 [security.py](../../api/app/security.py) 的 `encrypt_secret`（Fernet + `ENCRYPTION_KEY`）加密落库，并强绑定至规范化目标 `canonical_target`；变更 `base_url` / `url_mode` 时绝不将旧凭据静默发送至新地址；对外响应与日志强制脱敏。
3. **统一出站安全围栏**：渠道拉取模型、连通性测试、提示词生成、视觉反推全部经由同一出站传输层；直连模式强制执行 DNS 解析校验 + IP Pinning + TLS SNI + 禁止重定向；云元数据网段优先级最高，任何私网放行开关都不可绕过。
4. **幂等、事务与发送目标防篡改**：创建提示词生成与 `llm_api` 反推均强制带 `Idempotency-Key`（先查重于暂存校验）；多图绑定与任务建库同事务原子完成；请求绑定 `expected_provider_id / expected_provider_version / expected_target / expected_model`，并在后台真正发出前二次核验，杜绝竞态误发数据到变更后的渠道。
5. **断连不丢产出 & 进程重启可收敛**：浏览器断连后后台继续执行并定期刷盘 Checkpoint；SSE 重连通过单调递增 `seq` 游标精确补发或快照覆盖，绝不重复拼接正文；服务重启时自动将残留 `running` 记录收敛为 `failed`（保留已刷盘部分内容）并清理绑定暂存图。
6. **原图隐私与磁盘克制**：临时上传/粘贴图片用完即物理销毁，数据库绝不存 Base64 图片数据；历史预览仅存去 EXIF 的 400px 私有 WebP 缩略图（响应头 `Cache-Control: private, no-store`），纳入本地存储治理与级联清理。

---

## 3. 数据模型与持久化设计

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `project_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`）风格，新增 Alembic 迁移 `migrations/versions/0012_llm_assistant.py`，**所有配置与数据均严格按 `owner_id` 隔离**。

### 3.1 新增表结构

#### 1. `llm_providers`（按用户隔离的 OpenAI 兼容渠道配置）
- `id`：`str(64)`（`llmp_<uuid>`）
- `owner_id`：归属用户（索引）
- `state`：`"enabled"` / `"disabled"`
- `version`：`int`（每次配置变更递增，用于防篡改 `expected_provider_version` 校验）
- `data`（JSON）：
  ```json
  {
    "name": "DeepSeek Chat",
    "base_url": "https://api.deepseek.com/v1",
    "url_mode": "auto_v1",
    "canonical_target": "https://api.deepseek.com/v1",
    "credential_target": "https://api.deepseek.com/v1",
    "api_key_encrypted": "<fernet ciphertext or empty>",
    "api_key_hint": "sk-****8f2a",
    "model": "deepseek-chat",
    "supports_vision": false,
    "supports_prefill": true,
    "supports_stream_usage": true,
    "timeout_seconds": 120,
    "extra_headers_encrypted": "<fernet json ciphertext or empty>",
    "extra_headers_keys": ["HTTP-Referer", "X-Title"],
    "last_test_status": "ok",
    "last_test_at": "2026-12-08T03:00:00+00:00",
    "last_test_error": ""
  }
  ```

#### 2. `llm_presets`（用户自定义提示词预设）
内置只读模板由代码维护（保留前缀 `builtin:`，不可写库覆盖），用户新建或复制修改的预设落库：
- `id`：`str(64)`（`llmr_<uuid>`）
- `owner_id`：归属用户
- `state`：`"active"` / `"archived"`
- `data`（JSON）：完整预设结构（详见 §6.1）。

#### 3. `llm_generations`（创作页提示词生成历史）
独立于 `GpuJobRow`，避免高频提示词迭代污染 GPU 调度与 CU 账本：
- `id`：`str(64)`（`llmg_<uuid>`）
- `owner_id`、`project_id`、`state`（`running` / `completed` / `cancelled` / `failed`）
- 专用索引列：`idempotency_key: Mapped[str | None]`（`String(200)`）
- 组合索引：
  - `ix_llm_generations_owner_created (owner_id, created_at)`
  - `ix_llm_generations_owner_project_created (owner_id, project_id, created_at)`
  - 唯一索引 `uq_llm_generations_owner_idempotency (owner_id, idempotency_key)`（非空唯一）
- `data`（JSON）：
  ```json
  {
    "request_hash": "<sha256>",
    "workflow_id": "wf_xxx",
    "workflow_key": "krea2-moss-dual-t2i",
    "workflow_version": "1.2.0",
    "workflow_title": "Krea-2 + MOSS 双采文生图",
    "dialect": "natural",
    "effective_slots": {
      "positive_key": "prompt",
      "negative_key": "negative_prompt",
      "negative_effective": true,
      "json_param_key": null
    },
    "provider_id": "llmp_xxx",
    "provider_version": 3,
    "provider_name": "OpenRouter Gemini Flash",
    "canonical_target": "https://openrouter.ai/api/v1",
    "model": "google/gemini-2.5-flash",
    "preset_id": "builtin:creation_smart_expand",
    "preset_name": "默认 · 智能扩写",
    "output_mode": "dual",
    "parent_generation_id": null,
    "user_input": "雨夜赛博朋克街头，撑透明伞的少女回头看镜头",
    "attached_images": [
      {
        "label": "图1 · 临时附图",
        "source": "stage",
        "stage_id": "llms_xxx",
        "asset_id": null,
        "thumb_relpath": "llm-thumbs/<owner_hash>/llmg_xxx_0.webp",
        "width": 1024,
        "height": 1536
      }
    ],
    "rendered_messages_preview": [],
    "raw_output": "...",
    "thinking": "...",
    "truncated": false,
    "last_seq": 42,
    "parsed": {
      "positive": "...",
      "negative": "...",
      "json_output": null,
      "json_schema_warnings": [],
      "fallback_used": false,
      "parse_warning": ""
    },
    "usage": {
      "prompt_tokens": 612,
      "completion_tokens": 248,
      "total_tokens": 860
    },
    "duration_ms": 2840,
    "error_code": "",
    "error_message": "",
    "started_at": "...",
    "checkpoint_at": "...",
    "finished_at": "..."
  }
  ```
  > 注：`rendered_messages_preview` 仅存文本与图片占位描述，**绝不存 Base64 图片数据**。

#### 4. `llm_stages`（创作页助手临时附图暂存元数据）
对齐 [reverse_stage.py](../../api/app/reverse_stage.py) 的事务化暂存机制：
- `id`：`str(64)`（`llms_<uuid>`）
- `owner_id`：归属用户
- `state`：`"staged"` / `"bound"` / `"deleted"`
- 文件路径：`DATA_DIR/llm-stage/<owner_hash>/<stage_id>.bin`（`0600`）与 `DATA_DIR/llm-stage/<owner_hash>/<stage_id>.thumb.webp`（`0600`）
- `data`（JSON）：`expires_at`（未绑定 30 分钟 TTL）、`bound_generation_id`、`bound_expires_at`（绑定兜底 1 小时 TTL）、`orig_width`、`orig_height`、`mime`、`size_bytes`。

### 3.2 既有表/设置的轻量扩展

1. **按用户隔离的默认配置（存于现有 `settings` 表，id=`llm_assistant_settings:<owner_id>`，附带 `owner_id`）**：
   ```json
   {
     "default_text_provider_id": "llmp_xxx",
     "default_vision_provider_id": "llmp_yyy",
     "default_creation_preset_id": "builtin:creation_smart_expand",
     "default_reverse_preset_id": "builtin:reverse_default",
     "image_max_edge": 1536,
     "image_jpeg_quality": 85,
     "max_attached_images": 4,
     "retention_max_generations": 500
   }
   ```
2. **工作流级提示词备注（扩展现有 `CreationWorkflowPrefs`）**：
   - 在原 `WorkflowMetadataEditor.tsx`（v2 已合并至 [NativeWorkflowModals.tsx](../../web/src/components/NativeWorkflowModals.tsx)）对应的工作流偏好条目中增加可选字段 `llm_prompt_notes?: string`（上限 2000 字符），自动注入 `{{workflow_context}}` 与 `{{workflow_notes}}`。
3. **视觉反推任务（复用现有 `GpuJobRow`）**：
   - 扩展 `provider = "llm_api"`，在 `job.data.reverse_request` 与 `job.data.reverse_result` 中补录 `llm_provider_id`、`llm_provider_version`、`llm_provider_name`、`llm_canonical_target`、`llm_model`、`llm_preset_id`、`llm_preset_name`、`thinking`、`usage`，`cu_cost` 固定为 `0`。

---

## 4. OpenAI 兼容出站层、安全围栏与全链路资源预算

### 4.1 协议规范化与模型探测拆分（`api/app/integrations/openai_compat.py`）

- **URL 规范化与端点推导**：
  - 统一先清理首尾空格、去除末尾多余 `/`。
  - 若 `base_url` 已以 `/chat/completions` 结尾：
    - `chat_url = base_url`
    - `models_url = base_url[:-len("/chat/completions")] + "/models"`
    - `canonical_target = base_url[:-len("/chat/completions")]`
  - 否则：
    - `url_mode = "auto_v1"`（默认）：若路径不含 `/v1` 结尾则补齐 `/v1`；推导 `chat_url = prefix + "/chat/completions"`、`models_url = prefix + "/models"`、`canonical_target = prefix`。
    - `url_mode = "exact_prefix"`：应对 `/api/paas/v4`、`/v1beta/openai` 等非标准路径，直接 `chat_url = base_url + "/chat/completions"`、`models_url = base_url + "/models"`、`canonical_target = base_url`。
- **明确拆分「拉取模型列表」与「测试所选模型」**：
  - **拉取模型列表**（`POST /api/settings/llm/providers/models`）：仅调用 `GET {models_url}`，解析 `data[].id` 返回列表与延迟，用于前端辅助选填模型名；不代表具体某个模型可推理。
  - **测试所选模型**（`POST /api/settings/llm/providers/test`）：必须对用户填写的 `model` 发起一次真实最小推理请求（`POST {chat_url}`, `messages=[{"role":"user","content":"ping"}]`, `max_tokens=1`, `stream=false`），仅当上游返回合法响应时才判定 `ok`，避免 `GET /models` 放行但模型实际不可用的假绿。
- **流式与推理字段兼容**：
  - 正式生成默认发送 `stream: true`，当 `supports_stream_usage=true` 时附带 `stream_options: {"include_usage": true}`；若上游返回 `400/422` 且错误信息包含 `stream_options`，自动去掉该字段降级重试一次并在结果告警中建议关闭该开关；
  - 兼容标准 `delta.content` 与主流推理端点 `delta.reasoning_content` / `delta.reasoning`，分别路由至正文与思考流。

### 4.2 出站安全围栏与凭据目标绑定

**所有出站调用（拉取模型、测试模型、提示词生成、视觉反推）强制共用同一传输封装**：

1. **URL 语法校验**：沿用 [reverse_url_fetch.py:31-42](../../api/app/reverse_url_fetch.py#L31-L42)，仅允许 `http` / `https`，长度 ≤ 2048，禁止控制字符、userinfo（`user:pass@`）、host 中含 `%`、反斜杠 `\`，且 `follow_redirects=False`。
2. **地址过滤优先级（由高到低，不可颠倒）**：
   - **第一优先级（绝对禁令，永不可绕过）**：云元数据与非单播地址（`169.254.0.0/16`、`fe80::/10`、`fd00:ec2::254/128`、`0.0.0.0/8`、`::/128`、组播/保留网段）——即使开启内网放行也始终拒绝。
   - **第二优先级（显式内网白名单）**：仅当运维在环境变量显式配置 `LLM_ALLOW_PRIVATE_ENDPOINTS=1` 或 `LLM_ALLOWED_PRIVATE_HOSTS`（逗号分隔主机名或 CIDR，如 `127.0.0.1,host.docker.internal,192.168.1.0/24`）时，才放行匹配的内网/回环地址（用于本机 Ollama / vLLM / 局域网 One-API）。
   - **第三优先级（默认公网策略）**：默认仅允许公网全球单播 IP（同 `_public_ip`）。
3. **直连 IP Pinning 与显式代理策略（绝不静默继承环境代理）**：
   - **直连模式（默认）**：`httpx.AsyncClient(trust_env=False, follow_redirects=False)`；每次连接前异步解析 DNS，校验返回的**全部 IP**均通过上述地址策略，随后固定连接首个校验通过的 IP（`pinned = url.copy_with(host=ip)`），手动传递原始 `Host` 头与 `extensions={"sni_hostname": host}` 完成 TLS 证书主机名校验（与 [reverse_url_fetch.py:66-81](../../api/app/reverse_url_fetch.py#L66-L81) 保持同等安全等级）。
   - **显式代理模式**：仅当运维显式设置 `LLM_HTTP_PROXY`（或 `LLM_TRUST_ENV_PROXY=1`）时启用代理；启用代理前仍强制执行 URL 语法校验、绝对禁令 Host/字面量 IP 校验与 `follow_redirects=False`，并在设置页状态区明示当前处于代理模式。
4. **凭据强绑定 `canonical_target`（对齐 [hf_wd_tagger.py:227-260](../../api/app/integrations/hf_wd_tagger.py#L227-L260)）**：
   - 保存渠道时记录 `credential_target = canonical_target`。
   - 编辑渠道修改 `base_url` 或 `url_mode` 导致 `canonical_target` 变化时：
     - 若请求未提供新 `api_key` 且未显式传 `clear_api_key=true`（或存在加密自定义 Header 且未重填/未传 `clear_extra_headers=true`），后端直接返回 `409 LLM_CREDENTIAL_RECONFIRM_REQUIRED`，拒绝把旧目标凭据默默带往新地址。
   - 每次发出上游请求前再次校验 `credential_target == canonical_target`，不匹配则拒绝解密发送。
5. **Header 与错误脱敏**：禁止覆盖 `Host`、`Content-Length`、`Transfer-Encoding`、`Connection`；包含 `authorization / key / token / secret / cookie` 的自定义 Header 全部加密落库且仅回传键名列表；上游错误与日志做 `Bearer`、`sk-*` 及当前明文密钥精确脱敏并截断至 400 字符。

### 4.3 全链路资源上限与图片预处理（`api/app/llm_image_prep.py`）

| 资源维度 | 硬上限与保护机制 |
| :--- | :--- |
| **单图原始大小与像素** | `≤ 20 MiB`；Pillow 解码前启用 `DecompressionBombWarning` 报错，硬限制 `max(w, h) ≤ 16384` 且 `w * h ≤ 64,000,000`（64MP，与 `reverse_stage.py` 对齐）；全局解码并发信号量 = 4。 |
| **单次附图张数** | 默认最多 4 张，配置上限 6 张。 |
| **创作页 vs 反推分辨率边界** | 创作页 `llm-stage/` 暂存阶段保留至多 `2048px`（当配置为 `原图(0)` 时保留去 EXIF 后的原分辨率，受 20 MiB / 64MP 约束），发送前按用户 `image_max_edge`（`1024 / 1536 / 2048 / 0`）与 `image_jpeg_quality`（`60..95`，默认 `85`）编码为 JPEG（透明通道铺白底）。<br>视觉反推复用现有 [reverse_stage.py:154](../../api/app/reverse_stage.py#L154) 的 `1344px` 暂存预处理，因此实际缩放上限为 `min(image_max_edge, 1344)`（设置 `0` 时保持 `1344px`），前端反推页明确标注「反推输入最高 1344px」，避免与 Colab 反推冲突或虚标规格。 |
| **单次编码后整包请求上限** | 全部图片 Base64 + 文本 messages 序列化后 `≤ 12 MiB`；超限时在出站前返回 `413 LLM_PAYLOAD_TOO_LARGE` 并建议减少附图张数或调低长边上限。 |
| **SSE 事件与累计输出上限** | 单条 SSE 推送切片 `≤ 16 KiB`；单次生成累计 `len(raw_output) + len(thinking) ≤ 128 KiB`（UTF-8 字节）；触顶后主动中止上游流、标记 `truncated=true` 并保存已有结果，防止慢速无限吐字撑爆内存与 SQLite。 |
| **后台执行器并发上限** | 提示词助手有界线程池 `MAX_WORKERS=6`、`MAX_INFLIGHT=24`；视觉反推独立池 `MAX_WORKERS=4`、`MAX_INFLIGHT=16`；超载返回 `429 LLM_QUEUE_FULL`。 |
| **自定义提取正则预算** | 正则模式长度 `≤ 256` 字符；保存时拒绝明显嵌套量词（如 `(a+)+` 类 ReDoS 形态）；运行时仅作用于截断后的 `≤ 128 KiB` 文本，在独立受控子线程/超时预算（`≤ 200ms`）内执行，超时或异常立即降级为无正则提取并记录 `parse_warning`，绝不阻塞事件循环。 |

---

## 5. 工作流档案提炼器（`effective_slots` 与 `{{workflow_context}}`）

后端新增 `api/app/llm_workflow_context.py`，作为 **§5 上下文注入** 与 **§6 输出模式判定** 的唯一事实来源。

### 5.1 单一权威 `effective_slots` 判定

给定当前工作流 `manifest` 与 `params_snapshot`，后端先计算确定性的 `effective_slots`：
```json
{
  "positive_key": "prompt",
  "negative_key": "negative_prompt",
  "negative_effective": true,
  "negative_disabled_reason": "",
  "json_param_key": null,
  "json_schema": null,
  "reference_slots": [
    {"key": "first_frame", "label": "首帧", "has_image": true},
    {"key": "last_frame", "label": "尾帧", "has_image": true}
  ]
}
```
判定规则（全链路唯一）：
1. 若 `manifest.parameters` 中存在 [json_prompt.py](../../api/app/gpu/json_prompt.py) 识别的结构化 JSON 主提示词参数 → `json_param_key` 非空，`json_schema` 填充字段定义。
2. `negative_key` 仅当 `manifest.parameters` 显式暴露负向参数时非空。
3. 若 `negative_key` 为空 → `negative_effective = false`（`reason="no_slot"`）；若存在 `negative_key`，但工作流识别为典型免负向架构（如 `Flux`）且当前 `cfg <= 1.2` → `negative_effective = false`（`reason="low_cfg"`）。
4. **对齐保证**：`{{workflow_context}}` 对 LLM 的槽位说明、预设 `output_mode="auto"` 的目标模式判定、以及前端回填框是否启用负向勾选，**全部读取同一份 `effective_slots`**，彻底消除前后不一致。

### 5.2 `{{workflow_context}}` 提炼内容与底模特征库

提炼出的文本控制在约 **150~350 tokens**，包含：
- **工作流身份与画幅**：名称、`workflow_key`、模态（文生图 / 图生图 / 首尾帧视频 / 多参考图视频）、当前宽高与画幅；
- **底模与 Text Encoder / CLIP**：扫描节点图（`CheckpointLoaderSimple`、`UNETLoader`、`DiffusionModelLoader*`、`CLIPLoader`、`DualCLIPLoader`、`LoraLoader*`）与 `manifest.models`，提取文件名与 `type` 属性；
- **已生效 LoRA 与固定提示词**：LoRA 名称/权重/触发词 + 当前项目/工作流生效的固定提示词（提示模型避免重复堆砌）；
- **有效输入契约**：基于 `effective_slots` 明确告诉模型输出正向/双字段/JSON Schema 及参考图槽位；
- **内置底模特征库**：按关键词匹配 `Anima / Illustrious / NoobAI / Pony / SDXL / SD1.5`（Booru 标签层级、括号权重、`@artist`）、`Krea2 / MOSS / Flux / Qwen-Image / Z-Image / SD3`（自然语言材质镜头光影、避免下划线标签）、`MiniMax H3 / Wan / HunyuanVideo`（时序演变、运镜轨迹与动态）；
- **工作流自定义备注**：读取 `CreationWorkflowPrefs.llm_prompt_notes`（若有）。

### 5.3 模板宏（Placeholders）完整清单

采用单遍非递归安全替换（防止用户输入里的 `{{...}}` 二次展开），空宏所在的可选提示行自动折叠：

| 宏名称 | 适用场景 | 含义 |
| :--- | :--- | :--- |
| `{{workflow_context}}` | 创作 | 完整提炼的工作流档案（推荐默认使用） |
| `{{workflow_models}}` | 创作 | 仅底模、Text Encoder 与 LoRA 清单 |
| `{{workflow_slots}}` | 创作 | `effective_slots` 文本摘要（含画幅与参考图槽位） |
| `{{workflow_notes}}` | 创作 | 工作流元数据中的 `llm_prompt_notes` |
| `{{workflow_raw_json}}` | 创作（可选） | 裁剪长默认文本后的精简 ComfyUI API JSON（上限 16 KiB，默认不启用；启用时前端提交区明示） |
| `{{dialect}}` / `{{dialect_guide}}` | 创作 | 方言标识（`anima` / `natural`）及对应写法指南 |
| `{{lora_triggers}}` | 创作 | 当前启用 LoRA 的触发词 |
| `{{fixed_prompts}}` | 创作 | 当前已生效的固定正/负向提示词 |
| `{{json_schema}}` | 创作 | 结构化 JSON 工作流的字段 Schema |
| `{{current_prompt}}` / `{{current_negative_prompt}}` | 创作 | 创作页主/负向提示词框当前内容 |
| `{{attached_images_info}}` | 创作 / 反推 | 本次附带图片的编号与身份清单（如 `[图1 · 临时附图], [图2 · 工作流首帧]`） |
| `{{user_input}}` | 创作 / 反推 | 用户当次输入的想法、微调指令或反推补充说明 |
| `{{previous_positive}}` / `{{previous_negative}}` / `{{previous_json}}` | 快捷追问 | 上一轮产出（优先取用户在预览框手工编辑后的 `draft_*`，其次回退至 `parent_generation_id` 的 `parsed`） |
| `{{output_style}}` / `{{output_style_instruction}}` | 反推 | 反推目标输出风格及对应风格说明 |

---

## 6. 酒馆式提示词预设引擎与内置预设库

### 6.1 预设数据结构 Schema

```json
{
  "id": "builtin:creation_smart_expand",
  "name": "默认 · 智能扩写（自动适配工作流）",
  "description": "自动读取底模、方言、有效正负向槽位与 JSON Schema，开箱即用。",
  "scope": "creation",
  "output_mode": "auto",
  "readonly": true,
  "provider_id": null,
  "model_override": null,
  "sampling": {
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 2048,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0
  },
  "messages": [
    {
      "id": "blk_sys_role",
      "name": "系统角色与工作流契约",
      "role": "system",
      "enabled": true,
      "attach_images": false,
      "content": "You are an expert AI image/video prompt engineer...\n\n{{workflow_context}}"
    },
    {
      "id": "blk_user_main",
      "name": "当前任务与用户输入",
      "role": "user",
      "enabled": true,
      "attach_images": true,
      "content": "..."
    },
    {
      "id": "blk_prefill",
      "name": "末尾 Assistant 预填（可选）",
      "role": "assistant",
      "enabled": false,
      "attach_images": false,
      "content": "<positive>\n"
    }
  ],
  "prefill_stitch": true,
  "skip_prefill_if_unsupported": true,
  "postprocess": {
    "strip_think_tags": true,
    "positive_tag": "positive",
    "negative_tag": "negative",
    "custom_extract_regex": ""
  }
}
```

### 6.2 编排、解析、校验与回填对齐规则

1. **视觉图片挂载规则**：仅允许在 `role === "user"` 的消息块上勾选 `attach_images`；若本次附带图片但无任何启用 `user` 块勾选，则自动附着到最后一条启用的 `user` 消息；每张 `image_url` 前插入短文本身份标签（如 `"[Image 1: 临时参考图]"`）。
2. **末尾 `assistant` 预填与回拼**：
   - 目标渠道 `supports_prefill=false` 时：若 `skip_prefill_if_unsupported=true` 则自动跳过末尾预填块并记录提示；否则返回明确校验错误 `422 LLM_PREFILL_UNSUPPORTED`；
   - 正常发送末尾预填且 `prefill_stitch=true` 时，后端在解析前将预填文本拼回上游返回内容头部。
3. **`output_mode="auto"` 与 `effective_slots` 严格对齐**：
   - `effective_slots.json_param_key` 非空 → 判定为 `workflow_json`；
   - 否则若 `effective_slots.negative_effective == true` → 判定为 `dual`；
   - 否则（无负向槽位或低 CFG 导致负向无效）→ 判定为 `single`。
4. **输出解析与 JSON Schema 校验**：
   - **思考剥离**：优先采集上游 `reasoning_content`，再按 `strip_think_tags` 剥离正文 `<think>...</think>` 存入 `thinking`；
   - **`dual` 提取**：优先提取 `<positive>...</positive>` 与 `<negative>...</negative>`（或自定义标签/安全正则）→ 未命中时兼容解析含 `positive`/`negative` 键的 JSON → 仍未命中则标记 `fallback_used=true`，把清洗后全文放入 `positive`，绝不报错丢弃；
   - **`workflow_json` 校验与合并**：先剥离 Markdown 代码围栏并 `parse_json_prompt` 验语法；语法通过后对照 `effective_slots.json_schema` 校验字段名与值类型，将未知键或类型不匹配记录到 `json_schema_warnings` 并在前端预览标黄提示。回填时默认使用现有 `mergeJsonPrompt` 策略（仅合并 Schema 合法字段，同时提供「编辑 JSON」供用户手工修正）。
5. **快捷追问底稿契约**：
   - 点击「基于此结果微调」时，前端将**当前预览框里的内容**（即用户可能已手工修改过的 `draft_positive` / `draft_negative` / `draft_json`）连同 `parent_generation_id` 一并提交；后端优先使用 `draft_*` 填充 `{{previous_positive}}` / `{{previous_negative}}` / `{{previous_json}}`，缺失时才回退读取 `parent_generation_id` 的 `parsed` 字段。
6. **跨工作流历史回填规则**：
   - 任何历史记录均允许随时查看与复制；
   - 当历史记录的 `workflow_key` / `workflow_version` 与创作页当前工作流不一致时：
     - 纯文本历史 → 纯文本工作流：允许回填，并在按钮旁给出温和提示（“来自其他工作流”）；若当前工作流无有效负向槽位，自动取消勾选负向；
     - JSON 历史 → 纯文本工作流，或结构化 JSON 字段不兼容：禁止静默错位覆盖，预览区提示不兼容并提供一键复制或手工编辑。
7. **JSON 导入 / 导出**：导出格式含 `format: "ccs-llm-preset"` 与 `schema_version: 1`，自动置空 `provider_id`，绝不含任何密钥；导入时执行完整 Schema 与正则复杂度校验。

### 6.3 首批内置只读预设清单（8 套）

| 分组 | 预设 ID（`builtin:`） | 名称 | 核心定位 |
| :--- | :--- | :--- | :--- |
| 创作 | `creation_smart_expand` | **默认 · 智能扩写（自动适配工作流）** | 注入 `{{workflow_context}}`，`output_mode=auto`，根据 `effective_slots` 自动适配 Booru/自然语言/JSON 及是否输出负向；兼容自由附图。 |
| 创作 | `creation_anima_booru` | **Anima / Danbooru 标签专家** | 强化 Booru 标签分层、权重与画师规范，内置精炼 `user/assistant` few-shot，输出 `<positive>` + `<negative>`。 |
| 创作 | `creation_natural_photo` | **自然语言 · 摄影与质感扩写** | 针对 Krea-2 / MOSS / Flux，输出画面感强的英文长描述，侧重镜头、布光、景深与材质。 |
| 创作 | `creation_video_motion` | **视频运镜与动态脚本** | 面向图生视频 / 首尾帧 / 多参考图视频，结合附图重点写主体运动演变、运镜轨迹与节奏。 |
| 创作 | `creation_targeted_edit` | **定向局部改写 / 看图修词** | 以 `{{previous_*}}` 或 `{{current_prompt}}` 为底稿，结合微调指令或问题成图精准修正指定缺陷。 |
| 创作 | `creation_workflow_json` | **结构化 JSON 工作流填充** | 严格按 `{{json_schema}}` 输出合法 JSON，无多余解释。 |
| 反推 | `reverse_default` | **默认 · 通用视觉反推** | 注入 `{{output_style_instruction}}`，完整兼容 5 种反推输出风格。 |
| 反推 | `reverse_danbooru_pure` | **纯净 Danbooru 标签反推** | 面向二次元/插画图，输出去水、按重要度排序的逗号分隔标签（含 few-shot）。 |

---

## 7. 视觉图片反推独立路径与结果契约（接入 `reverse_routes.py`）

为避免耦合 Colab 静态模型白名单与 GPU 调度器，为 `provider = "llm_api"` 建立完整的独立契约（平行于现有 `hf_space` 分支）：

### 7.1 目录、预检与提交契约
- **虚拟目录哨兵项**：在 [reverse_models.py](../../api/app/gpu/reverse_models.py) 中新增云端虚拟模型项 `model_key = "llm-api-vision"`（`family="llm_api"`, `engine="openai_compat_vlm"`, `min_compute="cloud"`, `min_vram_gb=0`, `output_styles=list(PROMPTS.keys())`），使 `/api/gpu/reverse/catalog` 保持向后兼容，同时返回用户已配置的视觉渠道摘要列表（`supports_vision=true` 且 `state="enabled"`）。
- **请求模型扩展（[reverse_routes.py](../../api/app/reverse_routes.py)）**：
  - `Provider = Literal["mock", "colab", "hf_space", "llm_api"]`
  - `target_mode` 增加 `"llm_api"`，`LLM_API_SPEC = {"variant": "VARIANT_CLOUD", "accelerator": "LLM_API", "shape": "SHAPE_STANDARD"}`
  - 新增字段：`llm_provider_id: Id | None`、`llm_preset_id: Id | None`、`expected_provider_version: int | None`、`expected_target: str | None`、`expected_model: str | None`
- **独立预检与提交分支**：
  - 命中 `provider == "llm_api"` 时**绕过** `_real_enabled()` 与 Google 账号/GPU 校验；
  - 强制要求：`model_key == "llm-api-vision"`、`tag_model_key is None`、`target_mode == "llm_api"`、`target_instance_id is None`；
  - 校验 `llm_provider_id` 归属当前用户、已启用且 `supports_vision=true`，校验 `expected_provider_version / expected_target / expected_model` 一致（不一致返回 `409 LLM_PROVIDER_CHANGED`）；
  - 复用现有 `Idempotency-Key` 锁 + 先查重 + `reserve_llm_reverse_slot` + 单事务 `bind_stage` + 失败 `unbind_stage` 回滚；
  - 不创建任何实例、租约或 CU 会话，`max_runtime_minutes = 5`。

### 7.2 生命周期、取消、重启收敛与结果字段映射
- **执行器（`api/app/reverse_llm_runner.py`）**：
  - 采用有界线程池与 `cancel_event`；真正发 HTTP 前二次核验渠道版本与 `canonical_target`；
  - 从 `reverse_stage.py` 读取已去 EXIF 的暂存图（上限 1344px），按 `min(image_max_edge, 1344)` 与 `image_jpeg_quality` 编码发送；
  - **交付方式（与 §1.2 一致）**：复用现有 `ImageReverseModal` 轮询协议；后端在接收到上游响应（流式采集并受 128 KiB 上限约束）后，定期节流更新 `stage_detail`，终态时一次性写入完整 `reverse_result` 并物理删除暂存原图、持久化 400px 私有 WebP 缩略图。
- **调度器推进与取消（[scheduler.py](../../api/app/gpu/scheduler.py) `_advance()`）**：
  - 新增 `is_reverse(job) and self._provider_name(job) == "llm_api"` 独立分支（与 `hf_space` 同构）：
    - `cancel_requested=true` → 调用 `cancel_llm_reverse_job(job["id"])`，清理暂存图，置为 `cancelled`；
    - `self._expired(job)` → 调用 `cancel_llm_reverse_job(job["id"])`，清理暂存图，置为 `failed`（`error_code="LLM_API_TIMEOUT"`）；
  - **启动收敛**：API 重启时扫描所有 `provider == "llm_api"` 且非终态的 `GpuJobRow`，统一收敛为 `failed`（`error_code="SERVER_RESTART_INTERRUPTED"`）并删除其绑定暂存图。
- **五种输出风格 → [scheduler_reverse.py](../../api/app/gpu/scheduler_reverse.py) `clean_result()` 字段严格映射**：

| `output_style` | `format` | `prompt_text` | `caption_text` | `tags_text` | `parsed_json` / `json_valid` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `english_detailed` | `"text"` | 清洗后全文 | 清洗后全文 | `None` | `None` / `None` |
| `english_concise` | `"text"` | 清洗后全文 | 清洗后全文 | `None` | `None` / `None` |
| `chinese_detailed` | `"text"` | 清洗后全文 | 清洗后全文 | `None` | `None` / `None` |
| `danbooru_tags` | `"tags"` | 逗号分隔标签 | `None` | 逗号分隔标签 | `None` / `None` |
| `workflow_json` | `"json"` | 去围栏 JSON 文本 | `None` | `None` | `parse_json_prompt` 结果 / `bool` |

并随 `reverse_result` 附带扩展展示字段：`thinking`（可折叠思考过程）、`usage`（Token 明细）、`llm_provider_name`、`llm_model`、`llm_preset_id`、`llm_preset_name`、`truncated`。

---

## 8. API 契约、权限矩阵与可重放 SSE 协议

新增路由模块 `api/app/llm_routes.py` 并在 [main.py](../../api/app/main.py) 注册。

### 8.1 渠道与默认配置（`/api/settings/llm/...`）

| 方法与路径 | 权限 | 职责 |
| :--- | :--- | :--- |
| `GET /api/settings/llm/config` | `current_user` | 返回当前用户的默认配置 + 脱敏渠道列表 + 运行环境出站模式状态（直连 / 代理 / 是否允许私网） |
| `PATCH /api/settings/llm/defaults` | `current_user + admin` | 更新当前用户的默认文本/视觉渠道、默认预设、图片压缩参数与历史保留上限 |
| `POST /api/settings/llm/providers` | `current_user + admin` | 新增渠道（`api_key` 与敏感 Header 加密落库并绑定 `credential_target`） |
| `PATCH /api/settings/llm/providers/{id}` | `current_user + admin` | 修改渠道（`version` 自增；若 `canonical_target` 变化且未重填/未显式清空旧凭据，返回 `409 LLM_CREDENTIAL_RECONFIRM_REQUIRED`） |
| `DELETE /api/settings/llm/providers/{id}` | `current_user + admin` | 删除渠道并清理失效默认指向 |
| `POST /api/settings/llm/providers/models` | `current_user + admin` | 拉取可用模型列表（支持传 `provider_id` 或未保存草稿；自动剥离 `/chat/completions` 推导 `/models`） |
| `POST /api/settings/llm/providers/test` | `current_user + admin` | 真实最小推理验证所选 `model` 与鉴权可用性（`max_tokens=1`，支持传 `provider_id` 或草稿），更新 `last_test_*` |

### 8.2 提示词预设管理（`/api/llm/presets/...`）

| 方法与路径 | 权限 | 职责 |
| :--- | :--- | :--- |
| `GET /api/llm/presets?scope=creation\|reverse` | `current_user` | 返回内置只读预设 + 当前用户自定义预设 |
| `POST /api/llm/presets` | `current_user` | 新建自定义预设（校验消息块、正则复杂度） |
| `PATCH /api/llm/presets/{id}` | `current_user` | 修改本人自定义预设（对 `builtin:*` 返回 `403`） |
| `DELETE /api/llm/presets/{id}` | `current_user` | 删除本人自定义预设 |
| `POST /api/llm/presets/import` / `GET /api/llm/presets/export` | `current_user` | JSON 导入导出（不含密钥） |
| `POST /api/llm/presets/dry-run` | `current_user` | 渲染给定预设（可含未保存草稿）与当前上下文，返回 `effective_slots`、`workflow_context` 与最终 `messages` 预览 |

### 8.3 附图暂存、幂等生成、可重放 SSE 与历史管理（`/api/llm/...`）

| 方法与路径 | 权限 | 职责与契约 |
| :--- | :--- | :--- |
| `POST /api/llm/stage-image` | `current_user` | 上传/粘贴单张临时附图，Pillow 64MP 校验去 EXIF 后落盘至 `llm-stage/`（未绑定 30m TTL），返回 `stage_id` 与尺寸 |
| `DELETE /api/llm/stage-image/{stage_id}` | `current_user` | 事务校验后删除未绑定暂存图；若已绑定生成任务返回 `409 LLM_STAGE_BOUND` |
| `POST /api/llm/generations` | `current_user` | **强制 Header `Idempotency-Key`（1..200 字符）**：<br>1. 持每用户幂等锁先查重（同 Key 同摘要返回已有记录，同 Key 异摘要返回 `409 IDEMPOTENCY_CONFLICT`）；<br>2. 校验 `expected_provider_id / expected_provider_version / expected_target / expected_model`（不一致返回 `409 LLM_PROVIDER_CHANGED`）；<br>3. 预留执行器并发槽位；<br>4. 单事务（`db_lock + begin_immediate + with_for_update`）核验项目、全部 `stage_id` 与 `asset_id` 归属权，建库 `llm_generations(state="running")` 并原子绑定全部 `stage_id`（`bound_expires_at = now + 3600`）；<br>5. 启动后台流式任务（启动异常立即回滚并 `unbind_stages`），返回 `{generation_id, state: "running"}`。<br>入参支持可选 `parent_generation_id` 与 `draft_positive / draft_negative / draft_json`。 |
| `GET /api/llm/generations/{id}/stream` | `current_user` | **可重放游标 SSE（`text/event-stream`）**，支持请求头 `Last-Event-ID` 或查询参数 `?after_seq=<int>`：<br>• 每个事件带单调递增整数 `id: <seq>`；<br>• 若 `after_seq` 命中活跃内存环状缓冲（单任务上限 256 KiB）→ 仅补发 `seq > after_seq` 的增量事件；<br>• 否则（首次连接、缓冲溢出、或任务已终态）→ 先下发一次全量 **`snapshot`** 事件（含当前 `state / thinking / raw_output / parsed / usage / truncated / seq`），前端以快照**整体覆盖**本地状态，再继续接收 `seq > snapshot.seq` 的实时增量或结束流；<br>• 事件类型：`snapshot`、`thinking_delta`、`content_delta`、`done`、`cancelled`、`error`。 |
| `POST /api/llm/generations/{id}/cancel` | `current_user` | 触发取消信号中止上游连接，保存已接收的部分输出与解析结果并置为 `cancelled`，同步物理删除绑定的 `llm-stage/` 原图 |
| `GET /api/llm/generations` | `current_user` | 分页筛选查询本人历史（支持 `project_id`、`workflow_key`、`state`、`q` 搜索） |
| `GET /api/llm/generations/{id}` | `current_user` | 获取单条生成详情（含 `effective_slots`、`raw_output`、`thinking`、`parsed`、`usage`、`rendered_messages_preview`） |
| `GET /api/llm/generations/{id}/thumbs/{index}` | `current_user` | 读取本人私有去元数据缩略图（`Cache-Control: private, no-store`） |
| `DELETE /api/llm/generations/{id}` / `POST /api/llm/generations/clear` | `current_user` | 删除单条或按条件批量清理历史，同步物理删除关联 `llm-thumbs/` 文件 |

### 8.4 运行中 Checkpoint 与重启收敛协议（`api/app/llm_runner.py`）

- **定期 Checkpoint**：后台接收上游流式分片时，每累积 `≥ 1024` 字符或距上次刷盘 `≥ 2` 秒，将当前 `raw_output`、`thinking`、`last_seq` 写入数据库；
- **启动收敛（Startup Reconciliation）**：API 进程启动初始化时扫描：
  1. `llm_generations` 中所有 `state == "running"` 的记录 → 转为 `failed`（`error_code="SERVER_RESTART_INTERRUPTED"`），对已有部分文本执行一次兜底解析保留可用内容，并物理清理关联的 `llm-stage/` 文件；
  2. `GpuJobRow` 中所有 `provider == "llm_api"` 且非终态的记录 → 转为 `failed`（`error_code="SERVER_RESTART_INTERRUPTED"`）并清理绑定暂存图；
  3. 孤儿 `llm-stage/` 超过 `expires_at`（未绑定 30m）或 `bound_expires_at`（绑定 1h）的文件立即清理。

---

## 9. 前端 UI 与交互设计

沿用现有桌面宽屏 + 移动端响应式设计规范与主题变量（[gpu.module.css](../../web/src/gpu.module.css)）。

### 9.1 设置页：LLM 渠道管理（`web/src/components/LlmApiSettings.tsx`）
- 挂在 [SettingsPage.tsx](../../web/src/pages/SettingsPage.tsx) 的 **「通知与外部服务」** 分类下（与 `TelegramSettings`、`ImgBedSettings`、`HfReverseSettings` 并列）；
- 上部：默认指派区（默认文本渠道、默认视觉渠道、图片长边上限与 JPEG 质量、当前出站模式提示）；
- 下部：渠道卡片列表（新增/编辑/启用停用/复制/删除）；编辑弹窗分离 **「拉取模型列表」** 与 **「测试当前模型」** 两个独立动作；当用户修改 Base URL 时，前端明确提示凭据绑定变化并要求重填或显式清空 Key。

### 9.2 创作页：提示词助手抽屉（`web/src/components/LlmPromptAssistantDrawer.tsx`）
- **入口**：
  1. 创作页（v2 为 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx)，原 `CreatePage.tsx` 已退役）提示词卡片右上角（紧邻「图片反推」）新增 **「AI 助手」** 按钮；
  2. 创作结果区（v2 为 [NativeCreateResults.tsx](../../web/src/components/NativeCreateResults.tsx)，原 `CreateResults.tsx` 已退役）与 [GalleryViewer.tsx](../../web/src/components/GalleryViewer.tsx) 新增快捷按钮 **「发给提示词助手」**。
- **抽屉布局（桌面右侧宽抽屉 / 移动端全屏 Sheet）**：
  - **顶栏**：`生成` / `历史记录` Tab、预设选择 +「编辑预设」按钮、渠道/模型快捷覆写；
  - **工作流上下文折叠条**：紧凑展示已识别底模、方言、有效正负向/JSON 槽位状态（点开查看完整 `{{workflow_context}}`）；
  - **输入与附图区**：指令框（支持 `Ctrl+V` 粘贴图片）、附图条（自动编号 `图1 / 图2…`、上传/作品库选图/勾选工作流参考图）；
  - **发送目标明示条（提交按钮旁常驻）**：清晰显示最终发往的 `<渠道名 · 模型名>` 及附带内容范围（如 `附带：2 张图 + 工作流摘要`，若因附图自动切至视觉渠道或预设启用了 `{{workflow_raw_json}}` 则高亮徽标提示）；提交时自动携带 `expected_provider_id / expected_provider_version / expected_target / expected_model` 与 `Idempotency-Key`；
  - **流式输出与回填区**：实时状态条（停止按钮 / 耗时 / Token 消耗）、可折叠「思考过程」与「原始输出」、双字段（正向+负向）或 JSON（含 Schema 警告标注）可微调预览框、按字段勾选「替换 / 追加 / 合并回填」与「存入提示词库」；
  - **快捷追问改词栏**：结果生成后显示单行输入框，点击「基于此结果微调」时将预览框当前编辑后的内容作为 `draft_*` + `parent_generation_id` 发起新一轮；
  - **历史记录 Tab**：浏览当前项目（可切换全部）历史，点击即可在预览区查看/复原、继续追问或回填（跨工作流不兼容时给出明确提示）。

### 9.3 酒馆式预设编辑器弹窗（`web/src/components/LlmPresetEditorModal.tsx`）
- 左侧按 `创作助手 / 视觉反推` 分组的预设列表（内置模板只读，支持「复制为自定义」；顶部支持「新建」「导入 JSON」「导出 JSON」）；
- 右侧分栏：基础与采样参数 / 有序消息块编排器（`system / user / assistant` 角色、启用开关、排序、仅 `user` 可选的图片挂载开关、宏芯片快捷插入）/ 后处理与提取规则（剔除 `<think>`、预填回拼、正负向标签名、安全自定义正则）/ Dry-Run 预览按钮。

### 9.4 反推弹窗、任务页、工作流备注与存储治理联动
- **[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx)**：计算来源新增 **「LLM 视觉 API（免 GPU）」**，选择视觉渠道与反推预设后直接发起（无 Colab 账号/GPU 确认步），界面标注「反推输入最高 1344px」，沿用现有轮询与结果审阅交互（新增可折叠思考过程与 Token 展示）。
- **[JobsPage.tsx](../../web/src/pages/JobsPage.tsx)**：筛选扩展为 `全部 | 创作 | 反推 | 提示词`（「全部」默认仅含 GPU 创作与反推，不刷屏；「提示词」Tab 查看、搜索、回填与清理 `llm_generations`）。
- **工作流元数据编辑器**（v2 位于 [NativeWorkflowModals.tsx](../../web/src/components/NativeWorkflowModals.tsx)，原 `WorkflowMetadataEditor.tsx` 已退役）：新增可选「LLM 提示词备注」字段（保存至 `llm_prompt_notes`）。
- **[local_storage.py](../../api/app/local_storage.py) 与 [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx)**：纳入 `llm-stage/`、`llm-thumbs/` 磁盘占用与 `llm_generations` 清理管理。

---

## 10. 分阶段实施计划与测试验收清单

按 4 个独立可验证的里程碑推进，每阶段均需通过对应后端 `pytest`、前端 `tsc` / `vite build` 与 `web/tests` 单测：

| 阶段 | 核心交付 | 验收要点 |
| :--- | :--- | :--- |
| **M1：安全出站底座与渠道配置** | `0012_llm_assistant.py` 迁移、`db.py` 新表、`integrations/openai_compat.py`（统一出站层：DNS+IP Pinning+SNI / 显式代理 / 凭据目标绑定 / 脱敏）、`llm_routes.py` 渠道与默认设置路由（按用户隔离 + 逐路由权限）、`LlmApiSettings.tsx` 接入 `SettingsPage`。 | API Key 与敏感 Header 加密落库且不回传明文；变更 `base_url` 未重填/清空旧凭据返回 `409`；直连模式验证 IP Pinning 且元数据地址永不放行、显式私网开关可放行本地 Ollama；`/providers/models`（含剥离 `/chat/completions`）与 `/providers/test`（真实 `max_tokens=1`）职责分离且单测全过。 |
| **M2：工作流档案、预设引擎与创作页流式助手** | `llm_workflow_context.py`（单一权威 `effective_slots` + 底模特征库 + `llm_prompt_notes`）、`llm_presets.py`（8 套内置预设 + 宏渲染 + 双字段/JSON Schema 校验 + 安全正则预算 + Dry-Run + 导入导出）、`llm_runner.py`（幂等 + 定期 Checkpoint + 启动收敛 + 游标 SSE）、`LlmPromptAssistantDrawer.tsx`、`LlmPresetEditorModal.tsx`、`WorkflowMetadataEditor.tsx`。 | 低 CFG/无负向槽位时 `auto` 模式同步退化为 `single`；重复提交同 `Idempotency-Key` 不重复调上游；渠道版本变更拦截返回 `409`；SSE 断线重连按 `seq` 补发或 `snapshot` 覆盖零重复；刷新页面与模拟重启后历史可收敛且保留已刷盘产出；预览框手改后快捷追问携带 `draft_*`；JSON 回填校验 Schema 并正确处理跨工作流历史。 |
| **M3：自由附图与 `llm_api` 视觉反推整合** | `llm_image_prep.py`（64MP 硬校验 + 去 EXIF + 缩放 JPEG + 12 MiB 整包上限 + 400px 隐私缩略图）、`llm-stage/` 事务绑定与删除并发保护、`CreateResults`/`GalleryViewer` 快捷入口、`reverse_llm_runner.py` + `reverse_models.py` 虚拟目录 + `reverse_routes.py` & `scheduler.py` 独立分支 + `ImageReverseModal.tsx`。 | 纯文生图可自由贴图/选图且绝不污染工作流参考槽位；多图绑定与任务建库同事务、删已绑定图返回 `409`、终态立即物理删原图；反推页明确 1344px 上限约束；**在 `GPU_REAL_ENABLED=0` 且无任何 Google 账号时，`llm_api` 反推 5 种风格全部跑通并严格映射到 `clean_result()` 字段，且零实例、零租约、零 CU 记录**；取消/超时/重启收敛与思考过程/Token 展示全部验证通过。 |
| **M4：任务页历史、存储治理与全量回归** | `JobsPage.tsx` 新增「提示词」Tab 与清理、`local_storage.py` + `LocalStorageGovernance.tsx` 纳入 `llm-stage/`、`llm-thumbs/`、`llm_generations`、全链路边界回归测试。 | 任务页按项目筛选/搜索/删除提示词历史并级联物理删除缩略图；存储治理统计与一键清理准确；全套后端 `pytest`、前端构建与前端测试全部通过。 |
