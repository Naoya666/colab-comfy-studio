# 内置 LLM 大模型 API 接入（创作提示词助手与视觉反推）技术设计方案

> **基线版本**：本文档基于提交 `c6f2ca7` 编写，遵循项目既有的自托管安全边界（`ENCRYPTION_KEY` 加密落库、零 GPU 越界、原图用完即物理销毁）与 [创作页图片反推方案](IMAGE_PROMPT_REVERSE.md) 的架构约定。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

Colab GPU Studio 当前已具备完整的提示词词库（Danbooru / PoseWear / 提示词库 / Wildcards / 双语胶囊）、工作流方言识别（[prompt-dialect.ts](../../web/src/lib/prompt-dialect.ts)）、结构化 JSON 编辑器（[JsonPromptEditor.tsx](../../web/src/components/JsonPromptEditor.tsx)）与自部署 Colab/HF Space 图片反推链路。但在日常创作中仍存在三类高频痛点：

1. **跨工具复制上下文割裂**：在外部聊天网页里写提示词时，模型不知道当前工作流的底模、CLIP/Text Encoder 类型、已启用的 LoRA 触发词、固定提示词、是否支持负向提示词或结构化 JSON Schema，反复复制与手工改格式成本高。
2. **酒馆级提示词编排缺失**：单一的 System Prompt 难以发挥不同大模型的全部潜力，进阶用户需要类似 SillyTavern 的有序消息块（`system / user / assistant`）、few-shot 示例、末尾预填（Prefill）、宏替换、采样参数与正则/标签提取能力。
3. **视觉分析门槛高且意图单一**：当前 VLM 反推需申请 ≥15GB 显存的 Colab GPU（等待开机且消耗 CU）；此外用户往往不需要完整反推，而只是想“上传一张参考图或刚跑崩的图，让模型模仿构图、提取人物特征或直接帮我改词”。

本方案在 **Web 端创作台** 内置 OpenAI 兼容协议的 LLM/VLM API 接入，围绕「**工作流感知 + 酒馆式编排 + 自由附图 + 流式防丢持久化**」提供开箱即用且高度可定制的提示词辅助与视觉反推体验。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **功能范围** | 1. **创作页提示词助手**（纯文本扩写 / 局部改写 / 方言转换 / 结构化 JSON 填充 / 自由附图看图写词）；<br>2. **视觉图片反推**（作为 `llm_api` Provider 接入现有 [reverse_routes.py](../../api/app/reverse_routes.py) 反推体系）。 |
| **作用边界** | **仅服务 Web 端创作台**（创作页、结果/作品快捷入口、反推弹窗、任务页、设置页）。**不**介入 `creation_api` / `native_api` 外部转发，**不**内置可自动申请 GPU / 提交付费任务 / 修改工作流的自主 Agent。 |
| **模型协议** | 首批仅支持 **OpenAI 兼容协议**（`POST /chat/completions`、`GET /models`），覆盖 OpenAI、DeepSeek、OpenRouter、Gemini OpenAI 端点、中转站及本地 Ollama/vLLM；支持多配置档并区分默认文本 / 默认视觉渠道。 |
| **工作流上下文** | 默认注入后端提炼的紧凑 **`{{workflow_context}}`**（底模/编码器/LoRA 与触发词/暴露的正负向或 JSON Schema 槽位/参考图槽位/画幅与 CFG/内置底模特征库/工作流自定义备注），同时提供默认不启用的 `{{workflow_raw_json}}` 宏供按需引用。 |
| **提示词编辑能力** | 提供**两层渐进式体验**：日常使用层极简选预设生成；调教层提供类 SillyTavern 的完整消息块编排器（`system / user / assistant` 自由增删/排序/开关、few-shot、末尾预填及回拼、宏芯片、独立采样参数、Dry-Run 预览、JSON 导入/导出）+ **内置只读多套默认预设**（可一键复制魔改）。 |
| **多模态附图能力** | 创作页助手支持在任意工作流（含纯文生图）自由附带多张图片：**临时上传/拖拽/粘贴**、**从作品库或刚生成结果选图**、**可选勾选工作流参考图**；仅发给视觉 LLM，绝不污染工作流参考槽位。后端统一做去 EXIF 与可控缩放压缩（默认长边 `1536px` / JPEG `85`）。 |
| **交互与回填模式** | **单轮为主 + 快捷追问改词**（生成后可直接输入微调指令，自动带入本轮产出作为底稿发起轻量新一轮）；支持 **正向 + 负向双字段**（以及结构化 JSON）预览微调与按字段勾选「替换 / 追加」回填。 |
| **流式与防丢持久化** | 全程支持 **SSE 流式输出**（含思考过程折叠显示）。视觉反推记录进入现有任务表（`reverse` 分类，`provider="llm_api"`）；创作页提示词生成写入独立 `llm_generations` 表，发起即建库、页面刷新/断连后端仍跑完落库、主动取消保留已生成半截内容，并在**助手抽屉内历史**与**任务页独立「提示词」Tab**双入口可查。 |

---

## 2. 总体架构与核心不变量

### 2.1 系统协作与数据流

```mermaid
flowchart TB
    subgraph FE["前端 (web/src)"]
        SetUI["SettingsPage (通知与外部服务)<br/>LlmApiSettings 多渠道管理 + 默认指派 + 压缩配置"]
        CreateUI["CreatePage 提示词区 + CreateResults / GalleryViewer<br/>「AI 助手」按钮 / 「发给提示词助手」快捷入口"]
        Drawer["LlmPromptAssistantDrawer<br/>预设选择 + 指令 + 自由附图 + 流式预览 + 双字段回填 + 快捷追问 + 历史Tab"]
        PresetEd["LlmPresetEditorModal (酒馆式编排器)<br/>system/user/assistant 块 + 宏芯片 + 采样 + 提取规则 + Dry-Run"]
        RevModal["ImageReverseModal<br/>新增「LLM 视觉 API（免 GPU）」来源 + 反推预设"]
        JobsUI["JobsPage<br/>全部 / 创作 / 反推 / 提示词 筛选 + Token 明细 + 批量清理"]
    end

    subgraph CP["控制面后端 (api/app)"]
        LlmRoutes["llm_routes.py<br/>渠道CRUD / 预设CRUD / Dry-Run / 附图暂存 / 生成与SSE订阅"]
        CtxBuilder["llm_workflow_context.py<br/>提炼 {{workflow_context}} + 内置底模特征库 + 工作流备注"]
        PresetEng["llm_presets.py<br/>内置模板 + 宏渲染 + 多图挂载 + 输出清洗/双字段提取"]
        ImgPrep["llm_image_prep.py<br/>Pillow 校验 + 去EXIF + 长边缩放JPEG + 隐私缩略图"]
        LlmClient["integrations/openai_compat.py<br/>OpenAI兼容HTTP/SSE客户端 + SSRF围栏 + 脱敏"]
        Runner["llm_runner.py<br/>后台有界线程池 + 可重放SSE缓冲 + 断连续跑落库"]
        RevLlm["reverse_llm_runner.py<br/>接入 reverse_routes.py (provider=llm_api, 零CU)"]
    end

    subgraph Store["持久化与清理"]
        DB[("SQLite / Postgres<br/>llm_providers / llm_presets / llm_generations<br/>jobs (reverse+llm_api) / settings")]
        FS["本地私有存储 (纳入存储治理)<br/>llm-stage/ (临时附图用完即删)<br/>llm-thumbs/ & reverse-thumbs/ (400px去EXIF缩略图)"]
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

1. **零算力与零账本越界**：LLM 模块绝不调用 `InstanceService`、`Scheduler`、`admit_job` 或任何 Colab/CU 接口；所有输出均以文本/JSON 形式呈现，必须由用户在前端显式确认后回填表单，再自行提交生图/视频任务。
2. **凭据严格不出后端**：所有 API Key 与自定义认证 Header 均使用 [security.py](../../api/app/security.py) 的 `encrypt_secret`（Fernet + `ENCRYPTION_KEY`）加密落库；前端列表与编辑态仅接收脱敏掩码（如 `sk-****abcd`）与 `has_api_key: bool`；错误响应与日志强制做 Bearer/Key 脱敏。
3. **断连不浪费 Token**：创作页提示词生成采用「**先创建任务并启动后台执行器 → 再订阅可重放 SSE 流**」模型。若浏览器关闭、刷新或网络中断，后端继续完成上游流式接收并将完整结果与 Token 用量落库；仅当用户显式调用 `cancel` 接口时中止上游连接，并保存已接收的部分产出。
4. **原图隐私与磁盘克制**：临时上传/粘贴给提示词助手的图片仅存于隔离目录 `llm-stage/`，请求进入终态（或 TTL 过期）后立即物理删除；历史记录若需缩略图预览，仅保留 400px 去 EXIF 的私有 WebP 缩略图（响应头 `Cache-Control: private, no-store`），删除历史或执行存储治理时同步清理。
5. **工作流参考图硬隔离**：提示词助手里的「临时附图」与「作品库选图」仅参与 LLM 视觉请求，绝不写入 `CreatePage` 的 `selectedAssets`（ComfyUI 工作流输入槽位）。
6. **后处理永不静默丢内容**：当模型未按约定输出 XML 标签或合法 JSON 时，系统不报错丢弃生成结果，而是保留 `raw_output` 与 `thinking`，自动降级回填正文到正向预览框并给出温和提示。

---

## 3. 数据模型与持久化设计

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `project_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`）风格，新增 Alembic 迁移 `migrations/versions/0012_llm_assistant.py`。

### 3.1 新增表结构

#### 1. `llm_providers`（OpenAI 兼容渠道配置）
存储用户配置的多个 LLM 端点/模型档案，独立成表以支持增删改查与按 ID 引用：
- `id`：`str(64)`（如 `llmp_<uuid>`）
- `owner_id`：归属用户
- `state`：`"enabled"` / `"disabled"`
- `data`（JSON）：
  ```json
  {
    "name": "DeepSeek Chat",
    "base_url": "https://api.deepseek.com/v1",
    "url_mode": "auto_v1",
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
内置只读模板由代码维护（见第 6 节），仅用户新建或从内置模板复制修改的预设落库：
- `id`：`str(64)`（用户预设 `llmr_<uuid>`；内置模板使用保留前缀 `builtin:`，不可覆盖写库）
- `owner_id`：归属用户
- `state`：`"active"` / `"archived"`
- `data`（JSON）：完整预设结构（详见 6.1 节），包含 `name`、`description`、`scope`（`creation` / `reverse`）、`output_mode`、`provider_id`（可选绑定渠道，空则跟随全局默认）、`model_override`（可选）、`messages`（有序消息块数组）、`sampling`、`prefill_stitch`、`postprocess`、`based_on_builtin_id` 等。

#### 3. `llm_generations`（创作页提示词生成历史）
独立于 `GpuJobRow`，避免高频提示词迭代污染 GPU 调度与 CU 账本：
- `id`：`str(64)`（`llmg_<uuid>`）
- `owner_id`、`project_id`、`state`（`running` / `completed` / `cancelled` / `failed`）
- 索引：`(owner_id, created_at)`、`(owner_id, project_id, created_at)`
- `data`（JSON）：
  ```json
  {
    "workflow_id": "wf_xxx",
    "workflow_key": "krea2-moss-dual-t2i",
    "workflow_title": "Krea-2 + MOSS 双采文生图",
    "dialect": "natural",
    "provider_id": "llmp_xxx",
    "provider_name": "OpenRouter Gemini Flash",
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
        "asset_id": null,
        "thumb_relpath": "llm-thumbs/<owner_hash>/llmg_xxx_0.webp",
        "width": 1024,
        "height": 1536
      }
    ],
    "rendered_messages_preview": [...],
    "raw_output": "...",
    "thinking": "...",
    "parsed": {
      "positive": "...",
      "negative": "...",
      "json_output": null,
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
    "finished_at": "..."
  }
  ```
  > 注：`rendered_messages_preview` 仅存文本与图片占位描述，**绝不存 Base64 图片数据**，防止 SQLite 膨胀。

#### 4. `llm_temp_images`（或复用隔离目录 + 元数据表 `llm_stages`）
用于暂存提示词助手上传/粘贴的临时图片（30 分钟未绑定 TTL，绑定生成任务完成/失败/取消后立即物理删除原图）：
- 复用 [reverse_stage.py](../../api/app/reverse_stage.py) 的设计模式：文件放 `DATA_DIR/llm-stage/<owner_hash>/<stage_id>.bin`（权限 `0600`），启动自检与定时清理器清除孤儿暂存文件。

### 3.2 既有表/设置的轻量扩展

1. **全局 LLM 默认配置（存入现有 `settings` 表，key=`llm_assistant_settings`）**：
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
   - 在 [WorkflowMetadataEditor.tsx](../../web/src/components/WorkflowMetadataEditor.tsx) 对应的 `creation_workflow_prefs` 条目中增加可选字段 `llm_prompt_notes?: string`（上限 2000 字符），用于保存用户为某个特定工作流/底模总结的专属写词技巧，自动注入 `{{workflow_context}}`。
3. **视觉反推任务（复用现有 `GpuJobRow`）**：
   - 新增 `provider = "llm_api"`，在 `job.data.reverse` 中额外记录 `llm_provider_id`、`llm_provider_name`、`llm_model`、`llm_preset_id`、`llm_preset_name`、`thinking`、`usage`（token 明细），`cu_cost` 固定为 `0`。

---

## 4. OpenAI 兼容客户端、安全边界与图片预处理

### 4.1 OpenAI 兼容协议适配（`api/app/integrations/openai_compat.py`）

- **Endpoint 规范化**：
  - `url_mode = "auto_v1"`（默认）：若 `base_url` 未以 `/v1` 或 `/chat/completions` 结尾，自动拼接 `/v1/chat/completions` 与 `/v1/models`；若已含 `/v1` 则直接拼 `/chat/completions`。
  - `url_mode = "exact_prefix"`：应对非标准路径中转站（如 `/api/paas/v4`、`/openai`、`/v1beta/openai`），直接拼 `/chat/completions` 与 `/models`，不强行插 `/v1`。
- **流式与 Token 统计兼容**：
  - 请求体发送 `stream: true`，当 `supports_stream_usage=true` 时附带 `stream_options: {"include_usage": true}`；
  - 若上游返回 `400/422` 且报错提及 `stream_options`，自动降级去掉 `stream_options` 重试一次，并提示用户可关闭该选项；
  - 同时兼容标准 `delta.content` 与 DeepSeek/OpenRouter/vLLM 常见的 `delta.reasoning_content` / `delta.reasoning` 字段（独立归集到 `thinking` 通道推送，前端天然折叠显示）。
- **连接测试与模型拉取**：
  - `POST /api/settings/llm/providers/{id}/test`（或未保存草稿测试）：先尝试 `GET /models`（若失败再发极短 `max_tokens=1` 的 ping 请求验证真实鉴权与模型名可用性），返回延迟与可用模型列表供前端下拉选择。

### 4.2 网络与凭据安全边界

- **SSRF 防护**：
  - 仅允许 `http` / `https` 协议，禁止跟随 HTTP 重定向（`follow_redirects=False`）；
  - 始终阻断云元数据网段（`169.254.169.254/32`、`fd00:ec2::254` 等）与非法非单播地址；
  - **兼容自托管本地模型（Ollama / vLLM / LM Studio / 局域网 One-API）**：默认仅允许公网地址；通过环境变量 `LLM_ALLOW_PRIVATE_ENDPOINTS=1`（或 `LLM_ALLOWED_PRIVATE_HOSTS=127.0.0.1,host.docker.internal,192.168.1.0/24`）显式放行内网/本机端点，防止意外 SSRF 探测宿主机内网服务。
- **自定义 Header 过滤**：禁止覆盖 `Host`、`Content-Length`、`Transfer-Encoding`、`Connection`；包含 `authorization / key / token / secret / cookie` 的自定义 Header 全部加密存储且响应脱敏。
- **错误与日志脱敏**：复用 [hf_wd_tagger.py](../../api/app/integrations/hf_wd_tagger.py) 的脱敏思路，对上游错误体中的 `Bearer ...`、`sk-...` 及当前配置密钥做正则与精确替换，单条错误信息截断至 400 字符。

### 4.3 视觉图片预处理流水线（`api/app/llm_image_prep.py`）

- **硬安全校验**：单图上传上限 20 MiB，Pillow 解码前启用 `Image.MAX_IMAGE_PIXELS` 防解压炸弹，限制并发解码信号量（默认并发 4）。
- **标准化与压缩**：
  1. `ImageOps.exif_transpose()` 校正手机拍摄旋转方向；
  2. 彻底丢弃 EXIF / PNG 文本块元数据（避免把本地路径或旧元数据意外传给第三方 API）；
  3. 按配置 `image_max_edge`（可选 `1024 / 1536 / 2048 / 0(原图)`，默认 `1536`）等比缩小（不放大）；
  4. 含透明通道的图像默认铺白底转 `RGB`，以 JPEG（默认 `quality=85`）编码并输出 `data:image/jpeg;base64,...`；
  5. 为入库历史或反推任务同步生成一份 400px 低清私有 WebP 缩略图。
- **单次附图上限**：默认最多 4 张（可配置上限 6 张），防止请求体过大触发中转站 `413`。

---

## 5. 工作流档案提炼器（`{{workflow_context}}`）设计

后端新增 `api/app/llm_workflow_context.py`，根据当前选中的工作流 `manifest`、模型依赖表、用户当前参数值、已开启的固定提示词、LoRA 触发词以及 `CreationWorkflowPrefs.llm_prompt_notes`，提炼一份约 **150~350 tokens** 的高信噪比结构化工作流档案。

### 5.1 提炼内容清单

```text
[Workflow Profile]
- Title: Krea-2 + MOSS 双采文生图 (krea2-moss-dual-t2i)
- Modality: Text-to-Image (992x992, ratio 1:1)
- Base Models & Encoders:
  * UNET/Checkpoint: krea2_fp8.safetensors, moss_image_sft.safetensors
  * Text Encoder / CLIP: qwen3vl_4b_fp8_scaled.safetensors (type=krea2)
- Active LoRAs:
  * krea2-Cc-MJ-影视柔光 (strength 0.55)
  * krea2-Cc-MJ-风格滤镜 (strength 0.60)
  * Trigger words: (none)
- Exposed Prompt Slots:
  * positive: `prompt` (plain text)
  * negative: `negative_prompt` (plain text, optional)
  * structured_json: none
- Reference Image Slots: none
- Active Fixed Prompts (already auto-prepended/appended by Studio; avoid duplicating):
  * positive_prefix: ...
  * negative_suffix: ...
- Model Prompting Guide (built-in):
  * Natural language family (Krea-2 / MOSS / Qwen-VL encoder): prefer coherent descriptive English sentences covering subject, lighting, camera lens, material texture and composition; avoid Danbooru underscore tags, `@artist` prefixes, or heavy `(tag:1.4)` weight syntax.
- User Workflow Notes:
  * (from CreationWorkflowPrefs.llm_prompt_notes, if present)
```

关键智能判断点：
- **底模与编码器自动识别**：扫描 `workflow` 图中的 `CheckpointLoaderSimple`、`UNETLoader`、`DiffusionModelLoader*`、`CLIPLoader`、`DualCLIPLoader`、`LoraLoader*` 以及 Studio `manifest.models` / `model_dependencies`，同时提取文件名与 `type` 属性；
- **负向槽位真实性判断**：以 `manifest.parameters` 为准（而非只看节点图里有没有 `CLIPTextEncode`）。若 `manifest` 未暴露负向参数，或检测到典型无需负向的架构/低 CFG（如 `Flux` 且 `cfg <= 1.2`），档案中明确标注 `negative: unavailable (do not output <negative>)`；
- **JSON Schema 自动注入**：当存在 [json_prompt.py](../../api/app/gpu/json_prompt.py) 识别的结构化 JSON 参数时，把字段名、类型、说明及当前结构自动填入 `{{json_schema}}` 与 `{{workflow_context}}`；
- **内置常见底模提示词特征库**：维护一份轻量字典，按关键词匹配：
  - `Anima / Illustrious / NoobAI / Pony / SDXL / SD1.5`：Danbooru 标签系、层级排序、支持括号权重与负向质量词、`@artist` / `artist:` 习惯；
  - `Krea2 / MOSS / Flux / Qwen-Image / Z-Image / SD3`：自然语言长描述、镜头材质光影、不写 Booru 下划线和质量词堆砌；
  - `MiniMax H3 / Wan / HunyuanVideo`（视频系）：时序演变、主体动作、运镜（推/拉/摇/移/跟拍）、物理动态与环境音/氛围描述。

### 5.2 模板宏（Placeholders）完整清单

所有宏均采用 `{{macro_name}}` 语法，后端单遍非递归安全替换（防止用户输入里的 `{{...}}` 被二次展开注入）：

| 宏名称 | 适用场景 | 含义与展开行为 |
| :--- | :--- | :--- |
| `{{workflow_context}}` | 创作 | 完整提炼的工作流档案（推荐默认使用） |
| `{{workflow_models}}` | 创作 | 仅底模、Text Encoder 与 LoRA 清单 |
| `{{workflow_slots}}` | 创作 | 暴露的正负向槽位、参考图槽位与画幅 |
| `{{workflow_notes}}` | 创作 | 用户在工作流元数据中填写的专属提示词备注 |
| `{{workflow_raw_json}}` | 创作（可选） | 裁剪长默认文本后的精简 ComfyUI API JSON（默认不放进内置预设，按需选用） |
| `{{dialect}}` / `{{dialect_guide}}` | 创作 | 当前方言标识（`anima` / `natural`）及对应写法指南 |
| `{{lora_triggers}}` | 创作 | 当前勾选 LoRA 的触发词列表 |
| `{{fixed_prompts}}` | 创作 | 当前项目+工作流已生效的固定正/负向提示词 |
| `{{json_schema}}` | 创作 | 结构化 JSON 工作流的字段定义（非 JSON 工作流为空） |
| `{{current_prompt}}` | 创作 | 创作页主提示词框当前内容 |
| `{{current_negative_prompt}}` | 创作 | 创作页负向提示词框当前内容 |
| `{{attached_images_info}}` | 创作 / 反推 | 本次附带图片的编号与身份清单（如 `[图1 · 临时附图], [图2 · 工作流首帧]`） |
| `{{user_input}}` | 创作 / 反推 | 用户当次输入的想法、修改要求或补充说明 |
| `{{previous_positive}}` / `{{previous_negative}}` | 快捷追问 | 上一轮 LLM 生成的正/负向产出（仅追问微调时非空） |
| `{{output_style}}` / `{{output_style_instruction}}` | 反推 | 反推弹窗选择的目标输出风格及官方风格说明 |

> **空块清理约定**：支持极简可选段落标记或空宏自动折叠（例如无参考图、无固定提示词、非追问时自动省略对应标题行），避免发送空白字段干扰模型。

---

## 6. 酒馆式提示词预设引擎与内置预设库

### 6.1 预设数据结构 Schema

```json
{
  "id": "builtin:creation_smart_expand",
  "name": "默认 · 智能扩写（自动适配工作流）",
  "description": "自动读取底模、方言、正负向槽位与 JSON Schema，开箱即用。",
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
      "id": "blk_fewshot_u1",
      "name": "示例输入（可选开关）",
      "role": "user",
      "enabled": false,
      "attach_images": false,
      "content": "..."
    },
    {
      "id": "blk_fewshot_a1",
      "name": "示例输出（可选开关）",
      "role": "assistant",
      "enabled": false,
      "attach_images": false,
      "content": "..."
    },
    {
      "id": "blk_user_main",
      "name": "当前任务与用户输入",
      "role": "user",
      "enabled": true,
      "attach_images": true,
      "content": "Current positive prompt:\n{{current_prompt}}\n\nUser request:\n{{user_input}}"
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
  "postprocess": {
    "strip_think_tags": true,
    "positive_tag": "positive",
    "negative_tag": "negative",
    "custom_extract_regex": ""
  }
}
```

### 6.2 关键编排规则与边界处理

1. **视觉图片挂载规则**：
   - OpenAI 兼容视觉接口仅允许图片挂在 `user` 消息的 `content: [{type: "text", ...}, {type: "image_url", ...}]` 中；
   - 编辑器仅允许在 `role === "user"` 的块上勾选 `attach_images`（默认勾选最后一个含 `{{user_input}}` 的 `user` 块）；若用户未勾选任何块但本次上传了图片，运行时自动附加到**最后一条启用的 `user` 消息**；
   - 当挂有多张图时，在每张 `image_url` 前插入一个短文本分片 `"[Image 1: 临时参考图]"`，确保多图指代精准。
2. **末尾 `assistant` 预填（Prefill）与回拼**：
   - 中间层的 `user/assistant` 对作为 few-shot 通用支持；
   - 当最后一条启用的块为 `assistant` 且 `prefill_stitch=true` 时，后端在解析标签/JSON 前自动把该预填文本拼回上游返回文本头部；
   - 若目标渠道设置 `supports_prefill=false`，执行前给出明确提示（或由预设勾选“不兼容渠道自动跳过末尾预填”）。
3. **输出清洗、双字段提取与容错兜底**：
   - **思考过程分离**：优先采集上游 `reasoning_content`；若正文包含 `<think>...</think>` 且开启 `strip_think_tags`，剥离到 `thinking` 字段供折叠查看；
   - **`output_mode = "auto"` 动态判定**：若当前工作流为主 JSON 参数 → 走 `workflow_json` 解析；否则若暴露了负向槽位 → 走 `dual`；否则走 `single`；
   - **`dual` 解析顺序**：优先提取 `<positive>...</positive>` 与 `<negative>...</negative>`（或用户自定义标签名/正则）→ 若未命中但模型输出了含 `positive`/`negative` 键的 JSON 则自动兼容解析 → 若仍未命中，标记 `fallback_used=true` 并将清洗后的正文放入 `positive`，绝不丢弃结果；
   - **`workflow_json` 解析**：剥离 Markdown ` ```json ` 围栏并校验 JSON 合法性；解析失败时保留原文并提示用户手工微调。
4. **JSON 导入 / 导出**：
   - 支持导出单条或全部自定义预设为 `.json`（带 `format: "ccs-llm-preset"`, `schema_version: 1`，自动剥离 `provider_id` 或置空以免跨实例失效，绝不含任何密钥）；导入时做严格 Schema 校验与名称去重。

### 6.3 首批内置只读预设清单（8 套）

| 分组 | 预设 ID（`builtin:`） | 名称 | 核心定位与默认结构 |
| :--- | :--- | :--- | :--- |
| 创作 | `creation_smart_expand` | **默认 · 智能扩写（自动适配工作流）** | 注入 `{{workflow_context}}`，`output_mode=auto`，根据底模/槽位自动决定自然语言/Booru/JSON 与是否输出负向；支持附带任意图片参考。 |
| 创作 | `creation_anima_booru` | **Anima / Danbooru 标签专家** | 强化 Booru 标签分层、权重控制、画师/角色/服饰/镜头规范，内置精炼 `user/assistant` few-shot，输出 `<positive>` + `<negative>`。 |
| 创作 | `creation_natural_photo` | **自然语言 · 摄影与质感扩写** | 针对 Krea-2 / MOSS / Flux，输出画面感强的英文长句，强调光学镜头、布光、景深与材质细节。 |
| 创作 | `creation_video_motion` | **视频运镜与动态脚本** | 针对图生视频 / 首尾帧 / 多参考图视频，结合附带参考图重点编写主体动作演变、运镜轨迹与节奏。 |
| 创作 | `creation_targeted_edit` | **定向局部改写 / 看图修词** | 以 `{{current_prompt}}` / `{{previous_positive}}` 为底稿，结合用户指令或上传的“问题成图”只修正指定缺陷，严格保持其余元素不变。 |
| 创作 | `creation_workflow_json` | **结构化 JSON 工作流填充** | 强制按 `{{json_schema}}` 字段约束输出合法 JSON，不带多余解释文本。 |
| 反推 | `reverse_default` | **默认 · 通用视觉反推** | 注入 `{{output_style_instruction}}`，无缝兼容现有反推弹窗 5 种输出风格（含 `workflow_json`）。 |
| 反推 | `reverse_danbooru_pure` | **纯净 Danbooru 标签反推** | 面向二次元/插画图，输出去水、按重要度排序的逗号分隔 Danbooru 标签（含 few-shot 锚定格式）。 |

---

## 7. 视觉图片反推集成（复用 `reverse_routes.py`）

在现有 [reverse_routes.py](../../api/app/reverse_routes.py) 与 [reverse_hf_runner.py](../../api/app/reverse_hf_runner.py) 的架构上扩展第 4 种反推 Provider：

- **合约扩展**：
  - `Provider = Literal["mock", "colab", "hf_space", "llm_api"]`
  - `target_mode` 增加 `"llm_api"`
  - 新增常量 `LLM_API_SPEC = {"variant": "VARIANT_CLOUD", "accelerator": "LLM_API", "shape": "SHAPE_STANDARD"}`
  - `ReverseJob` 增加可选字段：`llm_provider_id: Id | None`、`llm_preset_id: Id | None`
- **零 GPU 确认流**：
  - 当用户在 [ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx) 选择「LLM 视觉 API（免 GPU）」时，无需选择 Google 账号、GPU 规格或 Colab 复用实例；仅展示所选视觉渠道/模型、反推预设与输出风格即可直接发起。
  - 若所选渠道 `supports_vision=false`，前端拦截并提示切换支持视觉的渠道。
- **执行与生命周期（`api/app/reverse_llm_runner.py`）**：
  - 复用有界并发执行池（如 `MAX_WORKERS=4`, `MAX_INFLIGHT_JOBS=16`）与 `cancel_event` 取消机制；
  - 读取 `reverse_stage.py` 暂存图 → `llm_image_prep.py` 压缩去 EXIF → 调用 `openai_compat.py`（支持流式更新任务阶段文本预览或完成后一次写入）→ 清理暂存原图并保留 400px 私有 WebP 缩略图；
  - 最终结果格式（`caption` / `tags` / `json_output`）与现有 `colab` VLM 反推 100% 同构，直接复用前端所有审阅、JSON 合并与一键回填逻辑。

---

## 8. API 契约与 SSE 协议

所有接口均受现有 Studio 登录鉴权保护（`current_user` / `admin`），新增路由模块 `api/app/llm_routes.py` 并在 [main.py](../../api/app/main.py) 注册。

### 8.1 渠道与全局默认配置（`/api/settings/llm/...`）

| 方法与路径 | 职责 |
| :--- | :--- |
| `GET /api/settings/llm/config` | 返回全局默认配置 + 所有渠道脱敏列表（不含明文 Key）+ 环境变量状态（是否允许内网端点） |
| `PATCH /api/settings/llm/defaults` | 更新默认文本/视觉渠道 ID、默认预设、图片压缩参数（`image_max_edge` / `image_jpeg_quality`） |
| `POST /api/settings/llm/providers` | 新增 OpenAI 兼容渠道（API Key / 敏感 Header 加密落库） |
| `PATCH /api/settings/llm/providers/{id}` | 修改渠道配置（留空 `api_key` 表示保持原加密值不变；传 `clear_api_key=true` 清空） |
| `DELETE /api/settings/llm/providers/{id}` | 删除渠道（自动清理失效的默认指向） |
| `POST /api/settings/llm/providers/test` | 连通性测试 + 拉取 `/models` 列表（支持传已有 `provider_id` 或未保存草稿测试） |

### 8.2 提示词预设管理（`/api/llm/presets/...`）

| 方法与路径 | 职责 |
| :--- | :--- |
| `GET /api/llm/presets?scope=creation\|reverse` | 返回内置只读预设 + 用户自定义预设列表 |
| `POST /api/llm/presets` | 新建自定义预设（或基于内置预设复制） |
| `PATCH /api/llm/presets/{id}` | 修改自定义预设（对 `builtin:*` 返回 `403`） |
| `DELETE /api/llm/presets/{id}` | 删除自定义预设 |
| `POST /api/llm/presets/import` / `GET /api/llm/presets/export` | 批量/单条 JSON 导入导出 |
| `POST /api/llm/presets/dry-run` | 给定 `preset`（可含未保存草稿）+ 当前创作上下文，返回渲染后的 `workflow_context` 与最终 `messages` JSON 预览 |

### 8.3 附图暂存、流式生成与历史管理（`/api/llm/...`）

| 方法与路径 | 职责 |
| :--- | :--- |
| `POST /api/llm/stage-image` | 上传/粘贴单张临时附图，校验并落盘至 `llm-stage/`，返回 `stage_id` 与基础尺寸 |
| `DELETE /api/llm/stage-image/{stage_id}` | 主动取消/移除未提交的临时附图 |
| `POST /api/llm/generations` | 创建提示词生成任务并在后台启动流式请求，立即返回 `{generation_id, state: "running"}`。<br>入参含：`project_id`、`workflow_id`、`preset_id`、`provider_id`(可选覆写)、`user_input`、`current_prompt`、`current_negative_prompt`、`params_snapshot`(含画幅/LoRA/CFG等)、`fixed_prompts`、`trigger_words`、`attached_images`(混合 `stage_id` / `asset_id` / `workflow_ref`)、`parent_generation_id`(快捷追问时传入) |
| `GET /api/llm/generations/{id}/stream` | **可重放 SSE 流**（`text/event-stream`）：若任务仍在运行，先补发已缓冲的 `thinking`/`content` 切片再持续推送实时增量；若已结束则直接发最终快照并关闭。<br>事件类型：`meta`、`thinking_delta`、`content_delta`、`parsed_preview`、`done`、`cancelled`、`error` |
| `POST /api/llm/generations/{id}/cancel` | 中止在途上游请求，落库已接收的部分产出并标记 `cancelled` |
| `GET /api/llm/generations` | 分页/筛选查询历史（支持 `project_id`、`workflow_key`、`q` 搜索、`state`） |
| `GET /api/llm/generations/{id}` | 获取单条生成完整详情（含 `raw_output`、`thinking`、`parsed`、`usage`、`rendered_messages_preview`） |
| `GET /api/llm/generations/{id}/thumbs/{index}` | 读取私有去元数据缩略图（鉴权 + `Cache-Control: private, no-store`） |
| `DELETE /api/llm/generations/{id}` / `POST /api/llm/generations/clear` | 单条删除或按条件批量清理历史，同步物理删除关联缩略图 |

---

## 9. 前端 UI 与交互设计

沿用现有桌面端宽屏 + 移动端响应式设计规范与主题变量（[gpu.module.css](../../web/src/gpu.module.css)）。

### 9.1 设置页：LLM 渠道管理（`web/src/components/LlmApiSettings.tsx`）
- 挂在 [SettingsPage.tsx](../../web/src/pages/SettingsPage.tsx) 的 **「通知与外部服务」** 分类下（与 `TelegramSettings`、`ImgBedSettings`、`HfReverseSettings` 并列）；
- 上部：默认指派区（默认文本生成渠道、默认视觉反推/看图渠道、默认图片压缩尺寸与质量）；
- 下部：渠道卡片列表（支持新增/编辑/启用停用/复制/删除），编辑弹窗内提供 Base URL、API Key、模型名输入框 + **「拉取模型」**与**「测试连接」**按钮 + 能力开关（支持视觉、支持末尾 Prefill、自定义 Header）。

### 9.2 创作页：提示词助手抽屉（`web/src/components/LlmPromptAssistantDrawer.tsx`）
- **入口**：
  1. [CreatePage.tsx](../../web/src/pages/CreatePage.tsx) 提示词卡片右上角（紧邻「图片反推」按钮）新增 **「AI 助手」** 按钮；
  2. [CreateResults.tsx](../../web/src/components/CreateResults.tsx) 与 [GalleryViewer.tsx](../../web/src/components/GalleryViewer.tsx) 新增快捷按钮 **「发给提示词助手」**，点击直接携带该图打开抽屉。
- **抽屉布局（桌面右侧宽抽屉 / 移动端全屏 Sheet）**：
  - **顶栏**：Tab 切换（`生成` / `历史记录`）、预设下拉选择 +「编辑预设」图标按钮、当前渠道/模型快捷切换徽标（若附带图片但当前是纯文本渠道，自动切至默认视觉渠道并提示）。
  - **工作流上下文折叠条**：一行紧凑胶囊展示已自动感知的底模、方言、正负向/JSON 槽位状态（点开可查看完整 `{{workflow_context}}` 摘要）。
  - **输入与附图区**：
    - 指令文本框（支持直接 `Ctrl+V` 粘贴图片）；
    - 附图条：已附图片缩略图带自动编号徽标（`图1`、`图2`…），支持「上传图片」「从作品库/刚生成选图」，以及当当前工作流挂有参考图时显示一键勾选「附带工作流参考图（N 张）」。
  - **流式输出与回填区**：
    - 顶部实时状态条（生成中动画 +「停止」按钮；完成后显示耗时与 `In / Out Token`）；
    - 可折叠「思考过程（Thinking）」与「原始输出」查看区；
    - **双字段结果预览区**：
      - `dual` 模式展示独立的「正向提示词」与「负向提示词」可编辑框（各带勾选开关，工作流无负向槽位时负向自动置灰并提示）；
      - `workflow_json` 模式展示格式化 JSON 预览与字段差异摘要；
      - 底部操作栏：**「替换回填」**、**「追加回填」**、**「存入提示词库」**。
    - **快捷追问改词栏**（结果生成后出现）：单行输入框（如“光影再暗一点，去掉背景路人”）+「基于此结果微调」按钮，点击后以当前结果作为 `parent_generation_id` 发起单轮追问，既省 token 又顺手迭代。
  - **历史记录 Tab**：展示当前项目（可切换全部）最近的提示词生成，点击任意一条即可切回结果区预览、一键重新回填或基于该版本继续追问。

### 9.3 酒馆式预设编辑器弹窗（`web/src/components/LlmPresetEditorModal.tsx`）
- 左侧栏：按 `创作助手 / 视觉反推` 分组的预设列表（内置模板带「内置」标签，点击「复制为自定义」即可编辑；顶部提供「新建」「导入 JSON」「导出 JSON」）。
- 右侧分栏：
  1. **基础与参数**：名称、适用分组、输出模式（`auto / dual / single / workflow_json`）、可选绑定渠道/模型、采样参数滑块（Temperature / Top-P / Max Tokens / Penalties）；
  2. **消息块编排器（Prompt Blocks）**：有序卡片列表，每张卡片含角色切换（`system / user / assistant`）、块名称、启用开关、上移/下移/删除、图片挂载开关（仅 `user` 块可选）、正文编辑框 + 底部**可点击插入的宏芯片条**（`{{workflow_context}}`、`{{current_prompt}}`、`{{user_input}}` 等）；
  3. **后处理与提取规则**：自动剔除 `<think>`、末尾预填回拼开关、正/负向提取标签名、可选自定义正则；
  4. **Dry-Run 预览按钮**：弹窗预览当前工作流下渲染后的真实 `messages` 结构与估算字符数。

### 9.4 任务页、工作流备注与存储治理联动
- **[JobsPage.tsx](../../web/src/pages/JobsPage.tsx)**：顶部筛选从 `全部 | 创作 | 反推` 扩展为 `全部 | 创作 | 反推 | 提示词`。「全部」视图默认仅展示 GPU 创作与反推任务（避免高频刷词淹没算力任务），切到「提示词」Tab 查看完整 `llm_generations` 列表（含项目筛选、搜索、Token 消耗与一键回填/清理）。
- **[WorkflowMetadataEditor.tsx](../../web/src/components/WorkflowMetadataEditor.tsx)**：增加「LLM 提示词备注（可选）」多行文本框，保存至 `CreationWorkflowPrefs.llm_prompt_notes`。
- **[local_storage.py](../../api/app/local_storage.py) 与 [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx)**：将 `llm-stage/`、`llm-thumbs/` 磁盘占用与 `llm_generations` 历史记录数纳入本地存储治理面板，支持安全清理。

---

## 10. 分阶段实施计划与测试验收清单

建议按 4 个独立可验证的里程碑推进，每阶段均可单独运行后端 `pytest` 与前端构建/单测：

| 阶段 | 核心交付 | 验收要点 |
| :--- | :--- | :--- |
| **M1：基础底座与渠道配置** | `0012_llm_assistant.py` 迁移、`db.py` 新表、`integrations/openai_compat.py`（SSRF + 加密 + SSE 流式 + 脱敏）、`llm_routes.py` 渠道与默认配置接口、`LlmApiSettings.tsx` 接入 `SettingsPage`。 | API Key 加密落库且接口不回传明文；SSRF 拦截私网/元数据 IP 且显式开关可放行本地 Ollama；Mock 上游测试连接与 `/models` 拉取通过。 |
| **M2：工作流档案、预设引擎与创作页助手** | `llm_workflow_context.py`（含底模特征库与 `llm_prompt_notes`）、`llm_presets.py`（8 套内置模板 + 宏渲染 + 双字段/JSON 提取 + Dry-Run + 导入导出）、`llm_runner.py`（断连续跑 + 可重放 SSE）、`LlmPromptAssistantDrawer.tsx`、`LlmPresetEditorModal.tsx`、`WorkflowMetadataEditor.tsx` 扩展。 | 创作页流式生成并双字段/JSON 回填；刷新页面后历史记录仍可找回完整产出与 Token；取消生成保留部分文本；快捷追问可基于上一轮产出连续微调；Dry-Run 准确展示渲染消息。 |
| **M3：自由附图与视觉反推整合** | `llm_image_prep.py`（Pillow 校验/去 EXIF/缩放压缩/隐私缩略图）、`/api/llm/stage-image`、多图编号挂载与 `CreateResults`/`GalleryViewer` 快捷入口、`reverse_llm_runner.py` 接入 `reverse_routes.py` 与 `ImageReverseModal.tsx`。 | 纯文生图工作流也可贴图/选图看图写词且不影响 ComfyUI 参考槽位；临时原图用完物理删除；反推弹窗选 `llm_api` 可零 CU 完成 5 种风格反推并进入任务页「反推」历史。 |
| **M4：任务页历史、存储治理与全量回归** | `JobsPage.tsx` 新增「提示词」Tab 与清理、`local_storage.py` + `LocalStorageGovernance.tsx` 纳入 `llm-stage`/`llm-thumbs`/`llm_generations`、完整单测与前端单测补齐。 | 任务页按项目筛选/搜索/删除提示词历史并联动删除缩略图；存储治理准确统计并清理；全套 `pytest` + `web` 构建与 `npm test` 全部通过。 |
