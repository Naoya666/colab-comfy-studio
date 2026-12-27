# Agent MCP 接入指南（`ccs-mcp` / `ccs mcp`）

面向 **Claude Desktop / Cursor / Codex CLI / AGY CLI / T3 Code** 等本地 MCP 客户端的官方 `stdio` MCP Server（`ccs-mcp` / `studio-mcp` / `ccs mcp`），已打包为独立轻量纯客户端包 [packages/studio-client](../packages/studio-client/README.md)（`colab-studio-client`，仅依赖 `httpx` / `pillow` / `mcp`），通过 HTTPS + `STUDIO_API_TOKEN` 驱动 Colab GPU Studio，无需 SSH 登录宿主机，也不需要在 Agent 机器上克隆完整仓库。

> 注意：MCP Server 位于 [mcp_server.py](../packages/studio-client/src/colab_studio_client/mcp_server.py)（[api/app/mcp_server.py](../api/app/mcp_server.py) 为兼容透传层），与底层调用 Google Colab 官方远端执行环境的客户端适配器 [gpu/mcp.py](../api/app/gpu/mcp.py) 完全独立。

---

## 1. 安装与快速配置

### 方式 A：在无源码仓库的电脑 / 远程 VPS 上独立安装（推荐）

只需装 `colab-studio-client` 轻量包（不含 FastAPI / SQLAlchemy / 数据库等后端依赖）：

```bash
# 直接从 Git 仓库子目录安装为全局命令 ccs / ccs-mcp
uv tool install "git+https://github.com/Naoya666/colab-comfy-studio.git#subdirectory=packages/studio-client"

# 或从构建好的 wheel 离线安装（可通过 uv build --package colab-studio-client 构建）
uv tool install colab_studio_client-0.6.0-py3-none-any.whl
```

然后配置远程 Studio 地址与 Token（写入 `~/.config/colab-comfy-studio/cli.json`，权限自动设为 `0600`）：

```bash
ccs config set \
  --set-base-url "https://your-studio.example.com" \
  --set-token "your-studio-api-token"
```

### 方式 B：在已有源码仓库的本机直接使用

MCP Server 默认读取与 `ccs` CLI 相同的连接配置（优先级：命令行参数 > 环境变量 > `~/.config/colab-comfy-studio/cli.json`）：

```bash
# 如已配置过 ccs，无需重复配置：
uv run ccs config set \
  --set-base-url "https://your-studio.example.com" \
  --set-token "your-studio-api-token"
```

### 权限档位（`--profile` / `STUDIO_MCP_PROFILE`）

| 档位 | 说明 |
|---|---|
| `readonly` | 只读查询：状态、账号、离线/在线工作流列表与内容、快捷创作 Schema、15 套内置预设、原生作品画廊与 PNG 工作流提取、反推目录、任务与实例查询、原生排障与存储概览、模型盘点/搜索/解析 |
| `generate`（默认） | 含 `readonly` + 原生开机（`native_start`）、快捷创作生图与续等（`native_create_run`，含参考图上传与按需模型预热）、画廊收藏/转参考图（`gallery_manage`）、图片反推（`image_reverse_run`）、取消任务（`job_cancel`） |
| `admin` | 含 `generate` + M1–M3 模型入库与运维、原始图直跑/预热（`native_run`/`native_prep`）、工作流导入/推送/预设导入/API 绑定/Prefs/回收站（`native_workflow_push`/`native_workflow_manage`）、快捷创作固定提示词与预设配置（`native_create_config`）、原生控制与 SSD/工作区清理（`native_control`）、画廊删除与归因回填、原生中继酒馆 API 模板/测试/Key 管理（`relay_api_manage`）、实例停止（`instance_manage`） |

### 工具组（`--toolsets` / `STUDIO_MCP_TOOLSETS`）

| 工具组 | 默认启用 | 覆盖场景 |
|---|---|---|
| `generate` | 是 | 日常生图闭环：全局预检、账号查询、原生开机与状态、离线/在线工作流浏览与快捷创作 Schema/表单出图、多模态看图预览、原生作品画廊高级筛选/管理与 PNG 提取工作流、图片反推（HF Space WD14 / LLM Vision API / Colab VLM）、任务与实例管理 |
| `native` | 否 | 底层原生 ComfyUI 原始 API 图执行与预热、无 SSH 排障与 SSD/工作区概览、工作流导入/绑定 API/内置预设导入/Prefs/回收站、快捷创作固定提示词与参数预设配置、实例控制与存储/插件/缓存清理 |
| `onboarding` | 否 | M1 模型盘点去重与找源、M2 批量入库与校验/更新/删除、M3 原生酒馆中继 API 模板导出、Key 授权管理与实测 |
| `all` | 否 | 一次启用 `generate,native,onboarding` 全部工具组 |

> 实际注册的工具取 **工具组 ∩ 权限档位** 的交集。默认 `--profile generate --toolsets generate` 暴露 16 个日常生图与反推工具（开箱即用冷/热原生生图闭环），需要完整工作流上架、底层排障与模型入库时可切到 `--profile admin --toolsets all`（33 工具）。

---

## 2. 客户端配置示例

### 无源码 VPS / 全局安装后的配置（`uv tool install`）

适用于 T3 Code（AGY CLI）、独立 `agy`、Claude Desktop、Cursor 等（无需克隆仓库，直接指向 `~/.local/bin/ccs-mcp`）：

```json
{
  "mcpServers": {
    "colab-gpu-studio": {
      "command": "/home/<user>/.local/bin/ccs-mcp",
      "args": ["--profile", "admin", "--toolsets", "all"]
    }
  }
}
```

> **T3 Code + AGY CLI 路径提示**：T3 Code 会为 Antigravity provider 维护独立配置目录 `~/.t3/userdata/providers/antigravity/<hash>/config/mcp_config.json`（终端独立 `agy` 读 `~/.gemini/config/mcp_config.json`）。写入后在 T3 Code 新开一个 Thread 即可自动生效。

### Claude Desktop / Cursor（本机源码目录模式，日常生图默认配置）

```json
{
  "mcpServers": {
    "colab-gpu-studio": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/colab-comfy-studio",
        "run",
        "ccs-mcp",
        "--profile",
        "generate",
        "--toolsets",
        "generate"
      ],
      "env": {
        "STUDIO_BASE_URL": "https://your-studio.example.com",
        "STUDIO_API_TOKEN": "your-studio-api-token"
      }
    }
  }
}
```

### 完整原生生图与工作流上架模式（M1–M3 + 原生 ComfyUI）

将上述 `args` 中的参数改为：

```json
"args": [
  "--directory",
  "/path/to/colab-comfy-studio",
  "run",
  "ccs-mcp",
  "--profile",
  "admin",
  "--toolsets",
  "all"
]
```

也可以通过 `ccs mcp` 子命令启动，参数完全一致：

```bash
uv run ccs mcp --profile admin --toolsets all --image-max-dim 1024
```

---

## 3. 核心设计特性

1. **多模态内联看图（`ImageContent` + 缩略图限流）**
   - `job_status`、`asset_get`、`native_create_run`、`native_run`、`native_wait`、`relay_api_manage(native_test)` 支持 `return_image="thumbnail"`（默认）或 `"none"`。
   - 自动使用 Pillow 生成长边不超过 `--image-max-dim`（默认 `1024`）的 WebP/JPEG 预览图作为 `ImageContent` 返回，单次最多内联 4 张，同时在 `structuredContent` 中返回原图尺寸、字节数、SHA-256 与本地落盘路径（传入 `out_dir` / `out_path` 时）。
2. **长耗时任务短等待 + 续等保护 + 进度通知**
   - 普通生图/反推工具默认等待 `90s`，长耗时工具（`models_ingest`/`models_wait`/`job_status`/`native_start`/`native_prep`）默认等待 `180s`（上限 `300s`，可通过 `STUDIO_MCP_MAX_WAIT_SECONDS` 调整），轮询过程通过 MCP `notifications/progress` 实时回传状态。
   - 若超时仍未结束，工具**不会抛错导致 Agent 盲目重提交**，而是返回 `timed_out: true`、`still_running: true` 与 `resume_hint`，引导调用 `job_status` / `native_create_run(action='wait', prompt_ids=...)` / `native_wait` / `models_wait` 续等。
3. **工具标注（`ToolAnnotations`）**
   - 所有工具均标注 `readOnlyHint` / `destructiveHint` / `idempotentHint` / `openWorldHint`，客户端可自动放行只读工具、对花钱/破坏性操作弹出确认。
4. **密钥脱敏策略**
   - `relay_api_check` 始终对 `path_code` 和带 token 的中继 URL 执行脱敏；仅 `admin` 档位的 `relay_api_manage(action='key_create')` 在创建新 Key 时一次性返回该 Key 的初始 token。

---

## 4. MCP Tools / Resources / Prompts 速查

### Tools 分组一览

| 工具组 | 工具名 | 最低权限 | 说明 |
|---|---|---|---|
| `generate` | `studio_status` | `readonly` | 全局预检：健康、CU 预算/熔断、原生状态与 `allocation_channel`、官方 REST 通道配额汇总（`rest_channels`）、在线实例 |
| `generate` | `studio_accounts_list` | `readonly` | 脱敏账号列表、官方 REST API 绑定状态/估算配额与空闲状态 |
| `generate` | `job_list` / `job_status` | `readonly` | 任务列表、状态查询、续等与产物预览 |
| `generate` | `job_cancel` | `generate` | 取消排队/运行中的任务 |
| `generate` | `gallery_search` / `asset_get` / `gallery_manage` | `readonly` / `generate`（删除与回填需 `admin`） | 原生作品画廊真分页与多维筛选（日期/来源/工作流/收藏/媒体类型）、看图与 PNG 工作流提取、收藏/转参考图/删除/归因回填 |
| `generate` | `image_reverse_catalog` / `image_reverse_run` | `readonly` / `generate` | 图片反推目录与执行（默认免费 HF Space WD14，支持 `llm_api` 自动选 `llm-api-vision` 与渠道/预设参数、Colab VLM，兼容 `native:<file_id>`） |
| `generate` | `instance_list` / `instance_manage` | `readonly` / `admin` | 实例列表与停止 |
| `generate` / `native` | `native_status` / `native_workflows_read` / `native_create_schema` | `readonly` | 原生状态/遥测（含 `allocation_channel` 与 `rest_quota_summary`，支持 `wait_until_ready=True` 直接等待开机就绪）、在线与离线工作流浏览/拉取/指纹/内置预设/工作区概览/酒馆导出/URL 解析、快捷创作表单 Schema |
| `generate` / `native` | `native_start` / `native_create_run` | `generate` | 启动原生 ComfyUI（支持显式 `channel='cli'\|'rest'` 双通道切换，REST 锁定所选 GPU 不做升降配；含多账号策略与 standby 复用）与原生快捷创作一站式出图/参考图上传/模型预热/续等/中断 |
| `native` | `native_diagnose` / `native_api_to_canvas` / `native_wait` | `readonly` | 无 SSH 排障（queue/logs/plugins/object_info/history/storage/workspace）、API 转画布与 prompt 续等 |
| `native` | `native_prep` / `native_run` | `admin` | 原生本地 SSD 模型预热与原始 ComfyUI API 图直跑 |
| `native` | `native_workflow_push` / `native_workflow_manage` / `native_create_config` | `admin` | 在线/离线工作流一步推送（可同时绑定 `api_file_path`、分类与封面）、导入、15 套内置预设一键导入、API 绑定/解绑（含历史 PNG 提取绑定）、Prefs、回收站、快捷创作固定提示词与参数预设 |
| `native` | `native_control` | `admin` | 清显存、中断、队列清理、重启、本地 SSD 清理、工作区插件运维/回滚、环境缓存与孤立对象清理 |
| `onboarding` | `models_list` / `models_inspect` / `models_search_resolve` / `models_wait` | `readonly` | M1 模型盘点（支持 `fields=[...]` 精简字段投影、精确 + CJK/UTF-8 十六进制模糊重复检测、Drive 用量）、搜索/验链与并发等待 |
| `onboarding` | `models_ingest` | `admin` | M2 单条/批量模型入库、重试准备、取消任务、安全去重、远端校验、元数据更新与删除 |
| `onboarding` | `relay_api_check` / `relay_api_manage` | `readonly` / `admin` | M3 原生中继酒馆 API 校验、模板导出、API Key 创建/更新/撤销与实测（`native_test` 支持 `seed_str` 无损传递超过 53 位精度的大整数种子） |

### Resources（只读上下文 URI）

- `studio://status`：全局预检状态
- `studio://models`：模型库摘要与统计
- `studio://accounts`：脱敏账号与空闲实例统计
- `studio://instances`：活跃 GPU 实例列表
- `studio://reverse/catalog`：图片反推模型目录与 HF Space 配置
- `studio://native/workflows`：离线可用的原生 Drive 工作流与工作区概览
- `studio://native/presets`：15 套零插件内置原生工作流预设及安装状态

### Prompts（内置 SOP 模板）

- `studio_generate_workflow`：原生快捷创作日常生图防烧卡预检与看图迭代 SOP
- `studio_image_reverse_and_regen`：参考图反推提示词（含 `llm_api` 与 `native:<file_id>`）与再生成 SOP
- `studio_onboard_m1_models`：M1 模型盘点、去重与四段式确认表 SOP
- `studio_onboard_m3_native`：M3 原生 ComfyUI 跑通、画布交付/API 绑定与原生中继酒馆 API SOP
