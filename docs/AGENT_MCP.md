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
uv tool install colab_studio_client-0.4.4-py3-none-any.whl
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
| `readonly` | 只读查询：状态、账号、工作流/参数 Schema、模型盘点/搜索/解析、画廊、反推目录、任务与实例查询、原生排障（日志/队列/插件/节点） |
| `generate`（默认） | 含 `readonly` + 创作模式生图（`generate_run`）、图片反推（`image_reverse_run`）、取消任务（`job_cancel`） |
| `admin` | 含 `generate` + M1–M5 模型入库、原生 ComfyUI 启停/预热/运行/控制、工作流脚手架/导入/审核/冒烟/发布、中继 API 导出与授权、实例停止/域转移 |

### 工具组（`--toolsets` / `STUDIO_MCP_TOOLSETS`）

| 工具组 | 默认启用 | 覆盖场景 |
|---|---|---|
| `generate` | 是 | 日常生图、多模态看图预览、画廊检索、图片反推（WD14 / VLM）、任务与实例管理 |
| `native` | 否 | 原生 ComfyUI 启动、模型本地预热、直接跑图、无 SSH 排障（logs/queue/plugins/object_info）、画布工作流拉取与推送校验 |
| `onboarding` | 否 | M1 模型盘点去重与找源、M2 批量入库、M4 脚手架/草稿/审核/真实冒烟/发布、M3/M5 酒馆中继 API 模板导出与测试 |
| `all` | 否 | 一次启用 `generate,native,onboarding` 全部工具组 |

> 实际注册的工具取 **工具组 ∩ 权限档位** 的交集。例如默认 `--profile generate --toolsets generate` 仅暴露 **13 个精简工具**，显著节省上下文 Token；需要完整上架工作流时可切到 `--profile admin --toolsets all`（34 个工具）。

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

### 完整工作流上架模式（M1–M5 + 原生 ComfyUI）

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
   - `generate_run`、`job_status`、`asset_get`、`native_run`、`native_wait`、`workflow_smoke`、`relay_api_manage(native_test / creation_test)` 支持 `return_image="thumbnail"`（默认）或 `"none"`。
   - 自动使用 Pillow 生成长边不超过 `--image-max-dim`（默认 `1024`）的 WebP/JPEG 预览图作为 `ImageContent` 返回，单次最多内联 4 张，同时在 `structuredContent` 中返回原图尺寸、字节数、SHA-256 与本地落盘路径（传入 `out_dir` / `out_path` 时）。
2. **长耗时任务短等待 + 续等保护 + 进度通知**
   - GPU 抢卡、模型入库与生图默认采用短等待（`wait_seconds=45`），轮询过程通过 MCP `notifications/progress` 实时回传状态。
   - 若超时仍未结束，工具**不会抛错导致 Agent 盲目重提交**，而是返回 `timed_out: true`、`still_running: true` 与 `resume_hint`，引导调用 `job_status` / `native_wait` / `models_wait` 续等。
3. **工具标注（`ToolAnnotations`）**
   - 所有工具均标注 `readOnlyHint` / `destructiveHint` / `idempotentHint` / `openWorldHint`，客户端可自动放行只读工具、对花钱/破坏性操作弹出确认。
4. **密钥永久脱敏**
   - `relay_api_check` 与 `relay_api_manage` 始终对 `path_code` 和带 token 的中继 URL 执行脱敏，MCP 不提供明文读取密钥的开关。

---

## 4. MCP Tools / Resources / Prompts 速查

### Tools 分组一览

| 工具组 | 工具名 | 最低权限 | 说明 |
|---|---|---|---|
| `generate` | `studio_status` | `readonly` | 全局预检：健康、CU 预算/熔断、原生状态、在线实例 |
| `generate` | `studio_accounts_list` | `readonly` | 脱敏账号列表与空闲状态 |
| `generate` | `workflow_list` / `workflow_schema` | `readonly` | 工作流列表（摘要）与精确参数 Schema |
| `generate` | `generate_run` | `generate` | 创作模式生图（支持本地 `refs` 自动上传、热实例复用、`provider='mock'` 干跑） |
| `generate` | `job_list` / `job_status` | `readonly` | 任务列表、状态查询、续等与产物预览 |
| `generate` | `job_cancel` | `generate` | 取消排队/运行中的任务 |
| `generate` | `gallery_search` / `asset_get` | `readonly` | 画廊搜索与按 `asset_id` 看图/下载 |
| `generate` | `image_reverse_catalog` / `image_reverse_run` | `readonly` / `generate` | 图片反推目录与执行（默认免费 HF Space WD14，支持 Colab VLM 与内嵌元数据检测） |
| `generate` | `instance_list` / `instance_manage` | `readonly` / `admin` | 实例列表、停止与 `native ↔ creation` 域转移 |
| `native` | `native_status` / `native_diagnose` | `readonly` | 原生状态/遥测与无 SSH 排障（queue/logs/plugins/object_info/history） |
| `native` | `native_workflows_read` / `native_workflow_push` | `readonly` / `admin` | 列出/拉取/推送画布工作流并做 SHA-256 回读校验 |
| `native` | `native_start` / `native_prep` / `native_run` / `native_wait` / `native_control` | `admin`（`native_wait` 为 `readonly`） | 原生 ComfyUI 全生命周期与直接跑图 |
| `onboarding` | `models_list` / `models_inspect` / `models_search_resolve` / `models_wait` | `readonly` | M1 模型盘点（精确 + 模糊重复检测）、搜索/验链与并发等待 |
| `onboarding` | `models_ingest` | `admin` | M2 单条/批量模型入库、重试准备与取消下载任务 |
| `onboarding` | `workflow_scaffold` / `workflow_draft_manage` / `workflow_review_publish` / `workflow_smoke` | `admin` | M4 脚手架、原地更新/校验、审核、真实 GPU 冒烟与发布 |
| `onboarding` | `relay_api_check` / `relay_api_manage` | `readonly` / `admin` | M3/M5 原生与创作中继酒馆 API 校验、模板导出、Key 授权、预热与实测 |

### Resources（只读上下文 URI）

- `studio://status`：全局预检状态
- `studio://workflows`：已发布工作流摘要
- `studio://workflows/{workflow_key}/schema`：指定工作流参数 Schema
- `studio://models`：模型库摘要与统计
- `studio://accounts`：脱敏账号与空闲实例统计
- `studio://instances`：活跃 GPU 实例列表
- `studio://reverse/catalog`：图片反推模型目录与 HF Space 配置

### Prompts（内置 SOP 模板）

- `studio_generate_workflow`：日常生图防烧卡预检与看图迭代 SOP
- `studio_image_reverse_and_regen`：参考图反推提示词与再生成 SOP
- `studio_onboard_m1_models`：M1 模型盘点、去重与四段式确认表 SOP
- `studio_onboard_m3_native`：M3 原生 ComfyUI 跑通与原生中继酒馆 API SOP
- `studio_onboard_m4_creation`：M4 创作模式脚手架、核心节点等价替换对照、冒烟与发布 SOP
- `studio_onboard_m5_creation_api`：M5 创作中继酒馆 API 导出、唯一匹配校验与实测 SOP
