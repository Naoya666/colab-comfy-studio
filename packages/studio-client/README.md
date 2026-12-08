# `colab-studio-client`

Colab GPU Studio 的**独立轻量纯客户端包**，包含 Agent CLI（`ccs` / `studio-cli`）和本地 `stdio` MCP Server（`ccs-mcp` / `studio-mcp`）。

- **零后端依赖**：仅依赖 `httpx`、`pillow`、`mcp` 三个包（不安装 `fastapi` / `sqlalchemy` / `psycopg` 等服务端组件）。
- **跨服务器运行**：可在任何没有源码仓库的本地电脑或远程 VPS 上安装，通过 HTTPS + `STUDIO_API_TOKEN` 驱动远程 Colab GPU Studio。

## 安装（无需克隆完整仓库）

```bash
# 方式 A：直接从 Git 仓库子目录安装为全局命令
uv tool install "git+https://github.com/Naoya666/colab-comfy-studio.git#subdirectory=packages/studio-client"

# 方式 B：从打包好的 wheel 文件离线安装
uv tool install colab_studio_client-0.4.4-py3-none-any.whl
```

升级到最新版本：

```bash
uv tool upgrade colab-studio-client
```

## 快速配置与使用

```bash
# 1. 保存远程 Studio 地址与 Token（写入 ~/.config/colab-comfy-studio/cli.json，权限 0600）
ccs config set --set-base-url "https://your-studio.example.com" --set-token "your-studio-api-token"

# 2. 验证连接
ccs status

# 3. 启动本地 stdio MCP Server（默认 generate 档位 13 工具；admin + all 为 35 工具）
ccs-mcp --profile admin --toolsets all
```

在 T3 Code / AGY CLI / Claude Desktop / Cursor 的 `mcp_config.json` 中指向安装好的 `ccs-mcp` 即可（通常是 `~/.local/bin/ccs-mcp`）：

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

## MCP 环境变量与响应防截断护栏

- `STUDIO_MCP_MAX_WAIT_SECONDS`：单次等待上限（默认 `300` 秒；长耗时工具如 `models_ingest`/`models_wait`/`workflow_smoke`/`job_status`/`native_start`/`native_prep`/`creation_test` 默认等待 `180` 秒，普通工具默认 `90` 秒，期间每 5 秒发送 MCP 进度心跳）。
- `STUDIO_MCP_MAX_RESPONSE_BYTES`：MCP 工具统一响应字节预算（默认 `12000` 字节，设为 `0` 关闭）。MCP 默认输出紧凑 JSON，列表工具（`workflow_list` / `models_list` / `job_list` / `instance_list` / `native_workflows_read`）内置分页与关键词过滤；任何工具响应超预算时会自动将完整 JSON 落盘至 `~/.cache/colab-comfy-studio/mcp-outputs/`（权限 `0600`，自动保留最近 50 份），并返回带 `_payload_guard` 元信息与 `full_output_path` 的合法精简 JSON，彻底避免宿主盲截断。
- `STUDIO_MCP_PRETTY_JSON=1`：可选开启缩进格式化 JSON 输出（默认紧凑输出以节省上下文）。
