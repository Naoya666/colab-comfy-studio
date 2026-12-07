# `colab-studio-client`

Colab GPU Studio 的**独立轻量纯客户端包**，包含 Agent CLI（`ccs` / `studio-cli`）和本地 `stdio` MCP Server（`ccs-mcp` / `studio-mcp`）。

- **零后端依赖**：仅依赖 `httpx`、`pillow`、`mcp` 三个包（不安装 `fastapi` / `sqlalchemy` / `psycopg` 等服务端组件）。
- **跨服务器运行**：可在任何没有源码仓库的本地电脑或远程 VPS 上安装，通过 HTTPS + `STUDIO_API_TOKEN` 驱动远程 Colab GPU Studio。

## 安装（无需克隆完整仓库）

```bash
# 方式 A：直接从 Git 仓库子目录安装为全局命令
uv tool install "git+https://github.com/Naoya666/colab-comfy-studio.git#subdirectory=packages/studio-client"

# 方式 B：从打包好的 wheel 文件离线安装
uv tool install colab_studio_client-0.4.3-py3-none-any.whl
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

# 3. 启动本地 stdio MCP Server（默认 generate 档位 13 工具；admin + all 为 34 工具）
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
