# Agent CLI 与 Skill 接入指南（`ccs`）

面向 **T3 Code / Codex CLI / AGY CLI** 等终端 Coding Agent 的官方轻量 CLI（`ccs` / `studio-cli`）与配套 Skill，全程通过 HTTPS + `STUDIO_API_TOKEN` 驱动，无需 SSH 登录宿主机。

> - **无源码机器独立安装**：CLI 与 MCP Server 已拆分为独立轻量包 [packages/studio-client](../packages/studio-client/README.md)（仅依赖 `httpx` / `pillow` / `mcp`），可在任意远程 VPS 一行安装：`uv tool install "git+https://github.com/Naoya666/colab-comfy-studio.git#subdirectory=packages/studio-client"`。
> - **MCP 协议接入**：如需在 **T3 Code (AGY) / Claude Desktop / Cursor** 等客户端中以标准 MCP 协议接入，请参阅 [Agent MCP 接入指南](./AGENT_MCP.md)（入口：`ccs-mcp` 或 `ccs mcp`）。

## 1. 配置连接

任选以下一种方式配置地址与 `STUDIO_API_TOKEN`：

```bash
# 方式 A：环境变量
export STUDIO_BASE_URL="https://your-studio.example.com"
export STUDIO_API_TOKEN="your-studio-api-token"

# 方式 B：保存到本机配置文件（权限自动设为 0600，~/.config/colab-comfy-studio/cli.json）
uv run ccs config set --set-base-url "https://your-studio.example.com" --set-token "your-studio-api-token"
```

验证连接与全局状态（健康、CU 用量、在线实例、原生 ComfyUI 状态）：

```bash
uv run ccs status
```

> CLI 标准输出始终为结构化 JSON，轮询进度打印到 `stderr`，方便 Agent 直接解析且不污染输出。

## 2. 配套 Skills

仓库内置两份通用 `SKILL.md`（位于 `.agents/skills/`，可直接使用或软链到 Codex / AGY / T3 Code 的全局 skills 目录）：

- [studio-workflow-onboarding](../.agents/skills/studio-workflow-onboarding/SKILL.md)：覆盖 3 个可独立叫停的里程碑（v2 统一原生架构）：
  - **M1**：模型盘点、库内去重（含疑似同款检测）与 HF/Civitai 找源汇总（零下载、零 GPU，暂停等确认）
  - **M2**：模型批量入库（零 GPU）
  - **M3**：原生 ComfyUI 跑通基准图 + 画布工作流交付 + **原生中继酒馆 API** 生成、校验与实测
- [studio-generate](../.agents/skills/studio-generate/SKILL.md)：原生 ComfyUI 与原生中继酒馆 API 生图、热实例复用、模型预热、画廊检索、图片反推与看图迭代。

## 3. 常用命令速查

| 阶段 / 场景 | 常用命令 |
|---|---|
| 全局预检 | `uv run ccs status`、`accounts list --idle-only` |
| 原生快捷创作（推荐日常生图） | `uv run ccs create schema demo.json`、`create run demo.json --set positive="..." --image image=./ref.png --prep --out ./out`、`create status <pid> --wait`、`create fixed-prompts` / `create presets` |
| 15 套内置原生预设 | `uv run ccs native presets list`、`native presets import <preset_id>` |
| M1 模型盘点与去重 | `uv run ccs models list --field filename --field trigger_words`、`models inspect wf.json`（内置含中文/UTF-8 十六进制编码同款模糊去重）、`models search <词>`、`models resolve <url>`、`models drive-usage` |
| M2 模型入库与维护 | `uv run ccs models add --url <url> --type loras --wait`、`models check <id>`、`models update <id> ...`、`models delete <id>` |
| M3 原生跑通 | `uv run ccs native start --gpu L4 --storage local --wait`、`native status --wait`（等待进行中的开机任务就绪）、`native prep wf.json --wait`（或 `--ref comfy:demo.json`）、`native run wf.json --prep --out ./out` |
| M3 离线/在线工作流管理与绑定 | `native workflows list [--offline]`、`pull`、`push <canvas.json> --api-file <api.json> --category <分类> --cover-asset-id native:<id> --overwrite --sync-local`（一步推送 + 绑定 API + 写分类/封面）、`import <file-or-url>`、`bind-api <canvas.json> --from-output native:<id>`、`unbind-api`、`export-tavern <path>`、`prefs get/patch`、`action archive/restore/trash` |
| 原生排障与存储/工作区运维 | `native wait <prompt_id> --out ./out`、`native queue`、`native interrupt`、`native plugins`、`native logs --tail 200`、`native storage status/cleanup`、`native workspace overview/plugins/clean-env-cache/clean-orphans` |
| M3 原生中继酒馆 API | `uv run ccs native-api template wf.json -o st-native.json`、`native-api check st-native.json`、`native-api test st-native.json --out ./out`、`native-api keys create/update/revoke` |
| 画廊筛选、提取与管理 | `uv run ccs gallery --q <词> --start-date 2026-12-01 --origin create --limit 20 --offset 0`、`gen download native:<id> -o ./out.png`、`gen workflow native:<id> -o ./wf.json`、`gen favorite native:<id> --on`、`gen delete native:<id>`、`gen backfill` |
| 图片反推 | `uv run ccs reverse catalog --provider hf_space\|llm_api\|colab`、`reverse run --file ./a.png --provider llm_api --wait`（亦支持 `--asset-id native:<id>`） |
| 实例管理 | `uv run ccs instances list`、`instances stop <id>` |
