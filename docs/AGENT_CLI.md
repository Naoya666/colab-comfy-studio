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

- [studio-workflow-onboarding](/.agents/skills/studio-workflow-onboarding/SKILL.md)：覆盖 5 个可独立叫停的里程碑：
  - **M1**：模型盘点、库内去重（含疑似同款检测）与 HF/Civitai 找源汇总（零下载、零 GPU，暂停等确认）
  - **M2**：模型批量入库（零 GPU）
  - **M3**：原生 ComfyUI 跑通基准图 + **原生中继酒馆 API** 生成、校验与实测（高频主产线）
  - **M4**：创作模式脚手架 `scaffold` + 非白名单节点官方核心节点等价替换（热原生同 seed 视觉对照）+ 原地更新草稿 + 审核/真实冒烟/发布
  - **M5**：**创作中继酒馆 API** 模板导出、唯一匹配校验、Key 授权与实测
- [studio-generate](/.agents/skills/studio-generate/SKILL.md)：日常创作模式与原生 ComfyUI 生图、热实例复用、本地参考图自动上传绑定、产物拉取与看图迭代。

## 3. 常用命令速查

| 阶段 / 场景 | 常用命令 |
|---|---|
| 全局预检 | `uv run ccs status` |
| M1 模型盘点与去重 | `uv run ccs models inspect wf.json`、`models search <词>`、`models resolve <url>` |
| M2 模型入库 | `uv run ccs models add --url <url> --type loras --wait` |
| M3 原生跑通 | `uv run ccs native start --gpu L4 --storage local --wait`、`native prep wf.json --wait`（或 `--ref comfy:demo.json`）、`native run wf.json --prep --out ./out` |
| M3 原生工作流与续等/排障 | `native workflows list/pull/push`、`native wait <prompt_id> --out ./out`、`native queue`、`native interrupt`、`native plugins`、`native logs --tail 200` |
| M3 原生中继酒馆 API | `uv run ccs native-api template wf.json -o st-native.json`、`native-api check st-native.json`、`native-api test st-native.json --out ./out` |
| M4 创作模式脚手架 | `uv run ccs workflow scaffold wf.json --from-native --key my-wf --model-id my-model -o draft.json` |
| M4 草稿迭代与发布 | `uv run ccs workflow upsert draft.json`、`workflow review <id>`、`workflow smoke <id> --gpu L4 --wait --out ./smoke`、`workflow publish <id> --smoke-job <job_id>` |
| M5 创作中继酒馆 API | `uv run ccs creation-api export <id> -o st-creation.json`、`creation-api check st-creation.json --substitute`、`creation-api test st-creation.json --workflow-id <id> --out ./out` |
| 日常生图 | `uv run ccs gen run <workflow_key> --prompt "..." --ref ref_1=./a.png --wait --out ./out` |
| 实例域转移 | `uv run ccs instances list`、`instances transfer <id> --target creation --preview` |
