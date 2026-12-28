# v0.6.1 更新说明

本版为原生 ComfyUI 新增**官方 Colab REST API 抢卡通道（`colab_rest`）**，提供独立 REST OAuth 账号授权、CLI/REST 跨通道运行时对账与只读回收、基于持久化配额账本的多账号轮询与限流退避，以及 Web UI、独立 CLI（`ccs`）与 MCP 工具全链路支持，并包含若干稳定性与移动端 UI 修复。

## 升级前说明

**升级前请先确认活跃原生实例的文件已同步到 Drive，正常停止实例并备份数据库。**

- 本版新增 Alembic 数据库迁移 `0022_colab_rest_quota_events`（创建 `colab_rest_quota_events` 配额事件账本表及相关索引），升级启动前请务必执行 `alembic upgrade head`。
- 原生 ComfyUI 默认抢卡通道仍为 `colab_cli`（Colab CLI 隧道），已有账号、CLI 隧道模式与历史配置完全向后兼容；如需启用官方 REST API 通道，请在账号管理中为对应账号补充绑定 `colab_rest` 凭证。

## 主要变化

- **官方 Colab REST 账号授权与共享 OAuth 护栏**：支持按用途独立绑定、探测健康状态与解绑官方 Colab REST OAuth 凭证，严格校验 Google `sub` 身份一致性，并在凭证变更、远端吊销与活跃租约存在时保护共享 Drive 授权与运行中实例。
- **跨通道运行时对账与只读回收清理**：持久化租约的 `allocation_channel` 与代理主机哈希，合并 REST 与 CLI 运行时清单以识别跨通道匹配、避免双开；保持 REST 回收探测为只读检查，确保正常停机与双端清理顺畅收口。
- **REST 配额账本、渐进限流退避与多账号轮询（Alembic `0022_colab_rest_quota_events`）**：串行化 REST 预占并记录发包边界与终态回写，支持项目级与用户级限流识别及渐进冷却、单任务与单账号尝试预算、多账号按可用项目优先轮询、首次创建前等待倒计时透出，以及待命原机引导重试与明确拒单 404 保护。
- **Web UI、CLI 与 MCP 全链路接入**：在 Web 端新增官方 REST 凭证绑定、原生页 `CLI / REST` 抢卡通道切换（待命重试期间自动锁定原通道）以及分离的 CLI / REST 抢卡与配额设置面板；独立客户端同步升级至 `0.6.1`，在 `StudioClient`、`ccs` CLI（`--channel cli|rest`、`native quota`）与 MCP 工具中完整透出通道选择与 REST 配额摘要。
- **稳定性与移动端体验修复**：为 Colab 代理刷新过程中的可重试传输与上游瞬态错误增加 MCP 侧重试（对认证与身份错误保持 fail-closed），并修复移动端接管账号行标签异常伸缩的布局问题。

## 安装与升级

使用 Docker Compose 的用户请在现有 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.6.1`，确认 Compose 使用该变量，再执行以下命令。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

从源码构建镜像时，检出 `v0.6.1`，用 `docker compose build` 替代拉取步骤。直接运行生产环境 API 且未使用一体化启动器的用户，请先运行 `python scripts/build_prompt_index.py`，或配置 `PROMPT_LIBRARY_SQLITE_PATH` 指向已构建的索引。

如需更新独立 CLI/MCP 客户端，下载本次发布的 wheel 后执行以下命令。

```bash
uv tool install --force ./colab_studio_client-0.6.1-py3-none-any.whl
```
