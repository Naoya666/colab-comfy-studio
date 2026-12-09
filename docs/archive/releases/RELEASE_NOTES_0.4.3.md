# v0.4.3 更新说明

`v0.4.3` 带来 **独立 `colab-studio-client` 包与本地 stdio MCP 服务（`ccs-mcp`）**、**Native 本地磁盘自动 LRU 淘汰与手动清理管理**、**按账号细粒度算力规格分配控制**，并全面加固了 **CU 异常扣额隔离、Native SSH 余额核验重试、模型依赖/工作流指纹检测** 及多项发布前审计问题。

> **升级提示**：本版本从 `v0.4.2` / `v0.4.1` / `v0.4.0` 升级**无新增数据库迁移**，拉取镜像重启即可平滑升级（若从 `v0.3.x` 或更早版本跨版本升级，仍需在重启后执行 `alembic upgrade head`）。

---

## 核心更新

### 1. 独立 `colab-studio-client` 与本地 MCP 服务（`ccs-mcp`）
- 将 `ccs` CLI 与新增的本地 stdio MCP 服务（`ccs-mcp` / `studio-mcp`）抽离为无后端依赖的独立工作区包 `packages/studio-client`，支持按权限档位（`readonly` / `generate` / `admin`）与工具集按需暴露，并共享统一 `agent_service` 门面。
- 新增工作流静态检查（`workflow_lint`）与配方指纹提取/比对、模型搜索多维度筛选（来源/作者/类型/NSFW）以及更丰富的冒烟与跨域名实例转移参数。
- 修复多项客户端契约：`resolve_workflow_row` 显式版本不存在时报错而非静默回退、`models add` 多文件未命中文件名时拒绝网页 URL 入库、`ccs status` / `studio_status` 完整展示 CU guard 与账号余额、`GET /api/gpu/gallery?q=...` 支持关键词搜索、`wait_job(wait_lease_deleted=True)` 兼容 `runtime_deleted` 轮询，以及 MCP `creation_export` 保留工作流原尺寸与显式 `seed=42`。

### 2. Native ComfyUI 本地磁盘自动 LRU 淘汰、手动清理与遥测
- 新增本地模型模式自动 LRU 淘汰策略（`NATIVE_COMFY_LOCAL_AUTO_CLEANUP` / `NATIVE_COMFY_LOCAL_MIN_FREE_GB`）与 `GET /api/gpu/native/storage`、`POST /api/gpu/native/storage/cleanup` 接口，支持清理可恢复模型、野模型（需二次确认）、下载残留 `.partial`、ComfyUI 临时文件与 HuggingFace 缓存（保留登录凭据）。
- 统一 Native 页面与算力中心磁盘使用率/剩余空间遥测卡片，重构双栏本地磁盘管理弹窗，并在弹窗刷新/清理期间引入请求取消与防竞态保护。
- 全链路加固清理与模型保护：准备失败或 `/prompt` 返回 409 时立即回收 handoff 保护；入队成功后将显式依赖保护移交至 `prompt_id` 覆盖排队与执行全程；清理 HF Hub 缓存时正确删除快照符号链接与空目录；消除别名目录（`diffusion_models`/`unet` 等）重复计数与误删，并在卸载显存前实时复核队列状态。

### 3. 按账号 GPU 规格分配控制与账号目录重构
- 支持为每个 Google 账号按规格配置 `disallowed_allocations`（同时记录探活返回的 `eligible_gpus`），统一贯彻到创作任务准入、自动抢卡重校验、Native 准入、模型转存与前端账号/实例选择器。
- 重构「账号目录」紧凑卡片、操作菜单与配置弹窗，支持断连 Drive 来源安全解绑并修正停用分配文案；创作页与 Native 页同步校验复用实例规格兼容性与原地 standby 重试豁免。

### 4. CU 计量、Native SSH 核验重试与模型依赖/工作流加固
- 隔离赠额过期等异常 CU 余额骤降（含空闲采样断档后的会话起点钳制），优化动态小时费率长会话优先校准；加固 Native SSH CU 核验退避重试、Drive 与规格交集校验，以及实例释放前的 GPU 计算排空与跨域名转移检查。
- 修正 `DownloadAndLoad*` 社区加载器节点进入 `manual_review`、收紧 Civitai AIR 链接匹配防止跨槽/旁路串号、阻止来源身份显式冲突时的同名自动提升、修复 `unknown` 类别 scaffold `KeyError` 以及已结束 Civitai Early Access 误标。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.3`（如使用默认 `docker-compose.example.yml`，请同步更新本地 `docker-compose.yml`）。
2. 拉取镜像并重启服务：

```bash
docker compose pull
docker compose up -d --no-build
```

（若从 `v0.3.x` 或更早版本跨版本升级，重启后请执行 `docker compose exec api alembic upgrade head`。）

### 源码构建升级

```bash
git pull
docker compose up -d --build
```
