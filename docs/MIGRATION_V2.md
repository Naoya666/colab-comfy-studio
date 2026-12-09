# v1 → v2（纯原生 ComfyUI 统一架构）升级与数据迁移指南

v2 架构全面统一至 **原生 ComfyUI**，移除了旧版托管「创作模式 / 创作 API」以及前端的 **「Studio 作品」** 本地作品库页签。所有新出图与视频（包括「创作」快捷表单、「原生 ComfyUI」画布及原生 Relay API）均直连原生 ComfyUI 并自动同步至 Google Drive 的 `native-comfy/output`，在「作品」页直接管理。

---

## ⚠️ 升级前必读：先迁移旧版「Studio 作品」数据

由于 v2 前端已**彻底移除「Studio 作品」页签**，如果你在旧版（v0.4.x 及以前）的「作品 → Studio 作品」中存有历史生成的图片、视频或工作流封面，**请务必在升级到 v2 前先完成导出或迁移**：

1. **在旧版界面批量打包导出（推荐）**
   - 升级前，先在旧版 Web 界面进入 **「作品 → Studio 作品」**；
   - 使用「批量管理」勾选需要保留的作品，点击 **「批量打包下载（ZIP）」** 导出至本地保存；
   - 如使用 Google Drive 管理作品，也可将导出的图片手动上传到 Drive 的 `native-comfy/output/` 目录，升级后即可在 v2「作品」页继续浏览。
2. **或上传至 CloudFlare-ImgBed 图床托管**
   - 升级前在旧版「作品 → Studio 作品」中通过「批量管理 → 批量上传图床」完成上云并备份链接。
3. **同时备份数据卷与 `.env`**
   - 备份宿主机或 Docker 数据卷中的 `studio.db`、`data/assets/` 目录及 `.env`（含 `ENCRYPTION_KEY`，用于解密 OAuth 令牌与原生隧道凭据）。
4. **旧工作流封面说明**
   - v2 起工作流封面改从 **原生作品（Drive）** 选择；若旧工作流曾引用 Studio 本地作品作为封面，升级后如原图不存在会自动回退为渐变首字母封面，可在「资产 → 工作流」或「作品」页重新指定封面。

> **如果已经直接升级、忘了提前导出怎么办？**
> `scripts/migrate_v2_db.py` **不会删除** `data/assets/` 目录下的原始图片文件，也不会清空 `assets` 表；你可以直接从宿主机数据卷的 `data/assets/<owner_id>/` 目录中找回历史原图，或使用迁移脚本生成的 `studio.db.v1-backup-*` 备份临时回退到 v1 版本进行批量导出。确认不再需要旧本地原图后，可在 v2「设置 → 存储与维护 → 本地存储治理」中按需释放磁盘空间。

---

## 数据库迁移步骤（`scripts/migrate_v2_db.py` / Alembic）

升级代码并拉取/构建新版镜像前，建议先停止运行中的容器，再将旧版数据库转换为干净的 v2 Schema（Alembic 版本 `0015_v2_cleanup`）：

> **PostgreSQL 部署说明**：`scripts/migrate_v2_db.py` 仅用于 SQLite。若使用 PostgreSQL，请先使用 `pg_dump -Fc` 完成备份，然后运行 `PYTHONPATH=api uv run alembic upgrade head` 即可自动执行 `0013` → `0015` 清理旧表、旧创作配置项与历史 `transferring` 实例状态。

### 1. 预检（不修改任何文件，SQLite）

```bash
PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --dry-run
```

预检报告会列出：
- 将要移除的旧版创作模式与多项目表（`creation_api_keys`、`gpu_models`、`gpu_workflows`、`gpu_batches`、`gpu_presets`、`gpu_model_dependencies`、`projects`）；
- 将要清理的旧版创作配置项；
- 源库中仍存在的旧版 **Studio 本地媒体作品数量**（`legacy_studio_media_assets`），若大于 0 会给出升级前迁移提醒。

### 2. 执行迁移

- **方式 A：原地迁移（推荐，自动在同目录创建时间戳备份 `*.v1-backup-*.db`）**

```bash
PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --in-place
```

- **方式 B：输出到全新数据库文件**

```bash
PYTHONPATH=api uv run python scripts/migrate_v2_db.py --source ./data/studio.db --target ./data/studio-v2.db
```

### 3. 启动 v2 服务

```bash
docker compose up -d --build
```

---

## v2 主要变更速览

| 模块 | v1 旧版 | v2 原生统一版 |
| --- | --- | --- |
| **作品库** | 双源切换（Studio 作品 + 原生作品） | 单一 **原生作品（Drive）**，彻底移除「Studio 作品」页签，不再占用 VPS 磁盘 |
| **创作工作台** | 独立托管创作池 + 创作 API | 原生 ComfyUI 快捷表单直连在线实例，完整保留 5 大提示词工具、固定提示词与预设 |
| **工作流管理** | 托管审核发布 + 原生离线列表 | 统一在「资产 → 工作流」可视化管理 Drive 原生工作流（封面、分类、导入导出、**本地持久化缓存秒开**） |
| **模型库 / 算力 / 提示词工具** | 完整保留 | 全部保留并无缝衔接原生 ComfyUI |
