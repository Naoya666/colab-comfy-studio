# v0.4.1 更新说明

`v0.4.1` 带来面向 Coding Agent 的官方 **`ccs` CLI 与配套 Skills**、工作流脚手架与原地草稿更新能力，并重点修复和优化了 **提示词库 / PoseWear / Danbooru 移动端适配** 与 **原生 ComfyUI 页面交互细节**。

> **升级提示**：本版本从 `v0.4.0` 升级**无新增数据库迁移**，拉取镜像重启即可平滑升级（若从 `v0.3.x` 或更早版本跨版本升级，仍需在重启后执行 `alembic upgrade head`）。

---

## 核心更新

### 1. Agent CLI（`ccs`）、统一 API Token 与配套 Skills
- 新增官方轻量命令行工具 **`ccs` / `studio-cli`** 及使用文档（[docs/AGENT_CLI.md](AGENT_CLI.md)），全程基于 HTTPS + `STUDIO_API_TOKEN` 驱动，无需 SSH 登录宿主机即可完成状态预检、模型盘点/入库、原生 ComfyUI 跑图、工作流上架与中继 API 验证。
- 补齐并修正原生 ComfyUI CLI 契约：新增 `native workflows list/pull/push`、`native queue`、`native wait`、`native interrupt`、`native plugins`、`native logs`，以及输出到 `stderr` 的结构化进度反馈；`status` 与 `instances list` 自动过滤已删除历史实例，输出更精简。
- 新增 **工作流脚手架（`workflow scaffold`）** 与 **草稿原地更新（`workflow upsert`）** 后端接口，配合仓库内置的两份通用 Skill（`studio-workflow-onboarding`、`studio-generate`），支持从原生工作流一步步完成模型盘点、原生/创作双通道跑通、审核冒烟与酒馆中继 API 导出测试。

### 2. 提示词库、PoseWear 与 Danbooru 弹窗移动端适配重构
- 修复移动端分类栏与词条区域上下挤压重叠、以及 PoseWear 顶部工具栏折行占满视口导致词条无法显示与滚动的问题；移动端改为全屏 Sheet 并大幅压缩顶栏与底栏高度，释放主体可视空间。
- 将模型方言切换（`Anima / Booru` vs `Krea2 / MOSS`）及各类显示/分级过滤开关收纳至顶栏右上角「设置/筛选」图标按钮（旁显当前方言简标与激活筛选角标）。
- **PoseWear** 16 个分类改为「单行横向滑动 + 右侧 `全部` 按钮展开分类弹层」；盲盒配置区支持移动端折叠展开。
- **PoseWear 浏览 / Danbooru 搜图 / Wildcards 卡片编辑器** 移动端重构为「列表 ↔ 详情」整页二级视图，点击卡片进入全屏详情/选词页，左上角点 `← 返回` 回到列表。

### 3. 原生 ComfyUI 页面细节打磨
- 优化原生 ComfyUI 顶栏状态徽章、失败重试面板与中性状态横幅的视觉层次与信息展示。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.1`（如使用默认 `docker-compose.example.yml`，请同步更新本地 `docker-compose.yml`）。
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
