# v0.5.0 更新说明（v2 原生 ComfyUI 统一架构）

`v0.5.0` 是 **v2 原生 ComfyUI 统一架构** 的首个正式版本：彻底收敛至原生 ComfyUI 单一运行时，移除了旧版托管创作模式、创作 API、多项目管理与「Studio 作品」本地库页签；同时带来全新的 **原生快捷创作表单**、**13 套零插件内置预设（含局部重绘）**、**交互式蒙版涂鸦编辑器**、**MOSS 坐标排版可视化编排与参考图对照**、**工作流管理器与历史 PNG API 提取绑定**、**作品库日期范围筛选与页码分页**，以及 **6 路并发 Range 206 模型下载与 16 MiB 零磁盘流式入库**。

> **⚠️ 从 v1（v0.4.x 及以前）升级必读**：
> v2 移除了「Studio 作品」页签、多项目表及旧创作模式数据表（新增 Alembic 迁移 `0013_remove_creation_mode` → `0014_remove_projects` → `0015_v2_cleanup`）。升级前请务必先导出需要保留的旧本地作品，并参考 [v1 → v2 升级与数据迁移指南](MIGRATION_V2.md) 完成数据库迁移与备份。

---

## 核心更新

### 1. 原生 ComfyUI 统一架构与快捷创作工作台（`创作`）
- **原生快捷创作表单**：直接读取 Google Drive 原生工作流（或绑定的 API 快照），自动解析正负提示词、画面比例/尺寸、多阶段采样器、Shift / CLIP Skip、Seed、参考图、LoRA 权重、一键生图前高清放大开关及自定义钉选节点，生成选项默认折叠并支持一键恢复工作流默认参数。
- **13 套零插件内置原生预设（核心 8 套 + 进阶 5 套）**：100% 基于 ComfyUI v0.46+ 官方核心节点与公开 Hugging Face 权重，新增 **Illustrious / SDXL 局部涂鸦重绘**（`illustrious-sdxl-inpaint`）与 **MOSS-Image SFT 局部涂鸦重绘**（`moss-image-inpaint`），一键导入 Drive 即用（详见 [内置原生预设说明](BUILTIN_WORKFLOWS.md)）。
- **交互式局部重绘蒙版编辑器**：自动识别黑白蒙版（`bw_image`）与 Alpha 通道蒙版（`alpha`）拓扑，支持画笔/橡皮擦、撤销重做、反选与蒙版羽化扩展（`grow_mask_by` / `GrowMask.expand`），Alpha 模式采用无损非预乘 RGBA PNG 编码保留原图底层 RGB。
- **MOSS 坐标排版可视化编排器与参考图对照**：支持拖拽/方向键微调多框坐标、`abs_centralized/yxyx` 自动编译与画布等比缩放、空白画布与 16px 对齐自定义尺寸、叠加/并排参考图对照（透明度滑块 + 空格键速览原图）、从历史 PNG 自动反解回填坐标，以及内置 `builtin:creation_moss_layout` LLM 预设按编号框锁定坐标填词。

### 2. 工作流管理器、历史 PNG API 提取绑定与原生作品库
- **原生工作流管理器（`资产 → 工作流`）**：支持离线/在线导入 JSON、PNG、URL 与内置预设，内置 SQLite 持久化索引与 SWR 增量刷新实现秒开；新增右侧详情抽屉、历史 PNG 一键提取并绑定可执行 API 工作流（`GET /api/gpu/native/outputs/{file_id}/workflow` + `source_asset_id` + 空封面自动补全）、封面选择器分页与回收伴生 warmup 文件自动清理。
- **原生作品库（`作品`）升级**：统一管理 Drive `native-comfy/output`，支持按 Studio 时区的 `start_date` / `end_date` 日期范围快捷筛选、数字页码分页与每页条数/跳页/URL Hash 同步、跨页全屏看图翻页、来源入口多选过滤与历史归因回填。

### 3. 模型传输加速与独立客户端升级
- **6 路并发 Range 206 分段下载**：Colab 本地 SSD 模型准备默认开启 `range6` 分段并发下载与自动 400/ETag 回退；模型库本地入库支持安全权重（`.safetensors` / `.gguf` / `.onnx`）以 16 MiB 分片直接流式校验写入 Google Drive，零宿主机落盘占用。
- **独立 `colab-studio-client`（`ccs` / `ccs-mcp`）同步升级至 `0.5.0`**：全面对齐 v2 原生接口，支持 `llm_api` 免 GPU 视觉反推与最新原生出图/归因能力。

### 4. 发布前安全与稳定性审计加固
- **安全与代理加固**：WebSocket/HTTP 鉴权 Fail-closed、跨站 `Sec-Fetch-Site` 拒绝、`native_proxy` 禁用环境代理、禁止不安全 pickle/PyTorch 上传、ZIP 条目与解压大小上限、SSRF/重定向守卫、Drive 401 刷新重试与可选 `CLOUDFLARED_VERSION`/`SHA256` 锁定。
- **可靠性与交互竞态修复**：修复 Range PNG 工作流提取遇 `studio_meta` 提前短路、MOSS 上下文非有限数/标签与 `summary.meta` 输入异常、历史 PNG 绑定与封面加载异步竞态/分页偏移错误、蒙版保存错误吞没与原图 RGB 破坏、作品页跳回「对照调坐标」被 schema 默认值覆盖、抽屉 `Esc` 穿透以及多处 `blob:` URL 与 SSE/定时器泄漏。

---

## 升级方式

### 从 v1（v0.4.x 及以前）升级
请先阅读 [v1 → v2 升级与数据迁移指南](MIGRATION_V2.md)，在旧版导出需保留的本地「Studio 作品」并备份数据库，随后执行迁移并启动 `v0.5.0` 镜像。

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.5.0`（或同步更新 `docker-compose.yml` 默认镜像标签）。
2. 拉取镜像、重启服务并执行数据库迁移：

```bash
docker compose pull
docker compose up -d --no-build
docker compose exec api alembic upgrade head
```

### 源码构建升级

```bash
git pull
docker compose up -d --build
docker compose exec api alembic upgrade head
```
