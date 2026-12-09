# v0.4.2 更新说明

`v0.4.2` 带来 **创作模式工作流分组/封面整理体系**、**无损原图输入暂存与 3 套内置超分/精修工作流**、**Hugging Face Space（WD14）反推引擎与 MCut 自适应阈值**，同时重构了 **算力中心页面** 并扩展了 **`ccs` Agent CLI** 与安全加固能力。

> **升级提示**：本版本从 `v0.4.1` / `v0.4.0` 升级**无新增数据库迁移**，拉取镜像重启即可平滑升级（若从 `v0.3.x` 或更早版本跨版本升级，仍需在重启后执行 `alembic upgrade head`）。

---

## 核心更新

### 1. 创作模式工作流分组、封面与整理体验
- 新增工作流偏好存储与 `GET/PATCH /api/gpu/workflows/prefs` 接口，支持按底模家族（Family）自定义分组、收藏置顶、创作模式显隐开关、自定义标题/备注以及工作流封面配置。
- 支持从收藏作品或最新生成结果自动计算回退封面，任务提交时自动记录最近使用时间；当关联素材被删除时自动清理已失效的封面覆盖。
- 在创作页、工作流管理页与作品画廊新增工作流选择器、分组管理弹窗与元数据编辑器，方便大数量工作流场景下的快速检索与切换。

### 2. 无损原图输入暂存、图级权重裁剪与 3 套内置超分/精修工作流
- 新增无损原图输入分片暂存链路（支持已存在文件校验短路、Colab 上传隔离围栏与排队中素材保护），并加固审核冒烟任务复用判断，防止混用无损原图与压缩暂存模式或跨权重误复用。
- 新增图级权重按需裁剪能力，支持扫描嵌套节点中的 `embedding:` 与 `<lora:...>` 引用，并在遇到未知或连线加载器时安全回退。
- 新增 3 套内置超分与精修工作流模板：`moss-image-refine`、`seedvr2-upscale`、`upscale-fast`。

### 3. Hugging Face Space（WD14）图片反推引擎与 MCut 阈值
- 新增 Hugging Face Space（`SmilingWolf/wd-tagger`）异步反推后端与设置界面，支持在无 Colab GPU 占用时直接完成图片提示词反推。
- 全链路加固反推任务治理：支持在途并发配额原子预留、Token 与目标 Space URL/Origin 绑定、端到端超时与取消（含卡死 SSE 流中断）以及取消/过期后的暂存输入清理。
- Colab Worker、Mock 执行器与 HF Space 三端统一支持可选 **MCut 自适应阈值** 标签筛选。

### 4. 算力中心重排、移动端优化与 GPU 规格修复
- 重构「算力」页面布局，引入顶部 KPI 摘要条与 3 个子标签页（实例中心、账号与额度、运行时配置），信息层级更清晰。
- **Danbooru 快捷标签** 支持后端同步并在原子事务中执行增删重置，避免多 Worker 并发丢更新；提示词库新增「全部」分类弹层，并优化移动端任务列表与画廊体验。
- 规范化单规格 G4 / H100 算力映射，并优化 Colab 4xx 分配错误诊断提示文案。

### 5. `ccs` Agent CLI 扩展与凭据脱敏
- 新增 `jobs`、`accounts`、`workflow get`、`models prepare` / `cancel-task` 等子命令；`models add` 支持自动触发模型准备并展示传输进度；新增多节点 `native object-info` 与 `--max-attempts` 重试上限，并精简 `workflow list` 输出。
- `native-api settings` 与 `creation-api status` 默认脱敏 `path_code` 与含令牌 URL（需显式传入 `--show-secrets` 才显示明文）；扩展创作 API 模板导出、占位符校验/测试以及配套 Agent Skills。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.2`（如使用默认 `docker-compose.example.yml`，请同步更新本地 `docker-compose.yml`）。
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
