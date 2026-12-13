# v0.5.4 更新说明

本版将原生 ComfyUI 工作区切换到 Colab 本地 SSD 和 Google Drive API v3 增量同步，降低控制面常驻内存占用，并修复关机同步、训练实例升级和历史列表的状态问题。

## 升级前请先完成同步

**在旧版中确认工作流、参考图和输出文件已保存到 Drive，再正常停止原生实例并备份数据库。** 如仍有上传任务或同步报错，请先处理并核对云端文件。强制停止可能丢失仅存于实例本地的文件。回滚前也请先完成同步。

- 原生实例不再使用 rclone 或 FUSE 挂载。旧配置及 CLI/MCP 参数中的 `drive_mount` 自动映射到 `local`，沿用现有 Drive 目录，无需搬迁文件。模型在 Colab 本地 SSD 上按需下载，请预留足够空间。
- 本版没有新增 Alembic 版本，当前基线仍为 `0018_lora_training_runs`。首次启动会分批校验旧数据，保留训练实例池，并依据明确的训练状态修正旧版本误分类的实例。

## 主要变化

- **Drive 同步**支持断点续传、持久化队列和状态查看。正常关机时会在上传后复扫目录，捕获上传期间新写入的文件。同步失败时会保护实例，等待处理。受保护的实例仍可能产生 CU 费用。
- **控制面内存优化**将提示词词典迁移到只读 SQLite 索引，按进程职责加载调度模块，并将常用查询和聚合交给数据库执行。Docker 镜像预置索引，本机和 Termux 启动器会自动构建并校验索引。
- **任务与实例监控**使用轻量概览和游标分页。反推实例不会误报为原生 ComfyUI 就绪，已加载的历史记录会保留最新状态。批量清理前会明确提示操作覆盖尚未加载的记录。
- **独立客户端**同步升级到 `0.5.4`，兼容旧版模型存储参数。

## 安装与升级

使用 Docker Compose 的用户请在现有 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.5.4`，确认 Compose 使用该变量，再执行以下命令。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

从源码构建镜像时，检出 `v0.5.4`，用 `docker compose build` 替代拉取步骤。直接运行生产环境 API 且未使用一体化启动器的用户，请先运行 `python scripts/build_prompt_index.py`，或配置 `PROMPT_LIBRARY_SQLITE_PATH` 指向已构建的索引。

如需更新独立 CLI/MCP 客户端，下载本次发布的 wheel 后执行以下命令。

```bash
uv tool install --force ./colab_studio_client-0.5.4-py3-none-any.whl
```
