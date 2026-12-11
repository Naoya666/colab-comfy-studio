# v0.5.2 更新说明

本版新增 LoRA 炼丹工作台，覆盖数据集准备、批量打标、训练、断点续训、Fizgig 修丹和模型入库。网页入口默认隐藏，可在「设置 → 常规」启用「显示炼丹工作台（进阶功能）」。[炼丹工作台指南](https://github.com/Naoya666/colab-comfy-studio/blob/v0.5.2/docs/LORA_TRAINING.md)

## 主要更新

- **数据集与批量打标。** 支持本地图片和原生作品导入、ZIP 分片与断点续传、批量标签编辑和标准 ZIP 导出。打标可使用 HF Space、视觉 LLM 或 Colab 上的 WD14、Qwen3-VL，人工编辑冲突可逐项处理。
- **LoRA 训练与断点续训。** 提供 Anima、Krea-2 RAW 和 MOSS-Image Base 的角色与画风配方。训练使用独立实例池，支持 CU 预算、优雅早停、已核验状态续训、检查点样图对比和复制入库。
- **原生 Fizgig 工作台。** 通过 Native SSH 打开 Fizgig WebUI，使用 Heatmaps 和 Repair Studio，并将产物同步到 Drive。可配置独立 HTTPS 域名或本机端口。Docker 部署使用独立端口时，在 Compose 的 `api.ports` 中追加相应映射。
- **原生创作与图库。** 新增多分镜提示词解析和按序批量提交，部分入队时只补交剩余份数。原生图库按需生成高清 WebP 预览，使用本地 LRU 缓存。Drive 存储治理界面更新，并保护炼丹数据集和训练产物目录。
- **稳定性。** 续训继承冻结的数据集，训练记录与调度任务一并写入，产物清理保护已被续训引用的目录并保留删除失败的 Drive 文件引用。修复残留插件错误误判原生实例忙碌的问题。独立 CLI 与 MCP 客户端同步升级至 `0.5.2`。

## 升级

从 v0.5.1 升级前，请备份现有数据库。本版新增 Alembic 迁移 `0017_lora_datasets` 和 `0018_lora_training_runs`。在 Compose 的 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.5.2`，然后拉取镜像、迁移数据库并启动服务。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

源码部署可检出 `v0.5.2` 后使用 `docker compose build` 构建镜像，再执行上述停止、迁移和启动步骤。独立客户端可从本次发布下载 wheel 并安装。

```bash
uv tool install --force ./colab_studio_client-0.5.2-py3-none-any.whl
```
