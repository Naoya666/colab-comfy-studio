# v0.5.5 更新说明

本版新增 Google Drive 客户端加密、跨账号 Google Drive 搬家向导、外部 Colab 运行时纳管与跨设备 Web OAuth 手动完成，并补充了渐进式重构路线图文档。

## 升级前说明

**升级前请先确认活跃原生实例的文件已同步到 Drive，正常停止实例并备份数据库。**

- 本版新增三项 Alembic 数据库迁移，版本基线由 `0018_lora_training_runs` 升级至 `0021_drive_account_migration`（依次包含 `0019_native_external_adoption`、`0020_drive_client_encryption`、`0021_drive_account_migration`）。升级容器时请务必执行 `alembic upgrade head`。
- 如需启用 Google Drive 客户端加密，请在向导中妥善保存恢复密钥备份，并可使用独立脚本 `scripts/cgs_decrypt.py` 执行离线解密校验。

## 主要变化

- **Google Drive 客户端加密**：新增 `.cgsenc` v1 加密容器格式与独立离线解密工具 `scripts/cgs_decrypt.py`；提供作用域隔离密钥库、近期二次认证、加密作品库索引与 Range 流式预览、离线工作区统一共存视图、Colab stdin 密钥安全通道与同步队列升级，以及设置页向导与支持加密 / 密钥轮换 / 解密的迁移任务引擎。
- **跨账号 Google Drive 搬家**：在设置与存储治理中集成五步迁移向导，支持预演校验、本地拷贝与 Colab CPU 中继传输，覆盖工作流、输出、插件、模型与数据集，提供切流重绑、运行校验及按任务范围锁定的源端回收站/永久清理保护。
- **外部 Colab 运行时纳管与稳定性修复**：支持纳管外部 Colab 运行时到原生实例体系，完善委托 Drive 账号绑定解析与生命周期护栏，并修复短暂引导失败跨调度周期的恢复逻辑。
- **跨设备 Google Web OAuth**：在账号管理页新增跨设备 Web OAuth 弹窗，支持复制授权链接到其他设备完成登录并手动提交回调地址完成授权。
- **独立客户端**同步升级到 `0.5.5`（版本对齐，无接口破坏性变更）。

## 安装与升级

使用 Docker Compose 的用户请在现有 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.5.5`，确认 Compose 使用该变量，再执行以下命令。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

从源码构建镜像时，检出 `v0.5.5`，用 `docker compose build` 替代拉取步骤。直接运行生产环境 API 且未使用一体化启动器的用户，请先运行 `python scripts/build_prompt_index.py`，或配置 `PROMPT_LIBRARY_SQLITE_PATH` 指向已构建的索引。

如需更新独立 CLI/MCP 客户端，下载本次发布的 wheel 后执行以下命令。

```bash
uv tool install --force ./colab_studio_client-0.5.5-py3-none-any.whl
```
