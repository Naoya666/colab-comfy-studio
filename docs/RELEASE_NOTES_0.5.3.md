# v0.5.3 更新说明

本版为 `v0.5.2` 之后的稳定性修复与可靠性加固版本，重点修复 LoRA 炼丹与原生 Fizgig 网关路由、模型挂载与下载完整性、AI 提示词历史筛选清理、模型库小文件分流以及独立 CLI/MCP 客户端等待状态等问题。

## 主要修复与改进

- **原生 Fizgig 网关与配置加固。** 新增数据库持久化的 Fizgig 配置向导（独立 HTTPS 域名与本机端口双模式、零 GPU 诊断），阻止 Fizgig / 原生 ComfyUI / Studio 主站域名或端口冲突，完善 HTTP/IPv6 与本机端口占用校验，并将 Drive 存储就绪检查改为核验真实 OAuth 授权状态。
- **炼丹模型挂载与下载完整性。** 严格校验显式槽位覆盖与挂载来源，在预演、提交与启动阶段统一拦截扁平化文件名冲突；调度器启动训练前先写入 `train_allowed_file_ids` 消除并发下载竞态；底模与 Repair Studio LoRA 统一执行 HTTP 206 `Content-Range` 与精确字节校验、缓存指纹校验及跳过项清理。修复炼丹工作台读取模型库就绪列表时未从 `items` 取数的问题，并统一 GPU 规格选择（支持 G4 96 GiB 与高显存档位及自定义模型挂载）。
- **任务历史、提示词助手与界面稳定性。** 任务时间线统一展示 GPU 与 AI 提示词记录，新增提示词生成详情检视与一键回填至原生创作，并改为服务端状态汇总、分页加载与按当前筛选精准清理已结束记录。新增全局错误边界（`ErrorBoundary`）、工作流封面灯箱与移动端创作栏；修复工作流批量操作请求字段不匹配、空图表与提示词预览异常，以及存储治理中仍显示已归档 Drive 账号的问题。
- **模型库与独立客户端（`0.5.3`）。** 模型库为 Civitai 与直链导入遵循小文件过滤策略（记录 `reported_size` 并在未知大小时执行 1 字节 Range 探测）。独立 CLI / MCP 客户端（`ccs` / `ccs-mcp`）同步升级至 `0.5.3`，优化响应负载、一步推送与 CJK/UTF-8 十六进制去重，修复 `wait_until_ready` 漏识别 `preparing`/`loading` 状态与重启阶段的问题，并在重启失败时明确返回错误。

## 升级

本版无新增 Alembic 数据库迁移（仍为 `0018_lora_training_runs` 基线），升级前仍建议先备份数据库。在 Compose 的 `.env` 中设置 `STUDIO_IMAGE=ghcr.io/naoya666/colab-comfy-studio:v0.5.3`，然后拉取镜像并重启服务。

```bash
docker compose pull
docker compose stop
docker compose run --rm --no-deps api alembic upgrade head
docker compose up -d --no-build
```

源码部署可检出 `v0.5.3` 后使用 `docker compose build` 构建镜像，再执行上述停止、迁移和启动步骤。独立客户端可从本次发布下载 wheel 并安装。

```bash
uv tool install --force ./colab_studio_client-0.5.3-py3-none-any.whl
```
