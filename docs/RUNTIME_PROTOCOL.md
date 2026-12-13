# Colab 运行时执行与控制协议

本文档说明 Colab GPU Studio 控制面（`api` / `worker` / `watchdog`）如何通过 Google Colab 官方执行通道安全引导、监控并回收远端 Colab 运行时（覆盖 **原生 ComfyUI**、**自部署图片反推**、**Colab CPU 模型云端传输**、**数据集批量打标** 与 **LoRA 轻炼丹 / 原生 Fizgig** 五类受控作业）。

---

## 1. 控制通道

系统支持两条官方控制通道（均与特定 `owner_id` 的加密 OAuth 令牌绑定，凭据永不写入仓库或日志）：

1. **Colab CLI 隧道通道（推荐，默认主通道）**：通过网页内置 Colab CLI OAuth 向导获取最小权限令牌（仅 `colaboratory` 与基础身份信息，不请求对方 Drive / GCP），经官方 Runtime Proxy / Jupyter Kernel 执行受控引导程序，并原生支持 **Native SSH** 端口转发、L0 TFE `keep-alive` 心跳与 `/tun/m/ccu-info` 实时余额采样。
2. **Colab MCP REST 通道（实验性备用）**：通过 `POST https://colaboratory.googleapis.com/mcp` JSON-RPC `tools/call`（`create_session` / `execute_code`）执行相同的受控引导程序，支持普通 JSON 与 `text/event-stream` 响应。

---

## 2. 幂等引导与隔离执行（Bootstrap）

调度器在向远端 Colab 运行时下发执行前，先在本地数据库持久化租约（`lease`）、UUID4 `runtime_id` 与固定 `execution_id`：

1. **受控引导载体**：仅下发仓库内审定的 Python 模块（`runtime_worker.py` 以及对应子模块 `native_runtime.py`、`native_drive_client.py`、`native_drive_sync.py`、`node_persistence.py`、`reverse_worker.py`、`model_transfer_worker.py`、`caption_batch_worker.py`、`train_worker.py`）与不可变任务快照（Base64 JSON），**绝不执行调用方传入的任意代码或 Shell**；
2. **独占锁防重入**：远端创建 `/content/ai-studio/<execution-id>/`，以原子 `O_CREAT | O_EXCL` 写锁、落盘 `payload.json` 与 `marker.json`，通过 `Popen([sys.executable, worker, payload], shell=False)` 异步拉起子进程；
3. **幂等恢复**：若网络抖动导致控制面未收到初始响应，调度器凭数据库内已持久化的 `execution_id` 发起只读探针（`poll`）检查 `status.json` / `meta.json`，不会重复启动第二个工作进程。

---

## 3. 五类受控远端作业

| 作业类型 | 远端入口模块 | 职责说明 |
| --- | --- | --- |
| **原生 ComfyUI（`native_comfy`）** | `native_runtime.py` + `native_drive_client.py` + `native_drive_sync.py` + `node_persistence.py` | 全程零 FUSE / 零 `rclone`：使用 Colab 本地 SSD 工作区完成 `user/`/`warmup/`/有界 `input/` 开机恢复与纯 Python Google Drive API v3 增量持久化（SQLite WAL 队列 + 断点续传 + `127.0.0.1:5573` Bearer 鉴权控制面）、通过 Drive API v3 恢复校验后的自定义节点归档与 `env-cache`、启动锁定 commit 的官方 ComfyUI（`--listen 127.0.0.1 --port 8188 --enable-manager`）、运行本地 SSD 模型预热（支持 6 路并发 Range 206）与 L1/L2 同机自愈看门狗（监控 ComfyUI / `drive_sync` / Tunnel） |
| **自部署图片反推（`image_reverse`）** | `reverse_worker.py` | 在 Colab CPU/GPU（或借用空闲原生实例）上运行 WD14 v3 / JoyCaption Beta One / Qwen-VL，返回标签/自然语言结果并销毁原图 |
| **Colab CPU 模型云端传输（`model_transfer_colab`）** | `model_transfer_worker.py` | 使用无 GPU 的 Colab CPU 实例高速下载 HF/Civitai/HTTPS 权重、计算 SHA-256 并分块直写 Google Drive 模型库 |
| **数据集批量打标（`dataset_caption`）** | `caption_batch_worker.py` | 在独立 Colab CPU/T4（或借用空闲原生实例，严禁复用 `POOL_TRAINING`）上常驻运行 WD14 ONNX / `llama-server` / `anima-dual`，通过可重放 `pending_results.jsonl` + `acked_seq` 逐批落库，严格确认末批入库、子进程退出且临时图清空后释放或归还实例 |
| **LoRA 轻炼丹 / 原生 Fizgig（`lora_train` / `fizgig_native`）** | `train_worker.py` | 运行在独占的 `POOL_TRAINING` 槽位：以锁定 40 位 SHA 的 `shootthesound/Fizgig` + `uv` 装机、SSD 余量预检与单文件并发 Range 底模预热，支持 Headless CLI 分步预缓存/训练/`.pause_requested` 早停/`--resume` 续训与原生 WebUI（`127.0.0.1:8081`）双形态同机热复用（切换前经 `active_child.pid` 清理前序进程组释放显存），并由 `OutputSyncSidecar` 通过控制面按需签发的 Google Drive Resumable Upload URL（支持断点偏移探测）将 Checkpoint、样图与代际 `state/` 增量回传 Drive（详见 [LoRA 炼丹工作台指南](LORA_TRAINING.md)） |

---

## 4. 状态观测、产物回传与断线续传

- **原子状态汇报**：远端 worker 原子更新 `status.json`（阶段、进度、错误码、资源遥测），控制面将 `starting` / `reserved` / `running` 或临时缺失视为运行中，绝不因短暂读空而误判重试。
- **小产物内联与分块流式传输**：小体量 JSON / 缩略图结果走低延迟内联回传；较大产物通过描述符清单与固定索引/偏移分块读取（校验 SHA-256 后落盘），原生 ComfyUI 推理图像与视频则直接经 Drive 持久化，不回传占用 VPS 磁盘。
- **瞬断退避重试**：遇 408 / 429 / 5xx 或瞬时网络中断时归类为 `MCPTransient`，在数据库持久化 `poll_retry_count` 与 `poll_retry_at` 最多退避重试 5 轮，VPS 重启后可无缝续接。

---

## 5. 安全边界与生命周期清理

- **最小凭据暴露**：运行时仅接收短期访问令牌；所有日志脱敏处理，不记录 OAuth 令牌、模型来源 API Key 或隧道密钥。原生 Fizgig 启动 `fizgig.py --web` 前还会彻底清除实例内的 Drive Access Token，仅由外部 `OutputSyncSidecar` 使用白名单 Resumable Session URL 回传产物。
- **回环绑定**：Colab 实例上的 ComfyUI（`8188`）、Drive 同步守护控制面（`127.0.0.1:5573`，强制 `Authorization: Bearer <sync_token>` 鉴权，且 `sync-token` 仅 `0600` 落盘、不注入 ComfyUI 子进程环境变量）与原生 Fizgig WebUI（`8081`）均仅监听 `127.0.0.1`，所有外部流量必须经过 Studio 控制面鉴权与加密隧道（原生 ComfyUI 支持 Native SSH / Cloudflare Access；原生 Fizgig 强制仅走 Native SSH 并由 `fizgig_proxy` 执行一次性 handoff JTI 防重放与 `Cookie: fizgig_session` 服务端免密注入）。
- **权威清理与停机排空**：`Scheduler` 与 `watchdog` 是租约、熔断与远端 runtime 销毁的唯一权威；原生 ComfyUI 所有正常停止、闲置到期、CU 软熔断与域转移路径均先经统一排空闸门 `ensure_native_drained()` 完成 `/studio_native/sync/drain` 确认数据持久化后再释放 GPU（排空失败则 Fail-Closed 转入 `quarantined`）。远端原生 ComfyUI 与炼丹守护进程亦内置 20 分钟失联保护，在确认空闲或完成安全收口后尝试自行释放（`google.colab.runtime.unassign()`），防止控制面极端宕机时长期空耗 CU。
