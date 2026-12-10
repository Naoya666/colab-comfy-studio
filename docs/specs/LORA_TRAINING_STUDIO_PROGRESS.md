# Colab LoRA 炼丹工作台 — 实施计划、完成情况与验收追踪

> **对应技术设计定稿**：[LORA_TRAINING_STUDIO.md](./LORA_TRAINING_STUDIO.md)（v3.2）  
> **起始代码基线**：`main @ 4da43ce`（Alembic 基线 `0016_drive_storage_governance`）  
> **当前 Alembic 进度**：`0017_lora_datasets`（步骤 1.1、1.2 与 1.3 已全部完成，阶段 1 闭环就绪）  
> **最后更新**：2026-12-10

---

## 1. 真机验收环境与算力使用约定

涉及真实 Google Colab / Google Drive / 原生 Fizgig 端到端验收时，统一按以下环境与约束执行：

| 项目 | 约定 |
| :--- | :--- |
| **真机验收服务器** | 通过 `ssh bero` 登录 **`bero`** 服务器执行真实环境部署、冒烟与端到端验收 |
| **优先计算账号** | 显式优先选用 **`s妈妈的ultra`**（避免自动账号池误用其他账号，严格遵循显式选号与四池隔离） |
| **可选实例规格** | 按场景按需选用 **`CPU` / `T4` / `L4`**：<br>• `CPU`：WD14 v3 批量打标冒烟（步骤 1.3）<br>• `T4`：VLM 批量打标冒烟（步骤 1.3）、Anima 双形态 PoC（阶段 2 前置门禁）与 Anima 轻炼丹验收（步骤 2.3）<br>• `L4`：Anima/Krea-2/MOSS-Image 显存与热切 PoC、原生 Fizgig Heatmaps/Repair Studio、Krea-2 & MOSS-Image 轻炼丹与续训验收（阶段 2/3） |
| **止损与清理纪律** | 每次真机验收务必确认：① 跑完即毁（`save`）或保留期结束后 VM 已释放；② 临时测试数据集/中间产物按需清理，防止长期占配额或空烧 CU；③ 所有 PoC 实测结论回填至本文档第 4 节「PoC 冻结定案表」后再开始阶段 2 编码 |

---

## 2. 总体进度总览

| 里程碑 | 范围摘要 | 迁移版本 | 实施状态 | 离线自动化验收 | `bero` 真机验收 | 更新日期 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **阶段 0** | 基线回归检查 + 阶段 1 `LORA_*` 配置骨架 | — | **已完成** | 通过 | 不适用 | 2026-12-10 |
| **步骤 1.1（P1-PR1）** | `0017` 迁移、数据集基础 CRUD/多图上传/作品库同跨号导入、标签乐观锁与批处理、`0016` 存储治理与账号生命周期保护、前端默认隐藏开关与数据集工作台 | `0017` | **已完成** | 通过 | 待随 P1 联调 | 2026-12-10 |
| **步骤 1.2（P1-PR2）** | 大 ZIP 分片可恢复异步导入（`chunks/<idx>.part` + `complete` 互斥 + `worker` 租约 + `watchdog` 回收）与标准同目录 ZIP + `dataset.toml` 受控导出 | `0017` | **已完成** | 通过 | 已用候选 Fizgig `f1b2db92b513114219986be078851f2d8acbd6d4` 实测验证导出包解析通过 | 2026-12-10 |
| **步骤 1.3（P1-PR3）** | Colab 批量打标闭环（`caption_batch_worker.py`、CPU WD14 / T4 `llama-server`、`anima-dual`、借用 `native` 二选一、可重放 `acked_seq`、严格末批收口与二次乐观锁） | `0017` | **已完成** | 通过 | **通过**：`bero`（`s妈妈的ultra`）CPU WD14 30 张（150.8s）& T4 Qwen3-VL 20 张（412.5s）增量落库并自动释放 VM | 2026-12-10 |
| **阶段 2 前置 PoC 门禁** | 真实 Colab `T4`/`L4` 双形态实测：锁定 40 位 `LORA_FIZGIG_COMMIT`、`uv` 依赖、Anima CLI 闭环、Native WebUI `8081` 鉴权协议、`prefs.json` 注入、热切显存释放 | — | 待开始 | 不适用 | **强门禁**：`bero`（`s妈妈的ultra` + `T4`/`L4`） | — |
| **步骤 2.1（P2-A）** | `0018` 迁移、`POOL_TRAINING` 单实例槽位与进程互斥、实例中心统一续期权威源反转、单次负载 CU 增量切段、`cu_guard` 温和/强制熔断、L0 保活、P1 通知 | `0018` | 待开始 | 待验证 | 待随 2.3 联调 | — |
| **步骤 2.2（P2-B）** | `FizgigBackend`、`train_worker.py`（双模式 + 双通道凭据分离 + Output Sync Sidecar + L1/L2 守护）、Native SSH 通用隧道改造、`fizgig_proxy.py`、两段式仅复制入库与独立清理 | `0018` | 待开始 | 待验证 | 待随 2.3 联调 | — |
| **步骤 2.3（P2-C）** | 前端炼丹状态条、轻炼丹三层表单与运行/挑丹详情、原生 Fizgig 控制台、实例中心/顶栏/创作页联动、离线 Mock 故障注入全量回归 | `0018` | 待开始 | 待验证 | **强验收**：`bero`（`s妈妈的ultra` + `T4`/`L4`）路径 A/B | — |
| **阶段 3（P3）** | Krea-2 RAW & MOSS-Image Base 4 套配方、原生一键底模预设、跨架构续训与 Repair Studio 闭环打磨、文档更新与全仓回归 | `0018` | 待开始 | 待验证 | **强验收**：`bero`（`s妈妈的ultra` + `L4`） | — |

---

## 3. 分阶段详细实施清单与验收项

### 阶段 0 + 步骤 1.1（P1-PR1）：数据集基础层、安全防护与前端入口 — ✅ 已完成

#### 已交付文件清单
- **配置**：`api/app/config.py`、`.env.example`
- **迁移与仓储**：`migrations/versions/0017_lora_datasets.py`、`api/app/gpu/train_repository.py`、`api/app/gpu/repository.py`
- **存储治理与账号生命周期保护**：`api/app/gpu/drive_usage.py`、`api/app/gpu/drive_storage_governance.py`、`api/app/gpu/account_lifecycle.py`、`api/app/gpu/model_library.py`、`api/app/gpu/drive.py`
- **数据集服务与路由**：`api/app/gpu/dataset_service.py`、`api/app/train_routes.py`、`api/app/main.py`
- **前端**：`web/src/lib/train-prefs.ts`、`web/src/lib/train-api.ts`、`web/src/lib/route-state.ts`、`web/src/components/TrainStudio.module.css`、`web/src/components/DatasetWorkbench.tsx`、`web/src/components/GalleryImportDatasetModal.tsx`、`web/src/pages/TrainStudioPage.tsx`、`web/src/pages/SettingsPage.tsx`、`web/src/components/NativeGalleryPanel.tsx`、`web/src/App.tsx`
- **自动化测试**：`tests/test_lora_datasets.py`、`tests/test_drive_storage_governance.py`（适配新分类与 `0016` 定向升级测试）、`web/tests/train-studio-stage1.test.mjs`

#### 验收清单（全部已通过）
- [x] `0017_lora_datasets` 从 `0016` 升级、局部唯一索引 `(owner_id, idempotency_key) WHERE idempotency_key IS NOT NULL` 生效及回滚至 `0016` 正常
- [x] 数据集 CRUD、跨用户归属隔离（`404`）、`LORA_TRAINING_ENABLED=0` 服务端关闭（`403`）
- [x] 本地多图上传：32 MiB / 64 MP 护栏、`ImageOps.exif_transpose()` 矫正、RGBA 透明通道检测与可配底色合成、**显式拒绝 GIF / 动图 WebP**、SHA-256 集内查重、ComfyUI/A1111 PNG 正向提示词继承、400px 去 EXIF WebP 缩略图（`Cache-Control: private, no-store`）
- [x] 单图编辑 `expected_version` 乐观锁（过期返回 `409 VERSION_CONFLICT`）；`batch-caption-edit` 幂等前置触发词、移除标签、查找替换等均逐条原子递增 `version` 并同步更新数据集计数
- [x] 作品库导入预检与执行：同 Drive 账号走零流量 `files.copy`；跨 Drive 账号 `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=1` 走 16 MiB 零落盘流式转发，`=0` 预检阻断且执行返回 `403 CROSS_ACCOUNT_IMPORT_DISABLED`
- [x] `0016` Drive 存储治理联动：`datasets/` 归入 `train_datasets`、`training-runs/` 归入 `train_runs`；`studio_other_cleanup` 的 `protected_roots` 放行跳过 `datasets/` 与 `training-runs/`
- [x] `account_lifecycle.py` 与 `model_library.py` 联动：模型库为 0 但存在数据集时阻断账号归档（`409 MODEL_LIBRARY_STORAGE_IN_USE`）与存储账号切换，删除数据集后解除阻断
- [x] 前端「设置 → 常规」默认关闭「显示炼丹工作台（进阶功能）」开关（仅控 UI 入口，不阻断后端 API 与直达 `#/train/*`）、独立样式模块与代码分割构建通过

#### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -q tests/test_lora_datasets.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_frontend_enhancements.py tests/test_model_library.py tests/gpu/` → **620 passed, 3 subtests passed**
- `uv run pytest -q tests/test_migrate_v2_db.py tests/test_release_audit_fixes.py` → **18 passed**
- `npm --prefix web run test:contract` → **全部契约检查通过**
- `(cd web && node --test tests/*.test.mjs)` → **274/274 passed**
- `npm --prefix web run build` → **`tsc -b && vite build` 通过**（`TrainStudioPage` 独立分包 23.43 kB）

---

### 步骤 1.2（P1-PR2）：大 ZIP 可恢复分片异步导入 + 标准 ZIP 导出 — ✅ 已完成

#### 已交付文件清单
- **仓储与分片状态机**：`api/app/gpu/train_repository.py`（`init_zip_import_atomic`、`record_zip_chunk_atomic`、`complete_zip_import_atomic`、`cancel_import_atomic`、`claim_next_queued_zip_import`、`renew_zip_import_lease`、`finish_zip_import`、`reclaim_stale_zip_imports`、`list_active_import_ids`）
- **大 ZIP 分片引擎与标准导出**：`api/app/gpu/dataset_zip.py`（`ChunkedPartsReader` 零拷贝拼接读取、防 Zip Bomb/路径穿越/符号链接护栏、Worker 租约解包入库、Watchdog 回收、Fizgig/Kohya 标准 `dataset.toml` 生成、单用户 `1` / 全局 `2` 导出并发与临时盘预算保护）
- **服务、Drive 下载与 Spool 回收**：`api/app/gpu/dataset_service.py`、`api/app/gpu/drive.py`（`download_file_bytes`）、`api/app/batch_zip.py`（`spooled_file_streaming_response` 增加 `on_close` 断连释放回调）
- **路由、体长控制、Worker/Watchdog 与本地存储治理**：`api/app/train_routes.py`、`api/app/main.py`（分片路由 `PUT .../chunks/{idx}` 按 `LORA_DATASET_UPLOAD_CHUNK_MB` 体长控制）、`api/app/worker.py`（独立后台线程池消费队列不阻塞 GPU 调度）、`api/app/gpu/scheduler_watchdog.py`（租约/过期回收）、`api/app/local_storage.py`（`temp_and_orphans` 兜底清理孤儿 `train-import-tmp` 且跳过在途作业）
- **前端**：`web/src/lib/train-api.ts`（WebCrypto + 纯 JS SHA-256 兜底、带自动重试与断点续传的 `uploadZipWithResume`、标准 ZIP 下载）、`web/src/components/DatasetWorkbench.tsx`、`web/src/components/TrainStudio.module.css`
- **自动化测试**：`tests/test_lora_dataset_zip.py`、`web/tests/train-studio-stage1.test.mjs`

#### 实施项与验收门禁（全部已通过）
- [x] 三步大 ZIP 分片上传 API：`POST .../import/zip/init`（`Idempotency-Key` 幂等与冲突校验）、`PUT .../import/zip/{import_id}/chunks/{idx}`、`POST .../import/zip/{import_id}/complete`、`GET .../imports`、`GET/DELETE .../imports/{import_id}`
- [x] 独立分片文件 `train-import-tmp/<import_id>/chunks/<idx>.part`（校验 `offset`/`size`/`chunk_sha256`、`os.replace` 原子落盘、跨进程文件锁 + `complete` 事务互斥拒绝迟到分片返回 `409`、磁盘预留预算 `total_bytes * 1.5 + 1 GiB`）
- [x] 防 Zip Bomb 护栏（最大 2000 条目 / 解压总字节 ≤ 4 GiB / 异常压缩比拒绝 / 拒绝绝对路径、`../`、符号链接 / 忽略 `__MACOSX` 与隐藏文件 / 自动配对同名 `.txt` ≤ 16 KiB）
- [x] `worker` 基于 `claim_token` + `lease_until` 零拷贝拼接解压直传 Drive 并 `finally` 删除临时目录；`watchdog` 统一基于 `expires_at` / `lease_until` 回收过期与崩溃作业（避免多进程重启互删在途文件）
- [x] `POST /api/gpu/train/datasets/{id}/export-zip`：同目录图片 + 同名 `.txt` + Fizgig/Kohya 严格 Schema 校验的 `dataset.toml`，受单用户 `1` / 全局 `LORA_DATASET_EXPORT_MAX_CONCURRENCY=2` 并发与临时盘预算保护，断连 `try/finally` 与 `on_close` 立即释放 spool 与并发槽位
- [x] 前端数据集工作台补齐「上传 ZIP 压缩包（含分片进度条、自动重试、断点续传与后台解包轮询）」与「导出标准 ZIP」按钮
- [x] 离线测试：Zip Bomb / 路径穿越 / 符号链接拦截、分片断点重试、`complete` 与分片写入并发互斥、`watchdog` 过期与租约崩溃回收、`local_storage` 跳过在途目录并清理孤儿目录、导出并发上限与断连清理
- [x] 实测验证：使用候选 40 位 Fizgig commit（`shootthesound/Fizgig @ f1b2db92b513114219986be078851f2d8acbd6d4`）的真实 `ConfigSanitizer` + `BlueprintGenerator` + `generate_dataset_group_by_blueprint` + `retrieve_text_encoder_output_cache_batches()` 对导出并解压后的标准 ZIP 目录直接解析 `dataset.toml` 与同目录 `.txt` 通过

#### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -q tests/test_lora_dataset_zip.py tests/test_lora_datasets.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_frontend_enhancements.py tests/test_model_library.py tests/gpu/` → **627 passed, 3 subtests passed**
- `npm --prefix web run test:contract` → **全部契约检查通过**
- `(cd web && node --test tests/*.test.mjs)` → **276/276 passed**
- `npm --prefix web run build` → **`tsc -b && vite build` 通过**（`TrainStudioPage` 独立分包 29.77 kB）

---

### 步骤 1.3（P1-PR3）：Colab 批量打标闭环（`dataset_caption`）— ✅ 已完成

#### 已交付文件清单
- **远端批量打标 Worker 与 VM 协议**：`api/app/gpu/caption_batch_worker.py`（CPU 常驻 WD14 ONNX 子进程 / T4 常驻 `llama-server`、`anima-dual` 规范拼接 `<trigger>, <wd14_tags>. <vlm_caption>`、脱敏 `tail_log`、可重放 `pending_results.jsonl` 与收口等待）、`api/app/gpu/reverse_vm.py`（`caption_launch` / `caption_probe` / `caption_cancel` 与按 `acked_seq` 裁剪及临时文件/凭据清理）、`api/app/gpu/runtime_worker.py`（注册受控模块与 teardown 进程清理）
- **仓储、服务与路由**：`api/app/gpu/train_repository.py`（`train_caption_runs` 幂等创建、同事务乐观锁批量落库与 `acked_seq` 推进、`resolve_caption_conflicts_atomic` 二次乐观锁）、`api/app/gpu/caption_service.py`（引擎目录、三套去偏提示词模板、公网 HMAC 签名只读流式下载与任务结束即吊销 / 内网短期令牌双通道、算力推荐预检与严格排除 `POOL_TRAINING`、四态续跑、免 GPU `hf_space_wd14`/`llm_api` 通道）、`api/app/train_routes.py`
- **调度器、MCP、Mock、实例池与账本联动**：`api/app/gpu/scheduler_caption.py`（严格末批收口顺序 `acked_seq == final_seq` → `process_exited && input_cleaned` → 释放/归还、超 45 分钟内网令牌刷新）、`api/app/gpu/scheduler.py`、`api/app/gpu/scheduler_reverse.py`、`api/app/gpu/mcp.py`、`api/app/gpu/compute.py`、`api/app/gpu/instances.py`、`api/app/gpu/ccu.py`、`api/app/presenters.py`、`api/app/telegram_notify.py`
- **前端**：`web/src/lib/train-api.ts`、`web/src/components/DatasetCaptionModal.tsx`、`web/src/components/DatasetWorkbench.tsx`、`web/src/components/TrainStudio.module.css`、`web/src/lib/gpu-api.ts`、`web/src/lib/job-stage-rows.ts`、`web/src/pages/JobsPage.tsx`（新增 `打标` 筛选与卡片进度展示）
- **自动化测试**：`tests/test_lora_dataset_caption.py`、`web/tests/train-studio-stage1.test.mjs`

#### 实施项与验收门禁（全部已通过）
- [x] `api/app/gpu/caption_batch_worker.py` 并注册至 `api/app/gpu/runtime_worker.py`：CPU WD14 v3（复用 `reverse_models.py`）/ T4 常驻 `llama-server` / `anima-dual` 规范拼接（`<trigger>, <wd14_tags>. <vlm_caption>`）
- [x] 双通道下载凭据（公网签名只读流式端点优先；内网受控 Worker 短期无 Refresh `drive.file` token 超 45 分钟轮询刷新）
- [x] 算力分配预检 `POST .../caption/preview`：独立 `CPU`/`T4`（默认跑完即毁）或借用空闲 `native`（复用 `reverse_borrow.py` 互斥围栏，严禁选择/复用 `POOL_TRAINING`）
- [x] 提交/查询/冲突解决/取消 API：`POST .../caption/jobs`（`Idempotency-Key`）、`GET /api/gpu/train/caption/runs/{run_id}`、`POST .../resolve-conflicts`（二次乐观锁）、`POST .../caption/jobs/{job_id}/cancel`
- [x] 可重放 `pending_results.jsonl` + `acked_seq`、严格末批收口顺序（`acked_seq == final_seq` → 确认子进程含 `llama-server` 退出且临时图清空 → 才释放/归还实例）、续跑四态划分与同事务乐观锁冲突写入
- [x] 前端批量打标确认弹窗、实时进度/尾部日志、冲突二选一解决面板及 `JobsPage.tsx` 任务筛选联动
- [x] 离线测试：末批收口顺序、重复回报幂等、控制面重启恢复、单图与批处理编辑并发冲突 + `resolve-conflicts` 二次乐观锁、`reverse_borrow` 互斥围栏零破坏
- [x] **`bero` 真机冒烟**（账号 `s妈妈的ultra`，隔离 DB 快照零影响线上）：
  - [x] `CPU` 实例跑 WD14（`wd14-swinv2-v3`）扫 30 张图增量落库（`acked_seq` 逐张推进至 `30/30`，总耗时 `150.8s`），严格收口后自动释放实例（剩余 `0` 台）并清理临时数据集
  - [x] `T4` 实例跑 Qwen3-VL（`qwen3-vl-8b-instruct-q4` 常驻 `llama-server`）扫 20 张图增量落库（`acked_seq` 逐张推进至 `20/20`，总耗时 `412.5s`，常驻推理约 5.5s/张），严格收口后自动释放实例（剩余 `0` 台）并清理临时数据集

#### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -q tests/test_lora_dataset_caption.py tests/test_lora_dataset_zip.py tests/test_lora_datasets.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_frontend_enhancements.py tests/test_model_library.py tests/gpu/` → **637 passed, 3 subtests passed**
- `npm --prefix web run test:contract` → **全部契约检查通过**
- `(cd web && node --test tests/*.test.mjs)` → **278/278 passed**
- `npm --prefix web run build` → **`tsc -b && vite build` 通过**（`TrainStudioPage` 独立分包 52.55 kB）

---

### 阶段 2 前置门禁：Fizgig 双形态 Colab 实测 PoC — ⬜ 待开始（阶段 2 编码前强门禁）

> **执行环境**：`ssh bero` 登录 `bero` 服务器，优先使用 **`s妈妈的ultra`**，在 **`T4` 与 `L4`** 实例上完成以下 7 项实测并回填冻结定案表。

#### 7 项实测验收清单
- [ ] **PoC-1**：确定 `shootthesound/Fizgig` 40 位 commit SHA 与精简 `uv` 依赖锁（验证裁剪 `pywebview`/GTK），记录全新 Colab 冷启动安装耗时
- [ ] **PoC-2**：Headless CLI 跑通 Anima 分步预缓存（`cache_latents` + `cache_text`）与 `train --family anima` 短训（有限 Loss 收敛、定时验证样图、`.safetensors` 落盘），并在原生 ComfyUI `anima-base-t2i` 工作流肉眼确认 LoRA 生效
- [ ] **PoC-3**：实测写入 `.pause_requested` 后到当前 epoch 结束写盘退出耗时（据此冻结配方单 epoch 步数上限 ≤ `360s` 窗口），并实测 `--resume <state_dir>` 续训的 epoch/step 续接准确性
- [ ] **PoC-4**：实测 `fizgig.py --web --host 127.0.0.1 --port 8081` 经 Native SSH 转发与独立 Host/端口反代打开，**明确精确鉴权协议（HTTP Basic / Header Token / 表单 Cookie）并定案 `fizgig_proxy` 免密注入方案**，确认静态资源、实时日志流、Heatmaps 与 Repair Studio 正常
- [ ] **PoC-5**：验证预写入 `prefs.json` 指向本地 SSD 预热单文件 `.safetensors` 后，原生 Fizgig 启动即识别底模就绪，无需重复从 HF 下载
- [ ] **PoC-6**：实测同机双形态热切（Headless 完原地拉起 8081；空闲 8081 挂起释显存 → 跑 Headless → 恢复 8081）的显存释放干净度与 `prefs.json` 重载
- [ ] **PoC-7**：实测 Anima 在 `T4`（16GB）与 `L4`（24GB）上 `auto`/显式精度下的训练与采样显存峰值

#### PoC 冻结定案表（实测后回填）

| 定案项 | 实测结论 / 冻结值 | 实测日期与实例 |
| :--- | :--- | :--- |
| `LORA_FIZGIG_COMMIT`（40 位 SHA） | _待实测回填_ | — |
| `uv` 冷启动装机耗时（裁减项） | _待实测回填_ | — |
| `.pause_requested` 早停耗时 & 单 epoch 步数建议上限 | _待实测回填_ | — |
| Native WebUI 精确鉴权协议 & 免密注入方案 | _待实测回填_ | — |
| `prefs.json` 关键键名与单文件底模路径结构 | _待实测回填_ | — |
| `T4` / `L4` 显存峰值 & Anima 稳态精度档位 | _待实测回填_ | — |

---

### 阶段 2：轻炼丹闭环（Anima + 续训）+ 原生 Fizgig 工作台 + 同机热复用（`0018_lora_training_runs.py`）— ⬜ 待开始

#### 步骤 2.1：数据库 `0018`、四池单实例热复用底座、CU 切段与止损/续期
- [ ] `migrations/versions/0018_lora_training_runs.py`（`train_runs`、`train_checkpoints`、`fizgig_sessions`，含 `drive_account_id`、`cu_baseline_at_start`、`pinned_state_folder_id` 与局部唯一索引）
- [ ] `account_lifecycle.py` 纳入未清理 `train_runs` 与活跃 `fizgig_sessions`；`drive_storage_governance.py` 模型引用分析纳入活跃/可续训训练底模
- [ ] `instances.py` 新增 `POOL_TRAINING`，单用户单活跃槽位与 `active_mode` 进程互斥；完成路径以 `instance.data` 为权威源（不被旧 `job.policy` 覆盖）；`retention()` 支持完成后保留、空闲续期与 `extend_hard_deadline`
- [ ] `ccu.py` 识别 `lora_train` / `fizgig_native` / `dataset_caption` 并按 `cu_baseline_at_start` 单次负载增量切段；`cu_guard.py` 温和熔断（`save_and_stop`）与余额底线 P0 强停；L0 TFE 保活；Telegram P1 通知

#### 步骤 2.2：Fizgig 双形态引擎、Native SSH 通用反代与产物入库闭环
- [ ] `train_recipes.py`（底模目录 `external_first` + Anima 配方 + 动态费率 CU 预估）
- [ ] `train_fizgig_backend.py`（`FizgigBackend`、`dataset.toml`/`prefs.json` 合成、Headless CLI 参数数组渲染 `shell=False`、能力矩阵二次强校验）
- [ ] `train_worker.py`（`uv` 锁定安装、SSD 动态余量预检 ≥10 GiB、底模增量预热、Headless CLI / Native WebUI 双模式、启动 WebUI 前清空任何 Drive Access Token、Output Sync Sidecar Resumable Upload 续传、L1/L2 同机看门狗、本地旧 `state/` 清理）
- [ ] Native SSH 通用隧道改造（仅 Native SSH，无 CF 降级）：`native_connection.py`、`native_ssh.py`（`_refresh_idle()` 按 `service_kind` 分发不误调 `/queue`）、`native_relay.py`、`port_listeners.py`、`api_access.py`
- [ ] `fizgig_proxy.py` 与 `fizgig_session_service.py`（鉴权、owner 校验、handoff JTI 防重放、按 PoC 方案免密注入、30s 节流刷新 `last_proxy_activity_at`）
- [ ] `scheduler.py` / `scheduler_watchdog.py` 状态机串联：持久化 `stop_control` 重投、批签 Resumable Upload URL、代际 `state/epoch-N` 校验切换与 `pinned_state_folder_id` 续训引用锁、抢占转 `interrupted_resumable`
- [ ] `model_library.py` 新增 `copy_and_register_from_drive_file`（两段式仅复制 + `.safetensors` 魔数/SHA-256 核验 + 幂等提交 `loras`）；独立 `cleanup-artifacts`（`409` 护栏）

#### 步骤 2.3：前端炼丹面板与原生 Fizgig 控制台 + 全量验证
- [ ] 前端：顶部常驻「炼丹算力状态条」、轻炼丹三层表单与运行/挑丹详情页（`StageTimelineBar`、`RuntimeTelemetryCard`、SVG Loss 曲线、脱敏日志、Checkpoint × Prompt 矩阵、`GalleryViewer` 灯箱）、原生 Fizgig 控制台（含 5 秒热切与送入 Repair Studio）、`InstanceCenter` / `GpuStatusPopover` / `NativeCreatePage` 联动
- [ ] 离线 Mock 仿真钩子与 6 大类故障注入自动化回归（四池隔离与热复用、续期权威源反转与引用锁、反代安全与无 Token 边界、止损超时与增量 CU 预算、凭据过期重建 Session URL、两段式入库与清理 `409`）
- [ ] **`bero` 真机端到端验收**（账号优先 `s妈妈的ultra`，规格 `T4`/`L4`）：
  - [ ] **路径 A（轻炼丹 + 热切）**：Anima Headless 外链直拉底模 + 完成后保留 15 分钟 → 在线看 Loss/样图/日志 → 完成后 5 秒热切原生 Fizgig 看 Heatmaps 并在 Repair Studio 调块保存 → Sidecar 自动同步回 Drive → 一键入库模型库并在原生 ComfyUI 出图生效
  - [ ] **路径 B（续期、早停与续训）**：运行中在实例中心延长硬时限 → 主动保存早停 → 从 `latest_verified_state` 一键 `--resume` 续训 → 空闲超时或手动关闭自动释放 VM

---

### 阶段 3：Krea-2 & MOSS-Image 配方扩展 + 修丹闭环打磨 + 文档与全仓回归 — ⬜ 待开始

#### 实施项
- [ ] `FizgigBackend` & `train_recipes.py` 接入 Krea-2 RAW（L4 `auto` 量化 + `--speed_lora` 预览）与 MOSS-Image Base（显式 `--family moss_image` + 9B TE 分步预缓存与推荐调度）4 套配方与原生一键底模预设
- [ ] 打磨 Krea-2 / MOSS-Image `--resume` 断点续训体验及「挑丹卡片 / 模型库 LoRA → 一键送入原生 Fizgig Repair Studio」快捷链路
- [ ] 编写 `docs/LORA_TRAINING.md`，更新 `README.md` 与 `docs/RUNTIME_PROTOCOL.md` 索引

#### 验收门禁
- [ ] **`bero` 真机 `L4` 验收**（账号优先 `s妈妈的ultra`）：Krea-2 与 MOSS-Image 轻炼丹、原生 Fizgig 预览及 Krea-2 `--resume` 续训
- [ ] 全仓最终回归全绿：
  - [ ] `uv run ruff check api packages/studio-client/src tests`
  - [ ] `uv run pytest -q`
  - [ ] `npm --prefix web run test:contract`
  - [ ] `(cd web && node --test tests/*.test.mjs)`
  - [ ] `npm --prefix web run build`

---

## 4. 实施与验收流水记录

| 日期 | 里程碑 | 执行环境 | 关键结果与备注 |
| :--- | :--- | :--- | :--- |
| 2026-12-10 | 阶段 0 + 步骤 1.1（P1-PR1） | 本地离线测试环境 | 完成 `0017` 迁移、数据集基础层、Drive 存储治理与账号生命周期保护、前端默认隐藏开关与数据集工作台；`ruff`、620+18 后端 pytest、274 前端单测、契约检查与 Vite 构建全绿。 |
| 2026-12-10 | 步骤 1.2（P1-PR2） | 本地离线测试环境 + 候选 Fizgig 实测 | 完成三步大 ZIP 分片可恢复异步导入（`chunks/<idx>.part`、`complete` 互斥、`worker` 租约、`watchdog` 过期与崩溃回收、防 Zip Bomb/路径穿越/符号链接）、标准同目录 ZIP + `dataset.toml` 受控导出与前端 UI；候选 `shootthesound/Fizgig @ f1b2db92b513114219986be078851f2d8acbd6d4` 实测 `ConfigSanitizer` + `retrieve_text_encoder_output_cache_batches()` 解析导出包通过；`ruff`、627 后端 pytest、276 前端单测、契约检查与 Vite 构建全绿。 |
| 2026-12-10 | 步骤 1.3（P1-PR3） | 本地离线测试环境 + `bero` 真机 Colab（`s妈妈的ultra`） | 完成 Colab 批量打标全闭环：`caption_batch_worker.py`（CPU 常驻 WD14 / T4 常驻 `llama-server` / `anima-dual` 规范拼接）、双通道下载凭据（公网 HMAC 签名只读流式 + 内网 45m 轮询刷新短期令牌）、算力预检与原生借用互斥围栏（严禁 `POOL_TRAINING`）、可重放 `pending_results.jsonl` + `acked_seq`、严格末批收口与二次乐观锁冲突解决、前端确认弹窗/实时进度/冲突面板与 `JobsPage` 筛选联动；离线 `ruff`、637 后端 pytest、278 前端单测、契约检查与 Vite 构建全绿；`bero` 真机 `s妈妈的ultra` 实测 CPU WD14 30 张（150.8s）与 T4 Qwen3-VL 20 张（412.5s）增量落库、自动释放 VM（剩余 0 台）并清理临时数据集全部通过。 |
