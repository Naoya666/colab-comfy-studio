# Colab LoRA 炼丹工作台 — 实施计划、完成情况与验收追踪

> **对应技术设计定稿**：[LORA_TRAINING_STUDIO.md](./LORA_TRAINING_STUDIO.md)（v3.2）
>
> **起始代码基线**：`main @ 4da43ce`（Alembic 基线 `0016_drive_storage_governance`）
>
> **当前 Alembic 进度**：`0018_lora_training_runs`（阶段 0、阶段 1 步骤 1.1–1.3、阶段 2 前置 PoC、阶段 2 步骤 2.1–2.3 与阶段 3 批次 3.1–3.3 已全部完成）
>
> **最后更新**：2026-12-11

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
| **阶段 2 前置 PoC 门禁** | 真实 Colab `T4`/`L4` 双形态实测：锁定 40 位 `LORA_FIZGIG_COMMIT`、`uv` 依赖、Anima CLI 闭环、Native WebUI `8081` 鉴权协议、`prefs.json` 注入、热切显存释放 | — | **已完成** | 不适用 | **通过**：`bero`（`s妈妈的ultra` + `T4`/`L4`）7 项实测全通并释放全部 PoC 实例 | 2026-12-10 |
| **步骤 2.1（P2-A）** | `0018` 迁移、`POOL_TRAINING` 单实例槽位与进程互斥、开机接入全局抢卡（`allocation_retry` 仅向上升配）、实例中心统一续期权威源反转、单次负载 CU 增量切段、`cu_guard` 温和/强制熔断、L0 保活、P1 通知 | `0018` | **已完成** | 通过 | 已随 2.3 真机联调通过 | 2026-12-10 |
| **步骤 2.2（P2-B）** | `FizgigBackend`、`train_worker.py`（双模式 + 双通道凭据分离 + Output Sync Sidecar + L1/L2 守护）、Native SSH 通用隧道改造、`fizgig_proxy.py`、两段式仅复制入库与独立清理 | `0018` | **已完成** | 通过 | 已随 2.3 真机联调通过 | 2026-12-10 |
| **步骤 2.3（P2-C）** | 前端炼丹状态条、轻炼丹三层表单与运行/挑丹详情、原生 Fizgig 控制台、实例中心/顶栏/创作页联动、离线 Mock 故障注入全量回归与真实 Colab 双路径验收 | `0018` | **已完成** | 通过 | **通过**：`bero`（`s妈妈的ultra` + `T4`）路径 A & 路径 B 全链路通过并零实例残留 | 2026-12-10 |
| **阶段 3（P3）** | Krea-2 RAW & MOSS-Image Base 4 套配方、原生一键底模预设、跨架构续训与 Repair Studio 闭环打磨、文档更新与全仓回归 | `0018` | **已完成** | 通过（全仓 5 项回归全绿） | **通过（3.2）**：`bero`（`s妈妈的ultra` + `L4`）Krea-2 RAW、MOSS-Image Base、原生 Fizgig & Repair Studio 及同机热复用 `--resume` 全通并零残留 | 2026-12-11 |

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

### 阶段 2 前置门禁：Fizgig 双形态 Colab 实测 PoC — ✅ 已完成（阶段 2 编码准入放行）

> **执行环境**：`ssh bero` 登录 `bero` 服务器（隔离 DB 快照 `/tmp/poc_studio.db`，零影响线上 `/data/studio.db`），显式选用 **`s妈妈的ultra`**，先后在真实 Colab **`T4`（15 GiB, Driver `580.82.07`, Python `3.13.18`）** 与 **`L4`（24 GiB, Driver `580.82.07`, Python `3.13.18`）** 上完成全部 7 项实测并确认两台 PoC 实例均已释放、临时文件已清空。

#### 7 项实测验收清单（全部已通过）
- [x] **PoC-1**：锁定 `shootthesound/Fizgig` 40 位 commit SHA `f5fec2bbfdb226c921944696fe3f3b6a05468a1c`（`v9.9.5`）与精简 `uv` 依赖（裁剪 `pywebview`/`triton-windows`/`soundfile`/`imageio-ffmpeg`/`ai-edge-litert`/`insightface`/`onnxruntime`/`timm` 8 项，`hqq` 必须 `DISABLE_CUDA=1`）；实测发现 T4 12 GiB 无 Swap 容器默认高并发解压 CUDA 13.4 wheel 会触发容器 OOM，加入 `UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_NO_CACHE=1` 后内存稳定 ~1.1 GiB，冷装总耗时 **L4 `52.9s` / T4 `~85s`**，`torch==2.15.0+cu134` 与 `bitsandbytes==0.50.2` 在 Colab Driver `580.82.07` 上 CUDA 实测通过（同时发现不可在 repo 根目录直接执行 `python -c`，需非 repo `cwd` 防 `fizgig.py` 遮蔽 `fizgig` 包）
- [x] **PoC-2**：Headless CLI 跑通 Anima 分步预缓存（`src/fizgig/families/cache.py --family anima --stage latents` 与 `--stage text`）与 `src/fizgig/families/train.py --family anima` 短训（L4 12 epochs / 96 步 Loss 从 `0.0061` 有限收敛至 `0.0024–0.0046`，定时生成 `1024×1024` 样图与 Training Maps，`.safetensors` 落盘）；在真实原生 ComfyUI `anima-base-t2i` 工作流中以同 Prompt/同 Seed（`42`）对比 Base 与挂载 `LoraLoaderModelOnly(poc_l4_anima.safetensors, strength_model=1.0)` 出图，像素均值差 `mean_abs_diff=15.15`，肉眼确认画面明显受红金网格圆环 LoRA 风格驱动且零报错
- [x] **PoC-3**：在 T4（`768×768`，4 steps/epoch）epoch 2 起始写入 `.pause_requested`，实测走完 epoch 2 并在边界写出完整 `poc_pause-000002-state`（`133 MiB`：`lora.safetensors` 88M + `optimizer.pt` 46M + `rng.pt` + `training_state.json`）后以 `rc=0` 退出总耗时 **`61.2s`**（存盘与退出开销仅 **`~2.4s`**）；随后 `--resume poc_pause-000002-state --max_train_epochs 4` 精确从 `epoch 3 / step 9` 续训至 `epoch 4 / step 16`（无重复 epoch，完整产出 `000003`/`000004` 与终版权重，`rc=0`）
- [x] **PoC-4**：实测 `FIZGIG_PASSWORD=<rand> python fizgig.py --web --host 127.0.0.1 --port 8081` 经真实 Colab Native SSH（主机公钥锁定 `asyncssh`）+ Starlette 反代打开；**实测锁死精确鉴权协议（无 WebSocket，纯 HTTP + SSE + Byte-Range；页内 `X-Fizgig-Token` 防 CSRF + `Cookie: fizgig_session=HMAC-SHA256(prefs.web_session_key, FIZGIG_PASSWORD)`）并定案 `fizgig_proxy` 免密注入方案**；验证无 Token 返回 `403`、无 Cookie 返回 `401`、错密返回 `401` 并限流 `429`、代理注入 Cookie 后 `/` `/app.js` `/style.css`、`/api/schema`（`logged_in=true`）、SSE `/api/log`（`text/event-stream`）、Heatmaps（`/api/runs/train_maps`）及 Repair Studio（`/api/studio/load` 8s 就绪、`/api/studio/render` 产出 `baseline_2.png`/`tweaked_2.png`、`/api/studio/save` 导出有效 840-tensor `.safetensors`）全通
- [x] **PoC-5**：预写入 `user_data/prefs.json`（`anima_dit`/`anima_vae`/`anima_text_encoder`/`lora_output_dir`/`cache_dir`/`web_port`/`web_session_key`/`update_check="0"`）指向 `/content/ai-studio/fizgig/models/*.safetensors` 后，`/api/prefs` 与 Repair Studio 启动即识别单文件底模就绪（8s 直接本地加载 INT8 + Qwen-Image VAE，零 HF 重复下载）
- [x] **PoC-6**：实测同机双形态热切（Headless 完原地拉起 8081 仅 ~1s；空闲 WebUI + Repair Studio 驻留显存 `2509 MiB` → `SIGTERM` 挂起 `fizgig.py --web` 耗时 `1.03s` 且 `studio_worker.py` 无残留，显存回落至 `133 MiB → 0 MiB` → 原地跑完 Headless CLI 显存归 `0 MiB` → 更新 `prefs.json` 热重启 8081 耗时 **`2.27s`** 且 `/api/prefs` 立即生效重载）
- [x] **PoC-7**：实测 Anima 在 `T4`（15 GiB）与 `L4`（24 GiB）上 `auto`/`bf16`/`int8`/`nf4` 全部精度档位下的训练与 `1024×1024` 采样显存峰值及步速，发现 T4 `auto` 误选软件模拟 `bf16`（27.5 s/step）而 `int8` 利用硬件 Tensor Core 快 1.53× 且省 1.9 GiB，据此完成双卡精度定案

#### PoC 冻结定案表（2026-12-10 实测冻结）

| 定案项 | 实测结论 / 冻结值 | 实测日期与实例 |
| :--- | :--- | :--- |
| `LORA_FIZGIG_COMMIT`（40 位 SHA） | **`f5fec2bbfdb226c921944696fe3f3b6a05468a1c`**（`shootthesound/Fizgig` `v9.9.5`） | 2026-12-10 (`T4` + `L4`) |
| `uv` 冷启动装机耗时（裁减项） | **L4 `52.9s`**（clone 7.2s + venv 0.2s + torch 38.3s + rest 7.1s）/ **T4 `~85s`**；裁剪 8 项桌面/冗余包（`pywebview`、`triton-windows`、`soundfile`、`imageio-ffmpeg`、`ai-edge-litert`、`insightface`、`onnxruntime`、`timm`）；**必选环境变量**：`DISABLE_CUDA=1`（`hqq`）+ `UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_NO_CACHE=1`（防 T4 12 GiB 容器 OOM）；Headless CLI 必须使用非 repo 根目录作 `cwd`（防 `fizgig.py` 遮蔽包名） | 2026-12-10 (`T4` + `L4`, Driver `580.82.07`, Py `3.13.18`) |
| `.pause_requested` 早停耗时 & 单 epoch 步数建议上限 | 写入 `.pause_requested` 至当前 epoch 边界存盘退出额外开销仅 **`~2.4s`**（`state/` 目录约 `133 MiB`，4 步 768px 总计 `61.2s`）；`--resume <state_dir>` epoch/step 续接 100% 准确。<br>**单 epoch 步数上限（确保 ≤ `240s` 落入 `360s` 优雅窗口）**：**L4**（`1024px bf16` `2.05 s/step`）建议 **≤ `100` 步/epoch**；**T4**（`1024px int8` `18.0 s/step` / `768px int8` `8.5 s/step`）建议 **`1024px` ≤ `12` 步 / `768px` ≤ `24` 步** | 2026-12-10 (`T4` + `L4`) |
| Native WebUI 精确鉴权协议 & 免密注入方案 | **精确协议（纯 HTTP + SSE `/api/log` + Byte-Range，无 WebSocket）**：① `GET /` 注入进程随机 `TOKEN`，`/api/*` 强校验 `X-Fizgig-Token`（或 `?t=`，缺省 `403`）；② 设 `FIZGIG_PASSWORD` 时强校验 `Cookie: fizgig_session=HMAC-SHA256(prefs.web_session_key, FIZGIG_PASSWORD)`（缺省 `401`，错密 `401` + IP 退避 `429`）。<br>**免密注入定案**：控制面每会话生成随机 `FIZGIG_PASSWORD`（≥8 位）与 `web_session_key`（≥24 位），预写 `web_session_key` 入 `user_data/prefs.json`；`fizgig_proxy` 经 Studio 登录与 `owner_id` 校验后，转发至 Native SSH 隧道时统一改写 `Host: 127.0.0.1:8081` 并注入 `Cookie: fizgig_session=<HMAC>`（剥离客户端原始 `Cookie` 与上游 `Set-Cookie`，浏览器零接触密码与上游会话）；实测全功能（含 SSE / Heatmaps / Repair Studio）直入无登录弹窗 | 2026-12-10 (`T4` 经真实 Native SSH + Starlette 反代) |
| `prefs.json` 关键键名与单文件底模路径结构 | 路径 `<repo>/user_data/prefs.json`（支持 `FIZGIG_USER_DATA`，每次请求实时读盘；热重启 `2.27s` 重载）。<br>**单文件底模键名**：Anima = `anima_dit` / `anima_vae` / `anima_text_encoder`（可选 `anima_turbo_dit` / `anima_turbo_lora`）；Krea-2 = `krea2_raw_dit` / `krea2_vae` / `krea2_text_encoder`；MOSS-Image = `moss_image_dit` / `moss_image_vae` / `moss_image_text_encoder` / `moss_image_sft_dit`。<br>**通用控制键**：`lora_output_dir`、`cache_dir`、`web_port`（`"8081"`）、`web_session_key`、`update_check`（`"0"`） | 2026-12-10 (`T4`) |
| `T4` / `L4` 显存峰值 & Anima 稳态精度档位 | **L4（24 GiB, Ada `sm_89`，首选推荐）**：`cache_latents` `2.05 GiB` / `cache_text` `2.48 GiB`；`1024×1024` **`bf16`（`auto`）训练峰值 `5.34 GiB`（`2.05 s/step`）、含 `1024×1024` 采样峰值 `6.72 GiB`**；`int8` `3.88 GiB`（`2.90 s/step`）；`nf4` `3.09 GiB`（`2.35 s/step`）→ **冻结档位：`auto`（原生 `bf16`）**。<br>**T4（15 GiB, Turing `sm_75`，无原生 bf16）**：`cache_latents` `6.81 GiB`（1024px）/ `4.01 GiB`（768px）、`cache_text` `2.38 GiB`；`1024×1024` `bf16`（`auto` 误选）`9.27 GiB`（`27.5 s/step`）、**`int8` `7.38 GiB`（`18.03 s/step`，快 1.53×）**、`nf4` `6.72 GiB`（`28.38 s/step`）；`768×768 int8` 仅 **`4.2 GB`（`8.48 s/step`）**，`1024×1024` 采样峰值 **`7.03 GiB`**（自动 CPU 暂存 DiT 解码）→ **冻结档位：服务端对 T4 显式强制 `int8`（覆盖 `auto`）并默认建议 `768px`** | 2026-12-10 (`T4` + `L4`) |

---

### 阶段 2：轻炼丹闭环（Anima + 续训）+ 原生 Fizgig 工作台 + 同机热复用（`0018_lora_training_runs.py`）— ✅ 已完成

#### 步骤 2.1（P2-A）：数据库 `0018`、四池单实例热复用底座、开机全局抢卡、CU 切段与止损/续期 — ✅ 已完成

##### 已交付文件清单
- **配置与迁移**：`api/app/config.py`、`.env.example`（补齐阶段 2 `LORA_*` 配置与冻结 40 位 `LORA_FIZGIG_COMMIT=f5fec2bbfdb226c921944696fe3f3b6a05468a1c`）、`migrations/versions/0018_lora_training_runs.py`
- **仓储与生命周期/治理联动**：`api/app/gpu/train_repository.py`（`TrainRunRow` / `TrainCheckpointRow` / `FizgigSessionRow`、Loss ≤1000 降采样、脱敏 `tail_log` ≤200 行、`stop_control` 优先级与事务写入、`actual_spec`/截止时间/抢占收口联动、`list_pinned_state_folder_ids`、`list_referenced_base_model_refs`、`list_referenced_dataset_item_ids`）、`api/app/gpu/account_lifecycle.py`、`api/app/gpu/model_library.py`、`api/app/gpu/drive_storage_governance.py`、`api/app/gpu/dataset_service.py`
- **训练池热复用、开机全局抢卡、CU 切段、止损、L0 保活与 P1 通知**：`api/app/gpu/instances.py`、`api/app/gpu/allocation_retry.py`、`api/app/gpu/native_connection.py`、`api/app/gpu/scheduler.py`、`api/app/gpu/ccu.py`、`api/app/gpu/cu_guard.py`、`api/app/gpu/native.py`、`api/app/gpu/scheduler_watchdog.py`、`api/app/telegram_notify.py`
- **自动化测试**：`tests/test_lora_training_foundation.py`（12 项完整覆盖迁移、存储治理与账号生命周期保护、单槽/互斥/热复用、权威源反转与硬时限续期、抢占转 `interrupted_resumable`、开机向上升配与 `actual_spec` 回写、单次负载 CU 增量切段、温和/强制熔断、L0 保活与 P1 通知）

##### 验收清单（全部已通过）
- [x] `migrations/versions/0018_lora_training_runs.py`（`train_runs`、`train_checkpoints`、`fizgig_sessions`，含 `drive_account_id`、`actual_spec`、`cu_baseline_at_start`、`pinned_state_folder_id` 与局部唯一索引，支持 `0017 ↔ 0018` 双向迁移）
- [x] `account_lifecycle.py` 纳入未清理 `train_runs` 与活跃 `fizgig_sessions`（含计算账号占槽保护）并联动 `model_library.save_storage()`；`drive_storage_governance.py` 模型引用分析纳入活跃/可续训训练底模与原生挂载 LoRA；`dataset_service.py` 接入活跃/可续训 `manifest.referenced_item_ids` 软删保护
- [x] `instances.py` 新增 `POOL_TRAINING`，单用户单活跃槽位（含抢卡排队期占槽，取消即释放）与 `active_mode` 进程互斥（`lora_train → retained_idle → fizgig_native` 与空闲 `fizgig_native → 挂起 8081 → lora_train`）；完成路径以 `instance.data` 为权威源（不被旧 `job.policy` 覆盖，优雅超时/熔断/预算耗尽直达 `releasing`）；`retention()` 支持完成后保留、空闲续期与 `extend_hard_deadline` 顺延 `soft_deadline_epoch`；`runtime_missing` 按是否存在已核验 state 分别转 `interrupted_resumable` 或 `failed`（不触发 L3）
- [x] `allocation_retry.py` 接入 `POOL_TRAINING`（方案 B）：仅对新建独立 GPU 实例的开机初始分配生效（排除热复用与已就绪运行中实例）；按全局 GPU 优先级表**仅向上升配**并过滤架构最低显存门槛（显式选号仅在该账号重试、自动选号可轮换、`fizgig_native` 强制 `native_ssh` 账号过滤且 `NATIVE_SSH_FORBIDDEN`/`UNSUPPORTED` 归入 `account_fatal`）；升配拿卡后回写 `actual_spec` 与最终 `account_id` 至 `gpu_jobs`/`gpu_instances`/`train_runs`/`fizgig_sessions`
- [x] `ccu.py` 识别 `lora_train` / `fizgig_native` / `dataset_caption` 并按 `cu_baseline_at_start` 单次负载增量切段（含未结算时长动态费率插值且不受同号并发原生 ComfyUI 干扰）；`cu_guard.py` 温和熔断立即下发 `save_and_stop` 与余额底线 P0 抢占 `force_abort` 强停；L0 TFE 保活覆盖活跃与 `retained_idle` 训练租约；Telegram 新增 P1 `lora_training` 通知

##### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -v tests/test_lora_training_foundation.py` → **12 passed**
- `uv run pytest -q tests/test_lora_training_foundation.py tests/test_lora_dataset_caption.py tests/test_lora_dataset_zip.py tests/test_lora_datasets.py tests/test_allocation_retry.py tests/test_telegram_notify.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_model_library.py tests/test_migrate_v2_db.py tests/test_release_audit_fixes.py tests/test_native_ssh.py tests/gpu/` → **730 passed, 3 subtests passed**

#### 步骤 2.2（P2-B）：Fizgig 双形态引擎、Native SSH 通用反代与产物入库闭环 — ✅ 已完成

##### 已交付文件清单
- **配方目录与 Fizgig 引擎**：`api/app/gpu/train_recipes.py`（`TRAIN_BASE_MODEL_CATALOG` 默认 `external_first`、6 套场景配方、蒸馏底模禁训校验、动态费率 CU 与单 epoch 耗时/360s 优雅窗口预警）、`api/app/gpu/train_fizgig_backend.py`（`TrainerBackend` / `FizgigBackend`、`moss -> moss_image` 显式映射、`dataset.toml` 与 PoC-5 `prefs.json` 合成、按 `actual_spec` 动态重算 `auto` 精度/`block_swap`、T4 强制 `int8` 且升配 L4/A100 切原生 `bf16`、`shell=False` 两步缓存与训练/WebUI 参数数组渲染、能力矩阵二次强校验）
- **远端 Colab 双形态 Worker 与 VM 协议**：`api/app/gpu/train_worker.py`（锁定 40 位 SHA + `uv` PoC-1 OOM 防护安装、SSD 动态余量预检 ≥10 GiB、单文件底模增量预热、Headless CLI / Native WebUI 双模式、启动 WebUI 前彻底清空 Drive Access Token 与环境凭据、`OutputSyncSidecar` 2 周期防读半截 + 仅白名单 Resumable Session URL 分块上传 + 401/404/410 过期重签 + 512px WebP 缩略图内联回传 + 旧 `-state/` 本地清理、L1/L2 同机自愈与 20 分钟失联自保）、`api/app/gpu/train_vm.py`、`api/app/gpu/runtime_worker.py`（注册受控模块）、`api/app/gpu/mcp.py`、`api/app/gpu/compute.py`（`MockGPUExecutor` 完整训练仿真与故障注入钩子）
- **Native SSH 通用隧道与独立端口/域名反代**：`api/app/gpu/native_connection.py`（`NativeSshSessionRef` 扩展 `service_kind`/`remote_port`、`is_fizgig_lease` 强制仅走 `native_ssh` 无 CF 降级）、`api/app/gpu/native_ssh.py`（`session_snapshot` 放行 `POOL_TRAINING` + `fizgig_native`、`forward_local_port` 参数化、`_refresh_idle` 按 `service_kind` 分发绝不误调 `/queue`）、`api/app/gpu/native_relay.py`、`api/app/port_listeners.py`（按 `kind` 分发 `fizgig` 独立监听端口 `LORA_FIZGIG_LISTEN_PORT`）、`api/app/api_access.py`（`kind="fizgig"` 匹配保留 `?t=`）
- **原生 Fizgig 反代网关与会话编排**：`api/app/fizgig_proxy.py`（Studio 鉴权与 `owner_id` 强校验、一次性 handoff JTI 防重放、按 PoC-4 定案重写 `Host: 127.0.0.1:8081` 并注入 `Cookie: fizgig_session=HMAC-SHA256(web_session_key, FIZGIG_PASSWORD)`、剥离客户端 `Cookie` 与上游 `Set-Cookie`、SSE/流式零改写转发、30s 节流刷新 `last_proxy_activity_at`）、`api/app/native_proxy.py`（挂载 `dispatch_fizgig_scope`）、`api/app/gpu/fizgig_session_service.py`（预检、5 秒热切复用、`handoff`、优雅/强制关闭）
- **调度状态机、两段式入库、独立清理与路由**：`api/app/gpu/scheduler_train.py`、`api/app/gpu/scheduler.py`、`api/app/gpu/scheduler_instances.py`、`api/app/gpu/scheduler_watchdog.py`（持久化 `stop_control` 重投、P0/P1/P2/P3 止损仲裁与优雅窗口超期直达强毁、批签去重 Resumable Upload URL、乱序样图缓冲挂载、代际 `state/epoch-N` 原子切换与 `pinned_state_folder_id` 清理保护、`reconcile_training_watchdog`）、`api/app/gpu/caption_service.py`（签发只读下载端点兼容 `lora_train`/`fizgig_native`）、`api/app/gpu/model_library.py`（`copy_and_register_from_drive_file` 两段式仅复制 + `.safetensors` 魔数头/SHA-256 校验 + 幂等提交 `loras`）、`api/app/gpu/train_service.py`（轻炼丹预检/冻结 `manifest.json`/提交/早停/续训事务锁定 `pinned_state_folder_id`/入库/独立 `cleanup-artifacts` `409` 护栏）、`api/app/local_storage.py`（新增 `train_sample_thumbs` 分类与清理）、`api/app/train_routes.py`（阶段 2 全量 REST 端点）
- **自动化测试**：`tests/test_lora_training_engine.py`（9 项专项测试全面覆盖配方/能力矩阵与升配精度重算、`train_worker` 凭据清除/SSD 检查/Sidecar 过期重签与旧 state 清理、Native SSH `service_kind` 分发不误调 `/queue`、`fizgig_proxy` handoff JTI 防重放/PoC-4 Cookie 注入/SSE、`lora_train` 与 `fizgig_native` 调度器全闭环、优雅窗口超时与 watchdog 回收、两段式仅复制入库故障恢复、`cleanup-artifacts` `409` 护栏及阶段 2 HTTP 路由）

##### 验收清单（全部已通过）
- [x] `train_recipes.py`（底模目录 `external_first` + Anima 配方 + 动态费率 CU 预估）
- [x] `train_fizgig_backend.py`（`FizgigBackend`、`dataset.toml`/`prefs.json` 合成、按 `actual_spec` 动态重算 `auto` 精度/`block_swap`——如 T4 强制 `int8`、升配 L4/A100 切原生 `bf16`、Headless CLI 参数数组渲染 `shell=False`、能力矩阵二次强校验）
- [x] `train_worker.py`（`uv` 锁定安装、SSD 动态余量预检 ≥10 GiB、底模增量预热、Headless CLI / Native WebUI 双模式、启动 WebUI 前清空任何 Drive Access Token、Output Sync Sidecar Resumable Upload 续传、L1/L2 同机看门狗、本地旧 `state/` 清理）
- [x] Native SSH 通用隧道改造（仅 Native SSH，无 CF 降级）：`native_connection.py`、`native_ssh.py`（`_refresh_idle()` 按 `service_kind` 分发不误调 `/queue`）、`native_relay.py`、`port_listeners.py`、`api_access.py`
- [x] `fizgig_proxy.py` 与 `fizgig_session_service.py`（鉴权、owner 校验、handoff JTI 防重放、按 PoC 方案免密注入、30s 节流刷新 `last_proxy_activity_at`）
- [x] `scheduler.py` / `scheduler_watchdog.py` 状态机串联：持久化 `stop_control` 重投、批签 Resumable Upload URL、代际 `state/epoch-N` 校验切换与 `pinned_state_folder_id` 续训引用锁、抢占转 `interrupted_resumable`
- [x] `model_library.py` 新增 `copy_and_register_from_drive_file`（两段式仅复制 + `.safetensors` 魔数/SHA-256 核验 + 幂等提交 `loras`）；独立 `cleanup-artifacts`（`409` 护栏）

##### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -v tests/test_lora_training_engine.py` → **9 passed**
- `uv run pytest -q tests/test_lora_training_engine.py tests/test_lora_training_foundation.py tests/test_lora_dataset_caption.py tests/test_lora_dataset_zip.py tests/test_lora_datasets.py tests/test_allocation_retry.py tests/test_telegram_notify.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_model_library.py tests/test_migrate_v2_db.py tests/test_release_audit_fixes.py tests/test_native_ssh.py tests/gpu/` → **739 passed, 3 subtests passed**
- `uv run pytest -q tests/test_weak_api_access.py tests/test_native_comfy.py` → **178 passed**

#### 步骤 2.3（P2-C）：前端炼丹面板与原生 Fizgig 控制台 + 全量验证 — ✅ 已完成

##### 已交付文件清单
- **前端核心与状态管理**：`web/src/lib/route-state.ts`（支持 `#/train/runs?run=<id>`）、`web/src/lib/train-api.ts`（阶段 2 全量 TypeScript 契约、API 客户端与 `submitFizgigHandoff` 隐藏 POST 表单交接）、`web/src/lib/train-studio-helpers.ts`（8 阶段时间轴构造、纯 SVG Loss 曲线几何、Checkpoint × Prompt 矩阵分组与状态标签）、`web/src/components/TrainingStatusStrip.tsx`（跨三子页常驻「炼丹算力状态条」、热切/打开/早停/续期/安全释放快捷动作）、`web/src/components/TrainRunsPanel.tsx`（轻炼丹三层渐进表单、CU/优雅窗口预估预警、运行与挑丹详情、`StageTimelineBar`、运行时遥测、纯 SVG Loss 曲线、脱敏尾部日志、Checkpoint × Prompt 矩阵、`GalleryViewer` 灯箱对比、一键入库模型库 +「去创作页试用 ↗」、送入 Repair Studio、`--resume` 续训弹窗与 opt-in 独立清理）、`web/src/components/FizgigWorkbench.tsx`（原生 Fizgig 启动/5 秒热切、保留时长预设、底模/数据集/LoRA 预挂载、`sync_state_enabled` 默认关开关、POST handoff 新标签打开、Sidecar 实时产物列表与一键入库）、`web/src/pages/TrainStudioPage.tsx`、`web/src/components/TrainStudio.module.css`
- **跨页面联动**：`web/src/lib/gpu-api.ts`、`web/src/components/AccountDirectory.tsx`、`web/src/lib/instance-display.ts`、`web/src/components/v020.module.css`、`web/src/components/InstanceCenter.tsx`（`training` 池标识、完成后保留切换与 `extend_hard_deadline` 顺延）、`web/src/components/InstanceWorkbench.tsx`、`web/src/lib/job-stage-rows.ts`、`web/src/lib/gpu-status-summary.ts`、`web/src/pages/JobsPage.tsx`（`轻炼丹` / `原生 Fizgig` 筛选与任务卡）、`web/src/App.tsx`
- **后端联动与真机联调加固**：`api/app/presenters.py`、`api/app/train_routes.py`（丰富 `GET /api/gpu/train/slot` 活跃运行/会话与实时 CU 增量）、`api/app/gpu/compute.py`（Mock 仿真暂停延迟、步数抢占 `runtime_missing` 与遥测钩子）、`api/app/gpu/train_fizgig_backend.py`（严格对齐冻结 `Fizgig @ f5fec2bbfdb2` 真实 CLI：`cache.py --model --skip_existing`、`train.py --precision/--network_type/--dop/--save_state_on_train_end/--training_maps/--sample_width/--sample_height`）、`api/app/gpu/train_worker.py`（两段式 `uv` 安装、`sample_prompts.txt` 与 `--resume` 状态下载、Fizgig 双序 Loss 日志解析、非阻塞子进程 stdout 队列读取、`user_data/runs.json` 历史桥接、Native WebUI TCP 就绪探活与 stdout 排水、`OutputSyncSidecar` 原子 `training_state.json` 末位提交顺序与 `trn_*` 过滤、WebUI 凭据剥离加固与遥测采集）、`api/app/gpu/train_vm.py`（远端单文件独立导入与退出日志回传）、`api/app/gpu/scheduler_train.py`（`appProperties.studio_file_key` 40 字节 SHA 摘要严守 Google Drive 124 字节上限、`pending_upload_grants` 持久化防 `MCPTransient` 丢凭证、采样图 `_eNNNNNN_PP_` 挂载、`training_state.json` 原子核验提交、强制刷新 Drive Token 30 分钟续签）、`api/app/gpu/native_admission.py`、`api/app/gpu/fizgig_session_service.py`、`api/app/gpu/train_service.py`（显式/热复用账号绑定与 `requested_account_id` 传递）
- **自动化测试**：`tests/test_lora_training_fault_injection.py`（6 大类故障注入全量回归）、`tests/test_lora_training_engine.py`（对齐真实 Fizgig CLI 契约断言）、`web/tests/train-studio-stage2.test.mjs`（阶段 2 前端纯函数与跨页联动单测）

##### 验收清单（全部已通过）
- [x] 前端：顶部常驻「炼丹算力状态条」、轻炼丹三层表单与运行/挑丹详情页（`StageTimelineBar`、运行时遥测、SVG Loss 曲线、脱敏日志、Checkpoint × Prompt 矩阵、`GalleryViewer` 灯箱）、原生 Fizgig 控制台（含热切、POST handoff 与送入 Repair Studio）、`InstanceCenter` / `GpuStatusPopover` / `JobsPage` / `NativeCreatePage` 联动
- [x] 离线 Mock 仿真钩子与 6 大类故障注入自动化回归（四池隔离/热复用/开机全局抢卡仅向上升配与升配后 `auto` 精度重算、续期权威源反转与 `pinned_state_folder_id` 引用锁、反代安全/JTI 防重放与无 Token 边界、止损超时与增量 CU 预算、凭据过期重建 Session URL、两段式入库与清理 `409`）
- [x] **`bero` 真机端到端验收**（显式账号 `s妈妈的ultra`，规格 `T4`，隔离 DB 快照零影响线上）：
  - [x] **路径 A（轻炼丹 + 热切 + Repair Studio + Sidecar + 提升入库）**：Anima Headless（`external_first` 外部直下底模、`768px` T4 强制 `int8` 峰值显存 `4.6 GB` + 完成后保留 15 分钟）全量跑通（`571.9s`），在线采集 `loss_points=2`、`tail_log=114` 行、采样图 WebP 缩略图可读（`sample_thumb_ok=true`）、3 份 Checkpoint 与 Epoch 2 代际 state 核验 `ready`，完成后实例保持 `retained_idle`；同机热复用（warm reuse 环境 + 底模缓存零重下）拉起原生 Fizgig（`44.9s`–`52.2s`），经真实 Native SSH + `FizgigGateway` 验证未认证 `401` / 一次性 handoff JTI 防重放 `401` / 无密码登录 `schema_logged_in=true` / 历史与 Heatmaps `GET /api/runs/train_maps` `200`（3 epochs × 3 keys）/ `prefs.json` 单文件识别 / Repair Studio 加载全部 28 个 Anima Block（`11.5s`）并执行 `block_0` 权重 `0.85` 微调保存（`rescaled_blocks: ["block_0"]`, `840/840 keys`）→ Output Sync Sidecar `17s` 内自动同步 `e2e_stage23_repaired.safetensors` 回 Drive → 一键两段式仅复制提升入库 `model_library`（`loras`, `ready`）并实测校验 Drive 产物 safetensors 头有效（`91,855,000 bytes` / `840` LoRA tensors，结合 PoC-2 同架构 Anima 原生 ComfyUI `LoraLoaderModelOnly` 出图验证可用）
  - [x] **路径 B（续期、早停与续训 + 自动释放零残留）**：4-epoch Anima 运行中经实例中心 API 调用 `extend_hard_deadline=True` 成功顺延硬上限 `+15.3m` 且 `soft_deadline_epoch` 同步顺延 `+15.3m` → Epoch 1 state 核验后主动下发 `save_and_stop`，优雅退出至 `stopped_early`（`latest_verified_state_epoch=2`）→ 释放旧实例后从 Drive `latest_verified_state` 发起一键 `--resume`（Epoch 2 → 3，`post_completion=save`），新 VM 自动拉回 state 精准续训至 `verified_state_ep=3` 并自动释放实例（确认 `Remaining non-deleted instances: 0`，临时 Drive 数据与 `bero:/tmp/stage23_e2e` 均已清空）

##### 已执行的回归命令与实测结果（2026-12-10）
- `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
- `uv run pytest -q tests/test_lora_training_fault_injection.py tests/test_lora_training_engine.py tests/test_lora_training_foundation.py tests/test_lora_dataset_caption.py tests/test_lora_dataset_zip.py tests/test_lora_datasets.py tests/test_allocation_retry.py tests/test_telegram_notify.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_model_library.py tests/test_migrate_v2_db.py tests/test_release_audit_fixes.py tests/test_native_ssh.py tests/test_weak_api_access.py tests/test_native_comfy.py tests/gpu/` → **923 passed, 3 subtests passed**
- `npm --prefix web run test:contract` → **全部契约检查通过**
- `(cd web && node --test tests/train-studio-stage1.test.mjs tests/train-studio-stage2.test.mjs tests/instance-renewal.test.mjs tests/gpu-status-popover.test.mjs)` → **33/33 passed**
- `npm --prefix web run build` → **`tsc -b && vite build` 通过**（`TrainStudioPage` 独立分包 `129.57 kB`）

---

### 阶段 3：Krea-2 & MOSS-Image 配方扩展 + 修丹闭环打磨 + 文档与全仓回归 — ✅ 已完成

#### 实施项
- [x] **（批次 3.1）** 核对冻结 `shootthesound/Fizgig @ f5fec2bbfdb226c921944696fe3f3b6a05468a1c`（`v9.9.5`）源码契约，`FizgigBackend` & `train_recipes.py` 接入 Krea-2 RAW（`Comfy-Org/Krea-2` `krea2_raw_bf16.safetensors` + L4 `auto` INT8 / 实测调优 8 块 block-swap + `--speed_lora` `krea2_turbo_lora_rank_64_bf16.safetensors` 预览）与 MOSS-Image Base（`moss_image_base_bf16.safetensors` + `qwen3.5_9b_int8_convrot.safetensors` 禁用不兼容 `w4a8_gptq` + 显式 `--family moss_image` + `--family_option lownoise_pct=11:7:40:8:3`）4 套配方、`POST /api/gpu/train/presets/{arch}/bind-models` 原生一键底模预设及 `train_worker` 大文件 HEAD 探测并发 range 下载/可选组件容错
- [x] **（批次 3.1）** 打磨 Krea-2 / MOSS-Image `--resume` 断点续训体验（按架构显存门槛屏蔽 T4、补齐账号/保留时长/追加 Epoch 提示、支持 `retained_idle`/空闲 `fizgig_native` 零等待同机热复用续训）及「挑丹卡片 / 模型库 LoRA（`ModelDetailDrawer` + 行菜单） → 一键送入原生 Fizgig Repair Studio（自动匹配架构底模预设与 ≥24G 显卡）」快捷链路
- [x] **（批次 3.3）** 编写用户与运维指南 `docs/LORA_TRAINING.md`（纳入 `T4`/`L4` 真机实测数据、6 套配方与防呆护栏、Native SSH/Nginx 反代、断点续训/热复用与环境变量速查），并同步更新 `README.md`、`README.en.md` 与 `docs/RUNTIME_PROTOCOL.md`（扩展至 5 类受控远端作业）

#### 验收门禁
- [x] **（批次 3.1 离线回归）**：`uv run ruff check api packages/studio-client/src tests`、`uv run pytest -q tests/test_lora_training_phase3.py ...`（155 passed）、`npm --prefix web run test:contract`、前端 Stage 1–3 单测（16/16 passed）及 `npm --prefix web run build`（`TrainStudioPage` 132.63 kB）全部通过
- [x] **（批次 3.2）`bero` 真机 `L4` 验收**（账号 `s妈妈的ultra`，隔离 DB 快照零影响线上）：
  - [x] **Krea-2 RAW 轻炼丹与 `--speed_lora` 8-step Turbo 预览**：`Comfy-Org/Krea-2` 官方 4 文件（~31.8 GiB）经 HEAD 探测并发 range 下载（SSD 余量 `235.6 → 199.5 GiB`）；实测 `auto → int8 + block_swap=8`（较初始 `block_swap=16` `42.4 s/step` 提速 ~3.4× 至 `~12.26 s/step`），峰值显存 **`14.92–14.94 GiB / 24 GiB`**（1024px Turbo 采样期剩余 `10.59 GiB`），Checkpoint / Epoch 状态核验 / 512px WebP 缩略图与断点续传上传零 `Broken pipe` 全通；同机热切原生 Fizgig（`46.7s`–`59.5s`）验证未认证 `401`、一次性 handoff JTI 防重放 `401`、`schema_logged_in=true` 及 `/api/prefs` 全通
  - [x] **MOSS-Image Base 轻炼丹 + 同机热切 Native Fizgig & Repair Studio + 挂起 8081 热复用 `--resume` + 自动释放**：`moss-character`（`--family moss_image`、`qwen3.5_9b_int8_convrot` 9B TE SHA-256 核验与特征预缓存、`--family_option lownoise_pct=11:7:40:8:3`、`int8 + block_swap=8`）2 Epochs 实测全通（`4 checkpoints`、`verified_state_epoch=2`、`sample_thumb_ok=true`，采样期显存占用仅 `4.78 GB / 24 GB`、余量 `16.96 GB`）；同机热复用拉起 Native Fizgig（`87.5s`），经真实 Native SSH + `FizgigGateway` 首连通过（`unauth 401` / `handoff 303` / `replay 401` / `schema_logged_in=true` / `/api/prefs["models"]` 三件套路径完整回填），并完成 MOSS Repair Studio 加载（**42 primary blocks，10.6s 就绪**）与渲染预览（`studio_render_http=200`、`86.1s`、`studio_shown=1`）；随后直接从运行中 Native Fizgig 同机热复用发起 `--resume`（自动终止 `fizgig.py --web` 及 Repair Studio 子进程释放显存、无冲突收口被接管的 WebUI 作业），精准续训至 `verified_state_epoch=2` 并由 `save` 策略自动释放实例（确认 DB 剩余训练实例 `0`、Colab 实盘运行清单 `0`、全部临时 Drive 目录与 `bero:/tmp/stage32_e2e` 均已清空）
  - [x] **3.2 实机加固回写（6 项）**：① Krea-2 L4 默认 `block_swap` 由 `16` 校准为 `8` 并更新步速预估；② `OutputSyncSidecar._upload_file_to_session` 补齐 `_probe_resumable_offset`（`Content-Range: bytes */total`）与 `URLError`/`BrokenPipeError` 断线续传恢复；③ `TrainRunService.resume_run` 支持同规格 `retained_idle` / 空闲 `fizgig_native` 零等待热复用；④ `fizgig_proxy._resolve_upstream` 将 Native SSH 首连等待延长至 `15s`；⑤ `train_worker.py` + `train_vm.py` 记录 `active_child.pid` 并在热复用启动时终止前序 WebUI/Repair Studio 子进程组释放显存与 8081 端口；⑥ `scheduler.py` + `scheduler_train.py` 补齐 `start_training` `MCPTransient` 3 次重试、终态 `_set_state` 同步失败收敛至 `train_runs`/`fizgig_sessions`（不阻断 `allocation_retry`），以及被后续热复用作业接管后的旧 `fizgig_native` 作业无冲突收口（不误报 `InstanceConflict` 且不误删共享租约）；全部补齐离线单测（`tests/test_lora_training_phase3.py` 8/8 通过）
- [x] **（批次 3.3）全仓最终回归全绿**（2026-12-11，顺带修正 `web/tests/drive-storage-governance.test.mjs` 2 处因前序 Drive 治理 UI 重设计陈旧的按钮文案正则）：
  - [x] `uv run ruff check api packages/studio-client/src tests` → **All checks passed!**
  - [x] `uv run pytest -q` → **1472 passed, 3 subtests passed**
  - [x] `npm --prefix web run test:contract` → **全部契约检查通过**
  - [x] `(cd web && node --test tests/*.test.mjs)` → **287/287 passed**
  - [x] `npm --prefix web run build` → **`tsc -b && vite build` 通过**（`TrainStudioPage` 独立分包 `132.63 kB`）

---

## 4. 实施与验收流水记录

| 日期 | 里程碑 | 执行环境 | 关键结果与备注 |
| :--- | :--- | :--- | :--- |
| 2026-12-10 | 阶段 0 + 步骤 1.1（P1-PR1） | 本地离线测试环境 | 完成 `0017` 迁移、数据集基础层、Drive 存储治理与账号生命周期保护、前端默认隐藏开关与数据集工作台；`ruff`、620+18 后端 pytest、274 前端单测、契约检查与 Vite 构建全绿。 |
| 2026-12-10 | 步骤 1.2（P1-PR2） | 本地离线测试环境 + 候选 Fizgig 实测 | 完成三步大 ZIP 分片可恢复异步导入（`chunks/<idx>.part`、`complete` 互斥、`worker` 租约、`watchdog` 过期与崩溃回收、防 Zip Bomb/路径穿越/符号链接）、标准同目录 ZIP + `dataset.toml` 受控导出与前端 UI；候选 `shootthesound/Fizgig @ f1b2db92b513114219986be078851f2d8acbd6d4` 实测 `ConfigSanitizer` + `retrieve_text_encoder_output_cache_batches()` 解析导出包通过；`ruff`、627 后端 pytest、276 前端单测、契约检查与 Vite 构建全绿。 |
| 2026-12-10 | 步骤 1.3（P1-PR3） | 本地离线测试环境 + `bero` 真机 Colab（`s妈妈的ultra`） | 完成 Colab 批量打标全闭环：`caption_batch_worker.py`（CPU 常驻 WD14 / T4 常驻 `llama-server` / `anima-dual` 规范拼接）、双通道下载凭据（公网 HMAC 签名只读流式 + 内网 45m 轮询刷新短期令牌）、算力预检与原生借用互斥围栏（严禁 `POOL_TRAINING`）、可重放 `pending_results.jsonl` + `acked_seq`、严格末批收口与二次乐观锁冲突解决、前端确认弹窗/实时进度/冲突面板与 `JobsPage` 筛选联动；离线 `ruff`、637 后端 pytest、278 前端单测、契约检查与 Vite 构建全绿；`bero` 真机 `s妈妈的ultra` 实测 CPU WD14 30 张（150.8s）与 T4 Qwen3-VL 20 张（412.5s）增量落库、自动释放 VM（剩余 0 台）并清理临时数据集全部通过。 |
| 2026-12-10 | 阶段 2 前置 PoC 门禁（Fizgig 双形态） | `bero` 真机 Colab（`s妈妈的ultra`，隔离 DB 快照，`T4` + `L4`） | 完成全部 7 项实测并回填冻结定案表：锁定 `shootthesound/Fizgig @ f5fec2bbfdb226c921944696fe3f3b6a05468a1c`（`v9.9.5`）；发现 T4 12 GiB 容器 `uv` 并发 OOM 并定案 `UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_NO_CACHE=1` + `DISABLE_CUDA=1`（裁剪 8 项桌面/冗余依赖后冷装 L4 `52.9s` / T4 `~85s`）；验证 Anima 分步预缓存、`1024×1024` 短训收敛（L4 `bf16` `2.05 s/step` 训练峰值 `5.34 GiB` / 采样 `6.72 GiB`；T4 发现 `auto` 误选模拟 `bf16` 27.5 s/step 而 `int8` 快 1.53× 达 `18.03 s/step` / `7.38 GiB`、`768px int8` `8.48 s/step` / `4.2 GB`）、原生 ComfyUI `anima-base-t2i` 肉眼确认 LoRA 生效（`mean_abs_diff=15.15`）、`.pause_requested` 早停（存盘退出开销 `~2.4s`，`state/` `133 MiB`）与 `--resume` 精准续训；经真实 Native SSH + Starlette 反代锁死 WebUI 鉴权协议（`X-Fizgig-Token` + `Cookie: fizgig_session=HMAC(web_session_key, FIZGIG_PASSWORD)`，纯 HTTP + SSE 无 WS）与 `fizgig_proxy` 免密注入、`prefs.json` 本地单文件免下载识别、Heatmaps 与 Repair Studio 渲染/保存；验证同机热切挂起 `1.03s` 释放显存 `2509 MiB → 0 MiB`（`studio_worker.py` 无残留）与 `2.27s` 重载 `prefs.json` 拉起 8081；两台 PoC 实例（`poc-t4-36a9a14c`、`poc-l4-009cbf6d`）与临时文件均已释放清空。 |
| 2026-12-10 | 步骤 2.1（P2-A） | 本地离线测试环境 | 完成 `0018_lora_training_runs` 双向迁移与阶段 2 `LORA_*` 配置（冻结 40 位 `LORA_FIZGIG_COMMIT`）、`TrainRepository` 阶段 2 模型/方法、`account_lifecycle` & `model_library` & `drive_storage_governance` & `dataset_service` 联动、`POOL_TRAINING` 单实例槽位（含抢卡排队期占槽）/进程互斥热复用/完成路径 `instance.data` 权威源反转/`retention()` 与 `extend_hard_deadline` 顺延 `soft_deadline_epoch`/`runtime_missing` 转 `interrupted_resumable` 或 `failed`、`allocation_retry` 方案 B（仅向上升配 + 架构显存门槛 + `fizgig_native` 强制 `native_ssh` 账号过滤 + `actual_spec`/`account_id` 回写）、`ccu.py` 单次负载增量 CU 切段（`cu_baseline_at_start` + 未结算插值）、`cu_guard.py` 温和 `save_and_stop` 与余额底线 P0 抢占 `force_abort`、L0 TFE 活跃/保留保活及 Telegram P1 `lora_training` 通知；`ruff` 与 730 项后端 pytest（含 12 项新增阶段 2.1 专项测试）全绿通过。 |
| 2026-12-10 | 步骤 2.2（P2-B） | 本地离线测试环境 | 完成 `train_recipes.py`（`external_first` 底模目录、6 套配方、动态费率 CU 与单 epoch 240s 预警）、`train_fizgig_backend.py`（`FizgigBackend`、`moss -> moss_image` 映射、`dataset.toml`/`prefs.json` 合成、按 `actual_spec` 动态重算 `auto` 精度/`block_swap`、T4 强制 `int8`/升配 L4 切 `bf16`、`shell=False` 参数数组渲染与能力矩阵二次强校验）、`train_worker.py` & `train_vm.py`（40 位 SHA `uv` 安装、SSD ≥10 GiB 预检、双形态执行、启动 WebUI 前清除全部 Drive Token、`OutputSyncSidecar` 2 周期防读半截 + Resumable Session URL 续传与 401/410 重签 + 本地旧 `state/` 清理 + L1/L2 看门狗）、Native SSH 通用隧道改造（`native_connection`/`native_ssh`/`native_relay`/`port_listeners`/`api_access`，`_refresh_idle` 按 `service_kind` 分发绝不误调 `/queue`）、`fizgig_proxy.py` & `fizgig_session_service.py`（鉴权、`owner_id` 校验、handoff JTI 防重放、PoC-4 Cookie 免密注入、SSE 流式转发与 30s 节流活跃心跳）、`scheduler_train.py` & `scheduler_watchdog.py` 状态机（持久化 `stop_control` 重投、P0/P1/P2/P3 止损、批签去重 Resumable Upload URL、乱序样图挂载、代际 `state/epoch-N` 原子切换与 `pinned_state_folder_id` 续训引用锁）、`model_library.copy_and_register_from_drive_file`（两段式仅复制 + `.safetensors` 魔数头/SHA-256 核验 + 幂等入库 `loras`）、`train_service.py` 独立 `cleanup-artifacts`（`409` 护栏）、`local_storage.py` `train_sample_thumbs` 清理与 `train_routes.py` 阶段 2 全量 API；`ruff`、739 项后端回归（含 9 项新增步骤 2.2 专项测试）及 178 项 Native Comfy / 弱鉴权回归全绿通过。 |
| 2026-12-10 | 步骤 2.3（P2-C） | 本地离线测试环境 + `bero` 真机 Colab（`s妈妈的ultra` / `T4`，隔离 DB 快照） | 完成阶段 2 全套前端 UI（常驻 `TrainingStatusStrip`、三层轻炼丹表单与运行/挑丹详情 `TrainRunsPanel`、原生 Fizgig 控制台 `FizgigWorkbench`、`InstanceCenter`/`GpuStatusPopover`/`JobsPage`/`NativeCreatePage` 跨页联动）与 6 大类离线故障注入回归（`tests/test_lora_training_fault_injection.py`）；在 `bero` 真实 Colab 联调中定位并加固了 5 项真实环境问题（Fizgig `cache.py`/`train.py` 真实 CLI 契约对齐、两段式 `uv` 安装与非阻塞 stdout/History 桥接、Google Drive `appProperties` 124 字节上限改用 40 字节 SHA 摘要、`pending_upload_grants` 持久化防 `MCPTransient` 丢凭证、`native_admission` 尊重热复用/显式账号绑定与 30m 强制刷新 Drive Token）；路径 A（Headless `571.9s` / Loss & 采样缩略图 / 同机热切原生 Fizgig / 代理鉴权 & JTI 防重放 / Heatmaps `200` / Repair Studio 28 块加载与 `block_0=0.85` 保存 / Sidecar `17s` 同步 / 一键入库 91.85 MB 840-tensor LoRA）与路径 B（运行中硬上限续期 `+15.3m` / 主动 `save_and_stop` Epoch 2 落盘 / Drive `--resume` Epoch 2→3 续训 / `save` 自动释放剩余 `0` 实例）全部一次跑通并清空临时数据；最终 `ruff`、923 项后端 pytest、前端契约/33 项相关单测与 `tsc -b && vite build` 全绿通过。 |
| 2026-12-10 | 阶段 3 批次 3.1（配方扩展、一键预设与修丹快捷链路） | 本地离线测试环境 | 对照冻结 Fizgig `f5fec2bbfdb2`（`v9.9.5`）修正 Krea-2 RAW（`krea2_raw_bf16.safetensors` + `krea2_turbo_lora_rank_64_bf16.safetensors`）与 MOSS-Image Base（`moss_image_base_bf16.safetensors` + `qwen3.5_9b_int8_convrot.safetensors` + `flux2-vae_small.safetensors`）官方源并开放全部 6 套配方；`FizgigBackend` 补齐 `--speed_lora`、`--family_option lownoise_pct=11:7:40:8:3`、`--trigger_word`、`nf4` 禁配 `blocks_to_swap`、`INCOMPATIBLE_TEXT_ENCODER` 拦截与 `prefs.json` 预览键；新增 `POST /api/gpu/train/presets/{arch}/bind-models` 一键外链/入 Drive 预设、`train_worker` 大文件 HEAD range 并发下载与可选组件容错；前端打磨轻炼丹/原生 Fizgig 一键底模预设、Krea-2/MOSS 续训显存门槛过滤与 `ModelLibraryPage`/`ModelDetailDrawer` → Repair Studio 跨页直达；`ruff`、151 项后端回归（含 4 项新增 P3 专项测试）、前端契约/16 项 Stage 1–3 单测与 `tsc -b && vite build` 全绿通过。 |
| 2026-12-10 | 阶段 3 批次 3.2（`bero` 真机 L4 实测与生产加固） | `bero` 真机 Colab（`s妈妈的ultra` / `L4`，隔离 DB 快照）+ 本地离线回归 | 在真实 Colab `L4`（24 GiB）上完成 Krea-2 RAW（`auto → int8 + block_swap=8`，`~12.26 s/step`，峰值 `14.92–14.94 GiB`，8-step Turbo 采样 + 断点续传零 `Broken pipe` + 同机热切 Native Fizgig 46.7s）与 MOSS-Image Base（`moss-character`、`--family moss_image`、9B `qwen3.5_9b_int8_convrot` SHA-256 与特征预缓存、`lownoise_pct=11:7:40:8:3`、2 Epochs 4 checkpoints、`ver_ep=2`、采样显存仅 `4.78 GB` / 余量 `16.96 GB`）全链路验收；同机热复用 Native Fizgig（`87.5s`）经真实 Native SSH + `FizgigGateway` 完成 MOSS Repair Studio（42 blocks、`10.6s` 加载、`86.1s` 渲染 `studio_shown=1`）并直接挂起 8081 同机热复用 `--resume` 精准续训至 `ver_ep=2` 后由 `save` 自动释放（DB 训练实例 `0`、Colab 实盘清单 `0`、Drive 与 `bero:/tmp/stage32_e2e` 均清空）；实机中定位并回写 6 项生产加固（Krea-2 L4 `block_swap=8` 校准、Resumable Upload 偏移探测重传、`resume_run` 零等待热复用、`fizgig_proxy` 15s SSH 首连等待、`active_child.pid` 跨代子进程显存释放、`scheduler` 终态失败同步/`start_training` `MCPTransient` 重试/热复用接管无冲突收口），新增 4 项专项单测（`test_lora_training_phase3.py` 8/8 通过）并通过 155 项 LoRA 炼丹与模型库回归。 |
| 2026-12-11 | 阶段 3 批次 3.3（文档交付、索引更新与全仓最终回归） | 本地全仓离线回归环境 | 编写用户与运维指南 `docs/LORA_TRAINING.md`（覆盖启用入口、Native SSH 与 Nginx SSE 反代、数据集与批量打标、6 套配方与非蒸馏底模护栏、`T4`/`L4` 实测性能与单 Epoch 步数建议、断点续训/同机热复用/Repair Studio、CU 控费与存储治理及环境变量速查）；同步更新 `README.md`、`README.en.md`、`docs/RUNTIME_PROTOCOL.md`（扩展至 5 类受控远端作业）及本文档；顺带修复 `web/tests/drive-storage-governance.test.mjs` 2 处因前序 UI 重设计陈旧的按钮文案断言；最终全仓 5 项回归全绿：`ruff` 通过、全量 `pytest` `1472 passed, 3 subtests passed`、`test:contract` 通过、全量前端单测 `287/287 passed`、`tsc -b && vite build` 通过（`TrainStudioPage` `132.63 kB`）。 |
