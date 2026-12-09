# Colab LoRA 炼丹工作台（数据集、Colab 批量打标与 Anima / Krea-2 / MOSS-Image 训练）技术设计方案

> **基线版本**：本文档基于 `main` 分支提交 `c80325a`（v2 原生 ComfyUI 统一架构，Alembic 基线 `0015_v2_cleanup`）编写，为 **v2 审计修订稿**，已全量吸纳静态审计的 2 项 P0、5 项 P1 与 2 项收口建议。方案严格遵循项目既有工程原则：受控远端执行（[RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md)）、宿主机零大模型/零原图囤积（[local_storage.py](../../api/app/local_storage.py)）、算力与 Google Drive 长期存储解耦（[MODEL_LIBRARY.md](../MODEL_LIBRARY.md)）、权威 CU 账本与两道熔断（[CU_ACCOUNTING_AND_FUSES.md](../CU_ACCOUNTING_AND_FUSES.md)）、控制面代签可续传上传会话（[model_transfer_worker.py](../../api/app/gpu/model_transfer_worker.py)）及原生借用互斥围栏（[reverse_borrow.py](../../api/app/gpu/reverse_borrow.py)）。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

在 ComfyUI 进阶创作场景中，面对特定画师画风、固定原创/同人角色或垂直视觉概念，仅靠底模权重与提示词工程往往难以稳定复现细节。Colab GPU Studio 已经具备了多账号调度、权威 CU 账本、两道真熔断、统一模型库、Google Drive 持久化、L0 活跃态保活与自部署 Colab 图片反推等核心底座。

本方案旨在这些既有底座之上，构建一套**闭环、低成本、可止损、与原生 ComfyUI 零冲突**的 **Colab LoRA 炼丹工作台**，实现「**选图建集 → Colab 批量打标与精修 → 能力驱动配方发起训练 → 在线看丹与可控早停/续训 → 网格挑丹一键入库 → 创作页立即试画**」的端到端体验。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **首批目标底模架构** | 聚焦当前主力三类现代 DiT 架构：**Anima**、**Krea-2**、**MOSS-Image**。初版仅支持**常规文生图 LoRA**（角色 / 画风 / 概念，单图 + 文本标注），**不**纳入 Krea-2 / MOSS-Image 的成对图 Edit / 多参考图训练（留作后续扩展）。 |
| **双受控训练引擎架构** | 保留 `TrainerBackend` 统一抽象，按上游实际维护入口拆分为两个受控后端实现（各自独立锁定 40 位 commit SHA、依赖锁文件、模型哈希与导出格式）：<br>1. **`SdScriptsBackend`**（`kohya-ss/sd-scripts`）：负责 **Anima**（`anima_train_network.py`，阶段 2 打样）与 **MOSS-Image**（`moss_image_train_network.py`，阶段 3）；<br>2. **`MusubiTunerBackend`**（`kohya-ss/musubi-tuner`）：负责 **Krea-2**（`krea2_train_network.py`，阶段 3）。 |
| **阶段 2 前置实测门禁** | 在阶段 2 正式编码前，先完成一次真实 Colab 短跑 PoC（Anima + `sd-scripts`）：验收有限 Loss、真实验证采样图、权重落盘，以及在原生 ComfyUI 加载后 LoRA 确实生效；T4 `fp16` 与各档显存配置以实测结果定案。 |
| **数据集准备方式** | 在 **Studio 网页一站式完成**：支持从「原生作品库」多选导入（预检区分同 Drive 账号 `files.copy` 与跨 Drive 账号受控流式传输，可选继承正向提示词）、本地多图上传、以及本地 ZIP 批量导入（自动配对同名 `.txt`）。同时保留**一键导出标准数据集 ZIP（图片与同名 `.txt` 同目录 + `dataset.toml`）**与导入外部 LoRA 的互操作能力。 |
| **批量打标策略** | 以 **Colab 自部署算力为主**：WD14 v3 默认跑在低价 **Colab CPU**，JoyCaption / Qwen-VL 默认跑在 **Colab T4**（常驻 `llama-server` 批量连续推理）；同时保留免 GPU 通道（HF Space WD14 / 内置 LLM Vision API）作为可选补充。采用**可重放待确认结果日志 + 条目版本乐观锁**防漏标与并发编辑冲突。 |
| **GPU 实例与四池隔离** | 原有 `native`、`reverse`、`cpu_transfer` 保持不变，新增独立 **`training`** 池：<br>1. **炼丹（`training`）**：绝对独立按需分配，跑完/早停/熔断立即销毁，绝不与 ComfyUI 混跑，也不承担打标；<br>2. **批量打标（`dataset_caption`）**：归入 `reverse` 体系，采用**显式二选一确认**——新建独立低价实例（CPU / T4，跑完即毁）或借用当前空闲的 `native` 原生实例（复用 `reverse_borrow.py` 互斥围栏），绝不复用炼丹实例。 |
| **能力驱动的三层配方** | 采用**场景配方（6 套预设） + 少量关键参数（常显） + 可选高级参数（折叠）**三层体验；参数合法性与互斥关系由服务端按 **`backend × arch × gpu`** 动态下发能力矩阵（`capabilities`）并在提交时二次强校验。 |
| **止损、续训与凭据机制** | 1. 确立硬优先级：**`余额底线强制熔断 / 绝对硬时限 > 优雅存盘与上传窗口（固定超时封顶） > 正常训练`**，到期先回收 VM，保留上一个已核验检查点；<br>2. 续训依赖不可变 **`manifest.json`** 冻结输入与**代际目录提交 `state/step-<N>/`**；<br>3. 绝不向 Colab 下发 Refresh Token，多小时上传复用控制面代签的 **Google Drive Resumable Upload Session URL**；<br>4. 首版**关闭** Drive 可执行 `venv` 归档缓存，统一采用锁定依赖安装，规避 Colab 镜像 ABI 漂移与校验风险。 |
| **产物入库与清理边界** | 网格挑丹后严格执行**「仅复制（绝不 move）并核验目标 → 幂等提交模型库 `ready` → 独立且默认不勾选的显式清理」**；活跃训练及被续训引用的状态与检查点受保护拒绝清理。 |

---

## 2. 总体架构、四池隔离与核心不变量

### 2.1 系统协作拓扑

```mermaid
flowchart TB
    subgraph FE["Web 前端 (web/src)"]
        Gallery["作品库 (NativeGalleryPanel)\n多选导入数据集"]
        DSUI["炼丹 - 数据集工作台\n上传 / ZIP导入 / 批量打标 / 词频精修 / 导出ZIP"]
        TrainUI["炼丹 - 发起与任务详情\n能力驱动配方 / 8阶段进度 / Loss曲线 / 网格挑丹"]
        CreateUI["创作页 (NativeCreatePage)\n一键带入已入库 LoRA 与触发词"]
    end

    subgraph CP["VPS 控制面 (api / worker / watchdog)"]
        TrainAPI["train_routes.py\n数据集CRUD / 批量打标 / 能力下发 / 训练控制"]
        DSMgr["dataset_service.py\nDrive同步 / 跨号预检 / ZIP校验 / 缩略图 / 标签批处理"]
        Backend["train_backends.py + train_recipes.py\nSdScriptsBackend / MusubiTunerBackend / 能力校验"]
        Borrow["reverse_borrow.py\n复用原生ComfyUI互斥围栏"]
        Sched["scheduler.py + cu_guard.py + watchdog\n四池调度 / 上传会话签发 / 止损优先级仲裁 / CU账本"]
        ModLib["model_library.py\n仅复制核验归档入库 (loras)"]
        DB[("SQLite / Postgres\n0016: train_datasets / train_dataset_items\n0017: train_runs / train_checkpoints\ngpu_jobs / gpu_instances / gpu_leases")]
    end

    subgraph Drive["Google Drive (drive.file 长期存储)"]
        DrvDS["datasets/{dataset_id}/images/"]
        DrvRun["training-runs/{run_id}/\nmanifest.json / checkpoints / samples / state/step-N"]
        DrvMod["models/by-sha256/\n底模复用与 LoRA 归档"]
    end

    subgraph Colab["Google Colab 远端执行层"]
        CapVM["批量打标运行时 (POOL_REVERSE 或借用 POOL_NATIVE)\ncaption_batch_worker.py\nCPU WD14 / T4 llama-server + 待确认结果日志"]
        TrainVM["独立炼丹运行时 (POOL_TRAINING)\ntrain_worker.py (独立 venv)\nSdScripts / MusubiTuner + 可续传会话上传"]
    end

    Gallery --> DSUI
    DSUI --> TrainAPI
    TrainUI --> TrainAPI
    TrainAPI --> DSMgr
    TrainAPI --> Backend
    TrainAPI --> ModLib
    TrainAPI --> DB
    DSMgr --> DrvDS
    ModLib --> DrvMod
    ModLib -.-> CreateUI

    TrainAPI --> Sched
    Sched <--> Borrow
    Sched --> DB
    Sched -->|"受控引导 / acked_seq 确认"| CapVM
    Sched -->|"受控引导 / control.json / upload_grants.json"| TrainVM

    CapVM <--> DrvDS
    TrainVM <--> DrvMod
    TrainVM <--> DrvDS
    TrainVM <--> DrvRun
```

### 2.2 四算力池隔离与借用矩阵

扩展 [instances.py](../../api/app/gpu/instances.py#L28-L31) 的池定义：

```python
POOL_NATIVE = "native"
POOL_REVERSE = "reverse"
POOL_CPU_TRANSFER = "cpu_transfer"
POOL_TRAINING = "training"
VALID_POOLS = frozenset({POOL_NATIVE, POOL_REVERSE, POOL_CPU_TRANSFER, POOL_TRAINING})
```

| 算力池 | 承担作业 (`job_kind`) | 典型规格 | 允许被谁借用 / 复用 | 释放与保活策略 |
| :--- | :--- | :--- | :--- | :--- |
| **`native`** | `native_comfy` | T4 / L4 / A100 | 空闲时可被单图反推与 `dataset_caption` 临时借用（受 `reverse_borrow.fence` 保护） | 长驻空闲超时回收 + L0/L1/L2/L3 |
| **`reverse`** | `image_reverse`、`dataset_caption` | CPU (WD14) / T4 (VLM) | 同池内短保留实例可被后续反推/打标复用 | 默认批量打标跑完即毁（`idle_retention_minutes=0`），可选短保留 5–15 分钟；不触发 L3 |
| **`cpu_transfer`** | `model_transfer` | CPU | 不可复用/借用 | 传输完即毁；不触发 L3 |
| **`training`** | `lora_train` | T4 / L4 / A100 / H100 | **严格独占，绝不被任何其他池复用或借用** | 开启 L0 活跃态 TFE 保活；完成后 / 早停后 / 熔断或硬时限回收时**立即销毁**；**不自动触发 L3 换机**（由用户显式一键「从已核验状态续训」，防止失控烧卡） |

### 2.3 核心系统不变量

1. **宿主机零大模型与零原图囤积**：VPS 控制面绝不加载 PyTorch / ONNX / llama.cpp，也绝不长期留存数据集原图、checkpoint 或 `save_state`；原图与训练产物统一落在 Google Drive，VPS 仅存去 EXIF WebP 缩略图与 SQLite 结构化索引。
2. **受控代码与零任意执行**：延续 [RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md) 安全模型，远端仅执行仓库审定的 `caption_batch_worker.py`、`train_worker.py` 与锁定 40 位 commit SHA 的 `sd-scripts` / `musubi-tuner`；前端只能提交结构化 JSON 配置，严禁传入任意 Shell 命令、自定义 Python 脚本、任意下载 URL 或原始未校验 TOML。
3. **训练池硬隔离**：`POOL_TRAINING` 实例在准入、调度、借用与清理路径上与 `POOL_NATIVE` / `POOL_REVERSE` 完全隔离；训练环境位于 `/content/ai-studio/train/`，绝不污染 ComfyUI 插件或全局 `site-packages`。
4. **原生借用打标零破坏**：`dataset_caption` 借用 `native` 实例时，100% 沿用 [reverse_borrow.py](../../api/app/gpu/reverse_borrow.py) 的 `dispatch_lock` 互斥围栏、`/queue` 空闲校验、`/free` 只清显存不清模型、不改 `instance_pool`、不缩减原定保留时长。
5. **批量打标可重放且尊重人工编辑**：远端结果按 `execution_id` 持久化待确认队列，控制面同事务落库与推进 `acked_seq`，并使用条目 `version` 乐观锁保护用户在途手工修改；已确认落库的结果可保留，未确认项可安全重跑。
6. **止损优先级绝对权威**：任何情况下遵循 **`余额底线强制熔断 / 绝对硬时限 > 优雅存盘与上传窗口 > 正常训练`**；优雅上传超期必须立刻回收 VM 止损，绝不因 Drive 故障无限拖住实例空烧 CU。
7. **无长效凭据外泄**：绝不向 Colab VM 传递 Google OAuth Refresh Token；多小时训练上传全部经由控制面按需签发的 Google Drive Resumable Upload Session URL 完成，下载短令牌由控制面按需刷新。
8. **续训输入不可变与状态代际提交**：训练提交时冻结不可变 `manifest.json`，被引用原图受删除保护；`save_state` 按代际目录 `state/step-<N>/` 上传并核验完整后才切换活跃指针，绝不就地覆写上一代有效状态。
9. **入库与清理严格解耦**：挑丹入库强制先**仅复制**至 `models/by-sha256/` 并核验后幂等提交 `ready`；清理中间产物为独立且默认不勾选的显式动作，且拒绝清理活跃训练或被续训引用的产物。
10. **分期平滑升级与离线可测**：阶段 1（`0016`）与阶段 2（`0017`）使用独立 Alembic revision；在 `GPU_REAL_ENABLED=0` 离线 Mock 模式下，全部核心路径（含故障注入与并发冲突）均可零真 GPU 自动化验证。

---

## 3. 数据模型与存储布局

### 3.1 分期独立数据库迁移

严格拆分为两次独立 Alembic 迁移（沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`：`id`, `owner_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`，全部按 `owner_id` 隔离），确保阶段 1 已部署实例平滑升级至阶段 2：

#### 阶段 1 迁移：`migrations/versions/0016_lora_datasets.py`

1. **`train_datasets`（炼丹数据集）**
   - `id`：`str(64)`（`tds_<uuid>`），`owner_id`（索引），`state`：`"ready"` / `"importing"` / `"deleting"`
   - `data`（JSON）：
     ```json
     {
       "name": "画师A-水彩风",
       "description": "45张精选图，目标 Anima / Krea-2",
       "target_arch": "anima",
       "concept_type": "style",
       "trigger_word": "artist_alpha_watercolor",
       "keep_tokens": 1,
       "drive_account_id": "acct_xxx",
       "drive_folder_id": "<google_drive_folder_id>",
       "image_count": 45,
       "included_count": 43,
       "captioned_count": 43,
       "total_bytes": 182451200,
       "cover_item_id": "tdi_xxx",
       "default_caption_prompt": "Describe the subject, pose, clothing, composition and background. Ignore the painting style, brush strokes and color palette."
     }
     ```

2. **`train_dataset_items`（数据集图片与标注条目）**
   - `id`：`str(64)`（`tdi_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`sha256`（复合索引 `(owner_id, dataset_id, sha256)`）
   - `version`：`int`（**每次标注或状态变更自增，用于批量打标落库的乐观锁冲突保护**）
   - `state`：`"ready"` / `"pending_upload"` / `"soft_deleted"` / `"deleted"`（被活跃或可续训训练 `manifest.json` 引用的条目删除时置 `soft_deleted` 并保留 Drive 原图直至引用解除）
   - `data`（JSON）：
     ```json
     {
       "filename": "001.png",
       "mime": "image/png",
       "width": 1024,
       "height": 1536,
       "size_bytes": 2418200,
       "drive_file_id": "<google_drive_file_id>",
       "source_kind": "native_gallery",
       "source_account_id": "acct_xxx",
       "source_asset_id": "nat_xxx",
       "included": true,
       "caption": "artist_alpha_watercolor, 1girl, solo, standing by window...",
       "caption_source": "colab_qwen3_vl",
       "caption_updated_at": "2026-12-09T06:00:00Z",
       "wd14_tags": ["1girl", "solo", "window"],
       "vlm_caption": "A young woman standing by a sunlit window...",
       "quality_warnings": []
     }
     ```

3. **`train_caption_runs`（批量打标批次进度与确认游标）**
   - `id`：`str(64)`（`tcap_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`job_id`（索引，关联 `gpu_jobs.id`）
   - `state`：`"queued"` / `"running"` / `"completed"` / `"partial_interrupted"` / `"cancelled"` / `"failed"`
   - `data`（JSON）：
     ```json
     {
       "execution_id": "<uuid4>",
       "engine": "qwen3-vl-8b-instruct-q4",
       "overwrite_mode": "missing_only",
       "target_items": [
         {"item_id": "tdi_001", "expected_version": 2}
       ],
       "acked_seq": 25,
       "completed_item_ids": ["tdi_001", "..."],
       "conflict_items": [
         {"item_id": "tdi_009", "expected_version": 2, "actual_version": 3, "candidate_caption": "..."}
       ],
       "failed_items": []
     }
     ```

#### 阶段 2 迁移：`migrations/versions/0017_lora_training_runs.py`

4. **`train_runs`（LoRA 训练运行记录）**
   - `id`：`str(64)`（`trn_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`job_id`（索引，关联 `gpu_jobs.id`），`parent_run_id`（`str(64) | None`，续训来源）
   - `state`：`"queued"` / `"running"` / `"stopping"` / `"completed"` / `"stopped_early"` / `"interrupted_resumable"` / `"failed"` / `"cancelled"`
   - `data`（JSON）：
     ```json
     {
       "name": "artist_alpha_anima_v1",
       "arch": "anima",
       "recipe_id": "anima-style-lora",
       "backend": "sd_scripts",
       "backend_commit": "<pinned-40-char-sha>",
       "trigger_word": "artist_alpha_watercolor",
       "base_models": {
         "dit": {"model_id": "ml_xxx", "filename": "anima-base-v1.0.safetensors", "sha256": "...", "source_mode": "library"},
         "text_encoder": {"model_id": "ml_yyy", "filename": "qwen_3_06b_base.safetensors", "sha256": "...", "source_mode": "library"},
         "vae": {"model_id": "ml_zzz", "filename": "qwen_image_vae.safetensors", "sha256": "...", "source_mode": "library"}
       },
       "manifest": {
         "drive_file_id": "<manifest_json_drive_file_id>",
         "sha256": "<manifest_sha256>",
         "included_count": 43,
         "referenced_item_ids": ["tdi_001", "..."]
       },
       "config": {
         "max_train_steps": 1200,
         "save_every_n_steps": 300,
         "sample_every_n_steps": 300,
         "sample_prompts": ["artist_alpha_watercolor, 1girl, portrait..."],
         "network_dim": 16,
         "network_alpha": 16,
         "learning_rate": 5e-5,
         "optimizer": "adamw8bit",
         "lr_scheduler": "cosine",
         "resolution": 1024,
         "precision_mode": "fp16",
         "cache_te_outputs": false,
         "shuffle_caption": true,
         "block_swap": 0,
         "save_state": true,
         "max_cu_budget": 15.0,
         "max_runtime_minutes": 180
       },
       "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
       "drive_run_folder_id": "<google_drive_folder_id>",
       "stop_control": {
         "requested_mode": null,
         "requested_reason": null,
         "requested_at": null,
         "grace_deadline_epoch": null,
         "ack_at": null
       },
       "progress": {
         "stage": "train_loop",
         "current_step": 600,
         "total_steps": 1200,
         "current_epoch": 5,
         "loss_ema": 0.142,
         "lr": 4.2e-5,
         "it_per_sec": 0.85,
         "eta_seconds": 705,
         "vram_used_gb": 11.8
       },
       "loss_history": [{"step": 50, "loss": 0.28}, {"step": 100, "loss": 0.21}],
       "verified_states": [
         {"step": 300, "drive_folder_id": "<fid_300>", "files_sha256": "...", "verified_at": "..."},
         {"step": 600, "drive_folder_id": "<fid_600>", "files_sha256": "...", "verified_at": "..."}
       ],
       "latest_verified_state_step": 600,
       "latest_verified_state_folder_id": "<fid_600>",
       "stop_reason": null,
       "cu_spent": 1.85
     }
     ```

5. **`train_checkpoints`（训练检查点与验证样图索引）**
   - `id`：`str(64)`（`tck_<uuid>`），`owner_id`（索引），`run_id`（索引），`step`（索引）
   - `state`：`"uploading"` / `"ready"` / `"promoted"` / `"cleaned"`
   - `data`（JSON）：含 `epoch`、`filename`、`drive_file_id`、`size_bytes`、`sha256`、`samples`（`prompt_index`、`prompt`、`seed`、`drive_file_id`、`thumb_relpath`）、`promoted_model_id`、`promote_idempotency_key`、`cleaned_at`。

6. **与既有 `gpu_jobs` 的协同**
   - 新增两个 `job_kind`：`dataset_caption`（`workflow_key = "tool/dataset-caption"`）与 `lora_train`（`workflow_key = "tool/lora-train"`）；
   - 严禁使用 `system/` 前缀，确保在 [JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 正常展示并完整纳入 CU 账本。

---

### 3.2 Google Drive 存储布局

绑定统一模型库使用的长期存储 Drive 账号（`model_library.storage_settings().account_id`，仅需既有 `drive.file` 权限），在 `AI-Studio/<owner>/` 下新增 2 个隔离顶层目录（**首版不建 `training-env-cache/`**）：

```text
AI-Studio/<owner>/
  models/                              # 既有：统一模型库（by-sha256 / native-index）
  native-comfy/                        # 既有：原生 ComfyUI 工作流/输出/插件归档/env-cache
  datasets/                            # 新增：炼丹数据集原图存储
    <dataset_id>/
      images/<item_id>.<ext>           # 不可变原图文件
      meta.json                        # 轻量灾备元数据快照
  training-runs/                       # 新增：炼丹运行产物
    <run_id>/
      manifest.json                    # 提交时冻结的不可变输入清单（图片/哈希/最终caption/底模/后端commit）
      checkpoints/<name>-step000300.safetensors
      samples/step000300_p0.png
      state/
        step-000300/                   # 代际目录：先完整上传并核验，再切换 DB 活跃指针
        step-000600/                   # 切换成功后再异步清理 step-000300 等更老代际
```

### 3.3 VPS 本地轻量存储与存储治理扩展

- `data_dir/dataset-thumbs/<owner_hash>/<dataset_id>/<item_id>.webp`（400px 去 EXIF 缩略图）
- `data_dir/train-sample-thumbs/<owner_hash>/<run_id>/s<step>_p<idx>.webp`（512px 去 EXIF 验证样图预览）
- `data_dir/train-import-tmp/`（ZIP 导入流式解压临时目录，单请求结束后 `finally` 立即物理删除，纳入 `temp_and_orphans` 兜底清理）
- 在 [local_storage.py](../../api/app/local_storage.py#L48-L57) 的 `_CLEANUP_ACTIONS` 新增 `train_sample_thumbs`，严格执行「先删盘、后写库」与 `Cache-Control: private, no-store`。

---

## 4. 一站式数据集工作台与 Colab 批量打标设计

### 4.1 三种入图通路、跨账号边界与安全护栏

1. **从「原生作品库」多选导入（含 Drive 跨账号边界）**：
   - 核对 [native_outputs.py:480](../../api/app/gpu/native_outputs.py#L480) 可知，每条原生作品记录自带 `account_id`，可能与数据集绑定的模型库 `drive_account_id` 不同（Google Drive `files.copy` 不支持跨账号直拷贝）；
   - 因此引入导入预检接口（`POST /api/gpu/train/datasets/{id}/import/gallery/preview`），逐条校验归属与账号：
     - **同 Drive 账号**：走服务端 Drive API `files.copy` 零流量复制；
     - **跨 Drive 账号**：预检显式标注 `cross_account_count` 与预计传输体积。当 `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=1`（默认开启）时，由控制面按 **16 MiB 分块流式转发**（从源账号下载流直接写入目标账号 Drive Resumable Upload，**零 VPS 落盘**，受单次数量上限 `100` 与并发锁保护）；当该开关设为 `0` 时，预检明确拒绝跨账号条目并提示原因。
   - 支持勾选「继承 PNG 元数据中的正向提示词作为初始标注草稿」。
2. **本地多图上传**：
   - 单图上限 `32 MiB`，硬像素上限 `64 MP`（Pillow 魔数与尺寸校验），流式计算 SHA-256 集内查重 → 直传 Drive → 落盘 400px WebP 缩略图 → 立即丢弃原图缓冲。
3. **本地 ZIP 批量导入**：
   - 防 Zip Bomb 护栏：单 ZIP 上限默认 `2 GiB`、最大条目数 `2000`、最大解压总字节 `4 GiB`、异常压缩比拒绝、严格拒绝绝对路径 / `../` / 符号链接、忽略 `__MACOSX` 与隐藏文件；
   - 仅放行 `.png/.jpg/.jpeg/.webp` 与同目录同主文件名 `.txt`（UTF-8，上限 `16 KiB`）自动配对为初始 `caption`，集内同 SHA-256 自动去重。

### 4.2 标签精修工具条与标准 ZIP 导出契约

- **触发词与词频治理**：支持 `trigger_word` + `keep_tokens` 一键幂等前置；统计全集英文逗号分隔 tag 词频 TOP 列表，支持一键全集移除指定高频特征词（炼角色去偏利器）；支持批量查找替换、追加前后缀、单图 `included` 开关与分辨率/长宽比体检。
- **标准 ZIP 导出布局与临时盘预算（`POST /api/gpu/train/datasets/{id}/export-zip`）**：
  - **目录结构严格兼容真实训练器**：图片与同名 `.txt` **位于同一目录**，根目录提供可直接被 `sd-scripts` / `musubi-tuner` 读取的 `dataset.toml`：
    ```text
    <dataset_slug>/
      dataset.toml                     # image_directory = "./dataset", caption_extension = ".txt"
      dataset/
        0001.png
        0001.txt
        0002.webp
        0002.txt
    ```
  - **临时盘与并发保护**：鉴于 [batch_zip.py:195](file:///home/dev/workspace/projects/colab-comfy-studio/api/app/batch_zip.py#L195) 的 `open_zip_spool()` 在超过内存阈值后会溢写至临时盘，导出接口强制施加：
    - 并发上限：每用户最多 `1` 个、全局最多 `2` 个在途导出；
    - 体积预算：导出前校验数据集总字节不超过 `LORA_DATASET_MAX_EXPORT_MB`（默认 `4096 MiB`）且临时盘剩余空间至少为预估体积的 `1.5× + 1 GiB`；
    - 断连回收：使用显式 `try / finally` 与流式响应关闭钩子，客户端中途断开或异常时立即关闭并解除临时 spool 文件。

### 4.3 Colab 批量打标引擎、算力分配与可重放一致性（`dataset_caption`）

#### 1. 支持的打标引擎

| 引擎 Key | 底层实现 | 最低算力 | 适用架构 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `wd14-swinv2-v3` / `wd14-eva02-large-v3` | Colab `onnxruntime`（CPU） | **Colab CPU** (`~0.07 CU/h`) | **Anima**（主力） | 复用 [reverse_models.py](../../api/app/gpu/reverse_models.py) 锁定权重，单进程常驻推理 |
| `qwen3-vl-8b-instruct-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / MOSS-Image / Anima** | 细节与中英双语描述最强 |
| `qwen25-vl-7b-captioner-relaxed-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / MOSS-Image** | 生图专精、无审查、叙事自然 |
| `joycaption-beta-one-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / Anima** | 欧美/二次元风格化描述强 |
| `anima-dual`（串联） | 同机先 WD14 后 VLM | **T4** (15GB VRAM) | **Anima**（双模态推荐） | 一次开机输出 `tags + natural language` 组合标注 |
| `hf_space_wd14` / `llm_api`（可选免 GPU） | 复用既有免 GPU 反推链路 | **免 GPU** | 轻量补标 | 零 CU 备选 |

#### 2. GPU 实例分配策略（与炼丹实例完全解耦）

沿用单图反推的「**预检 → 显式二次确认弹窗 → 提交**」三步交互（绝不允许选择或复用 `POOL_TRAINING` 实例）：
- **WD14 v3**：默认推荐 **新建独立 Colab CPU 实例（跑完即毁）**；有空闲 `native` 实例也列出供“0 等待复用”，若为 L4/A100 标示「无需占用大卡」。
- **VLM 或串联模式**：
  - 存在空闲 `native` 实例（显存 ≥ 15GB、规格 `T4/L4`）且待打标图数 `≤ 80` 张 → 推荐 **借用该空闲 `native` 实例**（经 [reverse_borrow.py](../../api/app/gpu/reverse_borrow.py) 互斥围栏保护，明示预计占用分钟数）；
  - 无空闲 `native` 实例、或 `native` 为 `A100/H100`、或待打标图数 `> 80` 张 → 推荐 **新建独立 T4 实例（默认跑完即毁，可选 5–15 分钟短保留）**。

#### 3. 批量打标 Worker 与可重放回报 / 并发编辑冲突规则

1. **常驻单次加载 + Drive 直拉原图**：VLM 模式起本机 `127.0.0.1` `llama-server` 仅加载一次权重连续处理整批图；Colab 凭控制面下发的短期只读令牌直拉 Drive 原图至 `/content/ai-studio/caption-batch/<execution_id>/`（若耗时超 45 分钟由控制面在轮询周期刷写更新后的短令牌），每张图处理完即删本地临时图。
2. **去偏提示词模板**：内置「画风去偏」「角色去偏」「完整客观」三套 VLM System Prompt，支持数据集级自定义保存。
3. **可重放待确认结果日志（防轮询落后丢结果）**：
   - 远端按 `execution_id` 维护 append-only 的 `pending_results.jsonl`，每条记录分配严格单调递增序号 `seq`（`{seq, item_id, caption, wd14_tags, vlm_caption, error}`）；
   - `status.json` 暴露 `max_seq` 与未确认窗口，控制面按 `after_seq = train_caption_runs.acked_seq` 分页拉取全部未确认条目；**只有控制面在轮询请求中显式回传最新 `acked_seq` 后，远端才可裁剪 `seq <= acked_seq` 的旧记录**。
4. **同事务落库 + 乐观锁编辑冲突保护**：
   - 控制面启动打标时在 `train_caption_runs.target_items` 快照每个待处理项的 `expected_version`；
   - 收到结果批次时在**同一数据库事务**内：
     - 跳过 `seq <= acked_seq`（幂等防重复回报）；
     - 校验 `train_dataset_items.version == expected_version`：
       - **版本一致**：更新 `caption`、`version += 1`，将 `item_id` 写入 `completed_item_ids`；
       - **版本已变（用户在打标期间手工改过该图）**：**绝不静默覆盖**，将新生成结果写入 `conflict_items`（保留人工版本，前端高亮提示用户选择“采用新标 / 保留手改”），同样计入已处理避免死循环；
     - 同事务推进 `train_caption_runs.acked_seq`。
   - **明确续跑语义**：承诺为**「已确认落库的结果保留，未确认项可重跑」**。无论最初是「仅补标空标注」还是「覆盖重打标」，续跑均精确筛选 `target_items - completed_item_ids - resolved_conflicts` 中的未确认条目，不再依赖“是否为空”猜测。

---

## 5. 双训练引擎抽象、后端能力矩阵与三层配方体系

### 5.1 双受控训练后端（`TrainerBackend`）

在 `api/app/gpu/train_backends.py` 定义统一抽象 `TrainerBackend`：
- `capabilities(arch, gpu_spec) -> BackendCapabilities`（返回允许的精度档位、缓存开关、互斥约束与参数合法区间）
- `validate_and_normalize(arch, recipe, params, gpu_spec) -> ValidatedTrainPlan`
- `render_remote_plan(plan) -> RemoteTrainPayload`（生成锁定结构的 `dataset.toml` 与纯参数数组，严禁拼 Shell 字符串）
- `parse_metrics(stdout_line, metrics_file) -> MetricEvent | None`

两个具体受控实现各自独立锁定上游仓库 40 位 commit SHA 与 `requirements` 锁文件：

| 后端实现 | 上游仓库 | 负责架构与训练入口 | 备注 |
| :--- | :--- | :--- | :--- |
| **`SdScriptsBackend`** | `kohya-ss/sd-scripts` | **Anima**（`anima_train_network.py`）<br>**MOSS-Image**（`moss_image_train_network.py`） | 阶段 2 先打样 Anima；原生支持 `--run_control`，便于实现可控安全保存点早停 |
| **`MusubiTunerBackend`** | `kohya-ss/musubi-tuner` | **Krea-2**（`krea2_train_network.py` + `krea2_cache_latents.py` + `krea2_cache_text_encoder_outputs.py`） | 阶段 3 接入；支持 `--fp8_base --fp8_scaled` / `--convrot_int8` / `--block_swap` / `--turbo_lora` |

> **阶段 2 编码前强制 PoC 门禁**：在正式编写阶段 2 代码前，必须在真实 Colab（T4 与 L4）上用目标锁定 commit 跑通一次 Anima 短跑训练，实测并冻结：
> 1. `sd-scripts` 目标 40 位 commit SHA 与完整依赖锁文件；
> 2. 有限 Loss 收敛、定时验证采样图正常生成、`.safetensors` 落盘格式；
> 3. 产物 LoRA 加载到原生 ComfyUI `anima-base-t2i` 工作流中肉眼可确认生效；
> 4. T4（`fp16` 稳态参数与显存峰值）与 L4（`bf16` 参数与显存峰值）的最终配方定值。

### 5.2 三大架构训练底模、显存护栏与后端互斥约束

对照 [native_presets.py](../../api/app/gpu/native_presets.py#L53-L150) 维护训练底模白名单 `TRAIN_BASE_MODEL_CATALOG`（严格区分训练用底模与推理用底模）：

| 架构 | 后端 | 训练用 DiT 底模（推荐） | 配套 TE / VAE | 最低 / 推荐 GPU | 服务端强制能力约束（`capabilities`） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Anima** | `sd_scripts` | `anima-base-v1.0.safetensors`（直接复用现有预设） | `qwen_3_06b_base.safetensors` + 配套 VAE | 最低 **T4** / 推荐 **T4 或 L4** | 1. **T4 禁用 `bf16`**，仅允许经 PoC 验证的 `fp16` 稳态配置；<br>2. **`cache_te_outputs` 与 `shuffle_caption` 严格互斥**：开启 `shuffle_caption`（角色配方默认）时强制关闭 TE 静态缓存（`qwen_3_06b_base` 仅 1.2GB，在线编码轻量）；开启 TE 缓存时强制关闭 `shuffle_caption` |
| **Krea-2** | `musubi_tuner` | **Krea-2 RAW**（12B 非蒸馏原版，**禁止拿 `krea2_turbo_fp8` 直接训练**） | `qwen3vl_4b` + `qwen_image_vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. **强制先缓存 Latent + 4B Qwen3-VL TE 后卸载**（关闭 `shuffle_caption`）；<br>2. **FP8 必须成对下发 `--fp8_base` + `--fp8_scaled`**，不得单传；<br>3. **采样与 `block_swap` 互斥约束**：启用 `block_swap` 时禁止走完整 Turbo 底模采样，改为 `--turbo_lora` 或兼容采样路径，且验证采样显存峰值必须纳入 L4 实测验收 |
| **MOSS-Image** | `sd_scripts` | **MOSS-Image Base**（5B 非蒸馏版；SFT 作为高级选项开放并警示降步数） | `qwen3.5_9b` + `flux2-vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. **强制冻结并预缓存 9B Qwen3.5 TE 后释放显存**（同步禁用 `shuffle_caption`）；<br>2. 收紧默认步数上限（600–1200 步）防止快速过拟合 |

### 5.3 六套预置场景配方（初版默认参考值，以 PoC 实测微调定案）

| 配方 ID | 后端 | 默认 `dim/alpha` | 默认 LR | 优化器 | 默认总步数 | 保存/采样间隔 | 缓存与增强默认策略 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `anima-character` | `sd_scripts` | `16 / 16` | `5e-5` | `adamw8bit` | `1200` | 每 `300` 步 | `cache_latents=true`，`cache_te_outputs=false`，`shuffle_caption=true`（锁 `keep_tokens`） |
| `anima-style` | `sd_scripts` | `32 / 16` | `8e-5` | `adamw8bit` | `1600` | 每 `400` 步 | `cache_latents=true`，`cache_te_outputs=true`，`shuffle_caption=false` |
| `krea2-character` | `musubi_tuner` | `16 / 16` | `1e-4` | `adamw8bit` | `1200` | 每 `300` 步 | `cache_latents=true`，`cache_te_outputs=true`，L4 默认 `fp8_base+fp8_scaled` |
| `krea2-style` | `musubi_tuner` | `32 / 16` | `1e-4` | `adamw8bit` | `1500` | 每 `300` 步 | 同上，较高 rank 捕捉构图光影风格 |
| `moss-character` | `sd_scripts` | `16 / 16` | `8e-5` | `adamw8bit` | `800` | 每 `200` 步 | `cache_latents=true`，`cache_te_outputs=true`，高频留点防早熟 |
| `moss-style` | `sd_scripts` | `24 / 16` | `1e-4` | `adamw8bit` | `1000` | 每 `200` 步 | 同上 |

### 5.4 三层参数表单与能力驱动校验

- **第 1 层（场景配方卡片）**：选定 6 套配方之一，自动拉取对应 `backend × arch × gpu` 能力矩阵。
- **第 2 层（核心必填/常显区，7 项）**：数据集、训练底模、产物名称与触发词、总步数与保存/采样步长、验证采样提示词（1–4 条固定 Seed）、目标 GPU（按显存门槛过滤 + 动态费率 CU 预估）、单次任务护栏（单次 CU 软预算 + 单次最大运行时长）。
- **第 3 层（高级参数折叠区）**：`network_dim` / `network_alpha`、优化器与调度器、`resolution` / `batch_size` / `gradient_accumulation_steps`、`caption_dropout_rate`、`shuffle_caption`（受 `capabilities` 实时联动开关）、`flip_aug`、`precision_mode`、`block_swap`、`save_state`。所有互斥规则前后端共享同一份能力契约，提交时服务端二次强校验拒绝非法组合。

---

## 6. Colab 远端训练作业协议（`lora_train`）、止损契约与续训闭环

### 6.1 八阶段受控状态机

```mermaid
stateDiagram-v2
    [*] --> allocate_gpu: 提交训练任务 (POOL_TRAINING)
    allocate_gpu --> prepare_env: 分配独立 VM 成功
    prepare_env --> fetch_models: uv 锁定依赖安装受控后端 (首版无 Drive venv 缓存)
    fetch_models --> fetch_dataset: range6 拉取 DiT/TE/VAE 到本地 SSD
    fetch_dataset --> cache_latents: 按不可变 manifest.json 拉图并生成同目录 .txt
    cache_latents --> cache_te_outputs: 预缓存 Latent 并卸载 VAE
    cache_te_outputs --> train_loop: 按能力开关执行 TE 缓存或直进训练
    train_loop --> graceful_stopping: 用户早停 / 温和熔断 / 单次预算 / 距硬时限缓冲
    train_loop --> finalize_cleanup: 达到目标总步数
    graceful_stopping --> finalize_cleanup: 存盘上传完成 或 优雅上传窗口到期强制截断
    train_loop --> force_teardown: 余额底线强制熔断 / 到达绝对硬时限 / 用户强停
    graceful_stopping --> force_teardown: 优雅窗口期间触发余额底线或到达绝对硬时限
    finalize_cleanup --> [*]: 核验产物 -> 释放 VM -> 发 Telegram 通知
    force_teardown --> [*]: 立即强制释放 VM 止损 (保留上一已核验检查点)
```

### 6.2 环境安装、模型拉取与多小时凭据续传（零 Refresh Token 外泄）

1. **首版关闭 Drive 可执行 `venv` 缓存**：
   - 在 `/content/ai-studio/train/venv` 中使用 `uv` 按仓库内置锁定依赖清单安装对应后端（`sd-scripts` 或 `musubi-tuner` 锁定 commit），彻底避免把二进制可执行 venv 归档存 Drive 带来的 Colab CUDA/Python ABI 漂移与校验隐患；
   - 保留 `LORA_TRAIN_ENV_CACHE_ENABLED=0` 配置项，待后续实测冷启动耗时确有瓶颈、并补全 ABI 键 + 锁文件 + SHA-256 信任校验契约后再评估启用。
2. **模型与数据集拉取（短令牌按需刷新）**：
   - 模型复用既有 `drive_first` / `external_first` + `range6` 6 路并发拉取并校验 SHA-256；数据集按冻结的 `manifest.json` 并行拉至本地 SSD 并落地同目录 `.txt`；
   - 仅下发短期只读 Drive Access Token 至 `0600` 令牌文件；若拉取阶段临近过期或遇 401，Worker 通过 `status.json` 请求续期，由控制面刷新 OAuth 后下发新短令牌。
3. **多小时产物上传（完全复用控制面代签可续传上传会话）**：
   - 遵循 [model_transfer_worker.py:1-6](../../api/app/gpu/model_transfer_worker.py#L1-L6) 安全模式，**绝不向 Colab VM 发送 Google Refresh Token**；
   - 每当产出新检查点 `.safetensors`、验证样图 `.png` 或代际状态文件 `state/step-<N>/*`，Worker 在 `status.json` 声明 `upload_requests: [{artifact_id, kind, step, filename, size_bytes, sha256}]`；
   - 控制面（持有加密 Refresh Token）自动刷新有效 OAuth 凭据，为每个文件在目标 Drive 目录创建 **Google Drive Resumable Upload Session URL**，写回远端 `upload_grants.json`；
   - Worker 仅允许向白名单上传域名（`www.googleapis.com` / `content.googleapis.com`）以 16–64 MiB 分块直传，单文件上传设硬超时封顶；遇 401/404/410 时上报 `grant_expired` 由控制面重新签发新 Session URL，无缝支持 6+ 小时训练而零凭据过期中断。

### 6.3 止损契约与优先级仲裁（阶段 2 必落地）

补齐与 [cu_guard.py](../../api/app/gpu/cu_guard.py#L263-L294) 和 [scheduler.py](../../api/app/gpu/scheduler.py#L2901-L2915) 的精确衔接：

1. **四级硬优先级（高位永远抢占低位）**：
   - **P0（最高，立即强停）**：**余额底线强制熔断**、**到达绝对硬时限 `hard_deadline_epoch`**、**用户显式点击「立即强停」** → 无论当前处于训练还是优雅存盘上传阶段，立刻终止训练进程并强制释放 VM 止损，回退保留上一个 `state="ready"` 且已核验的检查点。
   - **P1（触发优雅存盘与上传窗口）**：**用户点击「保存并早停」**、**今日 CU 上限温和熔断**（在 `cu_guard.py` 中对 `POOL_TRAINING` 专设分支：立即置 `stop_control.requested_mode="save_and_stop"`，不再像普通短任务那样傻等自然跑完）、**触及单次 CU 软预算**、**到达 `soft_deadline_epoch = hard_deadline_epoch - LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES`**。
   - **P2（优雅上传窗口封顶）**：进入 `stopping` 后，计算 `grace_deadline_epoch = min(now + LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS, hard_deadline_epoch)`（默认上传窗口上限 `360` 秒 / 6 分钟）。若在此窗口内安全保存点落盘并全部核验上传完成，正常进入 `stopped_early` / `interrupted_resumable` 并释放 VM；**若窗口到期仍因 Drive 持续失败或卡死未传完，调度器直接强制释放 VM 止损**，未核验完成的文件标记 `upload_aborted`，确保上一个已核验 `ready` 检查点完好无损。
2. **持久化停止指令与控制面重启幂等**：
   - 停止意图持久化于 `train_runs.data.stop_control`（含 `requested_mode`、`requested_reason`、`requested_at`、`grace_deadline_epoch`、`ack_at`）；
   - 调度器每次轮询检查到 `requested_mode != None` 且 `ack_at == None` 时，幂等重投远端 `control.json`（含唯一 `command_id`），直到 Worker 在 `status.json` 回传 `ack_command_id`；即使 VPS 在停止中途重启，恢复后也能继续投递并严格执行 `grace_deadline_epoch` 与 `hard_deadline_epoch` 回收。
3. **训练器安全保存点协议**：
   - `SdScriptsBackend` 优先利用 `sd-scripts` 原生 `--run_control` 机制（或约定的安全步边界保存钩子）在当前 optimizer step 完成后触发完整权重 + 状态保存并有序退出，杜绝写半截损坏文件；
   - `MusubiTunerBackend` 在阶段 3 同样以安全步边界保存钩子或约定信号实现等效语义，并经实测验收。

### 6.4 续训输入冻结、状态代际提交与步数语义验证

1. **不可变输入冻结（`manifest.json`）**：
   - 创建训练任务时，服务端读取当前所有 `included=true` 且 `state="ready"` 的 `train_dataset_items`，生成包含每张图 `item_id`、`drive_file_id`、`sha256`、`filename`、`最终生效 caption`（已展开触发词与格式）、底模清单、后端 commit 与完整配置的 `manifest.json`，上传至 `training-runs/<run_id>/manifest.json` 并落库哈希；
   - 后续即使数据集被修改标注或删除条目（触发 `soft_deleted` 保留底层 Drive 文件直至无活跃/可续训 run 引用），任何断点续训都 100% 还原原始训练输入。
2. **代际目录原子提交（绝不覆写 `latest`）**：
   - 第 `N` 步的状态上传至独立目录 `state/step-<N>/`（含 `state_manifest.json` 列出所有分片文件与 SHA-256）；
   - 控制面逐一核验该代际所有文件在 Drive 侧大小与校验和均无误后，才在数据库原子追加 `verified_states` 并切换 `latest_verified_state_step = N`；
   - 仅当新一代切换成功后，才异步删除更老代际（保留最新 1 代，最多允许 2 代并存于切换窗口）。
3. **显式续训与 `musubi-tuner` 步数语义实测门禁**：
   - 不接入自动无人 L3 换机；中断后标记 `interrupted_resumable` 并推送 Telegram **P1**，由用户显式点击「从第 N 步续训」创建新的 `train_run`（`parent_run_id = 原 run_id`、新 `instance_id`、独立 CU 账本分段）；
   - **针对 `musubi-tuner` 已知陷阱的专项验收**：鉴于上游 `musubi-tuner` 的 `trainer_base.py` 在 `load_state()` 后训练循环可能仍将 `global_step` 与 epoch 起点置为 `0`，**阶段 3 在开放 Krea-2「从第 N 步续训」前，必须先实测并确认（或在受控封装中显式适配）恢复后的 `global_step` 续接、LR 调度位置、采样/保存步长对齐以及仅执行剩余步数**，验收不通过则保持 Krea-2 续训入口禁用。

### 6.5 产物网格挑丹、可恢复入库与独立清理边界

1. **网格挑丹**：训练详情页展示 `Checkpoint × 验证提示词` 二维矩阵与 Loss 曲线，支持查看原图比对欠拟合/过拟合拐点。
2. **两段式可恢复入库（`POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote`，强制 `Idempotency-Key`）**：
   - **步骤 A（仅复制，绝不 move）**：后端在 Drive 内将 `training-runs/<run_id>/checkpoints/<file>` **复制**至 `models/by-sha256/<prefix>/<sha256>`，校验 `.safetensors` 头部与目标文件大小/校验和；
   - **步骤 B（幂等提交 DB）**：事务写入 `gpu_model_library`（`category="loras"`、`state="ready"`、`architecture=run.arch`、`trigger_words=[run.trigger_word]`、`source_kind="studio_training"`、`training_run_id=run_id`）并更新 `train_checkpoints`（`state="promoted"`、`promoted_model_id`）；
   - 若步骤 A 成功但步骤 B 失败，重试同一 `Idempotency-Key` 直接复用已校验目标对象完成幂等提交，绝不丢失源权重。
3. **独立且默认不勾选的显式清理（`POST /api/gpu/train/runs/{run_id}/cleanup-artifacts`）**：
   - 前端入库成功后**不默认勾选自动清理**，仅在页面提供独立的「清理未入库中间产物与续训状态」操作按钮及二次确认；
   - **保护锁**：若该 `run` 仍处于活跃态（`queued / running / stopping`），或存在任何子 `train_run`（`parent_run_id == run_id`）正在排队/运行/续训引用其 `state`，清理接口直接返回 `409 Conflict` 拒绝执行；
   - 清理仅移除未 `promoted` 的中间检查点与 `state/step-*`，永久保留样图记录与已入库模型库文件。

---

## 7. 后端模块划分、HTTP API 契约与权限口径

### 7.1 后端模块规划

| 模块路径 | 阶段 | 职责说明 |
| :--- | :---: | :--- |
| `migrations/versions/0016_lora_datasets.py` | P1 | 新增 `train_datasets`、`train_dataset_items`、`train_caption_runs` |
| `migrations/versions/0017_lora_training_runs.py` | P2 | 新增 `train_runs`、`train_checkpoints` |
| `api/app/gpu/train_repository.py` | P1/P2 | 炼丹相关 ORM 模型、乐观锁更新与事务仓储方法 |
| `api/app/gpu/dataset_service.py` | P1 | 数据集 CRUD、作品库同/跨号预检与导入、多图/ZIP 护栏导入、缩略图、词频/批量标签工具、同目录标准 ZIP + `dataset.toml` 受控导出 |
| `api/app/gpu/caption_batch_worker.py` | P1 | 远端 Colab 批量打标脚本（CPU WD14 / T4 `llama-server`、Drive 直拉原图、可重放 `pending_results.jsonl` + `acked_seq`） |
| `api/app/gpu/train_recipes.py` | P2/P3 | 训练底模白名单、6 套默认配方、动态费率 CU 预估 |
| `api/app/gpu/train_backends.py` | P2/P3 | `TrainerBackend` 抽象、`SdScriptsBackend`（Anima / MOSS）、`MusubiTunerBackend`（Krea-2）、`capabilities` 能力矩阵与二次强校验 |
| `api/app/gpu/train_worker.py` | P2/P3 | 远端 Colab 训练引导脚本（锁定依赖安装、SSD 预检、安全保存点早停、`upload_grants.json` 分块续传、代际 `state/step-<N>/` 校验上传） |
| `api/app/train_routes.py` | P1/P2 | FastAPI 路由注册与权限/幂等校验 |

#### 既有模块最小侵入集成点
- [api/app/gpu/instances.py](../../api/app/gpu/instances.py)：新增 `POOL_TRAINING = "training"`，更新 `job_pool` / `instance_pool_of`；
- [api/app/gpu/cu_guard.py](../../api/app/gpu/cu_guard.py)：针对 `POOL_TRAINING` 区分 `soft` 温和熔断（立即下发 `save_and_stop` 与上传窗口）与 `hard` 余额底线强制熔断（抢占一切立即强停释放）；
- [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py) & [api/app/gpu/scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)：新增 `dataset_caption` 确认游标同步、`lora_train` 停止指令重投、上传会话签发、`soft_deadline` / `grace_deadline` / `hard_deadline` 仲裁与 L0 保活；
- [api/app/gpu/runtime_worker.py](../../api/app/gpu/runtime_worker.py)：注册受控模块 `caption_batch_worker.py` 与 `train_worker.py`；
- [api/app/gpu/model_library.py](../../api/app/gpu/model_library.py)：新增 `copy_and_register_from_drive_file(...)`（仅复制不 move，核验后幂等落库 `ready`）；
- [api/app/local_storage.py](../../api/app/local_storage.py) & [api/app/telegram_notify.py](../../api/app/telegram_notify.py) & [api/app/main.py](../../api/app/main.py)：存储治理、P1 通知与路由挂载。

### 7.2 核心 HTTP API 契约

全部端点要求 `current_user` 登录鉴权与 `owner_id` 严格归属校验；涉及算力派发、入库与清理的写接口强制要求 `Idempotency-Key`：

| 分类 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| **数据集管理** | `GET/POST /api/gpu/train/datasets` | 列表 / 创建数据集 |
| | `GET/PATCH/DELETE /api/gpu/train/datasets/{id}` | 详情（含分页图、词频、体检）/ 修改 / 删除（受引用条目软删保护） |
| | `POST /api/gpu/train/datasets/{id}/import/gallery/preview` | 作品库导入预检（识别同账号 vs 跨账号条目与传输策略） |
| | `POST /api/gpu/train/datasets/{id}/import/gallery` | 执行作品库导入（同号 `files.copy`，跨号受控流式转发或按配置拒绝） |
| | `POST /api/gpu/train/datasets/{id}/import/files` | 本地多图上传 |
| | `POST /api/gpu/train/datasets/{id}/import/zip` | 本地 ZIP 安全导入（同目录 `.txt` 自动配对与去重） |
| | `PATCH /api/gpu/train/datasets/{id}/items/{item_id}` | 更新单图标注或 `included`（校验乐观锁 `expected_version`） |
| | `POST /api/gpu/train/datasets/{id}/items/batch-caption-edit` | 批量触发词前置 / 删除高频词 / 查找替换 / 排除 |
| | `GET /api/gpu/train/datasets/{id}/items/{item_id}/thumb` | 获取 400px 私有 WebP 缩略图 |
| | `POST /api/gpu/train/datasets/{id}/export-zip` | 受控并发流式导出标准 ZIP（图片与 `.txt` 同目录 + `dataset.toml`） |
| **批量打标** | `POST /api/gpu/train/datasets/{id}/caption/preview` | 预检待标项、返回候选算力列表（独立 CPU/T4 vs 空闲 `native` 借用）与推荐 |
| | `POST /api/gpu/train/datasets/{id}/caption/jobs` | 幂等提交 `dataset_caption` 作业（支持续跑未确认项） |
| | `GET /api/gpu/train/caption/runs/{run_id}` | 查看批量打标进度、已确认数与人工编辑冲突项列表 |
| | `POST /api/gpu/train/caption/runs/{run_id}/resolve-conflicts` | 解决批量打标与人工编辑冲突项（采用新标或保留人工版） |
| | `POST /api/gpu/train/caption/jobs/{job_id}/cancel` | 取消在途批量打标（保留已确认落库结果并释放实例/围栏） |
| **配方与训练** | `GET /api/gpu/train/recipes` | 返回 6 套配方、训练底模目录与按 `backend × arch × gpu` 生成的 `capabilities` 矩阵 |
| | `POST /api/gpu/train/runs/preview` | 二次校验参数与互斥约束、SSD 预估与动态费率 CU 区间 |
| | `POST /api/gpu/train/runs` | 幂等冻结 `manifest.json` 并提交 `lora_train` 作业 |
| | `GET /api/gpu/train/runs` & `GET /api/gpu/train/runs/{run_id}` | 列表与详情（8 阶段状态、止损控制状态、Loss 曲线、检查点与样图） |
| | `POST /api/gpu/train/runs/{run_id}/stop` | 幂等持久化停止指令（`save_and_stop` 或 `force_abort`） |
| | `POST /api/gpu/train/runs/{run_id}/resume` | 幂等从 `latest_verified_state` 派生新 `train_run` 续训 |
| | `GET /api/gpu/train/runs/{run_id}/samples/{ckpt_id}/{prompt_idx}/thumb` | 获取验证样图缩略图 |
| | `POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote` | 幂等入库（仅复制核验后提交模型库 `ready`，不隐式清理） |
| | `POST /api/gpu/train/runs/{run_id}/cleanup-artifacts` | 显式独立清理未入库中间检查点与未被引用的代际 `state` |

---

## 8. 前端信息架构与交互流设计

1. **导航与路由**：在 [App.tsx](../../web/src/App.tsx#L68-L78) 的「资产」内扩展为 **`工作流 / 模型库 / 炼丹`** 三子页签（哈希路由 `#/assets/train/datasets`、`#/assets/train/runs`），桌面与移动端一致响应式适配。
2. **数据集工作台视图**：图片网格 + 参训开关 + 单图标注编辑 + 词频统计一键剥离 + 批量编辑条 + 作品库导入（含跨号提示）/ 多图 / ZIP 导入 / 标准 ZIP 导出 + 批量打标二次确认弹窗 + 编辑冲突解决提示条。
3. **能力驱动炼丹表单与详情页**：
   - 选配方与 GPU 后实时按服务端 `capabilities` 联动禁用冲突开关（例如 Anima 开启 `shuffle_caption` 时明确灰显 `cache_te_outputs` 并附说明）；
   - 详情页展示 8 阶段进度、停止指令投递/确认状态与优雅上传倒计时、SVG Loss 曲线、`Checkpoint × Prompt` 网格挑丹区、独立「入库到模型库」与「清理未入库中间产物」按钮。
4. **跨页联动**：[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) 多选加入数据集；[JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 筛选增加 `打标 / 炼丹`；顶栏 `GpuStatusPopover` 展示 `training` 池状态；挑丹入库后快捷跳转 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx) 试用。

---

## 9. 安全边界与新增环境变量

### 9.1 安全清单
- **Drive 最小权限与零长效凭据外泄**：仅需既有 `drive.file` 权限；Colab VM 永不接触 Refresh Token，上传仅限白名单 Google 域名与控制面代签的 Resumable Session URL；
- **ZIP 与跨号流式防护**：严格防 Zip Bomb、路径穿越与符号链接；跨账号作品导入仅走受控流式转发（零落盘、限单次数量与并发）；
- **无 Shell 注入**：`train_worker.py` 与 `caption_batch_worker.py` 全部使用参数数组（`shell=False`），文本内容仅写入 TOML/JSON 数据文件；
- **权重与校验**：仅放行通过 `.safetensors` 魔数头与 SHA-256 校验的产物入库模型库。

### 9.2 新增环境变量（`.env.example` & `api/app/config.py`）

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LORA_TRAINING_ENABLED` | `1` | 总开关（`0` 隐藏入口并拒绝炼丹 API） |
| `LORA_TRAIN_MAX_RUNTIME_MINUTES` | `360` | 单次炼丹默认绝对硬时限上限（分钟，`30..720`） |
| `LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES` | `10` | 距绝对硬时限提前触发 `save_and_stop` 的缓冲分钟数 |
| `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS` | `360` | 进入优雅停止后的上传截止窗口上限（秒），超时强收 VM |
| `LORA_TRAIN_ENV_CACHE_ENABLED` | `0` | **首版默认关闭** Drive 可执行 `venv` 缓存（待锁文件/ABI/校验契约完备后再评估） |
| `LORA_DATASET_MAX_IMAGES` | `500` | 单数据集最大图片数 |
| `LORA_DATASET_MAX_ZIP_MB` | `2048` | 本地 ZIP 导入单包体积上限（MiB） |
| `LORA_DATASET_MAX_EXPORT_MB` | `4096` | 标准 ZIP 导出单包体积上限（MiB）与临时盘预算基线 |
| `LORA_DATASET_EXPORT_MAX_CONCURRENCY` | `2` | 全局同时导出 ZIP 的最大并发数（单用户固定为 `1`） |
| `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT` | `1` | `1` 允许跨 Drive 账号作品走 16 MiB 流式转发导入；`0` 预检直接拒绝 |
| `LORA_CAPTION_BATCH_FLUSH_SIZE` | `5` | 批量打标每完成多少张刷新待确认结果日志 |
| `LORA_CAPTION_MAX_BORROW_IMAGES` | `80` | 推荐借用空闲原生实例而非新建独立 T4 的图量阈值 |

---

## 10. 分期实施路线与自动化验收标准

### 阶段 1：一站式数据集工作台 + Colab 批量打标（迁移 `0016_lora_datasets.py`）
- **交付范围**：
  - `0016_lora_datasets.py`、`dataset_service.py`、`caption_batch_worker.py`、数据集与批量打标路由及前端工作台；
  - 作品库导入（含同/跨号预检）、多图/ZIP 安全导入、标准同目录 ZIP + `dataset.toml` 导出（含并发与临时盘清理）；
  - Colab CPU WD14 与 T4 常驻 `llama-server` 批量打标、原生借用二选一、可重放待确认日志与条目乐观锁冲突保护。
- **验收门禁**：
  - **离线自动化测试覆盖**：ZIP 攻击边界（Zip Bomb / 路径穿越 / 去重 / 配对）、**跨 Drive 账号作品导入与拒绝分支**、导出临时盘上限与客户端断开清理、**批量打标轮询落后多批次、重复回报、控制面重启恢复、并发人工编辑冲突保护**、原生借用互斥围栏冲突；
  - **真实 Colab 冒烟**：CPU WD14 扫 30 张图、T4 Qwen3-VL 扫 20 张图增量落库并自动释放实例；用真实 `sd-scripts` 读取导出的 ZIP 包验证 `dataset.toml` 与同目录 `.txt` 可直接解析。

### 阶段 2 前置门禁：真实 Colab 短跑 PoC（编码前必过）
- 使用锁定 commit 的 `kohya-ss/sd-scripts` 在真实 Colab T4 与 L4 上对 Anima 执行短跑训练；
- 验收项：有限 Loss、实际采样出图、`.safetensors` 落盘、原生 ComfyUI 加载后 LoRA 确实生效、实测定案 T4 `fp16` 与 L4 `bf16` 及采样显存配置。

### 阶段 2：`lora_train` 核心闭环 + Anima（`SdScriptsBackend`）（迁移 `0017_lora_training_runs.py`）
- **交付范围**：
  - `0017_lora_training_runs.py`、`POOL_TRAINING` 池隔离、`SdScriptsBackend`、`train_worker.py`、`cu_guard.py` 训练池温和熔断联动、控制面代签可续传上传会话、不可变 `manifest.json`、代际 `state/step-<N>/` 上传；
  - Anima 角色/画风两套配方、后端 `capabilities` 矩阵与二次校验、止损优先级仲裁、在线 Loss/样图、早停、两段式仅复制挑丹入库与独立清理接口。
- **验收门禁**：
  - **离线自动化测试覆盖**：
    - 四池硬隔离（确认 `training` 不可被 `reverse` 借用）；
    - **止损故障注入**：Drive 持续上传失败触发优雅窗口超时强制回收、VPS 重启后停止指令幂等重投、停止请求重复投递、**保存上传期间触发余额底线强制熔断立即抢占回收**；
    - **凭据过期模拟**：首次保存前 OAuth 过期、分块上传期间 401/410 触发控制面重建 Resumable Upload Session；
    - **入库与清理边界**：Drive 复制成功后 DB 写入失败幂等重试、重复入库幂等、活跃训练/被续训引用状态下清理返回 `409`；
    - 后端能力互斥校验（如 Anima `cache_te_outputs` 与 `shuffle_caption` 同时开启被服务端拒绝）。
  - **真实 Colab 端到端**：从数据集发起 Anima 训练 → 实时看到 Loss 与验证样图 → 主动早停与自然跑完各验证一次 → 自动释放 VM → 挑丹入库并在原生 ComfyUI 创作页出图确认 LoRA 生效。

### 阶段 3：横向扩展 Krea-2（`MusubiTunerBackend`）& MOSS-Image（`SdScriptsBackend`）+ 断点续训全开
- **交付范围**：
  - 接入 `MusubiTunerBackend`（Krea-2 RAW 训 + `--fp8_base --fp8_scaled` + 采样与 `block_swap` 互斥约束）与 `SdScriptsBackend` 的 MOSS-Image Base 配方（冻结预缓存 9B Qwen3.5 TE）；
  - 开放显式「从已核验代际 `state/step-<N>/` 断点续训」；
  - 同步补充用户文档（`docs/LORA_TRAINING.md`）并更新 `README.md` 与 `docs/RUNTIME_PROTOCOL.md` 索引。
- **验收门禁**：
  - **续训专项实测**：实测 Anima（`sd-scripts`）与 Krea-2（`musubi-tuner`）恢复训练后的 `global_step` 续接、LR 曲线、采样/保存步长以及**仅执行剩余步数**；确认不复用旧 `instance_id` 且独立建账；
  - **显存与采样实测**：在真实 Colab L4 上分别跑通 Krea-2 与 MOSS-Image 训练含验证采样的完整显存峰值验收与入库验证；
  - **全仓回归**：`uv run ruff check api packages/studio-client/src tests`、`uv run pytest -q`、`npm --prefix web run test:contract`、`(cd web && node --test tests/*.test.mjs)`、`npm --prefix web run build` 全绿通过。
