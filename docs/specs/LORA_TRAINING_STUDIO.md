# Colab LoRA 炼丹工作台（数据集、Colab 批量打标与 Anima / Krea-2 / MOSS-Image 训练）技术设计方案

> **基线版本**：本文档基于 `main` 分支提交 `c80325a`（v2 原生 ComfyUI 统一架构，Alembic 基线 `0015_v2_cleanup`）编写。方案严格遵循项目既有工程原则：受控远端执行（[RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md)）、宿主机零大模型/零原图囤积（[local_storage.py](../../api/app/local_storage.py)）、算力与 Google Drive 长期存储解耦（[MODEL_LIBRARY.md](../MODEL_LIBRARY.md)）、权威 CU 账本与两道熔断（[CU_ACCOUNTING_AND_FUSES.md](../CU_ACCOUNTING_AND_FUSES.md)）及原生借用互斥围栏（[reverse_borrow.py](../../api/app/gpu/reverse_borrow.py)）。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

在 ComfyUI 进阶创作场景中，面对特定画师画风、固定原创/同人角色或垂直视觉概念，仅靠底模权重与提示词工程往往难以稳定复现细节。Colab GPU Studio 已经具备了多账号调度、权威 CU 账本、两道真熔断、统一模型库、Google Drive 持久化、L0 活跃态保活与自部署 Colab 图片反推等核心底座。

本方案旨在这些既有底座之上，构建一套**闭环、低成本、防白练、与原生 ComfyUI 零冲突**的 **Colab LoRA 炼丹工作台**，实现「**选图建集 → Colab 批量打标与精修 → 配方化发起训练 → 在线看丹与早停/续训 → 网格挑丹一键入库 → 创作页立即试画**」的端到端体验。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **首批目标底模架构** | 聚焦当前主力三类现代 DiT 架构：**Anima**、**Krea-2**、**MOSS-Image**。初版仅支持**常规文生图 LoRA**（角色 / 画风 / 概念，单图 + 文本标注），**不**纳入 Krea-2 / MOSS-Image 的成对图 Edit / 多参考图训练（留作后续扩展）。 |
| **统一训练引擎** | 首选锁定 commit 的 **`kohya-ss/musubi-tuner`** 作为统一主引擎（原生覆盖 Anima / Krea-2 / MOSS-Image，直接消费模型库单文件 `.safetensors`，内置 Latent/TE 预缓存、ConvRot INT8/FP8 与 Block Swap）。代码层封装 `TrainerBackend` 抽象，预留后续扩展 `ai-toolkit` 等后端的接口。 |
| **数据集准备方式** | 在 **Studio 网页一站式完成**：支持从「原生作品库」多选直导入（Drive 内零流量复制，可选继承生图正向提示词）、本地多图上传、以及本地 ZIP 批量导入（自动配对同名 `.txt`）。同时保留**一键导出标准数据集 ZIP（含 `dataset.toml`）**与导入外部训练 LoRA 的互操作能力。 |
| **批量打标策略** | 以 **Colab 自部署算力为主**（避免商业视觉 LLM API 持续 token 成本及内容审查限制）：WD14 v3 默认跑在低价 **Colab CPU**，JoyCaption / Qwen-VL 默认跑在 **Colab T4**（常驻 `llama-server` 批量连续推理）；同时保留免 GPU 通道（HF Space WD14 / 内置 LLM Vision API）作为可选补充。 |
| **GPU 实例与池隔离** | 确立 **四池隔离架构**：原有 `native`、`reverse`、`cpu_transfer` 保持不变，新增独立 **`training`** 池。<br>1. **炼丹（`training`）**：绝对独立按需分配，跑完/早停/熔断立即销毁，绝不与 ComfyUI 混跑，也不承担打标；<br>2. **批量打标（`dataset_caption`）**：归入 `reverse` 体系，采用**显式二选一确认**——新建独立低价实例（CPU / T4，跑完即毁）或借用当前空闲的 `native` 原生实例（复用 `reverse_borrow.py` 互斥围栏），绝不复用炼丹实例。 |
| **参数配置体验** | 采用三层渐进式表单：**场景配方（6 套预设） + 少量关键参数（常显） + 可选高级参数（折叠展开）**，兼顾防踩坑与进阶调优。 |
| **容错、早停与续训** | 支持训练中实时 Loss 曲线与定时验证采样图预览、**一键保存并早停（`save_and_stop`）**、滚动保留最新 1 份 `save_state` 支持**用户显式断点续训**，以及触发「今日 CU 上限温和熔断」或临近硬时限时发送**优雅存盘退出信号**。 |
| **产物入库与空间治理** | 训练结束后提供 **`Checkpoint × 验证提示词` 二维网格挑丹**，选中最佳 `.safetensors` 一键零流量归档注册至统一模型库（`category=loras`，自动带触发词/架构/训练溯源），并支持勾选**联动清理本次训练未选中的中间检查点与续训状态**以节省 Google Drive 空间。 |

---

## 2. 总体架构、四池隔离与核心不变量

### 2.1 系统协作拓扑

```mermaid
flowchart TB
    subgraph FE["Web 前端 (web/src)"]
        Gallery["作品库 (NativeGalleryPanel)\n多选导入数据集"]
        DSUI["炼丹 - 数据集工作台\n上传/ZIP导入/批量打标/词频精修/导出ZIP"]
        TrainUI["炼丹 - 发起与任务详情\n三层配方表单 / 8阶段进度 / Loss曲线 / 网格挑丹"]
        CreateUI["创作页 (NativeCreatePage)\n一键带入已入库 LoRA 与触发词"]
    end

    subgraph CP["VPS 控制面 (api / worker / watchdog)"]
        TrainAPI["train_routes.py\n数据集CRUD / 批量打标预检与提交 / 训练任务控制"]
        DSMgr["dataset_service.py\nDrive原图同步 / ZIP校验 / 400px缩略图 / 标签批处理"]
        Recipe["train_recipes.py\n三大架构配方 / 白名单底模 / 受控TOML与CLI渲染"]
        Borrow["reverse_borrow.py\n复用原生ComfyUI互斥围栏"]
        Sched["scheduler.py & watchdog\n四池调度 / L0保活 / 温和熔断优雅存盘 / CU账本"]
        ModLib["model_library.py\nDrive侧零流量归档入库 (loras)"]
        DB[("SQLite / Postgres\ntrain_datasets / train_dataset_items\ntrain_runs / train_checkpoints\ngpu_jobs / gpu_instances / gpu_leases")]
    end

    subgraph Drive["Google Drive (drive.file 长期存储)"]
        DrvDS["datasets/{dataset_id}/images/"]
        DrvRun["training-runs/{run_id}/\ncheckpoints / samples / state"]
        DrvEnv["training-env-cache/\nmusubi-tuner 依赖缓存"]
        DrvMod["models/by-sha256/\n底模复用与 LoRA 归档"]
    end

    subgraph Colab["Google Colab 远端执行层"]
        CapVM["批量打标运行时 (POOL_REVERSE 或借用 POOL_NATIVE)\ncaption_batch_worker.py\nCPU WD14 / T4 llama-server 连续批处理"]
        TrainVM["独立炼丹运行时 (POOL_TRAINING)\ntrain_worker.py (独立 venv)\n预缓存 Latent & TE -> DiT LoRA 训练 -> 异步回传"]
    end

    Gallery --> DSUI
    DSUI --> TrainAPI
    TrainUI --> TrainAPI
    TrainAPI --> DSMgr
    TrainAPI --> Recipe
    TrainAPI --> ModLib
    TrainAPI --> DB
    DSMgr --> DrvDS
    ModLib --> DrvMod
    ModLib -.-> CreateUI

    TrainAPI --> Sched
    Sched <--> Borrow
    Sched --> DB
    Sched -->|"受控引导 + status.json 轮询"| CapVM
    Sched -->|"受控引导 + 信号控制 + status.json"| TrainVM

    CapVM <--> DrvDS
    TrainVM <--> DrvMod
    TrainVM <--> DrvDS
    TrainVM <--> DrvRun
    TrainVM <--> DrvEnv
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
| **`training`** | `lora_train` | T4 / L4 / A100 / H100 | **严格独占，绝不被任何其他池复用或借用** | 开启 L0 活跃态 TFE 保活；完成后 / 早停后 / 熔断优雅落盘后**立即销毁**；**不自动触发 L3 换机**（改由用户显式一键「从最近状态续训」，防止失控烧卡） |

### 2.3 核心系统不变量

1. **宿主机零大模型与零原图囤积**：VPS 控制面绝不加载 PyTorch / ONNX / llama.cpp，也绝不长期留存数据集原图、checkpoint 或 `save_state`；原图与训练产物统一落在 Google Drive，VPS 仅存 400px 去 EXIF WebP 缩略图与 SQLite 结构化索引。
2. **受控代码与零任意执行**：延续 [RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md) 安全模型，远端仅执行仓库审定的 `caption_batch_worker.py`、`train_worker.py` 与锁定 40 位 commit SHA 的 `musubi-tuner`；前端只能提交结构化 JSON 配置，严禁传入任意 Shell 命令、自定义 Python 脚本、任意下载 URL 或原始未校验 TOML。
3. **训练池硬隔离**：`POOL_TRAINING` 实例在准入、调度、借用与清理路径上与 `POOL_NATIVE` / `POOL_REVERSE` 完全隔离；原生代理写操作、图片反推、批量打标均不可触碰 `training` 实例，训练环境位于 `/content/ai-studio/train/`，绝不污染 ComfyUI 插件或全局 `site-packages`。
4. **复用原生打标零破坏不变量**：`dataset_caption` 借用 `native` 实例时，100% 沿用 [reverse_borrow.py](../../api/app/gpu/reverse_borrow.py) 的 `dispatch_lock` 互斥围栏、`/queue` 空闲校验、`/free` 只清显存不清模型、不改 `instance_pool`、不缩减原定保留时长。
5. **批量打标增量防丢**：批量打标每完成一个小批次（默认每 5 张或每 10 秒）即通过 `status.json` 回报并原子写入 `train_dataset_items`，任何中断均不丢失已完成标注。
6. **炼丹防白练与优雅止损**：每个保存点异步回传 `.safetensors`（及可选最新 1 份 `save_state`）至 Drive；收到用户早停、今日 CU 上限温和熔断或临近硬时限时，向训练子进程发受控保存退出信号，待当前检查点同步完成再释放 VM；余额底线强制熔断则保持立即释放止损。
7. **产物格式与完整性闭环**：入库模型库的 LoRA 必须校验 `.safetensors` 扩展名、魔数头与 SHA-256，严禁 pickle 权重静默入库；归档写入 `AI-Studio/<owner>/models/by-sha256/` 后核对远端 Drive 大小与校验和才标记 `ready`。
8. **幂等与单锁短事务**：创建数据集导入、批量打标作业、训练任务与断点续训均要求 `Idempotency-Key`，准入校验与状态切换在短数据库事务内完成，不持锁执行任何 Colab / Drive 外部 I/O。
9. **本地存储治理全覆盖**：新增 `dataset-thumbs/` 与 `train-sample-thumbs/` 私有目录均纳入 [local_storage.py](../../api/app/local_storage.py) 统计与清理动作，严格执行「先删盘、后写库」与 `Cache-Control: private, no-store`。
10. **离线零 GPU 可验证**：在 `GPU_REAL_ENABLED=0` 离线 Mock 模式下，数据集管理、ZIP 导入导出、Mock 批量打标、Mock 训练 8 阶段推进、早停/续训与挑丹入库全链路可离线运行与自动化测试。

---

## 3. 数据模型与存储布局

### 3.1 新增数据库表（Alembic `0016_lora_training.py`）

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`）风格，所有表严格按 `owner_id` 隔离：

#### 1. `train_datasets`（炼丹数据集）
- `id`：`str(64)`（`tds_<uuid>`）
- `owner_id`：`str(64)`（索引）
- `state`：`"ready"` / `"importing"` / `"deleting"`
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

#### 2. `train_dataset_items`（数据集图片与标注条目）
- `id`：`str(64)`（`tdi_<uuid>`）
- `owner_id`：`str(64)`（索引）
- `dataset_id`：`str(64)`（索引）
- `sha256`：`str(64)`（复合索引 `(owner_id, dataset_id, sha256)`，用于集内去重）
- `state`：`"ready"` / `"pending_upload"` / `"deleted"`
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

#### 3. `train_runs`（LoRA 训练运行记录）
- `id`：`str(64)`（`trn_<uuid>`）
- `owner_id`：`str(64)`（索引）
- `dataset_id`：`str(64)`（索引）
- `job_id`：`str(64)`（索引，关联 `gpu_jobs.id`，承载统一调度、执行日志、租约与 CU 账本归属）
- `parent_run_id`：`str(64) | None`（断点续训时指向被续训的源 `train_run.id`）
- `state`：`"queued"` / `"running"` / `"stopping"` / `"completed"` / `"stopped_early"` / `"interrupted_resumable"` / `"failed"` / `"cancelled"`
- `data`（JSON）：
  ```json
  {
    "name": "artist_alpha_anima_v1",
    "arch": "anima",
    "recipe_id": "anima-style-lora",
    "backend": "musubi_tuner",
    "backend_commit": "<pinned-40-char-sha>",
    "trigger_word": "artist_alpha_watercolor",
    "base_models": {
      "dit": {"model_id": "ml_xxx", "filename": "anima-base-v1.0.safetensors", "source_mode": "library"},
      "text_encoder": {"model_id": "ml_yyy", "filename": "qwen_3_06b_base.safetensors", "source_mode": "library"},
      "vae": {"model_id": "ml_zzz", "filename": "qwen_image_vae.safetensors", "source_mode": "library"}
    },
    "dataset_snapshot": {
      "included_count": 43,
      "manifest_sha256": "<sha256>"
    },
    "config": {
      "max_train_steps": 1200,
      "save_every_n_steps": 300,
      "sample_every_n_steps": 300,
      "sample_prompts": ["artist_alpha_watercolor, 1girl, portrait...", "..."],
      "network_dim": 16,
      "network_alpha": 16,
      "learning_rate": 5e-5,
      "optimizer": "adamw8bit",
      "lr_scheduler": "cosine",
      "resolution": 1024,
      "precision_mode": "bf16",
      "block_swap": 0,
      "save_state": true,
      "max_cu_budget": 15.0,
      "max_runtime_minutes": 180
    },
    "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
    "drive_run_folder_id": "<google_drive_folder_id>",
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
    "latest_state_drive_folder_id": "<drive_state_folder_id>",
    "latest_state_step": 600,
    "stop_reason": null,
    "cu_spent": 1.85
  }
  ```

#### 4. `train_checkpoints`（训练检查点与验证样图索引）
- `id`：`str(64)`（`tck_<uuid>`）
- `owner_id`：`str(64)`（索引）
- `run_id`：`str(64)`（索引）
- `step`：`int`（索引）
- `state`：`"uploading"` / `"ready"` / `"promoted"` / `"cleaned"`
- `data`（JSON）：
  ```json
  {
    "epoch": 5,
    "filename": "artist_alpha_anima_v1-step00000600.safetensors",
    "drive_file_id": "<drive_file_id>",
    "size_bytes": 114294784,
    "sha256": "<sha256>",
    "samples": [
      {
        "prompt_index": 0,
        "prompt": "artist_alpha_watercolor, 1girl, portrait...",
        "seed": 42,
        "drive_file_id": "<drive_sample_png_id>",
        "thumb_relpath": "<owner_hash>/<run_id>/s600_p0.webp"
      }
    ],
    "promoted_model_id": null,
    "cleaned_at": null
  }
  ```

#### 5. 与现有 `gpu_jobs` 的协同
- 新增两个任务类型：`job_kind = "dataset_caption"`（`workflow_key = "tool/dataset-caption"`）与 `job_kind = "lora_train"`（`workflow_key = "tool/lora-train"`）；
- 严禁使用 `system/` 前缀，确保在 [JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 正常可见并纳入统一账单与任务历史；
- 实例、租约、CU 账本与 Telegram 告警 100% 复用既有 `gpu_instances`、`gpu_leases`、`gpu_instance_usage_segments` 与 `gpu_ccu_ledger`。

---

### 3.2 Google Drive 存储布局

继续绑定统一模型库使用的长期存储 Drive 账号（`model_library.storage_settings().account_id`，仅需既有 `drive.file` 权限），在 `AI-Studio/<owner>/` 下新增 3 个隔离顶层目录：

```text
AI-Studio/<owner>/
  models/                              # 既有：统一模型库（by-sha256 / native-index）
  native-comfy/                        # 既有：原生 ComfyUI 工作流/输出/插件归档/env-cache
  datasets/                            # 新增：炼丹数据集原图存储
    <dataset_id>/
      images/<item_id>.<ext>           # 不可变原图文件（caption 权威源在 DB，下发前动态生成 .txt）
      meta.json                        # 轻量灾备元数据快照
  training-runs/                       # 新增：炼丹运行产物
    <run_id>/
      checkpoints/<name>-step000300.safetensors
      samples/step000300_p0.png
      state/latest/                    # 滚动覆盖仅留最新 1 份 save_state（防爆盘）
      run_config.json                  # 实际执行配方与锁定版本快照
  training-env-cache/                  # 新增：musubi-tuner 独立虚拟环境缓存归档
    musubi-<commit_short>-py311-cu12x.tar.zst
```

### 3.3 VPS 本地轻量存储与存储治理扩展

在 `data_dir` 下新增两类受治理私有缓存目录（响应头统一 `Cache-Control: private, no-store`，严格校验 `owner_id`）：
- `data_dir/dataset-thumbs/<owner_hash>/<dataset_id>/<item_id>.webp`（400px 去 EXIF 缩略图）
- `data_dir/train-sample-thumbs/<owner_hash>/<run_id>/s<step>_p<idx>.webp`（512px 去 EXIF 验证样图预览）
- `data_dir/train-import-tmp/`（ZIP 导入流式解压临时目录，单请求结束后立即物理删除，纳入 `temp_and_orphans` 兜底清理）

在 [local_storage.py](../../api/app/local_storage.py#L48-L57) 的 `_CLEANUP_ACTIONS` 中新增 `train_sample_thumbs`（仅清理已终态且超过保留天数的训练样图缩略图；数据集缩略图随数据集删除联动物理清理，避免误清在用数据集预览）。

---

## 4. 一站式数据集工作台与 Colab 批量打标设计

### 4.1 三种入图通路与安全护栏

1. **从「原生作品库」多选直导入**：
   - 在 [NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) 多选模式新增「加入炼丹数据集」动作；
   - 后端校验所选作品归属当前 `owner_id` 后，直接调用 Google Drive API `files.copy` 复制至 `datasets/<dataset_id>/images/`（**零 VPS 下行/上行流量**）；
   - 自动复用作品库已有的缩略图生成 `dataset-thumbs`，并支持勾选**「继承 PNG 元数据中的正向提示词作为初始标注草稿」**（过滤掉 LoRA 语法与多余权重括号）。
2. **本地多图上传**：
   - 前端分批并发上传（单图上限 `32 MiB`，硬像素上限 `64 MP`，复用 Pillow 校验与魔数检查），服务端流式计算 SHA-256 查重 → 直传 Drive → 本地落盘 400px WebP 缩略图 → 立即丢弃原图缓冲。
3. **本地 ZIP 批量导入**：
   - 严格防 Zip Bomb 护栏：单 ZIP 上限默认 `2 GiB`（可配）、最大条目数 `2000`、最大解压总字节 `4 GiB`、压缩比异常拒绝、严格路径归一化防 `../` 穿越、忽略 `__MACOSX` 与隐藏文件；
   - 自动识别允许的图片格式（`.png` / `.jpg` / `.jpeg` / `.webp`）与同主文件名 `.txt`（UTF-8 解码，上限 16 KiB）自动配对为初始 `caption`；
   - 遇到集内相同 SHA-256 图片自动跳过并汇报去重计数。

### 4.2 标签精修工具条与数据集导出后门

- **触发词治理**：设置 `trigger_word` 与 `keep_tokens`（默认 `1`），一键批量前置到所有选中图片标注开头（自动幂等防重复前缀）；训练时自动锁定前 `keep_tokens` 个 token 不参与随机打乱与 dropout。
- **词频统计与特征剥离（Tag 模式利器）**：前端/后端统计当前数据集内英文逗号分隔 tag 出现频次 TOP 列表，点击即可「全集移除该 tag」（炼角色时用于一键剥离固定发色/瞳色/服装词，强迫模型绑定到触发词）。
- **批量编辑操作**：全集/勾选图片的批量查找替换（支持纯文本与安全子串）、统一追加前后缀、批量清空标注、单图 `included` 参训开关。
- **数据体检与分桶预览**：自动检测 `< 512px` 过小图、宽高比 `> 3:1` 极端图、空标注图，并按目标分辨率（如 `1024`）预演分桶（Bucketing）分布图，提前发现单桶样本过少问题。
- **标准 ZIP 导出后门**：`POST /api/gpu/train/datasets/{id}/export-zip` 流式打包导出 `images/<idx>.<ext>` + `<idx>.txt` + `dataset.toml`（复用 [batch_zip.py](../../api/app/batch_zip.py) 的流式压缩机制），方便用户随时迁移到本地显卡或其他云平台训练。

### 4.3 Colab 批量打标引擎与算力分配机制（`dataset_caption`）

#### 1. 支持的打标引擎与适用推荐

| 引擎 Key | 底层实现 | 最低算力 | 适用架构 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `wd14-swinv2-v3` / `wd14-eva02-large-v3` | Colab `onnxruntime`（CPU） | **Colab CPU** (`~0.07 CU/h`) | **Anima**（主力） | 复用 [reverse_models.py](../../api/app/gpu/reverse_models.py) 锁定权重，100 张图约 1–2 分钟 |
| `qwen3-vl-8b-instruct-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / MOSS-Image / Anima** | 细节与中英双语理解最强，适合自然语言描述 |
| `qwen25-vl-7b-captioner-relaxed-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / MOSS-Image** | 生图专精、无审查、叙事自然 |
| `joycaption-beta-one-q4` | Colab `llama-server`（CUDA） | **T4** (15GB VRAM) | **Krea-2 / Anima** | 欧美/二次元风格化描述能力强 |
| `anima-dual`（串联模式） | 同机先 WD14 后 Qwen-VL/JoyCaption | **T4** (15GB VRAM) | **Anima**（双模态推荐） | 一次开机输出 `tags + natural language` 组合标注 |
| `hf_space_wd14` / `llm_api`（可选免 GPU） | 复用既有免 GPU 反推链路 | **免 GPU** | 轻量/小批量补标 | 作为低图量或零 CU 备选保留 |

#### 2. GPU 实例分配决策（与炼丹实例解耦）

沿用单图反推的「**预检 → 显式二次确认弹窗 → 提交**」三步交互（`POST /api/gpu/train/datasets/{id}/caption/preview` → `POST /api/gpu/train/datasets/{id}/caption/jobs`）：

- **硬约束**：`dataset_caption` 绝不允许选择或复用 `POOL_TRAINING` 实例。
- **智能推荐规则（弹窗展示推荐徽章，最终由用户显式勾选 `target_mode`）**：
  1. 选 **WD14 v3**：默认推荐 **新建独立 Colab CPU 实例（跑完即毁）**；若存在空闲 `native` 实例也列出供“0 等待复用”，但当 `native` 为 L4/A100 时标注「无需占用大卡」。
  2. 选 **VLM（JoyCaption / Qwen-VL）或串联模式**：
     - 当存在空闲 `native` 实例、显存 ≥ 15GB、规格为 `T4` / `L4`、且待打标图数 `≤ 80` 张时：推荐 **借用该空闲 `native` 实例**（免新卡排队与开机摊销，明示预计占用分钟数与借用期间暂停出图）；
     - 无空闲 `native` 实例、或 `native` 为 `A100/H100`、或待打标图数 `> 80` 张时：推荐 **新建独立 T4 实例（跑完立即销毁）**，并允许手动勾选 `5 / 15` 分钟短保留以便连续打标多个数据集。

#### 3. 批量打标 Worker（`caption_batch_worker.py`）核心优化

1. **常驻进程单次加载模型**：
   - VLM 模式在 Colab 本机 `127.0.0.1:<random_free_port>` 拉起预编译 `llama-server`（复用 [reverse_models.py](../../api/app/gpu/reverse_models.py#L31-L38) 锁定的 `LLAMA_ARTIFACTS` 与 `/content/ai-studio/reverse-models/`，并复用 Drive 侧 VLM 权重缓存），加载一次权重后通过本地 HTTP 循环推理完整批次，彻底消除逐图冷启动开销。
   - WD14 模式在单一 Python 进程中常驻 `onnxruntime.InferenceSession` 顺序推理。
2. **Colab 直拉 Drive 原图**：
   - Payload 仅携带 `[{item_id, drive_file_id, sha256}]` 清单与短期 Drive 只读令牌，Colab 并发拉图到本地 `/content/ai-studio/caption-batch/<execution_id>/`，不经过 VPS 中转；每张图处理完即清理本地临时图。
3. **数据集级去偏提示词模板**：
   - 内置三套针对炼丹优化的 VLM System Prompt：
     - **画风去偏模板**：要求详细描述人物、服饰、动作、构图、背景，**刻意省略画风、笔触、上色质感与渲染媒介**；
     - **角色去偏模板**：要求重点描述场景、姿势、表情、光线与可变服饰，**刻意省略角色的固定五官/发色/瞳色/标志性特征**；
     - **完整描述模板**：客观全面描述画面。
   - 允许用户在数据集层面自定义并保存该提示词。
4. **增量回写与断点续标**：
   - Worker 每处理完 `5` 张图（或每 `10` 秒）将结果增量写入 `status.json` 的 `batch_results` 滑动批次（带单调序号 `cursor`）；控制面 `Scheduler` 轮询拉取后立即落库 `train_dataset_items` 并推进确认游标；
   - 任何中途取消、超时或 Colab 回收后，已完成项全部安全持久化，下次默认勾选「仅打标未完成/空标注项」续跑。

---

## 5. 训练引擎抽象、三大架构配方与三层参数体系

### 5.1 受控引擎抽象（`TrainerBackend` + `musubi-tuner`）

后端定义统一的 `TrainerBackend` 接口（位于 `api/app/gpu/train_backends.py`）：
- `validate_config(arch, recipe, params, compute_spec) -> ValidatedTrainPlan`
- `render_remote_plan(plan) -> RemoteTrainPayload`（生成锁定版本的 `dataset.toml` 内容与参数化 CLI 列表，严禁拼 Shell 字符串）
- `parse_progress(stdout_line, metrics_file) -> ProgressSnapshot`

首期唯一启用的实现为 **`MusubiTunerBackend`**（锁定 `kohya-ss/musubi-tuner` 精确 40 位 commit SHA 及配套 Python 依赖锁定文件），远端采用 `Popen([...], shell=False)` 分步执行：
1. 预缓存 Latent（如 `krea2_cache_latents.py` / `anima_cache_latents.py` / `moss_cache_latents.py` 等对应脚本）
2. 预缓存 Text Encoder 输出（对应 `*_cache_text_encoder_outputs.py`）
3. 主训练循环（对应 `*_train_network.py`）

> **注意（实施前版本核验门禁）**：在进入 Phase 2 编码前，必须先对上游 `kohya-ss/musubi-tuner` 目标 commit 的实际脚本文件名、CLI 参数名与三架构最新实测兼容性做一次锁定校验，并把实测通过的 40 位 commit SHA 写入 `api/app/gpu/train_backends.py` 常量与 `train-env-cache` 缓存键中。

### 5.2 三大架构“训练底模 vs 推理底模”与显存矩阵

对照 [native_presets.py](../../api/app/gpu/native_presets.py#L53-L150)，为每类架构维护独立的**训练底模目录（`TRAIN_BASE_MODEL_CATALOG`）**，明确区分「训练用底模」与「推理用底模」：

| 架构 | 训练用 DiT 底模（推荐） | 配套 TE / VAE（可复用模型库） | 最低 / 推荐 GPU | 关键显存与数值护栏 |
| :--- | :--- | :--- | :--- | :--- |
| **Anima** | `anima-base-v1.0.safetensors` (~4.1GB，**直接复用现有预设**) | `qwen_3_06b_base.safetensors` + 对应 VAE | 最低 **T4 (16GB)** / 推荐 **T4 或 L4** | **T4 强制禁用 `bf16` 切 `fp16` 稳态配置**；L4+ 默认 `bf16`；开启预缓存后显存占用极低 |
| **Krea-2** | **Krea-2 RAW**（非蒸馏 12B 原版底模，**禁止拿 `krea2_turbo_fp8` 直接训练**） | `qwen3vl_4b` + `qwen_image_vae.safetensors` | 最低 **L4 (24GB)** / 推荐 **L4 或 A100** | **强制先缓存 Latent + 4B Qwen3-VL TE 再卸载**；L4 默认启用 `--fp8_base`（或 `--convrot_int8`）+ 自动计算 `block_swap` + `gradient_checkpointing`；验证采样支持挂 Turbo LoRA 加速出图；练完的 LoRA 兼容 RAW 与 Turbo 推理 |
| **MOSS-Image** | **MOSS-Image Base**（5B 非蒸馏版；SFT 作为高级选项开放并提示降步数） | `qwen3.5_9b` + `flux2-vae.safetensors` | 最低 **L4 (24GB)**（T4 实验性高 swap） / 推荐 **L4 或 A100** | **强制冻结并预缓存 9B Qwen3.5 TE 后彻底释放内存/显存**；L4 默认 `bf16` 或 `convrot_int8` + 轻量 `block_swap`；**严格收敛步数默认上限（600–1200 步）**防止过拟合崩图 |

底模拉取完全沿用既有 `model_download_priority`（`drive_first` / `external_first`）与 `range6` 6 路并发校验逻辑：若模型库已有对应文件则走 Drive 内网拉取，否则从白名单 HF 源按锁定 SHA-256 直拉 Colab 本地 SSD，不强制提前占用 Drive 空间。

### 5.3 六套预置场景配方（`TRAIN_RECIPES`）

| 配方 ID | 名称 | 默认 `dim/alpha` | 默认学习率 | 优化器 | 默认总步数 | 默认保存/采样间隔 | 特点说明 |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `anima-character` | **Anima · 角色 LoRA** | `16 / 16` | `5e-5` | `adamw8bit` | `1200` | 每 `300` 步（4 个点） | 保护原底模文本对齐，支持 Tag 随机打乱（保留触发词） |
| `anima-style` | **Anima · 画风 LoRA** | `32 / 16` | `8e-5` | `adamw8bit` | `1600` | 每 `400` 步（4 个点） | 较高 rank 捕捉笔触/色彩分布，关闭水平翻转可选 |
| `krea2-character` | **Krea-2 · 角色 LoRA** | `16 / 16` | `1e-4` | `adamw8bit` | `1200` | 每 `300` 步（4 个点） | RAW 训 + Turbo 采样预览，L4 自动配 FP8 + block swap |
| `krea2-style` | **Krea-2 · 画风 LoRA** | `32 / 16` | `1e-4` | `adamw8bit` | `1500` | 每 `300` 步（5 个点） | 侧重构图、光影与材质风格迁移 |
| `moss-character` | **MOSS-Image · 角色 LoRA** | `16 / 16` | `8e-5` | `adamw8bit` | `800` | 每 `200` 步（4 个点） | MOSS 收敛极快，刻意收紧步数并高频留点防过拟合 |
| `moss-style` | **MOSS-Image · 画风 LoRA** | `24 / 16` | `1e-4` | `adamw8bit` | `1000` | 每 `200` 步（5 个点） | 冻结 9B TE 预缓存，高保真保留中英双语提示词能力 |

### 5.4 三层参数表单契约

1. **第 1 层：场景配方卡片（必填单选）**
   选定 6 套配方之一后，自动填充全部默认参数并锁定合法底模架构与最低 GPU 门槛。
2. **第 2 层：核心参数区（常显，7 项）**
   - 数据集选择（展示有效图数、标注覆盖率；未打标图占比 > 0 时弹出温和提示并支持跳转补标）；
   - 训练底模（默认命中白名单推荐 Base/RAW，支持从模型库切换同架构底模）；
   - 产物名称 & 触发词（默认继承数据集 `trigger_word`）；
   - 训练总步数（`200..6000`）与保存/采样步长间隔（控制最终产出 `2..10` 个检查点）；
   - 验证采样提示词（`1..4` 条，默认自动附带触发词示例，固定 Seed 便于跨步数公平对比）；
   - 目标 GPU 规格（按架构显存门槛过滤，联动 [rates.py](../../api/app/gpu/rates.py) 展示实时动态小时费率与预估 CU 区间）；
   - **单次任务护栏**：单次 CU 软预算（可选，默认 `0` 表示跟随全局熔断）+ 单次最大运行时长（默认 `180` 分钟，上限 `600` 分钟）。
3. **第 3 层：高级参数区（默认折叠，按需展开）**
   - 网络：`network_dim`（`4..128`）、`network_alpha`（`1..128`）；
   - 优化器与调度：`optimizer`（`adamw8bit` / `adafactor` / `prodigy`）、`learning_rate`、`lr_scheduler`（`cosine` / `constant_with_warmup` / `linear`）、`lr_warmup_ratio`（`0..0.3`）；
   - 数据与分桶：`resolution`（`512 / 768 / 1024`）、`batch_size`（`1..4`）、`gradient_accumulation_steps`（`1..8`）、`caption_dropout_rate`（`0..0.3`）、`shuffle_caption`（Anima 常用）、`flip_aug`（默认关）；
   - 显存与续训：`precision_mode`（`auto / bf16 / fp16 / fp8_base / convrot_int8`，选 T4 时服务端强制拒绝 `bf16`）、`block_swap`（`auto` 或手动整数层数）、`save_state`（默认开，仅滚动保留最新 1 份）。

---

## 6. Colab 远端训练作业协议（`lora_train`）与容错状态机

### 6.1 八阶段受控状态机

```mermaid
stateDiagram-v2
    [*] --> allocate_gpu: 提交训练任务 (POOL_TRAINING)
    allocate_gpu --> prepare_env: 分配独立 VM 成功
    prepare_env --> fetch_models: 恢复 train-env-cache / uv 安装 musubi-tuner
    fetch_models --> fetch_dataset: range6 拉取 DiT/TE/VAE 到本地 SSD
    fetch_dataset --> cache_latents: 拉取数据集原图 + 生成 captions/*.txt & dataset.toml
    cache_latents --> cache_te_outputs: 预缓存 VAE Latent 并卸载 VAE
    cache_te_outputs --> train_loop: 预缓存 Text Encoder 并卸载 TE
    train_loop --> train_loop: 周期上报 Loss / 异步上传 checkpoint & state / 出验证样图
    train_loop --> finalize_cleanup: 达到总步数 / 早停信号 / 温和熔断优雅存盘
    finalize_cleanup --> [*]: 核验 Drive 产物 -> 立即释放 VM -> 发 Telegram 通知
```

每个阶段均由 `train_worker.py` 原子写入 `/content/ai-studio/<execution_id>/status.json`（与 [RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md) 保持一致），字段包含：`stage`、`stage_progress`、`current_step`、`total_steps`、`current_epoch`、`loss`、`loss_ema`、`lr`、`it_per_sec`、`eta_seconds`、`vram_used_gb`、`vram_total_gb`、`uploaded_checkpoints`、`latest_samples`、`latest_state`。

### 6.2 环境加速与本地 SSD 空间治理

- **独立环境缓存**：首次成功构建 `/content/ai-studio/train/venv` 后，将打包归档（按 `musubi_commit + python_ver + cuda_major` 哈希命名）上传至 Drive `training-env-cache/`；后续新机优先拉取解压，冷启动时间压缩至 ~1–2 分钟。
- **SSD 空间预检**：拉模型与数据集前检测 `/content` 剩余空间，若不足 `模型总体积 + 数据集体积 + 15 GB 预留` 则提前快速失败并给出明确提示（例如建议切 HighRAM / L4 更大盘或关闭 `save_state`）。
- **绝不挂载 FUSE 训练**：数据集与底模一律先落地 Colab 本地 SSD 再进入缓存与训练，彻底规避 rclone FUSE 随机读 I/O 抖动饿死 GPU。

### 6.3 在线看丹、早停控制与熔断/续训联动

控制面通过轻量控制文件（经 Colab Kernel/Runtime 写入 `/content/ai-studio/<execution_id>/control.json`）向运行中的 `train_worker.py` 下发异步信号：

1. **`save_and_stop`（保存并早停）**：
   - 触发场景：用户在网页看到验证样图已达标或出现过拟合趋势主动点击「保存并停止」；或触及**今日 CU 上限温和熔断**、**单次 CU 软预算**、**临近单次硬时限（提前 10 分钟）**；
   - 执行语义：Worker 拦截训练循环（或发约定信号触发 `musubi-tuner` 保存当前 checkpoint 与 `save_state`）→ 等待后台上传线程将全部已产出 `.safetensors`、样图与 `state` 同步至 Drive 并核验成功 → 状态置为 `stopped_early`（主动早停）或 `interrupted_resumable`（熔断/时限中断）→ 立即释放 Colab VM 停止计费。
2. **`force_abort`（强制中止）**：
   - 触发场景：触及**账号余额底线强制熔断**或用户显式点击「立即强停」；
   - 执行语义：立即终止训练进程并强制释放 VM（此前已经上传至 Drive 的历史保存点依然保留可用）。
3. **显式断点续训（Resume Run）**：
   - 当 `train_run.state == "interrupted_resumable"`（或 `stopped_early` / `failed` 且存在有效 `latest_state_drive_folder_id`）时，用户可在详情页点击「从第 N 步续训」；
   - 控制面创建一个新的 `train_run`（`parent_run_id = 原 run_id`，继承原数据集快照、配方与历史 `loss_history`）并分配新 VM；
   - 新 VM 完成环境与模型拉取后，先从 Drive 拉回 `state/latest/`，以 `--resume <state_dir>` 从断点步数继续训练，**绝不复用旧 `instance_id` 或污染旧 CU 账本分段**。
   - **不接入自动无人 L3 换机**：炼丹属于高 CU 消耗批处理任务，Colab 意外回收后将任务置为 `interrupted_resumable` 并通过 Telegram **P1** 通知用户，由用户确认后一键续训，杜绝无人值守死循环烧光额度。

### 6.4 产物网格挑丹、一键入库与空间清理

1. **网格挑丹**：训练详情页展示 `Checkpoint (行) × 验证提示词 (列)` 对比矩阵，支持点击放大查看原图与叠加 Loss 曲线判断欠拟合/过拟合拐点。
2. **一键注册至统一模型库（`POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote`）**：
   - 支持自定义展示名与相对子路径（默认 `loras/<arch>/<name>.safetensors`）；
   - 后端在 Google Drive 内直接将 `training-runs/<run_id>/checkpoints/<file>` 归档复制至 `models/by-sha256/<prefix>/<sha256>`（或同盘移动，**零 VPS 流量**），校验 `.safetensors` 头部与大小后写入 `gpu_model_library`：
     - `category = "loras"`
     - `architecture = run.arch`（`anima` / `krea2` / `moss_image`）
     - `trigger_words = [run.trigger_word]`
     - `source_kind = "studio_training"`，`training_run_id = run_id`
   - 若当前有在线原生 ComfyUI 实例，提示可点击「重启原生 ComfyUI」立即刷新 LoRA 列表，并提供「去创作页使用」快捷按钮。
3. **中间产物联动清理**：
   - 入库弹窗默认勾选**「同时清理本次训练未选中的其他中间检查点与续训状态（保留已选中的权重与样图记录）」**；
   - 独立提供 `POST /api/gpu/train/runs/{run_id}/cleanup-artifacts` 随时手动清理 Drive 中间检查点与 `state/latest/`，并将对应 `train_checkpoints.state` 置为 `cleaned`。
4. **外部 LoRA 导入**：直接复用现有模型库浏览器分块直传（`POST /api/gpu/model-library/upload-session`），在炼丹页提供快捷入口并预填 `category=loras`。

---

## 7. 后端模块划分、HTTP API 契约与权限口径

### 7.1 后端模块规划

| 模块路径 | 职责说明 |
| :--- | :--- |
| `migrations/versions/0016_lora_training.py` | 新增 `train_datasets`、`train_dataset_items`、`train_runs`、`train_checkpoints` 表与索引 |
| `api/app/gpu/train_repository.py` | 炼丹四张表的 SQLAlchemy ORM 模型与事务仓储方法（按 `owner_id` 隔离） |
| `api/app/gpu/dataset_service.py` | 数据集 CRUD、作品库 Drive 内复制导入、多图/ZIP 安全解包校验、SHA-256 去重、400px 缩略图管理、批量标签工具、标准 ZIP + `dataset.toml` 流式导出 |
| `api/app/gpu/caption_batch_worker.py` | 远端 Colab 批量打标执行脚本（stdlib + 隔离环境驱动 `llama-server` / `onnxruntime`，Drive 直拉原图、增量 `status.json` 回报） |
| `api/app/gpu/train_recipes.py` | 三大架构训练底模白名单、6 套默认配方、三层参数白名单校验与 CU 粗估 |
| `api/app/gpu/train_backends.py` | `TrainerBackend` 抽象与锁定版本的 `MusubiTunerBackend`（受控 TOML & CLI 生成、日志/Loss 解析） |
| `api/app/gpu/train_worker.py` | 远端 Colab 8 阶段训练引导脚本（独立 venv 缓存、SSD 预检、预缓存、异步上传 checkpoint/state/samples、`control.json` 早停响应） |
| `api/app/train_routes.py` | FastAPI 路由注册（数据集、批量打标、配方、训练生命周期、挑丹入库与清理） |

#### 既有模块最小侵入集成点
- [api/app/gpu/instances.py](../../api/app/gpu/instances.py)：新增 `POOL_TRAINING = "training"`，更新 `job_pool` / `instance_pool_of`；
- [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py) 与 [api/app/gpu/scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)：新增 `dataset_caption` 与 `lora_train` 的调度派发、增量结果回写、L0 活跃态保活、温和熔断优雅存盘信号下发及完成后即时释放；
- [api/app/gpu/runtime_worker.py](../../api/app/gpu/runtime_worker.py)：注册受控模块 `caption_batch_worker.py` 与 `train_worker.py` 的白名单分发入口；
- [api/app/gpu/model_library.py](../../api/app/gpu/model_library.py)：新增 `register_from_drive_file(...)` 支持同 Drive 账号内零流量校验归档至 `by-sha256`；
- [api/app/local_storage.py](../../api/app/local_storage.py)：将 `dataset-thumbs` 与 `train-sample-thumbs` 纳入本地磁盘统计与清理动作；
- [api/app/telegram_notify.py](../../api/app/telegram_notify.py)：接入 P1 事件（批量打标完成/失败、炼丹阶段样图产出、训练完成/早停/中断可续训）；
- [api/app/main.py](../../api/app/main.py)：挂载 `train_routes.router`。

### 7.2 核心 HTTP API 契约

全部端点要求既有登录鉴权 `current_user`（严格校验资源 `owner_id`）；涉及真实算力派发的写接口强制要求 `Idempotency-Key` 请求头：

| 分类 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| **数据集管理** | `GET /api/gpu/train/datasets` | 分页列表（含图数、标注进度、封面缩略图） |
| | `POST /api/gpu/train/datasets` | 创建数据集（绑定模型库 Drive 账号并建目录） |
| | `GET/PATCH/DELETE /api/gpu/train/datasets/{id}` | 查看详情（含分页图片、词频统计、体检警告）/ 修改元数据 / 删除（联动清理 Drive 与缩略图） |
| | `POST /api/gpu/train/datasets/{id}/import/gallery` | 从原生作品库多选直导入（可选继承正向提示词） |
| | `POST /api/gpu/train/datasets/{id}/import/files` | 本地多图上传（multipart） |
| | `POST /api/gpu/train/datasets/{id}/import/zip` | 本地 ZIP 导入（含同名 `.txt` 自动配对与去重） |
| | `PATCH /api/gpu/train/datasets/{id}/items/{item_id}` | 修改单图标注或 `included` 参训开关 |
| | `POST /api/gpu/train/datasets/{id}/items/batch-caption-edit` | 批量操作（前置触发词 / 删除高频词 / 查找替换 / 排除） |
| | `GET /api/gpu/train/datasets/{id}/items/{item_id}/thumb` | 获取 400px 私有 WebP 缩略图 |
| | `POST /api/gpu/train/datasets/{id}/export-zip` | 导出标准数据集 ZIP（图片 + `.txt` + `dataset.toml`） |
| **批量打标** | `POST /api/gpu/train/datasets/{id}/caption/preview` | 预检目标图数、返回候选算力列表（独立 CPU/T4 vs 空闲 `native` 借用）与智能推荐 |
| | `POST /api/gpu/train/datasets/{id}/caption/jobs` | 幂等提交 `dataset_caption` 作业（显式传 `target_mode`、`engine`、`prompt_template`） |
| | `POST /api/gpu/train/caption/jobs/{job_id}/cancel` | 取消在途批量打标（保留已完成项并释放实例/借用围栏） |
| **配方与训练** | `GET /api/gpu/train/recipes` | 返回 6 套场景配方、三大架构训练底模目录、当前模型库匹配状态与兼容 GPU 列表 |
| | `POST /api/gpu/train/runs/preview` | 校验三层参数、检查底模与 SSD 预估占用、返回动态费率 CU 预估与风险提示 |
| | `POST /api/gpu/train/runs` | 幂等提交 `lora_train` 作业并创建 `train_runs` 记录 |
| | `GET /api/gpu/train/runs` & `GET /api/gpu/train/runs/{run_id}` | 列表与详情（含 8 阶段状态、Loss 曲线、所有检查点与验证样图） |
| | `POST /api/gpu/train/runs/{run_id}/stop` | 下发早停信号（`mode: "save_and_stop" | "force_abort"`） |
| | `POST /api/gpu/train/runs/{run_id}/resume` | 幂等发起断点续训（从最新 `save_state` 派生新 `train_run`） |
| | `GET /api/gpu/train/runs/{run_id}/samples/{ckpt_id}/{prompt_idx}/thumb` | 获取验证样图缩略图 |
| | `POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote` | 一键归档注册至模型库 `loras`（可选联动清理未选中检查点与 `save_state`） |
| | `POST /api/gpu/train/runs/{run_id}/cleanup-artifacts` | 手动清理 Drive 中间检查点与 `save_state` 释放空间 |

---

## 8. 前端信息架构与交互流设计

### 8.1 导航与页面规划

在 [App.tsx](../../web/src/App.tsx#L68-L78) 与 `web/src/lib/route-state.ts` 中：
- 推荐在**「资产」**顶栏内扩展为三子页签：**`工作流` / `模型库` / `炼丹`**（或独立顶栏项，优先放入「资产」或独立「炼丹」Tab 以免移动端底部导航拥挤；桌面端侧/顶栏与移动端保持一致哈希路由 `#/train/datasets`、`#/train/runs`）；
- 炼丹模块内部采用清晰的双子视图 + 详情抽屉/子页：
  1. **`数据集`（Datasets）**：卡片列表 → 进入某数据集详情页（左侧图片网格 + 参训开关 + 缩略图；右侧单图标注编辑器 + 词频统计面板 + 触发词与批量操作工具条；顶部「作品库导入 / 上传图片 / 导入 ZIP / 批量打标 / 导出 ZIP / 用此数据集炼丹」）。
  2. **`炼丹任务`（Runs）**：发起训练向导（三层配方表单）+ 历史与进行中任务列表 → 点击进入任务详情页：
     - 顶部：8 阶段进度条、实时步数/速度/ETA/VRAM 遥测、当前 CU 消耗、「保存并早停 / 强停 / 断点续训」操作按钮；
     - 中部：平滑 Loss 曲线图（SVG 轻量渲染，零重图表依赖）；
     - 下部：**`Checkpoint × 验证提示词` 二维网格挑丹区**，每行检查点带「入库到模型库」与大小标注。

### 8.2 与现有界面的无缝联动

- **作品库联动**：[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) 多选工具条新增「加入炼丹数据集」弹窗。
- **任务页联动**：[JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 顶部筛选器扩展为 `全部 / 生成 / 反推 / 打标 / 炼丹 / 提示词`。
- **顶栏状态浮窗联动**：`GpuStatusPopover` 展示 `training` 池活跃实例、当前步数与 CU 消耗，支持快捷跳转对应训练详情页。
- **创作页闭环**：挑丹入库成功后，提供「前往创作页试用」按钮，跳转至 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx) 并提示刚入库的 LoRA 文件名与触发词一键复制/填充。

---

## 9. 安全边界、环境变量与运维配置

### 9.1 安全清单

- **Drive 最小权限**：全程仅依赖既有 `drive.file` 权限，仅读写由本 Studio 创建的目录与文件；
- **ZIP 与图片防攻击**：所有解压路径强制解析为相对安全 POSIX 路径，拒绝符号链接、绝对路径、越界路径与超大解压包；图片解码强制 `Image.MAX_IMAGE_PIXELS` 限幅并剥离 EXIF 后生成缩略图；
- **无 Shell 注入**：`train_worker.py` 与 `caption_batch_worker.py` 全部使用参数数组调用子进程（`shell=False`），触发词与提示词仅写入 TOML/JSON 数据文件，绝不拼入命令行字符串；
- **凭据脱敏**：Drive / HF 短期令牌通过独立 `0600` 凭据文件传入并在任务结束销毁，严禁写入 `run_config.json`、`status.json` 或标准输出日志；
- **权重安全校验**：仅允许 `.safetensors` 产物进入模型库，校验文件头 JSON 元数据合法性与 SHA-256。

### 9.2 新增环境变量（均写入 `.env.example` 与 `api/app/config.py`）

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LORA_TRAINING_ENABLED` | `1` | 总功能开关（`0` 时隐藏入口并拒绝炼丹 API） |
| `LORA_TRAIN_MAX_RUNTIME_MINUTES` | `360` | 单次炼丹默认硬时限上限（分钟，`30..720`） |
| `LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES` | `10` | 距硬时限提前触发 `save_and_stop` 优雅落盘的缓冲分钟数 |
| `LORA_TRAIN_ENV_CACHE_ENABLED` | `1` | 是否启用 Drive `training-env-cache` 加速 `musubi-tuner` 冷启动 |
| `LORA_DATASET_MAX_IMAGES` | `500` | 单个数据集允许的最大图片数量 |
| `LORA_DATASET_MAX_ZIP_MB` | `2048` | 本地 ZIP 导入单包体积上限（MiB） |
| `LORA_CAPTION_BATCH_FLUSH_SIZE` | `5` | 批量打标每完成多少张图增量刷盘回报一次 |
| `LORA_CAPTION_MAX_BORROW_IMAGES` | `80` | 推荐借用空闲原生实例而非新建独立 T4 的图量阈值 |

---

## 10. 分期实施路线与自动化验收标准

### 阶段 1：一站式数据集工作台 + Colab 批量打标
- **交付范围**：
  - Alembic `0016`（先落 `train_datasets`、`train_dataset_items`）；
  - `dataset_service.py`（作品库 Drive 复制导入、多图上传、ZIP 安全解包配对、缩略图、词频/触发词/批量标签精修、标准 ZIP + `dataset.toml` 导出）；
  - `caption_batch_worker.py`（Colab CPU WD14 与 T4 `llama-server` 常驻批处理、Drive 直拉原图、增量回写断点续标、`reverse_borrow` 原生借用二选一确认）；
  - 前端数据集管理页、作品库多选导入入口、批量打标确认弹窗、存储治理扩展。
- **验收门禁**：
  - 离线 Mock 全链路单测覆盖 ZIP 安全边界（Zip Bomb / 路径穿越 / 去重 / 同名 `.txt` 配对）、作品库导入、批量标签编辑、原生借用互斥围栏冲突与增量断点续标；
  - 真实 Colab 冒烟验证：CPU WD14 扫 30 张图与 T4 Qwen3-VL 扫 20 张图均正常增量落库并自动释放实例。

### 阶段 2：`lora_train` 核心闭环与 Anima 单架构打样
- **交付范围**：
  - 补全 `train_runs`、`train_checkpoints` 表与 `POOL_TRAINING` 池隔离调度；
  - 落地 `train_recipes.py`、`train_backends.py`（锁定实测通过的 `musubi-tuner` commit）与 `train_worker.py` 8 阶段状态机；
  - 先启用 **Anima** 两套配方（角色 / 画风）+ 三层表单 + 实时 Loss 曲线 + 定时验证样图 + `save_and_stop` 早停 + 网格挑丹一键入库 `loras` + 中间产物联动清理。
- **验收门禁**：
  - 离线 Mock 单测覆盖四池硬隔离（确认 `training` 不可被 `reverse` 借用）、幂等防重、8 阶段状态跃迁、早停、挑丹零流量归档与中间产物清理；
  - 真实 Colab T4 端到端实测：从数据集发起 Anima 角色 LoRA 训练 → 实时看到 Loss 与验证样图 → 结束后自动释放 VM → 一键入库并在原生 ComfyUI 创作页加载出图。

### 阶段 3：横向扩展 Krea-2 & MOSS-Image + 断点续训与熔断强化
- **交付范围**：
  - 接入 **Krea-2**（RAW 训 + Turbo 采样预览 + FP8/ConvRot INT8 + `block_swap`）与 **MOSS-Image**（Base 训 + 9B Qwen3.5 TE 冻结预缓存 + 严控步数配方）；
  - 补齐 `save_state` 滚动上传与显式一键断点续训（`POST /api/gpu/train/runs/{run_id}/resume`）；
  - 补齐「今日 CU 上限温和熔断 / 临近硬时限 / 单次 CU 软预算」自动下发 `save_and_stop` 优雅落盘信号与 Telegram P1 通知；
  - 同步补充用户文档（`docs/LORA_TRAINING.md`）并在 `README.md` 与 `docs/RUNTIME_PROTOCOL.md` 增加索引。
- **验收门禁**：
  - 离线单测覆盖温和熔断触发优雅存盘、余额底线触发强制止损、续训不复用旧 `instance_id` 且独立建账；
  - 真实 Colab L4 实测 Krea-2 与 MOSS-Image 各跑通一轮完整训练、中断续训与入库验证；
  - 全仓回归：`uv run ruff check api packages/studio-client/src tests`、`uv run pytest -q`、`npm --prefix web run test:contract`、`(cd web && node --test tests/*.test.mjs)`、`npm --prefix web run build` 全部通过。
