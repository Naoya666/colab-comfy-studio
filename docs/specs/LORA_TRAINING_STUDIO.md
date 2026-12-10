# Colab LoRA 炼丹工作台（原生 Fizgig 基底 + 轻炼丹面板）技术设计方案

> **基线版本**：本文档基于 `main` 分支提交 `e2232c9`（v2 原生 ComfyUI 统一架构，Alembic 基线 `0016_drive_storage_governance`）编写，为 **v3 架构修订稿**。本稿全量承袭 v2 静态审计确立的安全边界、止损优先级与一致性不变量，并将训练底座由 `sd-scripts + musubi-tuner` 双脚本后端升级为与「原生 ComfyUI 基底 + 轻创作台」对称的 **「原生 Fizgig 基底 + 轻炼丹面板」** 单引擎双形态架构。方案严格遵循项目既有工程原则：受控远端执行（[RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md)）、宿主机零大模型/零原图囤积（[local_storage.py](../../api/app/local_storage.py)）、算力与 Google Drive 长期存储解耦（[MODEL_LIBRARY.md](../MODEL_LIBRARY.md)）、权威 CU 账本与两道熔断（[CU_ACCOUNTING_AND_FUSES.md](../CU_ACCOUNTING_AND_FUSES.md)）、控制面代签可续传上传会话（[model_transfer_worker.py](../../api/app/gpu/model_transfer_worker.py)）、主机公钥锁定的 Colab SSH 端口转发（[native_ssh.py](../../api/app/gpu/native_ssh.py)）及原生借用互斥围栏（[reverse_borrow.py](../../api/app/gpu/reverse_borrow.py)）。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

Colab GPU Studio 在创作侧已经验证了 **「原生 ComfyUI 基底 + 轻创作台」** 的高可玩性范式：日常使用在轻创作台零门槛出图、管作品与模型库；进阶调节点、装插件或折腾实验性玩法时一键切入完整原生 ComfyUI。

本方案将这一对称架构引入炼丹侧，构建 **「原生 Fizgig 基底 + 轻炼丹面板」** 的 **Colab LoRA 炼丹工作台**，同时满足两类核心诉求：
1. **省心省钱的「轻炼丹面板」**：在 Studio 内零 GPU / 低价 CPU/T4 一站式完成「选图建集 → Colab 批量打标与词频精修 → 能力驱动三层配方发起无人值守 Headless 训练（跑完即毁）→ 在线看丹/可控早停/续训 → 网格挑丹一键入统一模型库 → 创作页立即试画」；
2. **高可玩性的「原生 Fizgig 工作台」**：复用既有 `native_ssh` 隧道与 `native_proxy` 反代基建，按需拉起独立 Colab GPU 实例并预挂载模型库单文件与选定数据集，在浏览器直达完整原生 **Fizgig WebUI**，开箱即享 **Training Maps / Heatmaps（学习与防串脸热力图）、Repair Studio（分块 EQ 滑块免重训修丹、Donor 融合）、LoRA Isolation、Slider、LoKR、多主体与全微调**，且所有产出由同机 Sidecar 自动同步回 Drive 并无缝汇入 Studio 模型库。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **首批目标底模架构** | 由 Fizgig 单引擎原生覆盖当前主力三类现代 DiT 架构：**Anima**（阶段 2 打样）、**Krea-2**、**MOSS-Image**（阶段 3），并天然预留 **MiniMax H3**（已在 [native_presets.py](../../api/app/gpu/native_presets.py#L152-L160) 收录）等架构的零额外引擎扩展能力。全系直接复用统一模型库中的 **ComfyUI 单文件 `.safetensors`**（`--dit` / `--text_encoder` / `--vae`）。 |
| **单引擎双形态架构** | 保留 `TrainerBackend` 抽象，统一收敛到单一受控上游 **`shootthesound/Fizgig`**（Apache-2.0，锁定 40 位 commit SHA 与 `uv` 依赖锁文件），提供严格解耦的两种运行形态：<br>1. **轻炼丹托管模式（`lora_train`）**：仅调用 Fizgig 官方 **Headless CLI**（`python -m fizgig.families.cache` / `train --family ...`），**不逆向或强耦合 `src/fizgig/web/server.py` 内部私有 HTTP 接口**；跑完/早停/熔断立即销毁 VM，CU 成本最低；<br>2. **原生 Fizgig 交互模式（`fizgig_native`）**：受控启动 `python fizgig.py --web --host 127.0.0.1 --port 8081`，自动注入预热后的模型库单文件与数据集到 `prefs.json`，经 `native_ssh`（远端 `8081`）+ Studio 鉴权反代打开完整原生 Fizgig WebUI；同机 Sidecar 监听输出目录实时同步产物回 Drive。 |
| **阶段 2 前置双形态 PoC 门禁** | 在阶段 2 正式编码前，先完成一次真实 Colab（T4 与 L4）双形态实测 PoC，验收：① `uv` 锁定依赖冷启动安装耗时；② Anima Headless CLI 有限 Loss、验证样图、`.pause_requested` 早停耗时、`.safetensors` 落盘及在原生 ComfyUI 中加载生效；③ `--web --host 127.0.0.1 --port 8081` 经 SSH 隧道反代、`Host`/密码校验、自动 `prefs.json` 注入单文件底模、Heatmaps 与 Repair Studio 正常可用。 |
| **数据集准备方式** | 在 **Studio 网页一站式完成**：支持从「原生作品库」多选导入（预检区分同 Drive 账号 `files.copy` 与跨 Drive 账号 16 MiB 受控流式传输，可选继承正向提示词）、本地多图上传、以及本地 ZIP 批量导入（自动配对同名 `.txt`）。同时保留**一键导出标准数据集 ZIP（图片与同名 `.txt` 同目录 + Fizgig/Kohya 通用 `dataset.toml`）**与导入外部 LoRA 的互操作能力。 |
| **批量打标策略** | 以 **Colab 自部署算力为主**：WD14 v3 默认跑在低价 **Colab CPU**，JoyCaption / Qwen-VL 默认跑在 **Colab T4**（常驻 `llama-server` 批量连续推理）；保留免 GPU 通道作为备选。采用**可重放待确认结果日志 + 条目版本乐观锁**防漏标与并发编辑冲突。 |
| **GPU 实例与四池隔离** | 原有 `native`、`reverse`、`cpu_transfer` 保持不变，新增独立 **`training`** 池：<br>1. **炼丹与原生 Fizgig（`training`）**：承载 `lora_train` 与 `fizgig_native`，严格独占，绝不与 ComfyUI 混跑，绝不被 `reverse` 借用；<br>2. **批量打标（`dataset_caption`）**：归入 `reverse` 体系，采用**显式二选一确认**——新建独立低价实例（CPU / T4，跑完即毁）或借用当前空闲的 `native` 原生实例（复用 `reverse_borrow.py` 互斥围栏），绝不复用 `training` 实例。 |
| **止损、交互空闲回收与凭据机制** | 1. 硬优先级不变：**`余额底线强制熔断 / 绝对硬时限 > 优雅存盘与上传窗口（固定超时封顶） > 正常训练 / 交互会话`**；<br>2. Headless 与原生模式均采用 `.pause_requested` 触发安全存盘（配方通过控制单 epoch 步数保证早停在上传窗口内完成）；原生交互模式额外叠加 **双信号空闲自动回收**（无活跃训练子进程 且 反代空闲超 `idle_retention_minutes` 即同步后毁机）；<br>3. 绝不向 Colab 下发 Refresh Token，多小时产物与状态同步全部经由控制面代签的 **Google Drive Resumable Upload Session URL** 完成；<br>4. 首版**关闭** Drive 可执行 `venv` 归档缓存，规避 Colab 镜像 ABI 漂移与校验风险。 |
| **产物入库、修丹与清理边界** | 无论 Headless 炼丹产出还是原生 Fizgig / Repair Studio 导出产物，均统一归集至 `train_runs` / `train_checkpoints`：支持**「仅复制（绝不 move）并核验目标 → 幂等提交模型库 `ready` → 独立且默认不勾选的显式清理」**，并支持从任意检查点或已入库 LoRA **一键送入原生 Fizgig Repair Studio 二次精修**。 |

---

## 2. 总体架构、四池隔离与核心不变量

### 2.1 系统协作拓扑

```mermaid
flowchart TB
    subgraph FE["Web 前端 (web/src)"]
        Gallery["作品库 (NativeGalleryPanel)\n多选导入数据集"]
        DSUI["炼丹 - 数据集工作台\n上传 / ZIP导入 / 批量打标 / 词频精修 / 导出ZIP"]
        LiteUI["炼丹 - 轻炼丹面板\n三层配方 / 8阶段进度 / Loss与样图 / 网格挑丹"]
        NativeFizUI["炼丹 - 原生 Fizgig 控制台\n选数据集+底模+待修LoRA / 开机反代 / Repair Studio"]
        CreateUI["创作页 (NativeCreatePage)\n一键带入已入库 LoRA 与触发词"]
    end

    subgraph CP["VPS 控制面 (api / worker / watchdog)"]
        TrainAPI["train_routes.py\n数据集 / 打标 / 轻炼丹 / 原生会话 / 入库"]
        DSMgr["dataset_service.py\nDrive同步 / 跨号预检 / ZIP校验 / 缩略图 / 标签批处理"]
        Backend["train_fizgig_backend.py + train_recipes.py\nFizgigBackend / prefs.json 合成 / 能力矩阵校验"]
        FizProxy["fizgig_proxy.py + native_ssh.py\n鉴权反代 (Host/端口模式) + SSH 转发 127.0.0.1:8081"]
        Borrow["reverse_borrow.py\n复用原生ComfyUI互斥围栏"]
        Sched["scheduler.py + cu_guard.py + watchdog\n四池调度 / 上传会话签发 / 双态空闲回收 / 止损仲裁"]
        ModLib["model_library.py\n仅复制核验归档入库 (loras)"]
        DB[("SQLite / Postgres\n0017: train_datasets / train_dataset_items / train_caption_runs\n0018: train_runs / train_checkpoints / fizgig_sessions")]
    end

    subgraph Drive["Google Drive (drive.file 长期存储)"]
        DrvDS["datasets/{dataset_id}/images/"]
        DrvRun["training-runs/{run_id}/\nmanifest.json / checkpoints / samples / state/epoch-N"]
        DrvMod["models/by-sha256/\n单文件底模复用与 LoRA 归档"]
    end

    subgraph Colab["Google Colab 远端执行层"]
        CapVM["批量打标运行时 (POOL_REVERSE 或借用 POOL_NATIVE)\ncaption_batch_worker.py\nCPU WD14 / T4 llama-server + 待确认结果日志"]
        TrainVM["独立炼丹运行时 (POOL_TRAINING)\ntrain_worker.py (独立 venv, 锁定 Fizgig SHA)\n模式A: Headless CLI (families.cache/train)\n模式B: fizgig.py --web 127.0.0.1:8081 + Output Sync Sidecar"]
    end

    Gallery --> DSUI
    DSUI --> TrainAPI
    LiteUI --> TrainAPI
    NativeFizUI --> TrainAPI
    NativeFizUI <-->|"独立Host/端口 鉴权反代"| FizProxy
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
    Sched -->|"受控引导 / acked_seq"| CapVM
    Sched -->|"受控引导 / control.json / upload_grants.json"| TrainVM
    FizProxy <-->|"Native SSH 隧道 -> 127.0.0.1:8081"| TrainVM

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
| **`training`** | `lora_train`（轻炼丹 Headless）<br>`fizgig_native`（原生 Fizgig 交互） | T4 / L4 / A100 / H100 | **严格独占，绝不被任何其他池复用或借用**；同一用户最多同时活跃 1 个 `fizgig_native` 会话（可按配置调整） | 开启 L0 活跃态 TFE 保活；<br>• `lora_train`：完成后/早停后/熔断后**立即销毁**；<br>• `fizgig_native`：采用**双信号空闲超时回收**（无活跃训练子进程且代理空闲超阈值自动同步并销毁）+ 20 分钟失联自保；<br>• **均不自动触发 L3 换机**（由用户显式一键续训，防止失控烧卡） |

### 2.3 核心系统不变量

1. **宿主机零大模型与零原图囤积**：VPS 控制面绝不加载 PyTorch / ONNX / llama.cpp，也绝不长期留存数据集原图、checkpoint 或训练状态；原图与产物统一落在 Google Drive，VPS 仅存去 EXIF WebP 缩略图与数据库结构化索引。
2. **分层安全信任边界（轻模式零任意执行 / 原生模式对标原生 ComfyUI）**：
   - `caption_batch_worker.py` 与 `lora_train`（Headless 轻炼丹）严格延续 [RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md) 零任意执行模型：仅运行锁定 40 位 commit SHA 的 Fizgig CLI 与结构化 JSON 渲染出的参数数组（`shell=False`），严禁传入任意 Shell 或未校验脚本；
   - `fizgig_native`（原生 Fizgig WebUI）采用与现有**原生 ComfyUI（`--enable-manager`）同级的单租户/受信用户交互信任边界**：仅监听 Colab 回环 `127.0.0.1:8081`，必须经 Studio 登录鉴权与 `owner_id` 强绑定隧道访问，且支持 `LORA_FIZGIG_NATIVE_ENABLED` 独立总开关一键启停；无论 WebUI 内如何操作，都无法触及 Refresh Token 或绕过 VPS 侧 CU 物理回收。
3. **训练池硬隔离**：`POOL_TRAINING` 实例在准入、调度、借用与清理路径上与 `POOL_NATIVE` / `POOL_REVERSE` 完全隔离；训练环境位于 `/content/ai-studio/fizgig/`，绝不污染 ComfyUI 插件或全局 `site-packages`。
4. **原生借用打标零破坏**：`dataset_caption` 借用 `native` 实例时，100% 沿用 [reverse_borrow.py](../../api/app/gpu/reverse_borrow.py) 的 `dispatch_lock` 互斥围栏、`/queue` 空闲校验、`/free` 只清显存不清模型、不改 `instance_pool`、不缩减原定保留时长。
5. **批量打标可重放且尊重人工编辑**：远端结果按 `execution_id` 持久化待确认队列，控制面同事务落库与推进 `acked_seq`，并使用条目 `version` 乐观锁保护用户在途手工修改。
6. **止损优先级绝对权威**：任何情况下遵循 **`余额底线强制熔断 / 绝对硬时限 > 优雅存盘与上传窗口 > 正常训练 / 交互会话`**；优雅上传超期必须立刻回收 VM 止损，绝不因 Drive 故障或长 epoch 无限拖住实例空烧 CU。
7. **无长效凭据外泄**：绝不向 Colab VM 传递 Google OAuth Refresh Token；多小时产物与状态同步（包括原生 Fizgig Output Sync Sidecar）全部经由控制面按需签发的 **Google Drive Resumable Upload Session URL** 完成，下载短令牌由控制面按需刷新。
8. **续训输入不可变与状态代际提交**：`lora_train` 提交时冻结不可变 `manifest.json`，被引用原图受软删保护；训练状态按代际目录 `state/epoch-<N>/`（或 `state/step-<N>/`）上传并核验完整后才切换活跃指针，绝不就地覆写上一代有效状态。
9. **入库与清理严格解耦**：挑丹或 Repair Studio 成品入库强制先**仅复制**至 `models/by-sha256/` 并核验后幂等提交 `ready`；清理中间产物为独立且默认不勾选的显式动作，且拒绝清理活跃训练/会话或被续训引用的产物。
10. **分期平滑升级与离线可测**：阶段 1（`0017`）与阶段 2（`0018`）使用独立 Alembic revision；在 `GPU_REAL_ENABLED=0` 离线 Mock 模式下，全部核心路径（含故障注入、反代鉴权与双态空闲回收）均可零真 GPU 自动化验证。

---

## 3. 数据模型与存储布局

### 3.1 分期独立数据库迁移

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`，全部按 `owner_id` 隔离），紧接 `0016_drive_storage_governance.py` 拆分为两次独立 Alembic 迁移：

#### 阶段 1 迁移：`migrations/versions/0017_lora_datasets.py`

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
   - `state`：`"ready"` / `"pending_upload"` / `"soft_deleted"` / `"deleted"`（被活跃或可续训 `manifest.json` 引用的条目删除时置 `soft_deleted` 并保留 Drive 原图直至引用解除）
   - `data`（JSON）：包含 `filename`、`mime`、`width`、`height`、`size_bytes`、`drive_file_id`、`source_kind`、`source_account_id`、`source_asset_id`、`included`、`caption`、`caption_source`、`caption_updated_at`、`wd14_tags`、`vlm_caption`、`quality_warnings`。

3. **`train_caption_runs`（批量打标批次进度与确认游标）**
   - `id`：`str(64)`（`tcap_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`job_id`（索引，关联 `gpu_jobs.id`）
   - `state`：`"queued"` / `"running"` / `"completed"` / `"partial_interrupted"` / `"cancelled"` / `"failed"`
   - `data`（JSON）：包含 `execution_id`、`engine`、`overwrite_mode`、`target_items`（`[{item_id, expected_version}]`）、`acked_seq`、`completed_item_ids`、`conflict_items`、`failed_items`。

#### 阶段 2 迁移：`migrations/versions/0018_lora_training_runs.py`

4. **`train_runs`（LoRA 训练与产物归集记录，统一覆盖轻炼丹与原生 Fizgig 产物）**
   - `id`：`str(64)`（`trn_<uuid>`），`owner_id`（索引），`dataset_id`（索引，可为空——如纯 Repair Studio 修丹会话），`job_id`（索引，关联 `gpu_jobs.id`），`parent_run_id`（`str(64) | None`，续训或二次修丹来源）
   - `state`：`"queued"` / `"running"` / `"stopping"` / `"completed"` / `"stopped_early"` / `"interrupted_resumable"` / `"failed"` / `"cancelled"`
   - `data`（JSON）：
     ```json
     {
       "name": "artist_alpha_anima_v1",
       "run_mode": "headless",
       "fizgig_session_id": null,
       "arch": "anima",
       "recipe_id": "anima-style-lora",
       "backend": "fizgig",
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
         "network_type": "lora",
         "max_train_epochs": 16,
         "num_repeats": 2,
         "save_every_n_epochs": 4,
         "sample_every_n_epochs": 4,
         "sample_prompts": ["artist_alpha_watercolor, 1girl, portrait..."],
         "network_dim": 16,
         "network_alpha": 16,
         "learning_rate": 5e-5,
         "optimizer": "adamw8bit",
         "lr_scheduler": "cosine",
         "resolution": 1024,
         "precision_mode": "auto",
         "enable_dop": true,
         "block_swap": "auto",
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
         "current_epoch": 8,
         "total_epochs": 16,
         "current_step": 688,
         "total_steps": 1376,
         "loss_ema": 0.142,
         "lr": 4.2e-5,
         "it_per_sec": 0.85,
         "eta_seconds": 809,
         "vram_used_gb": 11.8
       },
       "loss_history": [{"step": 50, "loss": 0.28}, {"step": 100, "loss": 0.21}],
       "verified_states": [
         {"epoch": 4, "step": 344, "drive_folder_id": "<fid_e4>", "files_sha256": "...", "verified_at": "..."},
         {"epoch": 8, "step": 688, "drive_folder_id": "<fid_e8>", "files_sha256": "...", "verified_at": "..."}
       ],
       "latest_verified_state_epoch": 8,
       "latest_verified_state_folder_id": "<fid_e8>",
       "stop_reason": null,
       "cu_spent": 1.85
     }
     ```

5. **`train_checkpoints`（训练检查点、Repair Studio 精修成品与验证样图索引）**
   - `id`：`str(64)`（`tck_<uuid>`），`owner_id`（索引），`run_id`（索引），`step`（索引）
   - `state`：`"uploading"` / `"ready"` / `"promoted"` / `"cleaned"`
   - `data`（JSON）：含 `artifact_origin`（`"headless_train" | "native_train" | "repair_studio" | "native_export"`）、`epoch`、`filename`、`drive_file_id`、`size_bytes`、`sha256`、`samples`（`prompt_index`、`prompt`、`seed`、`drive_file_id`、`thumb_relpath`）、`heatmap_thumbs`（可选：热力图缩略图索引）、`promoted_model_id`、`promote_idempotency_key`、`cleaned_at`。

6. **`fizgig_sessions`（原生 Fizgig 交互工作台会话）**
   - `id`：`str(64)`（`fzs_<uuid>`），`owner_id`（索引），`run_id`（索引，关联归集产物用的 `train_runs.id`），`job_id`（索引），`instance_id`（索引），`lease_id`（索引）
   - `state`：`"starting"` / `"preparing"` / `"ready"` / `"training"` / `"draining"` / `"closed"` / `"failed"`
   - `data`（JSON）：
     ```json
     {
       "arch_list": ["anima"],
       "mounted_dataset_ids": ["tds_xxx"],
       "mounted_base_models": {"anima": {"dit": "ml_xxx", "text_encoder": "ml_yyy", "vae": "ml_zzz"}},
       "mounted_loras": [{"source_kind": "checkpoint", "id": "tck_xxx", "filename": "artist_alpha-e08.safetensors"}],
       "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
       "idle_retention_minutes": 15,
       "max_runtime_minutes": 240,
       "max_cu_budget": 20.0,
       "remote_port": 8081,
       "webui_auth_mode": "gateway_session",
       "training_active": false,
       "last_proxy_activity_at": "2026-12-10T02:30:00Z",
       "pending_sync_files": 0,
       "synced_checkpoint_count": 3,
       "drive_run_folder_id": "<google_drive_folder_id>",
       "close_reason": null
     }
     ```

7. **与既有 `gpu_jobs` 的协同**
   - 新增三个 `job_kind`：`dataset_caption`（`workflow_key = "tool/dataset-caption"`）、`lora_train`（`workflow_key = "tool/lora-train"`）与 `fizgig_native`（`workflow_key = "tool/fizgig-native"`）；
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
  training-runs/                       # 新增：轻炼丹与原生 Fizgig 运行产物（统一归集）
    <run_id>/
      manifest.json                    # 提交/挂载时冻结的输入清单（图片/哈希/caption/底模/Fizgig commit）
      checkpoints/<name>-000004.safetensors
      checkpoints/<name>-repaired-v1.safetensors   # Repair Studio 精修导出
      samples/epoch0004_p0.png
      heatmaps/epoch0004_map.png       # 可选：Fizgig Training Maps 诊断图
      state/
        epoch-000004/                  # 代际目录：先完整上传并核验，再切换 DB 活跃指针
        epoch-000008/                  # 切换成功后再异步清理更老代际
```

### 3.3 VPS 本地轻量存储与存储治理扩展

- `data_dir/dataset-thumbs/<owner_hash>/<dataset_id>/<item_id>.webp`（400px 去 EXIF 缩略图）
- `data_dir/train-sample-thumbs/<owner_hash>/<run_id>/e<epoch>_p<idx>.webp`（512px 去 EXIF 验证样图与热力图预览）
- `data_dir/train-import-tmp/`（ZIP 导入流式解压临时目录，单请求结束后 `finally` 立即物理删除，纳入 `temp_and_orphans` 兜底清理）
- 在 [local_storage.py](../../api/app/local_storage.py#L49-L58) 的 `_CLEANUP_ACTIONS` 新增 `train_sample_thumbs`，严格执行「先删盘、后写库」与 `Cache-Control: private, no-store`。

---

## 4. 一站式数据集工作台与 Colab 批量打标设计

### 4.1 三种入图通路、跨账号边界与安全护栏

1. **从「原生作品库」多选导入（含 Drive 跨账号边界）**：
   - 核对 [native_outputs.py](../../api/app/gpu/native_outputs.py) 可知，每条原生作品记录自带 `account_id`，可能与数据集绑定的模型库 `drive_account_id` 不同（Google Drive `files.copy` 不支持跨账号直拷贝）；
   - 引入导入预检接口（`POST /api/gpu/train/datasets/{id}/import/gallery/preview`），逐条校验归属与账号：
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
  - **目录结构严格兼容 Fizgig 与 Kohya 生态**：图片与同名 `.txt` **位于同一目录**，根目录提供可直接被 `fizgig.families.cache / train` 读取的标准 `dataset.toml`（`[general]` + `[[datasets]]`）：
    ```text
    <dataset_slug>/
      dataset.toml                     # [general] + [[datasets]] image_directory = "./dataset"
      dataset/
        0001.png
        0001.txt
        0002.webp
        0002.txt
    ```
  - **临时盘与并发保护**：鉴于 [batch_zip.py:195](../../api/app/batch_zip.py#L195) 的 `open_zip_spool()` 在超过内存阈值后会溢写至临时盘，导出接口强制施加：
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

1. **常驻单次加载 + Drive 直拉原图**：VLM 模式起本机 `127.0.0.1` `llama-server` 仅加载一次权重连续处理整批图；Colab 凭控制面下发的短期只读令牌直拉 Drive 原图至 `/content/ai-studio/caption-batch/<execution_id>/`（耗时超 45 分钟由控制面在轮询周期刷写更新后的短令牌），每张图处理完即删本地临时图。
2. **去偏提示词模板**：内置「画风去偏」「角色去偏」「完整客观」三套 VLM System Prompt，支持数据集级自定义保存。
3. **可重放待确认结果日志（防轮询落后丢结果）**：
   - 远端按 `execution_id` 维护 append-only 的 `pending_results.jsonl`，每条记录分配严格单调递增序号 `seq`（`{seq, item_id, caption, wd14_tags, vlm_caption, error}`）；
   - `status.json` 暴露 `max_seq` 与未确认窗口，控制面按 `after_seq = train_caption_runs.acked_seq` 分页拉取全部未确认条目；**只有控制面在轮询请求中显式回传最新 `acked_seq` 后，远端才可裁剪 `seq <= acked_seq` 的旧记录**。
4. **同事务落库 + 乐观锁编辑冲突保护**：
   - 控制面启动打标时在 `train_caption_runs.target_items` 快照每个待处理项的 `expected_version`；
   - 收到结果批次时在**同一数据库事务**内跳过 `seq <= acked_seq`，校验 `train_dataset_items.version == expected_version`：版本一致则更新 `caption` 并 `version += 1`；版本已变则**绝不静默覆盖**，写入 `conflict_items` 供用户在前端二选一解决；同事务推进 `acked_seq`；
   - **明确续跑语义**：「已确认落库的结果保留，未确认项可重跑」，精确筛选 `target_items - completed_item_ids - resolved_conflicts`。

---

## 5. 统一 Fizgig 引擎、双运行形态与三层配方体系

### 5.1 单引擎抽象（`FizgigBackend`）与两种入口解耦

在 `api/app/gpu/train_fizgig_backend.py` 实现统一抽象 `TrainerBackend` 的主实现 **`FizgigBackend`**（上游仓库 `shootthesound/Fizgig`，Apache-2.0，独立锁定 40 位 commit SHA 与 `uv` 依赖锁文件）：

| 运行形态 | 远端调用入口 | 适用场景 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **轻炼丹托管模式**<br>（`lora_train`） | 1. `python -m fizgig.families.cache --family <arch> ...`<br>2. `python -m fizgig.families.train --family <arch> ...` | 常规角色/画风/概念批量炼丹、夜间挂机、最低 CU 成本（跑完即毁） | 服务端按能力矩阵渲染标准 `dataset.toml` 与参数数组（`shell=False`）；支持 `--dit` / `--text_encoder` / `--vae` 直指单文件模型库；通过 `.pause_requested` 早停与 `--resume <state_dir>` 续训 |
| **原生 Fizgig 模式**<br>（`fizgig_native`） | `python fizgig.py --web --host 127.0.0.1 --port 8081` | **Heatmaps 诊断防串脸**、**Repair Studio 分块修丹/Donor 融合**、**LoRA Isolation / Slider / LoKR / 全微调**、新模型尝鲜 | 启动前自动预热选中底模/数据集/待修 LoRA 并合成 `prefs.json`；通过 `native_ssh`（远端 `8081`）+ `fizgig_proxy` 鉴权反代打开原生 WebUI；同机 Output Sync Sidecar 实时回传产物回 Drive |

> **关键解耦原则**：轻炼丹面板**绝不调用** `src/fizgig/web/server.py` 的内部私有 HTTP 接口，仅调用官方 Headless CLI 与文件系统协议（`dataset.toml`、`.pause_requested`、`--resume`、输出目录），确保 Fizgig 上游前端高频迭代不会破坏 Studio 轻面板稳定性。

### 5.2 阶段 2 编码前强制双形态 PoC 门禁

在正式编写阶段 2 代码前，必须在真实 Colab（T4 与 L4）上用锁定 commit 的 `shootthesound/Fizgig` 跑通一次双形态短跑 PoC，实测并冻结以下 6 项定案：
1. **锁版本与冷启动耗时**：确定 `shootthesound/Fizgig` 40 位 commit SHA 与 `uv` 依赖锁文件，实测 Colab 全新实例装环境耗时（验证是否需要裁剪桌面端 `pywebview`/GTK 等无用依赖）；
2. **Headless CLI Anima 闭环**：实测 `python -m fizgig.families.cache --family anima` + `train --family anima` 的有限 Loss 收敛、定时采样图生成、`.safetensors` 落盘，以及在原生 ComfyUI `anima-base-t2i` 工作流中肉眼确认 LoRA 生效；
3. **早停与续训实测**：实测写入 `.pause_requested` 后从触发到当前 epoch 结束写盘退出所需耗时（据此定案轻炼丹配方每 epoch 的步数上限，确保不超优雅上传窗口），并实测 `--resume <state_dir>` 续训的 epoch/step 续接与剩余进度准确性；
4. **原生 WebUI 反代闭环**：实测 `fizgig.py --web --host 127.0.0.1 --port 8081` 通过 `native_ssh` 端口转发与独立 Host/端口反代打开，验证 `Host` 头与 `FIZGIG_PASSWORD` 鉴权机制，确认页面静态资源、实时日志流、Heatmaps 与 **Repair Studio** 预览/保存全功能正常；
5. **`prefs.json` 单文件模型库免下载注入**：验证预写入 `prefs.json` 指向本地 SSD 预热的 ComfyUI 单文件 `.safetensors` 后，原生 Fizgig WebUI 启动即识别模型就绪，无需重复从 HF 下载；
6. **T4 / L4 显存定案**：实测 Anima 在 T4（16GB）与 L4（24GB）上 `auto` / 显式精度档位下的显存峰值与采样显存峰值。

### 5.3 目标架构训练底模目录、显存护栏与能力矩阵

对照 [native_presets.py](../../api/app/gpu/native_presets.py#L53-L160) 维护训练底模白名单 `TRAIN_BASE_MODEL_CATALOG`（严格区分训练用底模与蒸馏推理底模，全系复用单文件 `.safetensors`）：

| 架构 (`family`) | 阶段 | 训练用 DiT 底模（推荐） | 配套 TE / VAE | 最低 / 推荐 GPU | 服务端强制能力约束（`capabilities`） |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Anima** (`anima`) | P2 | `anima-base-v1.0.safetensors`（直接复用现有预设） | `qwen_3_06b_base.safetensors` + 配套 VAE | 最低 **T4** / 推荐 **T4 或 L4** | 1. T4 禁用原生 `bf16`，由 PoC 定案 `auto`/`fp16` 稳态精度；<br>2. 默认先执行 `families.cache` 预缓存 Latent/TE 卸载大组件，若启用在线动态 caption 增强则由能力矩阵自动联动关闭静态 TE 缓存 |
| **Krea-2** (`krea2`) | P3 | **Krea-2 RAW**（12B 非蒸馏原版；**轻模式禁止拿 `krea2_turbo_fp8` 直接裸训**，若需 Turbo 加速预览/训练须配套 `--speed_lora` / `--training_adapter`） | `qwen3vl_4b` + `qwen_image_vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. 强制先运行 `families.cache` 预缓存 Latent + 4B Qwen3-VL TE 后卸载；<br>2. L4（24GB）默认启用 `precision_mode="auto"`（INT8/NF4 + 自动 block-swap），禁止裸 `bf16` 全载 OOM；<br>3. 预览采样优先挂载 `--speed_lora` 降低采样显存与耗时 |
| **MOSS-Image** (`moss`) | P3 | **MOSS-Image Base**（5B 非蒸馏版；可选挂 SFT 权重仅用于预览，按 Fizgig 推荐管线配置） | `qwen3.5_9b` + `flux2-vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. 强制预缓存 9B Qwen3.5 TE 后释放显存；<br>2. 启用 Fizgig 针对 MOSS-Image 的推荐时间步调度，收紧默认 epoch 上限防早熟过拟合 |
| **MiniMax H3** *(预留)* | 后续 | `minimax_h3` 非蒸馏/适配训练版 | 配套 TE / VAE | 推荐 **A100**（L4 需激进量化） | 原生 Fizgig 模式可直接尝鲜，待实测后纳入轻炼丹白名单配方 |

### 5.4 六套轻炼丹预置场景配方（以 PoC 实测微调定案）

> **早停粒度适配规则**：由于 Fizgig 的 `.pause_requested` 在 **epoch 边界** 触发安全存盘，轻炼丹配方默认将 `num_repeats` 设为较小值（通常 `1–2`）并用 `max_train_epochs` 控制总步数，使单 epoch 耗时稳定落在 **1–3 分钟以内**，确保触发早停或温和熔断时可在 `360s` 优雅上传窗口内完成完整存盘与上传。

| 配方 ID | `family` | 默认网络 | 默认 `dim/alpha` | 默认 LR | 优化器 | 默认 `epochs`（参考步数） | 保存/采样频率 | 特色增强默认策略 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| `anima-character` | `anima` | `lora` | `16 / 16` | `5e-5` | `adamw8bit` | `16`（~1000–1400 步） | 每 `4` epoch | `enable_dop=true`（角色防底模遗忘），`precision=auto` |
| `anima-style` | `anima` | `lora` | `32 / 16` | `8e-5` | `adamw8bit` | `20`（~1400–1800 步） | 每 `5` epoch | 画风向较高 rank，可折叠切换 `lokr` |
| `krea2-character` | `krea2` | `lora` | `16 / 16` | `1e-4` | `adamw8bit` | `16`（~1000–1400 步） | 每 `4` epoch | 强制预缓存，`precision=auto` + `block_swap=auto`，`enable_dop=true` |
| `krea2-style` | `krea2` | `lora` | `32 / 16` | `1e-4` | `adamw8bit` | `20`（~1400–1600 步） | 每 `4` epoch | 同上，较高 rank 捕捉构图与光影风格 |
| `moss-character` | `moss` | `lora` | `16 / 16` | `8e-5` | `adamw8bit` | `12`（~700–1000 步） | 每 `3` epoch | 强制预缓存 9B TE，启用 MOSS 专用调度 + 高频留点 |
| `moss-style` | `moss` | `lora` | `24 / 16` | `1e-4` | `adamw8bit` | `14`（~900–1200 步） | 每 `3` epoch | 同上 |

### 5.5 轻炼丹三层参数表单与能力驱动校验

- **第 1 层（场景配方卡片）**：选定 6 套配方之一，自动拉取对应 `arch × gpu` 能力矩阵（页面同时提供「想用热力图 / Repair Studio / LoRA Isolation / Slider？→ 切换到原生 Fizgig 工作台」快捷引导）。
- **第 2 层（核心必填/常显区，7 项）**：数据集、训练底模、产物名称与触发词、总 epoch（含预估总步数与单 epoch 预计耗时提示）与保存/采样间隔、验证采样提示词（1–4 条固定 Seed）、目标 GPU（按显存门槛过滤 + 动态费率 CU 预估）、单次任务护栏（单次 CU 软预算 + 单次最大运行时长）。
- **第 3 层（高级参数折叠区）**：`network_type`（`lora` / `lokr`）、`network_dim` / `network_alpha`、优化器与调度器、`resolution` / `batch_size` / `num_repeats`、`enable_dop`（DOP 防遗忘）、`precision_mode`（`auto` / `int8` / `nf4` / `fp16` / `bf16`）、`block_swap`、`save_state`。前后端共享同一份能力契约，提交时服务端二次强校验拒绝非法组合。

---

## 6. 双形态远端协议、原生 Fizgig 反代、止损契约与同步闭环

### 6.1 形态 A：轻炼丹托管作业状态机（`lora_train`）

```mermaid
stateDiagram-v2
    [*] --> allocate_gpu: 提交轻炼丹任务 (POOL_TRAINING)
    allocate_gpu --> prepare_env: 分配独立 VM 成功
    prepare_env --> fetch_models: uv 锁定依赖安装 Fizgig (首版无 Drive venv 缓存)
    fetch_models --> fetch_dataset: range6 拉取单文件 DiT/TE/VAE 到本地 SSD
    fetch_dataset --> cache_features: 按不可变 manifest.json 拉图并生成 dataset.toml
    cache_features --> train_loop: 执行 fizgig.families.cache 预缓存 Latent/TE
    train_loop --> graceful_stopping: 用户早停 / 温和熔断 / 单次预算 / 距硬时限缓冲 -> 写 .pause_requested
    train_loop --> finalize_cleanup: 达到目标 epoch
    graceful_stopping --> finalize_cleanup: epoch 边界存盘上传完成 或 优雅上传窗口到期强制截断
    train_loop --> force_teardown: 余额底线强制熔断 / 到达绝对硬时限 / 用户强停
    graceful_stopping --> force_teardown: 优雅窗口期间触发余额底线或到达绝对硬时限
    finalize_cleanup --> [*]: 核验产物 -> 释放 VM -> 发 Telegram 通知
    force_teardown --> [*]: 立即强制释放 VM 止损 (保留上一已核验检查点)
```

### 6.2 形态 B：原生 Fizgig 交互工作台协议（`fizgig_native`）

复刻现有原生 ComfyUI 的成熟隧道、反代与治理模型，同时补齐 Colab 无持久盘的自动化预置与产物同步：

#### 1. 启动前免配置预置（Zero-Friction Bootstrap）
1. **环境安装**：在 `/content/ai-studio/fizgig/venv` 中使用 `uv` 按锁定依赖安装指定 40 位 commit 的 `shootthesound/Fizgig`（跳过无用的桌面 `pywebview` 依赖，保留完整 WebUI 与训练/修丹引擎）。
2. **底模与数据集预热**：
   - 底模走统一模型库 `drive_first` / `external_first` + `range6` 并发拉取至 `/content/ai-studio/fizgig/models/` 并校验 SHA-256；
   - 选定数据集按快照拉取原图并落地同目录 `.txt` 与标准 `dataset.toml` 至 `/content/ai-studio/fizgig/datasets/<slug>/`；
   - 若用户是从已有检查点或模型库 LoRA 点「送入 Repair Studio 修丹」，自动将该 `.safetensors` 预拉至 `/content/ai-studio/fizgig/output_loras/imported/`。
3. **自动合成 `prefs.json`**：启动 `fizgig.py` 前，由 `train_worker.py` 写入锁定结构的 `prefs.json`（配置 `web_port = 8081`、各已选架构的 `dit`/`text_encoder`/`vae` 本地单文件路径、默认数据集/输出目录路径、以及按当前 GPU 自动匹配的基础加速项），用户打开 WebUI 即可直接开训或进 Repair Studio，无需在 Preferences 手工配路径或重下底模。

#### 2. 隧道转发与独立 Host/端口鉴权反代（复用 `native_ssh` + `native_proxy`）
1. **回环绑定**：远端仅以 `python fizgig.py --web --host 127.0.0.1 --port 8081` 启动（结合控制面生成的一次性随机 `FIZGIG_PASSWORD`），绝不监听公网接口。
2. **通用化 Native SSH 端口转发**：扩展 [native_ssh.py](../../api/app/gpu/native_ssh.py#L319)，将硬编码远端端口 `8188` 抽象为 `remote_port: int = 8188`，使原生 Fizgig 会话可直接复用同一套主机公钥锁定（`known_hosts`）、WebSocket-over-SSH 桥接与断线重连池转发远端 `127.0.0.1:8081`。
3. **独立 Host / 端口反代（`fizgig_proxy.py`）**：
   - 鉴于 Fizgig WebUI 为根路径 `/` 设计，优先采用与原生 ComfyUI 一致的 **独立子域名（`LORA_FIZGIG_PUBLIC_URL`，如 `https://fizgig.studio.example.com`）或本地独立端口映射**，延续 [native_proxy.py](../../api/app/native_proxy.py#L1-L5) 的 **零前端重写（no frontend rewriting）** 策略，完整支持流式响应、大文件上传与 WebSocket/SSE；
   - **严格鉴权**：反代入口复用 Studio 会话鉴权与一次性交接令牌（handoff JTI），强校验 `current_user.id == session.owner_id`，转发至本地 SSH 监听端口时由网关规范 `Host: 127.0.0.1:8081` 并自动注入/透传一次性 `FIZGIG_PASSWORD` 凭据（用户无需手动抄密码），同时屏蔽私有头与敏感响应头。
   - **活跃心跳打点**：反代每次放行有效用户请求时，异步节流刷新 `fizgig_sessions.data.last_proxy_activity_at`（如每 30 秒最多写库一次），作为空闲回收判活依据之一。

#### 3. 同机 Output Sync Sidecar（零 Refresh Token 实时回传 Drive）
- 无论是 Headless 还是原生 Fizgig 模式，均在同机伴随运行受控的 **Output Sync Sidecar**（内嵌于 `train_worker.py` 主循环）：
  1. 定时扫描 `/content/ai-studio/fizgig/output_loras/` 下的 `.safetensors`、样图 `.png`、热力图与 `-state/` 代际目录；
  2. **防读半截保护**：仅当文件尺寸与 `mtime` 连续两个探测周期稳定（且非 `.tmp`/`.partial`），计算 SHA-256 并在 `status.json` 声明 `upload_requests`；
  3. **控制面代签可续传上传会话**：严格遵循 [model_transfer_worker.py:1-6](../../api/app/gpu/model_transfer_worker.py#L1-L6) 安全模式，**绝不向 Colab VM 下发 Refresh Token**；控制面刷新 OAuth 后签发目标 Drive 目录的 **Resumable Upload Session URL** 写回 `upload_grants.json`；Sidecar 仅允许向白名单 Google 域名分块直传，遇 401/404/410 自动申请重建 Session URL；
  4. 控制面核验回传文件的 Drive 大小与 SHA-256 后实时写入 `train_checkpoints`，**用户在原生 Fizgig 里刚训出第 4 个 epoch 或刚在 Repair Studio 点完保存，几秒后 Studio 轻面板就能直接看到并一键入库**。

### 6.3 止损契约、双态空闲回收与优先级仲裁（阶段 2 必落地）

精确衔接 [cu_guard.py](../../api/app/gpu/cu_guard.py#L263-L310) 与 [scheduler.py](../../api/app/gpu/scheduler.py)：

1. **四级硬优先级（高位永远抢占低位）**：
   - **P0（最高，立即强停）**：**余额底线强制熔断**、**到达绝对硬时限 `hard_deadline_epoch`**、**用户显式点击「立即强停」** → 无论处于训练、交互还是优雅存盘上传阶段，立刻终止远端进程并强制释放 VM 止损，保留上一个已核验的 `ready` 检查点。
   - **P1（优雅存盘与收尾窗口）**：**用户点击「保存并早停 / 安全关闭会话」**、**今日 CU 上限温和熔断**（在 `cu_guard.py` 中对 `POOL_TRAINING` 专设分支：立即置 `stop_control.requested_mode="save_and_stop"`，绝不傻等自然跑完）、**触及单次 CU 软预算**、**到达 `soft_deadline_epoch = hard_deadline_epoch - LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES`**：
     - 若正在运行训练/缓存子进程（`training_active == true`）：Worker 向当前输出目录写入 `.pause_requested` 触发 epoch 边界安全存盘 + 完整同步至 Drive；
     - 若为原生 Fizgig 空闲交互态（`training_active == false`）：先向前端/会话广播 `draining` 提示并把在途新文件同步完 Drive，随即收尾退出。
   - **P2（优雅上传窗口封顶）**：进入 `stopping` / `draining` 后，计算 `grace_deadline_epoch = min(now + LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS, hard_deadline_epoch)`（默认 `360` 秒 / 6 分钟）。若窗口内完成存盘并全部核验上传，正常释放 VM；**若窗口到期仍未结束（例如单 epoch 过长或 Drive 故障卡死），调度器直接强制释放 VM 止损**，未核验完成文件标 `upload_aborted`，确保上一个已核验 `ready` 检查点完好无损。
   - **P3（原生 Fizgig 双信号空闲自动回收）**：仅适用于 `fizgig_native`——当且仅当 **远端无活跃训练/缓存子进程（`training_active == false`）** 且 **距离 `last_proxy_activity_at` 已超过 `idle_retention_minutes`（默认 `15` 分钟，可选 `5..60` 分钟）** 时，自动触发一次最终产物同步并优雅销毁 VM（叠加远端 20 分钟控制面失联自保 `unassign()`），杜绝交互会话忘记关闭导致空烧 CU。
2. **持久化停止指令与控制面重启幂等**：
   - 停止意图持久化于 `train_runs.data.stop_control`（含 `requested_mode`、`requested_reason`、`requested_at`、`grace_deadline_epoch`、`ack_at`）；
   - 调度器每次轮询检查到 `requested_mode != None` 且 `ack_at == None` 时，幂等重投远端 `control.json`（含唯一 `command_id`），直到 Worker 回传 `ack_command_id`；VPS 重启后无缝续投并严格执行各截止时间回收。

### 6.4 续训输入冻结、状态代际提交与产物闭环

1. **不可变输入冻结（`manifest.json`）**：
   - `lora_train` 创建时冻结所有 `included=true` 且 `state="ready"` 条目的 `item_id`、`drive_file_id`、`sha256`、`filename`、最终生效 `caption`、底模清单、Fizgig commit 与完整配置至 `training-runs/<run_id>/manifest.json`；
   - 被活跃或可续训 run 引用的原图条目删除时仅置 `soft_deleted` 并保留 Drive 文件，直至引用全部解除。
2. **代际目录原子提交（绝不覆写 `latest`）**：
   - Fizgig 产出的 `<name>-NNNNNN-state/` 目录按代际上传至 Drive `state/epoch-<NNNNNN>/`（附带 `state_manifest.json` 列出所有文件及 SHA-256）；
   - 控制面逐一核验大小与校验和无误后，才原子追加 `verified_states` 并切换 `latest_verified_state_epoch`；切换成功后再异步清理更老代际（保留最新 1 代，切换期最多 2 代并存）。
3. **显式续训（不走自动无人 L3 换机）**：
   - 中断后标记 `interrupted_resumable` 并推 Telegram **P1**，由用户显式点击「从第 N 个 epoch 续训」派生新的 `train_run`（`parent_run_id = 原 run_id`、新 `instance_id`、独立 CU 账本分段），远端拉回 `state/epoch-<N>/` 并以 `--resume` 接续训练（可顺便调大 `max_train_epochs` 延训）。
4. **网格挑丹、两段式可恢复入库、送入修丹与独立清理边界**：
   - **网格挑丹**：详情页展示 `Checkpoint × 验证提示词` 二维矩阵（含 Repair Studio 导出版本与可选热力图预览）及 Loss 曲线；
   - **两段式可恢复入库（`POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote`，强制 `Idempotency-Key`）**：
     - 步骤 A（仅复制，绝不 move）：Drive 内复制至 `models/by-sha256/<prefix>/<sha256>`，校验 `.safetensors` 魔数头、大小与校验和；
     - 步骤 B（幂等提交 DB）：事务写入 `gpu_model_library`（`category="loras"`、`state="ready"`、`architecture=run.arch`、`trigger_words=[run.trigger_word]`、`source_kind="studio_training"`、`training_run_id=run_id`）并置 `train_checkpoints.state="promoted"`；步骤 A 成功而 B 失败时，相同 `Idempotency-Key` 重试直接复用已核验对象完成提交；
   - **一键送入 Repair Studio 修丹**：在任意已就绪检查点或已入库 LoRA 卡片点击「在原生 Fizgig 中精修」，自动以该 LoRA + 对应底模为初始挂载拉起 `fizgig_native` 会话，修完另存的新 `.safetensors` 自动回传至新/关联 `train_run` 供再次挑丹入库；
   - **独立且默认不勾选的显式清理（`POST /api/gpu/train/runs/{run_id}/cleanup-artifacts`）**：
     - 活跃训练/活跃原生会话，或存在被子 `train_run` 引用的续训状态时直接返回 `409 Conflict`；
     - 仅清理未 `promoted` 的中间检查点与未被引用的代际 `state/`，永久保留样图记录与已入库模型库文件。

---

## 7. 后端模块划分、HTTP API 契约与权限口径

### 7.1 后端模块规划

| 模块路径 | 阶段 | 职责说明 |
| :--- | :---: | :--- |
| `migrations/versions/0017_lora_datasets.py` | P1 | 新增 `train_datasets`、`train_dataset_items`、`train_caption_runs` |
| `migrations/versions/0018_lora_training_runs.py` | P2 | 新增 `train_runs`、`train_checkpoints`、`fizgig_sessions` |
| `api/app/gpu/train_repository.py` | P1/P2 | 炼丹与原生 Fizgig 会话 ORM 模型、乐观锁更新与事务仓储方法 |
| `api/app/gpu/dataset_service.py` | P1 | 数据集 CRUD、作品库同/跨号预检与导入、多图/ZIP 护栏导入、缩略图、词频/批量标签工具、同目录标准 ZIP + `dataset.toml` 受控导出 |
| `api/app/gpu/caption_batch_worker.py` | P1 | 远端 Colab 批量打标脚本（CPU WD14 / T4 `llama-server`、Drive 直拉原图、可重放 `pending_results.jsonl` + `acked_seq`） |
| `api/app/gpu/train_recipes.py` | P2/P3 | 训练底模白名单、6 套默认轻炼丹配方、单 epoch 时长与动态费率 CU 预估 |
| `api/app/gpu/train_fizgig_backend.py` | P2/P3 | `TrainerBackend` 抽象与 `FizgigBackend`（锁定 SHA、`dataset.toml`/`prefs.json` 合成、Headless CLI 参数数组渲染、能力矩阵与二次强校验） |
| `api/app/gpu/fizgig_session_service.py` | P2 | 原生 Fizgig 会话预检、开机挂载清单冻结、活跃心跳更新、安全关闭与送入 Repair Studio 快捷编排 |
| `api/app/fizgig_proxy.py` | P2 | 原生 Fizgig 独立 Host/端口鉴权反代网关（复用 `native_proxy.py` 头部净化、WebSocket/流式转发与一次性 handoff JTI，自动注入 `FIZGIG_PASSWORD` 并刷新代理活跃时间） |
| `api/app/gpu/train_worker.py` | P2/P3 | 远端 Colab 统一引导脚本（`uv` 锁定安装 Fizgig、SSD 预检、单文件模型预热、Headless CLI 跑训 / Native WebUI `127.0.0.1:8081` 守护、`.pause_requested` 早停、Output Sync Sidecar 分块续传与代际 `state/epoch-<N>/` 上传） |
| `api/app/train_routes.py` | P1/P2 | FastAPI 路由注册与权限/幂等校验 |

#### 既有模块最小侵入集成点
- [api/app/gpu/instances.py](../../api/app/gpu/instances.py#L28-L74)：新增 `POOL_TRAINING = "training"`，更新 `job_pool` / `instance_pool_of` 识别 `lora_train` 与 `fizgig_native`；
- [api/app/gpu/native_ssh.py](../../api/app/gpu/native_ssh.py#L319)：将 `forward_local_port("127.0.0.1", 0, "127.0.0.1", 8188)` 参数化为支持指定 `remote_port`（`8188` 供 ComfyUI，`8081` 供原生 Fizgig），复用现有主机公钥锁定与连接池；
- [api/app/gpu/cu_guard.py](../../api/app/gpu/cu_guard.py#L263-L310)：针对 `POOL_TRAINING` 区分 `soft` 温和熔断（立即下发 `save_and_stop` 与上传窗口）与 `hard` 余额底线强制熔断（抢占一切立即强停释放）；
- [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py) & [api/app/gpu/scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)：新增 `dataset_caption` 确认游标同步、`lora_train` 与 `fizgig_native` 停止指令重投、上传会话签发、双信号空闲超时回收、`soft_deadline` / `grace_deadline` / `hard_deadline` 仲裁与 L0 保活；
- [api/app/gpu/runtime_worker.py](../../api/app/gpu/runtime_worker.py)：注册受控模块 `caption_batch_worker.py` 与 `train_worker.py`；
- [api/app/gpu/model_library.py](../../api/app/gpu/model_library.py)：新增 `copy_and_register_from_drive_file(...)`（仅复制不 move，核验后幂等落库 `ready`）；
- [api/app/local_storage.py](../../api/app/local_storage.py#L49-L58)、[api/app/telegram_notify.py](../../api/app/telegram_notify.py) & [api/app/main.py](../../api/app/main.py)：存储治理、P1 通知与路由/反代挂载。

### 7.2 核心 HTTP API 契约

全部端点要求 `current_user` 登录鉴权与 `owner_id` 严格归属校验；涉及算力派发、会话开关、入库与清理的写接口强制要求 `Idempotency-Key`：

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
| **轻炼丹托管** | `GET /api/gpu/train/recipes` | 返回 6 套配方、训练底模目录与按 `arch × gpu` 生成的 `capabilities` 矩阵 |
| | `POST /api/gpu/train/runs/preview` | 二次校验参数与互斥约束、单 epoch 预计耗时、SSD 预估与动态费率 CU 区间 |
| | `POST /api/gpu/train/runs` | 幂等冻结 `manifest.json` 并提交 Headless `lora_train` 作业 |
| | `GET /api/gpu/train/runs` & `GET /api/gpu/train/runs/{run_id}` | 列表与详情（8 阶段状态、止损状态、Loss 曲线、检查点/样图/热力图） |
| | `POST /api/gpu/train/runs/{run_id}/stop` | 幂等持久化停止指令（`save_and_stop` 写 `.pause_requested` 或 `force_abort`） |
| | `POST /api/gpu/train/runs/{run_id}/resume` | 幂等从 `latest_verified_state` 派生新 `train_run` 续训 |
| **原生 Fizgig 工作台** | `POST /api/gpu/train/fizgig/sessions/preview` | 预检挂载数据集、单文件底模、待修 LoRA 的 SSD 占用与动态 CU 费率 |
| | `POST /api/gpu/train/fizgig/sessions` | 幂等启动 `fizgig_native` 交互会话（同步创建归集用 `train_run`） |
| | `GET /api/gpu/train/fizgig/sessions/active` & `GET /api/gpu/train/fizgig/sessions/{id}` | 查询会话状态、隧道就绪态、训练中/空闲倒计时与 Sidecar 已同步产物数 |
| | `POST /api/gpu/train/fizgig/sessions/{id}/handoff` | 签发一次性短时交接令牌，返回可直接打开原生 Fizgig WebUI 的鉴权入口 URL |
| | `PATCH /api/gpu/train/fizgig/sessions/{id}/retention` | 动态调整空闲回收保留时长（`5..60` 分钟） |
| | `POST /api/gpu/train/fizgig/sessions/{id}/close` | 优雅关闭（若在训先写 `.pause_requested` 同步完再毁机；支持 `force=true` 强停） |
| **产物入库与清理** | `GET /api/gpu/train/runs/{run_id}/samples/{ckpt_id}/{prompt_idx}/thumb` | 获取验证样图或热力图缩略图 |
| | `POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote` | 幂等入库（仅复制核验后提交模型库 `ready`，不隐式清理） |
| | `POST /api/gpu/train/runs/{run_id}/cleanup-artifacts` | 显式独立清理未入库中间检查点与未被引用的代际 `state` |

---

## 8. 前端信息架构与交互流设计

1. **导航与路由**：在 [route-state.ts](../../web/src/lib/route-state.ts#L1-L24) 与 [App.tsx](../../web/src/App.tsx#L73-L82) 的「资产」内扩展为 **`工作流 / 模型库 / 炼丹`** 三子页签，炼丹内部提供三视角路由：
   - `#/assets/train/datasets`：**数据集工作台**（上传 / 作品库导入 / ZIP 导入导出 / Colab 批量打标 / 词频精修 / 编辑冲突解决）；
   - `#/assets/train/runs`：**轻炼丹任务与产物库**（三层能力驱动表单 / 8 阶段进度 / Loss 曲线 / 网格挑丹 / 一键入库 / 一键送入 Repair Studio）；
   - `#/assets/train/fizgig`：**原生 Fizgig 工作台**（对标 [NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)——顶部控制台负责选数据集、选架构底模、勾选要带入 Repair Studio 的已有 LoRA、选 GPU 与空闲回收时长、展示实时 CU 消耗与 Sidecar 同步状态、以及「新标签打开原生 Fizgig / 安全关闭会话」按钮）。
2. **双形态自然衔接**：
   - 轻炼丹表单提供高级玩法入口提示，允许把当前选中的数据集与底模一键带到「原生 Fizgig 工作台」开机；
   - 原生 Fizgig 会话产出的任何检查点与 Repair Studio 另存成品，均实时出现在「轻炼丹任务与产物库」的对应 `train_run` 详情页中，支持统一挑丹与一键入统一模型库。
3. **跨页联动**：[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) 多选加入数据集；[JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 筛选增加 `打标 / 轻炼丹 / 原生 Fizgig`；顶栏 `GpuStatusPopover` 展示 `training` 池状态与原生 Fizgig 空闲倒计时；挑丹入库后快捷跳转 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx) 试用。

---

## 9. 安全边界与新增环境变量

### 9.1 安全清单
- **Drive 最小权限与零长效凭据外泄**：仅需既有 `drive.file` 权限；Colab VM（无论轻模式还是原生 Fizgig 模式）永不接触 Refresh Token，上传仅限白名单 Google 域名与控制面代签的 Resumable Session URL；
- **原生 Fizgig 隔离与鉴权**：`fizgig.py --web` 仅绑定回环 `127.0.0.1:8081`，必须经主机公钥锁定的 SSH 隧道与 Studio 鉴权反代访问，严格绑定 `owner_id`，并支持 `LORA_FIZGIG_NATIVE_ENABLED` 独立关闭；
- **ZIP 与跨号流式防护**：严格防 Zip Bomb、路径穿越与符号链接；跨账号作品导入仅走受控流式转发（零落盘、限单次数量与并发）；
- **轻模式零 Shell 注入**：`train_worker.py` 与 `caption_batch_worker.py` 全部使用参数数组（`shell=False`），文本内容仅写入 TOML/JSON 数据文件；
- **权重与校验**：仅放行通过 `.safetensors` 魔数头与 SHA-256 校验的产物入库模型库。

### 9.2 新增环境变量（`.env.example` & `api/app/config.py`）

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LORA_TRAINING_ENABLED` | `1` | 炼丹总开关（`0` 隐藏入口并拒绝炼丹 API） |
| `LORA_FIZGIG_NATIVE_ENABLED` | `1` | 原生 Fizgig 交互工作台独立开关（`0` 仅保留轻炼丹 Headless 模式，关闭 8081 反代） |
| `LORA_FIZGIG_COMMIT` | `<pinned-40-sha>` | 经 PoC 验收锁定的 `shootthesound/Fizgig` 40 位 commit SHA |
| `LORA_FIZGIG_PUBLIC_URL` | `""` | 原生 Fizgig 独立反代域名（如 `https://fizgig.example.com`；留空时仅允许本地/独立端口模式） |
| `LORA_FIZGIG_IDLE_RETENTION_MINUTES` | `15` | 原生 Fizgig 无训练且无代理访问时的默认空闲自动回收分钟数（`5..60`） |
| `LORA_TRAIN_MAX_RUNTIME_MINUTES` | `360` | 单次炼丹/原生会话默认绝对硬时限上限（分钟，`30..720`） |
| `LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES` | `10` | 距绝对硬时限提前触发 `.pause_requested` 的缓冲分钟数 |
| `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS` | `360` | 进入优雅停止后的存盘上传截止窗口上限（秒），超时强收 VM |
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

### 阶段 1：一站式数据集工作台 + Colab 批量打标（迁移 `0017_lora_datasets.py`）
- **交付范围**：
  - `0017_lora_datasets.py`、`dataset_service.py`、`caption_batch_worker.py`、数据集与批量打标路由及前端工作台；
  - 作品库导入（含同/跨号预检）、多图/ZIP 安全导入、标准同目录 ZIP + `dataset.toml` 导出（含并发与临时盘清理）；
  - Colab CPU WD14 与 T4 常驻 `llama-server` 批量打标、原生借用二选一、可重放待确认日志与条目乐观锁冲突保护。
- **验收门禁**：
  - **离线自动化测试覆盖**：ZIP 攻击边界（Zip Bomb / 路径穿越 / 去重 / 配对）、跨 Drive 账号作品导入与拒绝分支、导出临时盘上限与客户端断开清理、批量打标轮询落后多批次/重复回报/控制面重启恢复/并发人工编辑冲突保护、原生借用互斥围栏冲突；
  - **真实 Colab 冒烟**：CPU WD14 扫 30 张图、T4 Qwen3-VL 扫 20 张图增量落库并自动释放实例；用真实 Fizgig CLI 读取导出的 ZIP 包验证 `dataset.toml` 与同目录 `.txt` 可直接解析。

### 阶段 2 前置门禁：Fizgig 双形态 Colab 实测 PoC（编码前必过）
- 使用锁定 commit 的 `shootthesound/Fizgig` 在真实 Colab T4 与 L4 上完成第 5.2 节全部 6 项验收：
  1. `uv` 冷启动装环境耗时与精简依赖锁文件定案；
  2. Headless CLI 跑通 Anima 短训、有限 Loss、采样出图、`.pause_requested` 早停耗时、`--resume` 续训，并在原生 ComfyUI 确认 LoRA 生效；
  3. `--web --host 127.0.0.1 --port 8081` 经 `native_ssh` + 独立 Host/端口反代跑通原生 WebUI、`prefs.json` 注入单文件模型库、Heatmaps 与 Repair Studio 导出。

### 阶段 2：轻炼丹闭环（Anima）+ 原生 Fizgig 工作台（迁移 `0018_lora_training_runs.py`）
- **交付范围**：
  - `0018_lora_training_runs.py`、`POOL_TRAINING` 池隔离、`FizgigBackend`、`train_worker.py`（Headless CLI + Native WebUI 双模式与 Output Sync Sidecar）、`native_ssh.py` 端口参数化、`fizgig_proxy.py`、`fizgig_session_service.py`、`cu_guard.py` 训练池温和/强制熔断联动；
  - Anima 角色/画风轻炼丹配方、原生 Fizgig 控制台（挂载数据集/底模/待修 LoRA、独立反代打开、双信号空闲回收）、在线 Loss/样图、两段式仅复制挑丹入库与独立清理接口。
- **验收门禁**：
  - **离线自动化测试覆盖**：
    - 四池硬隔离（确认 `training` 不可被 `reverse` 借用，且单用户原生 Fizgig 会话互斥）；
    - **原生 Fizgig 代理与安全边界**：未登录/跨 `owner_id` 拒绝访问、一次性 handoff JTI 防重放、`LORA_FIZGIG_NATIVE_ENABLED=0` 拒绝启动与代理、双信号空闲回收（`training_active=true` 时不误杀，空闲超阈值自动同步释放）；
    - **止损故障注入**：Drive 持续上传失败触发优雅窗口超时强制回收、VPS 重启后停止指令幂等重投、保存上传期间触发余额底线强制熔断立即抢占回收；
    - **凭据过期模拟**：首次保存前 OAuth 过期、Sidecar 分块上传期间 401/410 触发控制面重建 Resumable Upload Session；
    - **入库与清理边界**：Drive 复制成功后 DB 写入失败幂等重试、重复入库幂等、活跃训练/活跃原生会话/被续训引用状态下清理返回 `409`。
  - **真实 Colab 端到端**：
    - 路径 A（轻炼丹）：发起 Anima Headless 炼丹 → 在线看 Loss/样图 → 验证主动早停与自然跑完各一次 → 自动释放 VM → 挑丹入库并在原生 ComfyUI 创作页出图生效；
    - 路径 B（原生 Fizgig）：一键挂载数据集与已训 LoRA 启动原生 Fizgig → 浏览器经鉴权反代打开原生 WebUI → 查看 Heatmaps 并在 Repair Studio 调块保存新权重 → 确认 Sidecar 自动同步回 Drive 且可在 Studio 一键入库 → 验证空闲超时或手动关闭自动释放 VM。

### 阶段 3：横向扩展 Krea-2 & MOSS-Image 配方 + 断点续训全开 + 修丹闭环打磨
- **交付范围**：
  - 在 `FizgigBackend` 接入 Krea-2 RAW（含 L4 `auto` 量化 + `--speed_lora` 预览）与 MOSS-Image Base（含 9B TE 预缓存与推荐调度）4 套轻炼丹配方及原生工作台一键底模预设；
  - 开放显式「从已核验代际 `state/epoch-<N>/` 断点续训」（`--resume`）与「挑丹卡片 / 模型库 LoRA → 一键送入原生 Fizgig Repair Studio 精修」快捷链路；
  - 同步补充用户文档（`docs/LORA_TRAINING.md`）并更新 `README.md` 与 `docs/RUNTIME_PROTOCOL.md` 索引。
- **验收门禁**：
  - **续训专项实测**：实测 Anima 与 Krea-2 使用 Fizgig `--resume` 恢复后的 epoch/step 续接、LR 位置与仅执行剩余进度；确认不复用旧 `instance_id` 且独立建账；
  - **显存与采样实测**：在真实 Colab L4 上分别跑通 Krea-2 与 MOSS-Image 轻炼丹与原生 Fizgig 预览的显存峰值验收；
  - **全仓回归**：`uv run ruff check api packages/studio-client/src tests`、`uv run pytest -q`、`npm --prefix web run test:contract`、`(cd web && node --test tests/*.test.mjs)`、`npm --prefix web run build` 全绿通过。
