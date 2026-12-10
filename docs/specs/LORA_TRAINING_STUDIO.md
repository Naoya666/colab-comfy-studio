# Colab LoRA 炼丹工作台（原生 Fizgig 基底 + 轻炼丹面板）技术设计方案

> **基线版本**：本文档基于 `main` 分支（v2 原生 ComfyUI 统一架构，Alembic 基线 `0016_drive_storage_governance`）编写，为 **v3.2 实施前定稿**。本稿全量承袭 v2 静态审计确立的安全边界、止损优先级与一致性不变量，采用与「原生 ComfyUI 基底 + 轻创作台」对称的 **「原生 Fizgig 基底 + 轻炼丹面板」单引擎双形态 + 同池单实例热复用** 架构，并补齐了与 Drive 存储治理（`0016`）、账号生命周期绑定清单（`account_lifecycle.py`）、实例中心统一续期与单次负载 CU 切段、成熟 L0/L1/L2 保活体系、多进程安全的分片 ZIP 租约协议、批量打标末批收口顺序、上传/下载双通道凭据分离、Native SSH 通用隧道及前端黑白极简 UI 规范的全部集成契约。方案严格遵循项目既有工程原则：受控远端执行（[RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md)）、宿主机零大模型/零原图囤积（[local_storage.py](../../api/app/local_storage.py)）、算力与 Google Drive 长期存储解耦（[MODEL_LIBRARY.md](../MODEL_LIBRARY.md)）、权威 CU 账本与两道熔断（[CU_ACCOUNTING_AND_FUSES.md](../CU_ACCOUNTING_AND_FUSES.md)）、控制面代签可续传上传会话（[model_transfer_worker.py](../../api/app/gpu/model_transfer_worker.py)）、主机公钥锁定的 Colab SSH 端口转发（[native_ssh.py](../../api/app/gpu/native_ssh.py)）及原生借用互斥围栏（[reverse_borrow.py](../../api/app/gpu/reverse_borrow.py)）。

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
| **首批目标底模架构与底模来源** | 由 Fizgig 单引擎原生覆盖当前主力三类现代 DiT 架构：**Anima**（阶段 2 打样）、**Krea-2**、**MOSS-Image**（阶段 3），并天然预留 **MiniMax H3**（已在 [native_presets.py](../../api/app/gpu/native_presets.py#L152-L160) 收录）等架构的零额外引擎扩展能力。底模来源策略与现有原生 ComfyUI 完全一致：全系直接复用统一模型库单文件 `.safetensors`（`--dit` / `--text_encoder` / `--vae`），**用户可选导入 Google Drive 或仅绑定远端链接，默认优先从外部链接直拉（`external_first`）**并自动复用模型库已配置的 HF Token。 |
| **单引擎双形态与同池热复用** | 保留 `TrainerBackend` 抽象，统一收敛到单一受控上游 **`shootthesound/Fizgig`**（Apache-2.0，锁定 40 位 commit SHA 与 `uv` 依赖锁文件），提供严格解耦的两种运行形态，并采用 **方案 C：同池单实例槽位 + 进程级互斥按需热复用**：<br>1. **轻炼丹托管模式（`lora_train`）**：仅调用 Fizgig 官方 **Headless CLI**（分步缓存 `cache_latents` / `cache_text` + `train --family ...`），**不逆向或强耦合 `src/fizgig/web/server.py` 内部私有 HTTP 接口**；<br>2. **原生 Fizgig 交互模式（`fizgig_native`）**：受控启动 `python fizgig.py --web --host 127.0.0.1 --port 8081`，自动注入预热后的底模与数据集到 `prefs.json`，**仅经 Native SSH（远端 `8081`）+ Studio 鉴权反代打开**（不适配已半废弃的 Cloudflare Tunnel）；同机 Sidecar 监听输出目录实时同步产物回 Drive；<br>3. **同机热复用（进程互斥）**：同用户 `POOL_TRAINING` 最多同时存在 **1 台**活跃实例（只允许同时跑 **1 个** `lora_train`），两形态共享同一套 `/content/ai-studio/fizgig/`（venv + 本地 SSD 底模 + 数据集）；轻炼丹完成后若处于保留期可 5 秒热切进原生 Fizgig（免重装/免重下底模），空闲原生 Fizgig 亦可按需挂起 8081 进程释放显存供轻炼丹热复用。 |
| **阶段 2 前置双形态 PoC 门禁** | 在阶段 2 正式编码前，先完成一次真实 Colab（T4 与 L4）双形态实测 PoC，验收：① `uv` 锁定依赖冷启动安装耗时；② Anima Headless CLI 有限 Loss、验证样图、`.pause_requested` 早停耗时、`.safetensors` 落盘及在原生 ComfyUI 中加载生效；③ `--web --host 127.0.0.1 --port 8081` 经 Native SSH 反代、精确鉴权协议（Basic/Token/Cookie）免密注入、`prefs.json` 注入单文件底模、Heatmaps 与 Repair Studio 正常可用；④ 同机 Headless ↔ Native WebUI 切换时的显存释放与配置重载。 |
| **数据集准备方式** | 在 **Studio 网页一站式完成**：支持从「原生作品库」多选导入（预检区分同 Drive 账号 `files.copy` 与跨 Drive 账号 16 MiB 受控流式传输，可选继承正向提示词）、本地多图上传、以及**本地大 ZIP 分片上传 + 异步导入**（每片 ≤ 64 MiB，绕开 `main.py` 默认 100 MiB 请求体上限与前置反代限制，自动配对同名 `.txt`）。同时保留**一键导出标准数据集 ZIP（图片与同名 `.txt` 同目录 + Fizgig/Kohya 通用 `dataset.toml`）**与导入外部 LoRA 的互操作能力。 |
| **批量打标策略** | 以 **Colab 自部署算力为主**：WD14 v3 默认跑在低价 **Colab CPU**，JoyCaption / Qwen-VL 默认跑在 **Colab T4**（常驻 `llama-server` 批量连续推理）；保留免 GPU 通道作为备选。采用**可重放待确认结果日志 + 条目版本乐观锁**防漏标与并发编辑冲突。 |
| **GPU 实例、四池隔离与显式选号** | 原有 `native`、`reverse`、`cpu_transfer` 保持不变，新增独立 **`training`** 池：<br>1. **炼丹与原生 Fizgig（`training`）**：同用户**单实例槽位**（最多 1 台活跃 VM，同时仅允许 1 个活跃 `lora_train` 或 1 个 `fizgig_native` 活跃负载），支持像原生 ComfyUI 一样**显式指定 Colab 计算账号**（或自动选号），严格独占，绝不与 ComfyUI 混跑，绝不被 `reverse` 借用；**开机初始分配接入全局自动排队抢卡（`allocation_retry.py`），支持按全局 GPU 优先级表仅向上升配并在拿到实际 GPU 后动态重算 `auto` 精度/块交换/费率**（运行中仍不做自动 L3 跨机换卡）；<br>2. **批量打标（`dataset_caption`）**：归入 `reverse` 体系，采用**显式二选一确认**——新建独立低价实例（CPU / T4，跑完即毁）或借用当前空闲的 `native` 原生实例（复用 `reverse_borrow.py` 互斥围栏），绝不复用 `training` 实例。 |
| **生命周期、续期、保活与止损机制** | 1. **任务驱动 + 灵活保留 + 实例中心统一续期**：活跃训练期绝不按空闲计时回收；轻炼丹默认「跑完即毁（`save`，0 分钟）」，但支持发单时或运行中随时改为「完成后保留 N 分钟（`retain`，如 15/30/60 分钟）」以便热切原生 Fizgig；安全兜底硬时限与空闲倒计时均无缝接入既有 **「监控 → 实例中心」统一续期（`PATCH /api/gpu/instances/{id}/retention`，含 `extend_hard_deadline`）**；<br>2. **接入既有成熟保活体系**：为 `POOL_TRAINING` 启用控制面 **L0 活跃态 TFE `keep-alive`** 与同机 **L1/L2 守护看门狗**，仅不启用自动无人 L3 跨机换卡（防止失控烧卡，意外抢占后按已核验状态转 `interrupted_resumable`）；<br>3. **四级止损硬优先级不变**：**`余额底线强制熔断 / 绝对硬时限 > 优雅存盘与上传窗口（固定超时封顶） > 正常训练 / 交互会话`**；原生交互态无训练子进程且代理空闲超阈值自动同步毁机；<br>4. 绝不向 Colab 下发 Refresh Token，全部经控制面代签 **Google Drive Resumable Upload Session URL** 完成；首版关闭 Drive 可执行 `venv` 缓存。 |
| **产物入库、存储治理与清理边界** | 无论 Headless 炼丹产出还是原生 Fizgig / Repair Studio 导出产物，均统一归集至 `train_runs` / `train_checkpoints`：支持**「仅复制（绝不 move）并核验目标 → 幂等提交模型库 `model_type="loras"` `ready` → 独立且默认不勾选的显式清理」**；同时必须联动 `0016` Drive 存储治理将 `datasets/` 与 `training-runs/` 纳入独立分类与 `protected_roots`，防止被当作 `studio_other` 残留误删。 |
| **前端入口与 CLI/MCP 范围** | 1. **前端独立一级 Tab + 默认隐藏开关**：桌面与移动端均设独立一级 Tab **`炼丹`**，因属进阶功能**默认关闭**，在「设置 → 常规」打开后显示入口（**该开关仅控制前端入口可见性，不在后端做能力限制**）；<br>2. **首版不接入 CLI / MCP**：v1（P1–P3）仅覆盖 Web 与 HTTP API，暂不接入 `ccs` CLI（`packages/studio-client`）与 MCP（`api/app/mcp_server.py`），待功能完善后再评估。 |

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
        DB[("SQLite / Postgres\n0017: train_datasets / items / imports / caption_runs\n0018: train_runs / checkpoints / fizgig_sessions")]
    end

    subgraph Drive["Google Drive (drive.file 长期存储)"]
        DrvDS["datasets/{dataset_id}/images/"]
        DrvRun["training-runs/{run_id}/\nmanifest.json / checkpoints / samples / state/epoch-N"]
        DrvMod["models/by-sha256/\n单文件底模复用与 LoRA 归档"]
    end

    subgraph Colab["Google Colab 远端执行层"]
        CapVM["批量打标运行时 (POOL_REVERSE 或借用 POOL_NATIVE)\ncaption_batch_worker.py\nCPU WD14 / T4 llama-server + 待确认结果日志"]
        TrainVM["单实例槽位炼丹运行时 (POOL_TRAINING, 进程互斥热复用)\ntrain_worker.py (独立 venv, 锁定 Fizgig SHA, L1/L2看门狗)\n模式A: Headless CLI (cache_latents/cache_text/train)\n模式B: fizgig.py --web 127.0.0.1:8081 + Output Sync Sidecar"]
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
| **`training`** | `lora_train`（轻炼丹 Headless）<br>`fizgig_native`（原生 Fizgig 交互） | T4 / L4 / A100 / H100 | **对外严格独占，绝不被任何其他池复用或借用**；<br>**池内采用单实例槽位 + 进程互斥热复用**：同用户最多 1 台活跃 VM（同时最多 1 个 `lora_train`），轻炼丹与原生 Fizgig 共用 `/content/ai-studio/fizgig/` venv 与本地 SSD 底模/数据集，按需热切换但严禁同时运行两路显存负载 | **开机全局抢卡（仅向上升配）+ 任务驱动活跃期 + 灵活保留 + 实例中心统一续期 + L0/L1/L2 保活**：<br>• 新建独立 GPU 实例的初始开机分配失败接入全局自动排队抢卡（`allocation_retry.py`），按全局 GPU 顺序表**仅允许向上升配**（显式选号仅在指定账号重试，自动选号可轮换候选账号；`fizgig_native` 仅筛选支持 Native SSH 账号），拿到实际 GPU 后按实卡动态重算 `auto` 精度/`block_swap`/费率；<br>• 活跃训练期间（`lora_train` 或 `fizgig_native` `training_active=true`）不计空闲，接入控制面 L0 TFE `keep-alive` 与同机 L1/L2 守护看门狗；<br>• `lora_train` 默认跑完即毁（`save`），可设完成后保留 N 分钟（`retain`）转入 `retained_idle` 供 5 秒热切原生 Fizgig；<br>• `fizgig_native` 无训练且代理空闲超阈值自动同步毁机（叠加 20 分钟失联自保）；<br>• 运行中与空闲态均支持经「监控 → 实例中心」统一修改保留策略与延长硬时限（`extend_hard_deadline`）；<br>• **不自动触发 L3 跨机换卡**（运行中意外抢占仍按已核验 state 转 `interrupted_resumable` 由用户显式一键续训） |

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
9. **入库、存储治理与清理严格解耦**：挑丹或 Repair Studio 成品入库强制先**仅复制**至 `models/by-sha256/` 并核验后幂等提交 `model_type="loras"` `ready`；清理中间产物为独立且默认不勾选的显式动作，且拒绝清理活跃训练/会话或被续训引用的产物；同时 `datasets/` 与 `training-runs/` 必须纳入 `0016` Drive 存储治理的独立分类与 `protected_roots`，严禁被 `studio_other_cleanup` 误删，活跃/可续训底模同步纳入模型引用保护。
10. **分期平滑升级、启动对账与离线可测**：阶段 1（`0017`）与阶段 2（`0018`）使用独立 Alembic revision 并为写接口落库数据库级 `idempotency_key` 唯一索引；API/Worker 启动时自动执行炼丹残留目录、僵尸导入与在途会话对账；在 `GPU_REAL_ENABLED=0` 离线 Mock 模式下，全部核心路径（含故障注入、反代鉴权、单实例热复用与续期/回收）均可零真 GPU 自动化验证。

---

## 3. 数据模型与存储布局

### 3.1 分期独立数据库迁移

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `state`, `version`, `data` JSON, `created_at`, `updated_at`，全部按 `owner_id` 隔离），紧接 `0016_drive_storage_governance.py` 拆分为两次独立 Alembic 迁移：

#### 阶段 1 迁移：`migrations/versions/0017_lora_datasets.py`

> **数据库级幂等与一致性约定**：参考 [db.py](../../api/app/db.py#L82-L96) 的 `LlmGenerationRow`，凡要求 `Idempotency-Key` 的主任务表（`train_dataset_imports`、`train_caption_runs`、`train_runs`、`fizgig_sessions`）均增设 `idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)` 及局部唯一索引 `(owner_id, idempotency_key) WHERE idempotency_key IS NOT NULL`；`train_datasets` 的汇总计数（`image_count` / `included_count` / `captioned_count` / `total_bytes`）与条目变更在同一数据库事务内原子更新，并支持按需对账重算防漂移。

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
   - `version`：`int`（**每次单图编辑、批量标签精修或状态变更均自增，用于批量打标落库的乐观锁冲突保护**）
   - `state`：`"ready"` / `"pending_upload"` / `"soft_deleted"` / `"deleted"`（被活跃或可续训 `manifest.json` 引用的条目删除时置 `soft_deleted` 并保留 Drive 原图直至引用解除）
   - `data`（JSON）：包含 `filename`、`mime`、`width`、`height`、`size_bytes`、`drive_file_id`、`source_kind`、`source_account_id`、`source_asset_id`、`included`、`caption`、`caption_source`、`caption_updated_at`、`wd14_tags`、`vlm_caption`、`quality_warnings`。

3. **`train_dataset_imports`（大 ZIP 分片上传与异步导入作业）**
   - `id`：`str(64)`（`tdimp_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`idempotency_key`（局部唯一索引）
   - `state`：`"uploading_chunks"` / `"queued"` / `"processing"` / `"completed"` / `"failed"` / `"cancelled"` / `"expired"`
   - `data`（JSON）：包含 `source_kind`（`"zip_chunked" | "gallery_batch"`）、`total_bytes`、`chunk_size_bytes`、`expected_chunk_count`、`received_chunks`（`{idx: {offset, size, sha256}}`）、`claim_token`、`lease_until`、`expires_at`、`reserved_disk_bytes`、`processed_count`、`imported_count`、`deduped_count`、`skipped_count`、`error_message`。

4. **`train_caption_runs`（批量打标批次进度与确认游标）**
   - `id`：`str(64)`（`tcap_<uuid>`），`owner_id`（索引），`dataset_id`（索引），`job_id`（索引，关联 `gpu_jobs.id`），`idempotency_key`（局部唯一索引）
   - `state`：`"queued"` / `"running"` / `"completed"` / `"partial_interrupted"` / `"cancelled"` / `"failed"`
   - `data`（JSON）：包含 `execution_id`、`engine`、`overwrite_mode`、`target_items`（`[{item_id, expected_version}]`）、`acked_seq`、`completed_item_ids`、`conflict_items`、`failed_items`、`tail_log`。

#### 阶段 2 迁移：`migrations/versions/0018_lora_training_runs.py`

5. **`train_runs`（LoRA 训练与产物归集记录，统一覆盖轻炼丹与原生 Fizgig 产物）**
   - `id`：`str(64)`（`trn_<uuid>`），`owner_id`（索引），`dataset_id`（索引，可为空——如纯 Repair Studio 修丹会话），`job_id`（索引，关联 `gpu_jobs.id`），`parent_run_id`（`str(64) | None`，续训或二次修丹来源），`idempotency_key`（局部唯一索引）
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
         "dit": {"model_id": "ml_xxx", "filename": "anima-base-v1.0.safetensors", "sha256": "...", "source_mode": "external_first"},
         "text_encoder": {"model_id": "ml_yyy", "filename": "qwen_3_06b_base.safetensors", "sha256": "...", "source_mode": "external_first"},
         "vae": {"model_id": "ml_zzz", "filename": "qwen_image_vae.safetensors", "sha256": "...", "source_mode": "external_first"}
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
         "post_completion_retention": {"mode": "save", "idle_minutes": 0},
         "max_cu_budget": 15.0,
         "max_runtime_minutes": 360
       },
       "account_id": "acct_colab_xxx",
       "drive_account_id": "acct_drive_xxx",
       "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
       "drive_run_folder_id": "<google_drive_folder_id>",
       "cu_baseline_at_start": 0.0,
       "pinned_state_folder_id": null,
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
       "tail_log": ["[epoch 8/16] step=688 loss=0.142 lr=4.2e-5"],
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
   - **JSON 膨胀约束**：`loss_history` 最多保留 **1000 个降采样点**（超出后按均匀步长合并），`tail_log` 仅保留脱敏后的最后 **200 行**（单行 ≤ 512 字节，剔除所有查询串/令牌）。

6. **`train_checkpoints`（训练检查点、Repair Studio 精修成品与验证样图索引）**
   - `id`：`str(64)`（`tck_<uuid>`），`owner_id`（索引），`run_id`（索引），`step`（**`int | None`，`nullable=True`，索引**——允许 Repair Studio 导出产物无训练步数）
   - `state`：`"uploading"` / `"ready"` / `"promoted"` / `"upload_aborted"` / `"cleaned"`
   - `data`（JSON）：含 `artifact_origin`（`"headless_train" | "native_train" | "repair_studio" | "native_export"`）、`lora_name`（原生会话产出多个不同名 LoRA 时用于分组展示）、`epoch`、`filename`、`drive_file_id`、`size_bytes`、`sha256`、`samples`（`prompt_index`、`prompt`、`seed`、`drive_file_id`、`thumb_relpath`）、`heatmap_thumbs`（可选：热力图缩略图索引）、`promoted_model_id`、`promote_idempotency_key`、`cleaned_at`。

7. **`fizgig_sessions`（原生 Fizgig 交互工作台会话）**
   - `id`：`str(64)`（`fzs_<uuid>`），`owner_id`（索引），`run_id`（索引，关联归集产物用的 `train_runs.id`），`job_id`（索引），`instance_id`（索引），`lease_id`（索引），`idempotency_key`（局部唯一索引）
   - `state`：`"starting"` / `"preparing"` / `"ready"` / `"training"` / `"suspended_for_headless"` / `"draining"` / `"closed"` / `"failed"`
   - `data`（JSON）：
     ```json
     {
       "account_id": "acct_colab_xxx",
       "drive_account_id": "acct_drive_xxx",
       "cu_baseline_at_start": 0.0,
       "reused_from_instance_id": null,
       "arch_list": ["anima"],
       "mounted_dataset_ids": ["tds_xxx"],
       "mounted_base_models": {"anima": {"dit": "ml_xxx", "text_encoder": "ml_yyy", "vae": "ml_zzz"}},
       "mounted_loras": [{"source_kind": "checkpoint", "id": "tck_xxx", "filename": "artist_alpha-e08.safetensors"}],
       "requested_spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
       "sync_state_enabled": false,
       "max_runtime_minutes": 360,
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
   - **单一事实源**：原生 Fizgig 会话的空闲保留时长与硬时限统一以关联 `gpu_instances` 记录（`retention_mode` / `retain_idle_minutes` / `hard_deadline_at`）为唯一权威源，在「监控 → 实例中心」与炼丹顶部状态条共享同一套续期接口。

8. **与既有 `gpu_jobs` 的协同**
   - 新增三个 `job_kind`：`dataset_caption`（`workflow_key = "tool/dataset-caption"`）、`lora_train`（`workflow_key = "tool/lora-train"`）与 `fizgig_native`（`workflow_key = "tool/fizgig-native"`）；
   - 严禁使用 `system/` 前缀，确保在 [JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 正常展示并完整纳入 CU 账本。

---

### 3.2 Google Drive 存储布局与 `0016` 存储治理联动

绑定统一模型库使用的长期存储 Drive 账号（`model_library.storage_settings().account_id`，仅需既有 `drive.file` 权限），在 `AI-Studio/<owner>/` 下新增 2 个隔离顶层目录（**首版不建 `training-env-cache/`**）：

```text
AI-Studio/<owner>/
  models/                              # 既有：统一模型库（by-sha256 / native-index）
  native-comfy/                        # 既有：原生 ComfyUI 工作流/输出/插件归档/env-cache
  datasets/                            # 新增：炼丹数据集原图存储
    <dataset_id>/
      images/<item_id>.<ext>           # 不可变原图文件
      meta.json                        # 轻量灾备元数据快照（批量导入/关键修改后节流刷新，防高频写 Drive 限流）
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

#### 与 Drive 存储治理（`0016`）与账号生命周期绑定的必选联动（阶段 1 即落地）
1. **防止 `studio_other_cleanup` 误删**：在 [drive_usage.py](../../api/app/gpu/drive_usage.py#L30-L39) 与 `_classify_path`（`L149-L166`）中新增 `train_datasets`（`datasets/`）与 `train_runs`（`training-runs/`）两个独立存储分类；同步在 [drive_storage_governance.py](../../api/app/gpu/drive_storage_governance.py#L1279-L1287) 将 `protected_roots` 扩展为 `{"models", "native-comfy", "datasets", "training-runs"}`，确保 `datasets/` 与 `training-runs/` 永远不会落入“其他 Studio 残留”被绕过引用保护清空（由炼丹工作台专属清理接口治理）。
2. **底模引用保护**：`drive_storage_governance.py` 的模型引用分析补充扫描活跃或可续训 `train_runs` 与活跃 `fizgig_sessions` 所引用的 `base_models`，避免非蒸馏训练底模因未出现在 ComfyUI 工作流中被误判为未引用模型。
3. **覆盖全账号生命周期的存储绑定保护（[account_lifecycle.py:70-82](../../api/app/gpu/account_lifecycle.py#L70-L82)）**：
   - 现有 `account_lifecycle._inventory()` 仅统计 `ModelLibraryRow` 数量，若用户模型库为空但已有数据集，会放行归档/删除存储账号导致数据集孤立；
   - **P1 必落地**：在 `account_lifecycle._inventory()` 中纳入未删除的 `train_datasets` 计数（`dataset_count > 0` 即 `blocking=True`），完整覆盖存储账号切换、换绑、归档、删除与 OAuth 断连后的恢复提示；
   - **P2 扩展**：纳入未清理的 `train_runs` 与活跃 `fizgig_sessions` 计数；在 `train_runs.data` 与 `fizgig_sessions.data` 显式持久化实际 `drive_account_id`（与计算 `account_id` 解耦），读取与清理始终严格按记录自身的 `drive_account_id` 访问。

### 3.3 VPS 本地轻量存储、存储治理与多进程安全对账

- `data_dir/dataset-thumbs/<owner_hash>/<dataset_id>/<item_id>.webp`（400px 去 EXIF 缩略图）
- `data_dir/train-sample-thumbs/<owner_hash>/<run_id>/e<epoch>_p<idx>.webp`（512px 去 EXIF 验证样图与热力图预览）
- `data_dir/train-import-tmp/<import_id>/chunks/<idx>.part`（大 ZIP 独立分片临时目录，禁止直接覆写单一主文件；单作业完成/取消/过期后 `finally` 物理删除，纳入 `temp_and_orphans` 兜底清理）
- 在 [local_storage.py](../../api/app/local_storage.py#L49-L58) 的 `_CLEANUP_ACTIONS` 新增 `train_sample_thumbs`，严格执行「先删盘、后写库」与 `Cache-Control: private, no-store`。
- **多进程安全对账（避免 `api` / `worker` 独立重启互删在途文件）**：鉴于 [docker-compose.example.yml](../../docker-compose.example.yml#L17-L41) 中 `api`、`worker`、`watchdog` 共享 `/data` 且独立启动，**严禁在进程启动时一刀切把在途 `uploading_chunks` / `processing` 作业标失败或删目录**；改为由 `watchdog` 统一基于数据库租约执行回收：① 回收 `uploading_chunks` 且 `now > expires_at`（默认 2 小时未完成上传）的过期分片与目录；② 回收 `processing` 且 `now > lease_until`（worker 崩溃失联超过租约有效期）的僵尸解包作业并清理临时目录；③ 对对应 `run` 已终态但停留在 `uploading` 的 `train_checkpoints` 标记 `upload_aborted`；④ 触发在途 `stop_control` 重投检查与失联 `fizgig_sessions` 状态收敛。

---

## 4. 一站式数据集工作台与 Colab 批量打标设计

### 4.1 三种入图通路、跨账号边界与安全护栏

1. **从「原生作品库」多选导入（含 Drive 跨账号边界）**：
   - 核对 [native_outputs.py](../../api/app/gpu/native_outputs.py) 可知，每条原生作品记录自带 `account_id`，可能与数据集绑定的模型库 `drive_account_id` 不同（Google Drive `files.copy` 不支持跨账号直拷贝）；
   - 引入导入预检接口（`POST /api/gpu/train/datasets/{id}/import/gallery/preview`），逐条校验归属与账号：
     - **同 Drive 账号**：走服务端 Drive API `files.copy` 零流量复制；
     - **跨 Drive 账号**：预检显式标注 `cross_account_count` 与预计传输体积。当 `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=1`（默认开启）时，由控制面按 **16 MiB 分块流式转发**（从源账号下载流直接写入目标账号 Drive Resumable Upload，**零 VPS 落盘**，受单次数量上限 `100` 与并发锁保护）；当该开关设为 `0` 时，预检明确拒绝跨账号条目并提示原因。
   - 支持勾选「继承 PNG 元数据中的正向提示词作为初始标注草稿」。
2. **本地多图上传与图片标准化契约**：
   - 单图上限 `32 MiB`，硬像素上限 `64 MP`（Pillow 魔数与尺寸校验，**显式拒绝动图 WebP/GIF**）；
   - **标准化预处理**：生成缩略图与读取尺寸前强制执行 `ImageOps.exif_transpose()` 矫正 EXIF 旋转方向；若输入为带透明通道的 RGBA/LA/P PNG，记录 `has_alpha=true` 并在预览/训练读取时按数据集可配底色（默认白底 `#FFFFFF`，可选黑底）合成 RGB；
   - 流式计算 SHA-256 集内查重 → 直传 Drive → 落盘 400px WebP 缩略图 → 立即丢弃原图缓冲。
3. **本地 ZIP 可恢复分片上传 + 租约化异步安全导入（绕开 `100 MiB` 请求体与反代超时限制）**：
   - 鉴于 [main.py:160-170](../../api/app/main.py#L160-L170) 的 `security_context` 默认强制校验 `Content-Length <= settings.max_upload_bytes`（`100 MiB`）且 Cloudflare/Nginx 等前置反代通常限制单请求体 `≤ 100 MiB` 与读写超时，大 ZIP 采用 **独立分片文件 + 租约互斥三步异步导入**：
     1. `POST /api/gpu/train/datasets/{id}/import/zip/init`：幂等创建 `train_dataset_imports`（状态 `uploading_chunks`，写 `expires_at = now + 7200s`），校验总包体积 ≤ `LORA_DATASET_MAX_ZIP_MB`（默认 `2048 MiB`）、每用户最多 `1` 个 / 全局最多 `2` 个在途导入，并按预留体积 `total_bytes × 1.5 + 1 GiB` 扣减磁盘预算；
     2. `PUT /api/gpu/train/datasets/{id}/import/zip/{import_id}/chunks/{chunk_idx}`：每片默认 ≤ `LORA_DATASET_UPLOAD_CHUNK_MB = 64 MiB`，请求强制携带并校验 `offset`、实际长度 `size` 与 `chunk_sha256`；在锁内校验作业仍处 `uploading_chunks` 且未过期，原子写临时文件再 `os.replace` 至 `train-import-tmp/<import_id>/chunks/<chunk_idx>.part`（断片重试安全幂等，绝不损坏归档）；
     3. `POST /api/gpu/train/datasets/{id}/import/zip/{import_id}/complete`：在数据库事务内与在途分片写入互斥，核验 `0..expected_chunk_count-1` 全部分片偏移连续且总字节匹配后，将状态原子切换为 `queued`（此后再到来的分片写入直接返回 `409`）；随后由 `worker` 抢占 `claim_token` + `lease_until`（周期续租）按序拼接验证、流式解压并直传 Drive，前端轮询 `GET .../imports/{import_id}` 看进度或取消，结束后 `finally` 物理删除临时目录；超时/崩溃由 `watchdog` 基于 `expires_at` / `lease_until` 统一回收。
   - 防 Zip Bomb 护栏：最大条目数 `2000`、最大解压总字节 `4 GiB`、异常压缩比拒绝、严格拒绝绝对路径 / `../` / 符号链接、忽略 `__MACOSX` 与隐藏文件；仅放行静态 `.png/.jpg/.jpeg/.webp` 与同目录同主文件名 `.txt`（UTF-8，上限 `16 KiB`）自动配对为初始 `caption`，集内同 SHA-256 自动去重。

### 4.2 标签精修工具条、并发锁与标准 ZIP 导出契约

- **触发词与词频治理**：支持 `trigger_word` + `keep_tokens` 一键幂等前置；统计全集英文逗号分隔 tag 词频 TOP 列表，支持一键全集移除指定高频特征词（炼角色去偏利器）；支持批量查找替换、追加前后缀、单图 `included` 开关与分辨率/长宽比体检；**`batch-caption-edit` 批处理必须对每条实际发生改动的条目原子递增 `version`**，确保与在途 `dataset_caption` 批量打标并发时自动进入 `conflict_items` 而不静默覆盖。
- **`anima-dual` 双模态标注拼接契约**：使用 `anima-dual` 串联打标时，统一产出规范格式：`<trigger_word>, <wd14_tags_comma_separated>. <vlm_natural_language>`（若 `trigger_word` 为空则省略前置；`keep_tokens` 默认覆盖前置触发词及前 N 个核心标签），同时保留原始 `wd14_tags` 与 `vlm_caption` 字段供二次重排与词频统计解析。
- **标准 ZIP 导出布局与临时盘预算（`POST /api/gpu/train/datasets/{id}/export-zip`）**：
  - **目录结构严格兼容 Fizgig 与 Kohya 生态**：图片与同名 `.txt` **位于同一目录**，根目录提供可直接被 Fizgig 缓存/训练 CLI 读取的标准 `dataset.toml`（`[general]` + `[[datasets]]`）：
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

1. **常驻单次加载 + 诚实界定的下载凭据通道**：VLM 模式起本机 `127.0.0.1` `llama-server` 仅加载一次权重连续处理整批图；鉴于 Google Drive API 原生不提供按文件降权的只读 OAuth Token（[drive.py:89](../../api/app/gpu/drive.py#L89) 获取的是 1 小时时效的 `drive.file` access token，无 Refresh Token）：
   - 当 VPS 具备公网可达入口时，优先由控制面签发**按 `job_id + file_id` 强绑定的短时 HMAC 签名只读流式下载端点**（零 VPS 落盘、仅支持 `GET/Range`、任务结束即吊销，Colab 零接触 Drive Token）；
   - 无公网入口的内网部署场景下，受控无任意执行的 `caption_batch_worker.py` 沿用现有受控运行时短期 `drive.file` access token（绝无 Refresh Token，耗时超 45 分钟由控制面在轮询周期刷写更新），每张图处理完即删本地临时图。
2. **去偏提示词模板**：内置「画风去偏」「角色去偏」「完整客观」三套 VLM System Prompt，支持数据集级自定义保存。
3. **可重放待确认结果日志与严格收口顺序（防漏末批与过早归还）**：
   - 远端按 `execution_id` 维护 append-only 的 `pending_results.jsonl`，每条记录分配严格单调递增序号 `seq`（`{seq, item_id, caption, wd14_tags, vlm_caption, error}`），完成全部条目后在 `status.json` 写出 `final_seq`；
   - 控制面按 `after_seq = train_caption_runs.acked_seq` 分页拉取全部未确认条目；**只有控制面在轮询请求中显式回传最新 `acked_seq` 后，远端才可裁剪 `seq <= acked_seq` 的旧记录**；
   - **正常完成收口顺序（Strict Drain Order，沿用 [scheduler_reverse.py:371-419](../../api/app/gpu/scheduler_reverse.py#L371-L419) 约束）**：① 控制面落库推进直至 `acked_seq == final_seq` → ② 通知远端结束并确认打标子进程（含 `llama-server`）完全退出且临时目录清空（`process_exited == true && input_cleaned == true`）→ ③ 才销毁独立实例或归还借用的 `native` 互斥围栏。
4. **同事务落库 + 乐观锁编辑冲突保护 + 精确续跑分类**：
   - 控制面启动打标时在 `train_caption_runs.target_items` 快照每个待处理项的 `expected_version`；
   - 收到结果批次时在**同一数据库事务**内跳过 `seq <= acked_seq`，校验 `train_dataset_items.version == expected_version`：版本一致则更新 `caption` 并 `version += 1`；版本已变则**绝不静默覆盖**，写入 `conflict_items`（记录冲突发生时的条目版本 `conflict_version`）；同事务推进 `acked_seq`；
   - **冲突解决二次乐观锁**：`POST .../resolve-conflicts` 选用新标写入时必须再次校验 `train_dataset_items.version == expected_version`（若冲突产生后用户又手工编辑了标注则返回 `409 Conflict` 提示刷新，避免静默覆盖）；
   - **续跑四态精确划分**：区分 `completed_item_ids`（跳过）、`conflict_items`（挂起待人工确认，默认不自动重跑）、`failed_items`（续跑可选重跑）与 `unacked_items`（必重跑）。

---

## 5. 统一 Fizgig 引擎、双运行形态与三层配方体系

### 5.1 单引擎抽象（`FizgigBackend`）与两种入口解耦

在 `api/app/gpu/train_fizgig_backend.py` 实现统一抽象 `TrainerBackend` 的主实现 **`FizgigBackend`**（上游仓库 `shootthesound/Fizgig`，Apache-2.0，独立锁定 40 位 commit SHA 与 `uv` 依赖锁文件）：

| 运行形态 | 远端调用入口 | 适用场景 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **轻炼丹托管模式**<br>（`lora_train`） | 1. 预缓存拆为两步：`cache_latents` + `cache_text`（按 Fizgig CLI `--family <cli_family>` 显式映射，如 `moss → moss_image`）<br>2. `train --family <cli_family> ...` | 常规角色/画风/概念批量炼丹、夜间挂机、最低 CU 成本（可设跑完即毁或短保留） | 服务端按能力矩阵与架构映射表渲染标准 `dataset.toml` 与参数数组（`shell=False`）；支持 `--dit` / `--text_encoder` / `--vae` 直指单文件模型库；通过 `.pause_requested` 早停与 `--resume <state_dir>` 续训 |
| **原生 Fizgig 模式**<br>（`fizgig_native`） | `python fizgig.py --web --host 127.0.0.1 --port 8081` | **Heatmaps 诊断防串脸**、**Repair Studio 分块修丹/Donor 融合**、**LoRA Isolation / Slider / LoKR / 全微调**、新模型尝鲜 | 启动前自动预热选中底模/数据集/待修 LoRA 并合成 `prefs.json`；通过 `native_ssh`（远端 `8081`）+ `fizgig_proxy` 鉴权反代打开原生 WebUI；同机 Output Sync Sidecar 实时回传产物回 Drive |

> **关键解耦原则**：轻炼丹面板**绝不调用** `src/fizgig/web/server.py` 的内部私有 HTTP 接口，仅调用官方 Headless CLI 与文件系统协议（`dataset.toml`、`.pause_requested`、`--resume`、输出目录），确保 Fizgig 上游前端高频迭代不会破坏 Studio 轻面板稳定性。

### 5.2 阶段 2 编码前强制双形态 PoC 门禁

在正式编写阶段 2 代码前，必须在真实 Colab（T4 与 L4）上用锁定 commit 的 `shootthesound/Fizgig` 跑通一次双形态短跑 PoC，实测并冻结以下 7 项定案：
1. **锁版本与冷启动耗时**：确定 `shootthesound/Fizgig` 40 位 commit SHA 与 `uv` 依赖锁文件，实测 Colab 全新实例装环境耗时（验证是否需要裁剪桌面端 `pywebview`/GTK 等无用依赖）；
2. **Headless CLI Anima 闭环**：实测 Anima 分步预缓存（`cache_latents` + `cache_text`）与 `train --family anima` 的有限 Loss 收敛、定时采样图生成、`.safetensors` 落盘，以及在原生 ComfyUI `anima-base-t2i` 工作流中肉眼确认 LoRA 生效；
3. **早停与续训实测**：实测写入 `.pause_requested` 后从触发到当前 epoch 结束写盘退出所需耗时（据此定案轻炼丹配方每 epoch 的步数上限，确保不超优雅上传窗口），并实测 `--resume <state_dir>` 续训的 epoch/step 续接与剩余进度准确性；
4. **原生 WebUI 反代与精确鉴权协议**：实测 `fizgig.py --web --host 127.0.0.1 --port 8081` 经 Native SSH 端口转发与独立 Host/端口反代打开，**明确 Fizgig WebUI 的精确鉴权形态（HTTP Basic / Header Token / 表单登录签 Cookie）并冻结 `fizgig_proxy` 免密注入方案**，确认页面静态资源、实时日志流、Heatmaps 与 **Repair Studio** 预览/保存全功能正常；
5. **`prefs.json` 单文件模型库免下载注入**：验证预写入 `prefs.json` 指向本地 SSD 预热的 ComfyUI 单文件 `.safetensors` 后，原生 Fizgig WebUI 启动即识别模型就绪，无需重复从 HF 下载；
6. **同机双形态热切与显存回收**：验证同一台 Colab VM 上「Headless CLI 完成后原地拉起 `fizgig.py --web :8081`」及「空闲 `fizgig.py --web` 暂停释放显存 → 执行 Headless CLI → 恢复 WebUI」两种切换路径的显存释放干净度与 `prefs.json` 重载行为；
7. **T4 / L4 显存定案**：实测 Anima 在 T4（16GB）与 L4（24GB）上 `auto` / 显式精度档位下的显存峰值与采样显存峰值。

### 5.3 目标架构训练底模目录、来源策略与能力矩阵

对照 [native_presets.py](../../api/app/gpu/native_presets.py#L53-L160) 维护训练底模白名单 `TRAIN_BASE_MODEL_CATALOG`（严格区分训练用非蒸馏底模与蒸馏推理底模，全系复用单文件 `.safetensors`）。

- **与原生 ComfyUI 完全一致的底模获取与绑定策略**：
  - 用户可将训练底模（含 Krea-2 RAW、MOSS-Image Base、`--speed_lora`）通过既有模型库入口**导入 Google Drive**，或**仅绑定远端外链（不占 Drive 配额）**；
  - 远端 Colab 训练机预热底模时**默认采用 `external_first`（优先从外部链接 `range6` 并发直拉到本地 SSD，自动复用 `model_library.tokens()` 中已配置的 HF Token）**，若外链不可用且已入 Drive 则自动回退 Drive 下载，支持与原生 ComfyUI 相同的 `drive_first` / `external_first` 偏好设置。

| 架构 (`family`) | 阶段 | 训练用 DiT 底模（推荐） | 配套 TE / VAE | 最低 / 推荐 GPU | 服务端强制能力约束（`capabilities`） |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Anima** (`anima`) | P2 | `anima-base-v1.0.safetensors`（直接复用现有预设） | `qwen_3_06b_base.safetensors` + 配套 VAE | 最低 **T4** / 推荐 **T4 或 L4** | 1. T4 禁用原生 `bf16`，由 PoC 定案 `auto`/`fp16` 稳态精度；<br>2. 默认先分步执行 `cache_latents` + `cache_text` 预缓存 Latent/TE 卸载大组件，若启用在线动态 caption 增强则由能力矩阵自动联动关闭静态 TE 缓存 |
| **Krea-2** (`krea2`) | P3 | **Krea-2 RAW**（12B 非蒸馏原版；**轻模式禁止拿 `krea2_turbo_fp8` 直接裸训**，若需 Turbo 加速预览/训练须配套 `--speed_lora` / `--training_adapter`） | `qwen3vl_4b` + `qwen_image_vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. 强制先分步执行 `cache_latents` + `cache_text` 预缓存 Latent + 4B Qwen3-VL TE 后卸载；<br>2. L4（24GB）默认启用 `precision_mode="auto"`（INT8/NF4 + 自动 block-swap），禁止裸 `bf16` 全载 OOM；<br>3. 预览采样优先挂载 `--speed_lora` 降低采样显存与耗时 |
| **MOSS-Image** (`moss` → CLI `moss_image`) | P3 | **MOSS-Image Base**（5B 非蒸馏版；可选挂 SFT 权重仅用于预览，按 Fizgig 推荐管线配置） | `qwen3.5_9b` + `flux2-vae.safetensors` | 最低 **L4** / 推荐 **L4 或 A100** | 1. 强制先分步执行 `cache_latents` + `cache_text` 预缓存 9B Qwen3.5 TE 后释放显存，CLI `--family` 显式映射为 `moss_image`；<br>2. 启用 Fizgig 针对 MOSS-Image 的推荐时间步调度，收紧默认 epoch 上限防早熟过拟合 |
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
- **第 2 层（核心必填/常显区，8 项）**：数据集、训练底模（标明 `外链直拉` 或 `Drive 就绪`，支持一键绑外链）、产物名称与触发词、总 epoch（含预估总步数与单 epoch 预计耗时提示）与保存/采样间隔、验证采样提示词（1–4 条固定 Seed）、**Colab 计算账号（显式选号，复用 `AccountSelectOptions`）+ 目标 GPU（按显存门槛过滤 + 动态费率 CU 预估）**、**完成后实例策略（默认 `跑完即毁 save`，可选 `完成后保留 15/30/60 分钟 retain` 便于热切原生 Fizgig）**、安全护栏（可选单次 CU 软预算 + 安全硬时限上限，运行中可于实例中心随时续期）。
- **第 3 层（高级参数折叠区）**：`network_type`（`lora` / `lokr`）、`network_dim` / `network_alpha`、优化器与调度器、`resolution` / `batch_size` / `num_repeats`、`enable_dop`（DOP 防遗忘）、`precision_mode`（`auto` / `int8` / `nf4` / `fp16` / `bf16`）、`block_swap`、`save_state`。前后端共享同一份能力契约，提交时服务端二次强校验拒绝非法组合。

---

## 6. 双形态远端协议、同机热复用、生命周期与止损闭环

### 6.1 同池单实例热复用状态机与形态 A（`lora_train`）

`POOL_TRAINING` 对同一用户实行 **单实例槽位 + 进程级互斥按需热复用**（最多 1 台活跃 VM，同时最多 1 个活跃 `lora_train`）：
- 远端实例维护 `active_mode: "idle" | "headless" | "native_webui"`，两种形态共享 `/content/ai-studio/fizgig/`（锁定 `uv` venv + 本地 SSD 已预热的底模与数据集缓存）；
- **轻炼丹 → 原生 Fizgig 无缝热切**：当 `lora_train` 完成后，若用户设定了完成后保留策略（`retention_mode="retain"` 且 `idle_minutes > 0`，或运行中在实例中心临时改为保留），实例不立即销毁而转入 `retained_idle`；此时用户点击「在原生 Fizgig 中打开 / 送入 Repair Studio」，控制面向同一台 VM 下发切换指令——**零重装、零重下底模、数秒内拉起 `fizgig.py --web 127.0.0.1:8081` 并复用/建立 Native SSH 隧道**；
- **空闲原生 Fizgig → 轻炼丹热复用**：若当前存在同规格且 `training_active == false` 的 `fizgig_native` 实例，用户在轻炼丹面板发起新训练时，预检显式提供「0 等待复用当前炼丹热机」选项；确认后控制面挂起远端 8081 WebUI（释放 Repair Studio 等潜在显存占用，会话标 `suspended_for_headless`）→ 执行 Headless CLI → 训练结束后按策略销毁或恢复 `native_webui` 空闲态；
- **不同规格/不复用**：若新任务请求的 GPU 规格或显式计算账号与当前空闲热机不一致，需先显式释放当前空闲实例再分配新机（不静默同时开两台 `POOL_TRAINING` VM）。
- **开机初始分配接入全局抢卡（支持向上升配）**：新建独立 GPU 实例（非热复用）在开机拿到卡之前遇到上游繁忙/无卡等可重试失败时，接入既有 `allocation_retry.py` 全局自动排队抢卡（排队期间继续占用 `POOL_TRAINING` 单活跃槽位，取消时立即释放）；按全局 GPU 优先级表**仅允许向上升配**（如 T4 → L4 → A100，严禁降配至低于目标架构门槛的规格）；拿到实际 GPU 后同步持久化 `actual_spec` 与最终 `account_id`，并由 `FizgigBackend` 按**实际 GPU 规格**动态重算自适应参数（如 `precision_mode="auto"` 从 T4 `int8` 自动升为 L4/A100 原生 `bf16`、`block_swap="auto"`、预览采样与动态 CU 费率插值，同时保留 `manifest.json` 冻结的数据集与核心超参不变）。

```mermaid
stateDiagram-v2
    [*] --> allocate_gpu: 提交轻炼丹 (无同规格热机；开机失败走全局抢卡，可向上升配)
    [*] --> fetch_models: 复用同规格 retained_idle / 空闲原生热机 (挂起8081)
    allocate_gpu --> prepare_env: 分配独立 VM 成功 (按 actual_spec 动态重算 auto 精度/费率)
    prepare_env --> fetch_models: uv 锁定依赖安装 Fizgig
    fetch_models --> fetch_dataset: external_first + range6 补齐缺失底模到 SSD
    fetch_dataset --> cache_features: 按不可变 manifest.json 拉图并生成 dataset.toml
    cache_features --> train_loop: 分步执行 cache_latents + cache_text 预缓存
    train_loop --> graceful_stopping: 用户早停 / 温和熔断 / 单次预算 / 距硬时限缓冲 -> 写 .pause_requested
    train_loop --> finalize_normal: 达到目标 epoch (无早停/无熔断)
    graceful_stopping --> finalize_stopped: 优雅窗口内 epoch 边界存盘与上传全部核验完成
    graceful_stopping --> force_teardown: 优雅上传窗口到期截断 / 窗口期间触发余额底线或硬时限
    train_loop --> force_teardown: 余额底线强制熔断 / 到达绝对硬时限 / 用户强停
    finalize_normal --> retained_idle: 实例实时策略为 retain (且无熔断，可 5 秒热切原生 Fizgig 或续期)
    finalize_normal --> [*]: 实例实时策略为 save -> 核验产物 -> 释放 VM -> 发通知
    finalize_stopped --> retained_idle: 仅用户主动早停且实例实时策略为 retain (无熔断/无超预算)
    finalize_stopped --> [*]: 温和熔断 / 预算触发 / save 策略 -> 立即释放 VM -> 发通知
    retained_idle --> [*]: 空闲超时 / 用户手动释放
    force_teardown --> [*]: 立即强制释放 VM 止损 (保留上一已核验检查点)
```

### 6.2 形态 B：原生 Fizgig 交互工作台协议（`fizgig_native`，仅走 Native SSH）

复刻现有原生 ComfyUI 的成熟 Native SSH 隧道、鉴权反代与治理模型（**明确仅支持 Native SSH，不适配已半废弃的 Cloudflare Tunnel**）：

#### 1. 启动前免配置预置（Zero-Friction Bootstrap）
1. **环境安装（冷启 / 热切免重装）**：冷启时在 `/content/ai-studio/fizgig/venv` 中使用 `uv` 按锁定依赖安装指定 40 位 commit 的 `shootthesound/Fizgig`（跳过无用的桌面 `pywebview` 依赖）；热切复用已有 `POOL_TRAINING` 实例时直接跳过安装。
2. **底模与数据集预热（按本地缓存增量补齐）**：
   - 底模遵循与原生 ComfyUI 一致的 **`external_first`（默认外链直拉，复用 `model_library.tokens()` HF Token，失败且已入 Drive 则回退 Drive）** + `range6` 并发拉取至 `/content/ai-studio/fizgig/models/` 并校验 SHA-256（本地已存在同 SHA-256 文件则直接命中零重下）；
   - 选定数据集按快照拉取原图并落地同目录 `.txt` 与标准 `dataset.toml` 至 `/content/ai-studio/fizgig/datasets/<slug>/`；
   - 若用户是从已有检查点或模型库 LoRA 点「送入 Repair Studio 修丹」，自动将该 `.safetensors` 预拉至 `/content/ai-studio/fizgig/output_loras/imported/`。
3. **自动合成并锁定 `prefs.json`**：启动 `fizgig.py` 前，由 `train_worker.py` 写入锁定结构的 `prefs.json`（配置 `web_port = 8081`、各已选架构的 `dit`/`text_encoder`/`vae` 本地单文件路径、默认数据集与输出根目录 `/content/ai-studio/fizgig/output_loras/`、以及按当前 GPU 自动匹配的基础加速项），用户打开 WebUI 即可直接开训或进 Repair Studio，且 Studio 前端明示：**仅落在默认输出根目录内的产物会被 Sidecar 自动同步回 Drive**。

#### 2. 仅 Native SSH 隧道转发与独立 Host/端口鉴权反代（完整改造范围）
1. **仅走 Native SSH（无 Cloudflare Tunnel 降级）**：远端仅以 `python fizgig.py --web --host 127.0.0.1 --port 8081` 启动（结合控制面生成的一次性随机 `FIZGIG_PASSWORD`），绝不监听公网接口。若所选 Colab 账号返回 `NATIVE_SSH_FORBIDDEN (403)` 或 `NATIVE_SSH_UNSUPPORTED (404)`，直接返回清晰可操作错误，引导切换支持 Native SSH 的账号，**不降级或引入 Cloudflare Tunnel**。
2. **通用化 Native SSH 隧道基建（补齐既有强耦合点）**：
   - [native_connection.py](../../api/app/gpu/native_connection.py#L20-L35)：扩展 `NativeSshSessionRef` 携带 `service_kind`（`"comfy" | "fizgig"`）与 `remote_port`（`8188` / `8081`）；
   - [native_ssh.py](../../api/app/gpu/native_ssh.py#L81-L101)：泛化 `session_snapshot()` 放行 `POOL_TRAINING` + `fizgig_native` 租约；参数化 `forward_local_port(..., remote_port)`（`L319`）；**重写 `_refresh_idle()`（`L416-L443`）按 `service_kind` 分发探活逻辑**——对 `comfy` 沿用 `/queue` + `/studio_native/state`，对 `fizgig` 仅在控制面观测 `training_active == false` 且无活跃流时允许在 proxy token 临期前平滑轮换 SSH 隧道，彻底避免误调 ComfyUI `/queue` 报 404 导致长会话断连；
   - [native_relay.py](../../api/app/gpu/native_relay.py#L38-L42)：扩展内部中继仅放行 Fizgig 必要的健康探针路由；
   - [port_listeners.py](../../api/app/port_listeners.py#L52-L68) 与 [api_access.py](../../api/app/api_access.py#L216-L230)：`_DedicatedPortASGI` 按 `self.kind`（`"native"` vs `"fizgig"`）分别路由至 `dispatch_native_scope` / `dispatch_fizgig_scope`，支持独立端口环境变量 `LORA_FIZGIG_LISTEN_PORT`（`LORA_FIZGIG_PUBLIC_URL` 留空时启用本地独立端口模式，Docker 部署补充对应端口映射说明）。
3. **独立 Host / 端口反代（`fizgig_proxy.py`）**：
   - 优先支持独立子域名（`LORA_FIZGIG_PUBLIC_URL`）或本地独立端口（`LORA_FIZGIG_LISTEN_PORT`），延续 [native_proxy.py](../../api/app/native_proxy.py#L1-L5) 的 **零前端重写** 策略，完整支持流式响应、大文件上传与 WebSocket/SSE；
   - 严格鉴权：复用 Studio 会话鉴权与一次性交接令牌（handoff JTI），强校验 `current_user.id == session.owner_id`；转发至本地 SSH 端口时由网关规范 `Host: 127.0.0.1:8081` 并按 5.2 PoC 定案的协议自动注入一次性 `FIZGIG_PASSWORD`（免用户手抄密码）；
   - 活跃心跳打点：反代每次放行有效用户请求时，异步节流刷新 `fizgig_sessions.data.last_proxy_activity_at`（每 30 秒最多写库一次）。

#### 3. 控制面 ↔ Colab 远端 Wire Contract 与 Output Sync Sidecar
- **传输通道与轮询契约**：延续 [RUNTIME_PROTOCOL.md](../RUNTIME_PROTOCOL.md) 的受控 Jupyter/MCP 原子文件探针（轮询周期：训练中每 `5–10s`，原生空闲态每 `15s`；单次 `status.json` 严格控制在 `≤ 256 KiB`）：
  1. **增量指标与排错日志**：远端按单调 `metrics_seq` 增量回报 `loss_points`（控制面合并并降采样至最多 1000 点）与脱敏后 `tail_log`（最后 200 行，自动剥离 URL 查询串与令牌）；
  2. **缩略图远端预生成**：验证样图 `.png` 与热力图由远端 Sidecar 顺手生成 512px 去 EXIF WebP 缩略图（通常 `< 40 KiB`）随探针内联/分块回传 VPS 落盘 `train-sample-thumbs/`，原图直传 Drive，避免 VPS 回拉大图耗带宽；
  3. **上传与下载双通道凭据严格分离（绝不影响长跑回传 Drive）**：
     - **上传回传通道（6–12 小时任意长训稳定可用）**：Sidecar 往 Drive 回传 checkpoint / 样图 / `state/` **完全不依赖任何 Drive OAuth Access Token**，全程由控制面按单个文件签发 **Google Drive Resumable Upload Session URL**（天然仅限写入该新文件、不经 VPS 带宽直传 Google、遇 401/404/410 控制面随时重签续传）；
     - **下载预热通道（仅开机拉取阶段使用）**：优先走默认 `external_first` 直连 HF；需要从 Drive 拉数据集/底模时，有公网入口或经 SSH 反向通道时优先走控制面按 `job_id + file_id` 签名的只读流式下载端点；无公网入口的 Headless 受控 Worker 则仅按需使用 1 小时无 Refresh 的短期 `drive.file` token（超 45 分钟由控制面刷新）；**`fizgig_native` 在启动 `fizgig.py --web` 交互进程前必须彻底清空内存/磁盘上的任何 Drive Access Token，严禁暴露给交互 WebUI 进程**（后续长达数小时的训练产物回传全部走 Resumable Upload Session URL，完全不受影响）。
- **Output Sync Sidecar（零 Refresh Token 批量续传 + 本地盘与 Drive 配额防护）**：
  1. 定时扫描 `/content/ai-studio/fizgig/output_loras/` 下的 `.safetensors`、样图 `.png`、热力图与 `-state/` 代际目录（**原生 Fizgig 默认 `sync_state_enabled=false`，防误开全微调或高频存盘撑爆用户 Drive 配额，可在控制台显式勾选开启**）；单文件超 `LORA_FIZGIG_MAX_SYNC_FILE_MB`（默认 `4096 MiB`）时跳过自动同步并在前端告警提示；
  2. **防读半截保护**：文件尺寸与 `mtime` 连续两个探测周期稳定（且非 `.tmp`/`.partial`）后计算 SHA-256，按唯一 `file_key`（相对路径 + SHA-256）在 `status.json` 批量声明 `upload_requests`；
  3. **控制面批签去重与核验回收**：控制面先检查用户 Drive 剩余配额，按 `file_key` 去重签发目标 Drive 目录的 **Resumable Upload Session URL** 写回 `upload_grants.json`（严禁下发 Refresh Token；在途上传跨多个轮询周期不重复签发）；Sidecar 仅向白名单 Google 域名分块直传，遇 401/404/410 标记 `grant_expired` 触发控制面重建 Session URL；上传完毕回报 `drive_file_id`，控制面核验 Drive 侧 `size` 与 `sha256Checksum` 无误后落库 `train_checkpoints` 并回传 `synced_file_keys`；
  4. **动态磁盘余量与本地旧代际清理**：虽 Colab L4 等实例本地盘可达 ~240 GiB，仍实行启动前动态 `disk_usage` 校验（保留 ≥ `10 GiB` 安全余量）；Sidecar 收到 `synced_file_keys` 确认回执后，自动清理远端本地早于最新一代的已同步 `-state/` 目录，确保长跑多次存盘绝不 `ENOSPC`。

### 6.3 任务驱动生命周期、实例中心统一续期、保活与止损契约（阶段 2 必落地）

精确衔接 [cu_guard.py](../../api/app/gpu/cu_guard.py#L263-L310)、[instances.py](../../api/app/gpu/instances.py#L1528-L1593)、[ccu.py](../../api/app/gpu/ccu.py#L556-L570)、[recovery.py](../../api/app/gpu/recovery.py) 与 [scheduler.py](../../api/app/gpu/scheduler.py)：

1. **任务驱动生命周期 + 灵活保留 + 实例中心统一续期**：
   - **活跃任务驱动（不按空闲误杀）**：炼丹属长周期任务，只要实例上存在运行中的 `lora_train` 或 `fizgig_native` 内 `training_active == true`，**不触发空闲超时回收**；
   - **完成后灵活保留**：轻炼丹提交时支持选择完成后策略——默认 **跑完即毁（`save`，`idle_minutes=0`）**，亦可选 **完成后保留（`retain`，`idle_minutes=15/30/60`，上限 `LORA_TRAIN_MAX_POST_IDLE_MINUTES=60`）**，完成后实例进入 `retained_idle` 态供 5 秒热切原生 Fizgig 或继续复训；
   - **无缝复用「监控 → 实例中心」统一续期（`PATCH /api/gpu/instances/{instance_id}/retention`）**：
     - 扩展 `InstanceService.retention()` 及任务完成路径（[instances.py:1355-1445](../../api/app/gpu/instances.py#L1355-L1445)）支持 `POOL_TRAINING`：
       - **权威源优先级反转（修复现有完成路径覆盖问题）**：现有代码在 `L1359` / `L1426` 优先读取不可变的 `job.execution_policy`，会覆盖运行中改过的保留策略；**对 `POOL_TRAINING` 强制改为以 `instance.data.retention_mode` / `instance.data.retain_idle_minutes` 为唯一权威源**（仅在无熔断、无预算耗尽且未触发优雅窗口超时截断时才允许进入 `retained_idle`）；
       - **运行中随时改策略**：即使发单时选了「跑完即毁」，训练中途看效果不错可随时在实例中心或炼丹状态条将其改为「完成后保留 30 分钟」；
       - **空闲态续期**：在 `retained_idle` 或 `fizgig_native` 空闲倒计时期间，随时以 `extend_mode="extend"` 追加保留分钟数；
       - **动态延长安全硬上限**：`max_runtime_minutes`（默认 `360` 分钟）作为防失控安全兜底上限而非写死配额；当长训练比预期耗时更久时，用户在实例中心续期弹窗勾选 **`extend_hard_deadline=true`** 即可动态拉长 `hard_deadline_at`（不超过 Colab 物理上限）并同步顺延 `soft_deadline_epoch = hard_deadline_epoch - lead_minutes`。
2. **接入项目既有开机全局抢卡与成熟保活体系（开机 `allocation_retry` + 运行中 L0/L1/L2，不自动 L3）**：
   - **开机初始分配全局抢卡（仅限拿卡前，可向上升配）**：在 [allocation_retry.py](../../api/app/gpu/allocation_retry.py#L291-L420) 的 `is_retry_eligible_job()` 中将 `POOL_TRAINING` 纳入抢卡白名单（仅限新建独立 GPU 实例、且 `allocation_confirmed_ready != True`、非热复用路径）；在 `build_candidate_specs()` 中对 `POOL_TRAINING` 实行**仅向上升配**策略（`[initial_spec, *higher_specs_from_global_gpu_pool]`，过滤低于架构最低显存门槛的规格）；遵循既有账号边界——显式选号仅在该账号重试不跨号、自动选号可轮换候选账号、`fizgig_native` 叠加 `native_ssh` 账号过滤并将 `NATIVE_SSH_FORBIDDEN`/`UNSUPPORTED` 归入 `account_fatal`；每次升配成功拿到卡后写回 `actual_spec` 并由 `FizgigBackend` 按实卡重算 `auto` 精度/`block_swap`/费率（如 T4 `int8` 升配 L4 自动切原生 `bf16`）；排队抢卡期间同样占用 `POOL_TRAINING` 单活跃槽位并支持随时取消；
   - **L0（控制面活跃保活）**：为 `POOL_TRAINING` 实例（运行中或保留空闲期）开启与 `POOL_NATIVE` 同等的控制面活跃态 TFE `keep-alive` 心跳；
   - **L1 / L2（同机守护自愈）**：`train_worker.py` 内嵌同机看门狗——`fizgig_native` 模式下对 `fizgig.py --web` 异常闪退（非 OOM/非确定性参数错）与 Output Sync Sidecar 异常执行有上限的 L1/L2 同机拉起；
   - **不做自动 L3 跨机换卡**：一旦开机就绪进入训练/交互阶段，仍严禁无人值守自动跨机换卡（防止长训失控烧 CU）；当 Colab 物理 VM 在运行中被意外抢占/回收（`runtime missing`）时，调度器检查 `latest_verified_state_epoch`——存在已核验代际状态则迁移为 `interrupted_resumable` 并推 Telegram P1 通知供一键续训（P2 即开放 Anima 基础 `--resume` 闭环），尚无已核验状态则迁移为 `failed`。
3. **CU 账本与同 VM 热复用下的单次负载预算切段**：
   - 在 [ccu.py](../../api/app/gpu/ccu.py#L556-L570) 的 `_kind()` 中新增识别 `lora_train`、`fizgig_native`、`dataset_caption` 独立会话类别；
   - 鉴于 [ccu.py:690](../../api/app/gpu/ccu.py#L690) 按 `instance-lifetime:{instance.id}` 整台 VM 建账，在方案 C 同一 VM 热复用跑多轮训练/交互时，每轮 `train_run` 与 `fizgig_session` 启动时必须在事务内记录 **`cu_baseline_at_start`**（当前该实例累计分摊 CU）；单次任务的 **`max_cu_budget` 软预算严格按 `当前实例分摊 CU（含未结算时长 × 动态费率插值） - cu_baseline_at_start` 的本轮增量判定**，既不受同账号并发原生 ComfyUI 干扰，也不把同一 VM 上一轮训练或空闲期的消耗错算进下一轮。
4. **四级止损硬优先级（高位永远抢占低位）**：
   - **P0（最高，立即强停）**：**余额底线强制熔断**、**到达绝对硬时限 `hard_deadline_epoch`**、**用户显式点击「立即强停」** → 无论处于训练、交互还是优雅存盘上传阶段，立刻终止远端进程并强制释放 VM 止损，保留上一个已核验的 `ready` 检查点。
   - **P1（优雅存盘与收尾窗口）**：**用户点击「保存并早停 / 安全关闭会话」**、**今日 CU 上限温和熔断**（在 `cu_guard.py` 中对 `POOL_TRAINING` 专设分支：立即置 `stop_control.requested_mode="save_and_stop"`，绝不傻等自然跑完）、**触及单次 CU 软预算**、**到达 `soft_deadline_epoch = hard_deadline_epoch - LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES`**：
     - 若正在运行训练/缓存子进程（`training_active == true`）：Worker 向当前输出目录写入 `.pause_requested` 触发 epoch 边界安全存盘 + 完整同步至 Drive；
     - 若为原生 Fizgig 空闲交互态（`training_active == false`）：先向前端/会话广播 `draining` 提示并把在途新文件同步完 Drive，随即收尾退出。
   - **P2（优雅上传窗口封顶）**：进入 `stopping` / `draining` 后，计算 `grace_deadline_epoch = min(now + LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS, hard_deadline_epoch)`（默认 `360` 秒 / 6 分钟）。若窗口内完成存盘并全部核验上传，按策略释放 VM；**若窗口到期仍未结束（例如单 epoch 过长或 Drive 故障卡死），调度器直接强制释放 VM 止损**，未核验完成文件标 `upload_aborted`，确保上一个已核验 `ready` 检查点完好无损。
   - **P3（空闲自动回收）**：当且仅当 **无活跃训练/缓存子进程（`training_active == false`）** 且 **`retained_idle` 倒计时到期，或 `fizgig_native` 距离 `last_proxy_activity_at` 超过实例 `retain_idle_minutes`（默认 `15` 分钟，可在实例中心续期）** 时，自动触发一次最终产物同步并优雅销毁 VM（叠加远端 20 分钟控制面失联自保 `unassign()`）。
5. **持久化停止指令与控制面重启幂等**：
   - 停止意图持久化于 `train_runs.data.stop_control`（含 `requested_mode`、`requested_reason`、`requested_at`、`grace_deadline_epoch`、`ack_at`）；
   - 调度器每次轮询检查到 `requested_mode != None` 且 `ack_at == None` 时，幂等重投远端 `control.json`（含唯一 `command_id`），直到 Worker 回传 `ack_command_id`；VPS 重启后无缝续投并严格执行各截止时间回收。

### 6.4 续训输入冻结、状态代际提交与产物闭环

1. **不可变输入冻结（`manifest.json`）**：
   - `lora_train` 创建时冻结所有 `included=true` 且 `state="ready"` 条目的 `item_id`、`drive_file_id`、`sha256`、`filename`、最终生效 `caption`、底模清单、Fizgig commit 与完整配置至 `training-runs/<run_id>/manifest.json`；
   - 被活跃或可续训 run 引用的原图条目删除时仅置 `soft_deleted` 并保留 Drive 文件，直至引用全部解除。
2. **代际目录原子提交与引用锁（绝不覆写 `latest`）**：
   - Fizgig 产出的 `<name>-NNNNNN-state/` 目录按代际上传至 Drive `state/epoch-<NNNNNN>/`（附带 `state_manifest.json` 列出所有文件及 SHA-256）；
   - 控制面逐一核验大小与校验和无误后，才原子追加 `verified_states` 并切换 `latest_verified_state_epoch`；**仅保留最新 1 代已核验状态**（切换期最多 2 代并存），并在异步清理更老代际前在事务内校验该代际未被任何活跃/排队子 `train_run.data.pinned_state_folder_id` 锁定。
3. **显式续训（P2 随 Anima 一并落地，不走自动无人 L3 换机）**：
   - 中断后标记 `interrupted_resumable` 并推 Telegram **P1**，由用户显式点击「从最新已核验状态续训」调用 `POST /api/gpu/train/runs/{run_id}/resume`：在同一事务内校验 `latest_verified_state_folder_id` 有效且将其写入子 `train_run.data.pinned_state_folder_id`（引用锁定，防止子任务排队期间源状态被清理）、派生新 `train_run`（`parent_run_id = 原 run_id`、独立 `cu_baseline_at_start`），远端拉回该代际目录并以 `--resume` 接续训练（可顺便调大 `max_train_epochs` 延训）。
4. **网格挑丹、两段式可恢复入库、送入修丹与独立清理边界**：
   - **网格挑丹**：详情页展示 `Checkpoint × 验证提示词` 二维矩阵（含 Repair Studio 导出版本与可选热力图预览）及 Loss 曲线；
   - **两段式可恢复入库（`POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote`，强制 `Idempotency-Key`）**：
     - 步骤 A（仅复制，绝不 move）：Drive 内复制至 `models/by-sha256/<prefix>/<sha256>`，校验 `.safetensors` 魔数头、大小与校验和；
     - 步骤 B（幂等提交 DB）：事务写入 `gpu_model_library`（**对齐 [model_library.py:229-262](../../api/app/gpu/model_library.py#L229-L262) 实际字段**：`model_type="loras"`、`relative_path`、`filename`、`drive_account_id`、`drive_file_id`、`sha256`、`size`、`state="ready"`、`architecture=run.arch`、`trigger_words=[run.trigger_word]`、`source_kind="studio_training"`、`training_run_id=run_id`）并置 `train_checkpoints.state="promoted"`；步骤 A 成功而 B 失败时，相同 `Idempotency-Key` 重试直接复用已核验对象完成提交；
   - **一键送入 Repair Studio 修丹**：在任意已就绪检查点或已入库 LoRA 卡片点击「在原生 Fizgig 中精修」，自动以该 LoRA + 对应底模为初始挂载拉起 `fizgig_native` 会话，修完另存的新 `.safetensors` 自动回传至新/关联 `train_run` 供再次挑丹入库；
   - **独立且默认不勾选的显式清理（`POST /api/gpu/train/runs/{run_id}/cleanup-artifacts`）**：
     - 活跃训练/活跃原生会话，或存在被子 `train_run` 引用的续训状态时直接返回 `409 Conflict`；
     - 仅清理未 `promoted` 的中间检查点与未被引用的代际 `state/`，永久保留样图记录与已入库模型库文件。

---

## 7. 后端模块划分、HTTP API 契约与权限口径

### 7.1 后端模块规划

| 模块路径 | 阶段 | 职责说明 |
| :--- | :---: | :--- |
| `migrations/versions/0017_lora_datasets.py` | P1 | 新增 `train_datasets`、`train_dataset_items`、`train_dataset_imports`、`train_caption_runs`（含 `idempotency_key` 局部唯一索引） |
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
- [api/app/gpu/account_lifecycle.py](../../api/app/gpu/account_lifecycle.py#L55-L108)：在 `_inventory()` 存储绑定清单中，P1 纳入未删除 `train_datasets` 计数，P2 纳入未清理 `train_runs` 与活跃 `fizgig_sessions` 计数，覆盖存储账号切换、换绑、归档、删除与断连恢复；
- [api/app/gpu/instances.py](../../api/app/gpu/instances.py#L28-L74)、完成路径（`L1355-L1445`）& `retention()`（`L1528-L1593`）：新增 `POOL_TRAINING = "training"`，强制单用户单活跃槽位与 `active_mode` 进程互斥；完成路径对 `POOL_TRAINING` 强制以 `instance.data` 的实时保留策略为唯一权威源（不让旧 `job.policy` 覆盖运行中续期修改）；扩展 `retention()` 支持完成后保留、空闲续期与 `extend_hard_deadline`；
- [api/app/gpu/allocation_retry.py](../../api/app/gpu/allocation_retry.py#L291-L420)：扩展 `is_retry_eligible_job()` 纳入 `POOL_TRAINING`（仅新建独立 GPU 实例开机分配阶段，排除热复用），扩展 `build_candidate_specs()` 为 `POOL_TRAINING` 启用按全局 GPU 优先级表**仅向上升配**与架构显存门槛过滤，并对 `fizgig_native` 复用 `native_ssh` 账号过滤；升配拿卡后回写 `actual_spec` 供 `FizgigBackend` 动态重算 `auto` 精度/`block_swap`/费率；
- [api/app/gpu/drive_usage.py](../../api/app/gpu/drive_usage.py#L30-L166) & [api/app/gpu/drive_storage_governance.py](../../api/app/gpu/drive_storage_governance.py#L1279-L1287)：新增 `train_datasets` / `train_runs` 独立存储分类，将 `datasets` 与 `training-runs` 加入 `protected_roots` 防止 `studio_other_cleanup` 误删，并在模型引用分析中纳入活跃/可续训训练底模；
- [api/app/gpu/native_connection.py](../../api/app/gpu/native_connection.py#L20-L35)、[api/app/gpu/native_ssh.py](../../api/app/gpu/native_ssh.py#L81-L443) & [api/app/gpu/native_relay.py](../../api/app/gpu/native_relay.py#L38-L42)：通用化 `NativeSshSessionRef`（携带 `service_kind` / `remote_port`）、`session_snapshot()` 与按服务区分的 `_refresh_idle()` 探活，仅走 Native SSH（不适配 CF 隧道）；
- [api/app/port_listeners.py](../../api/app/port_listeners.py#L52-L68) & [api/app/api_access.py](../../api/app/api_access.py#L216-L230)：`_DedicatedPortASGI` 按 `self.kind` 分发 `native` / `fizgig` 独立本地端口监听，扩展网关匹配支持 `kind="fizgig"`；
- [api/app/gpu/ccu.py](../../api/app/gpu/ccu.py#L556-L570) & [api/app/gpu/cu_guard.py](../../api/app/gpu/cu_guard.py#L263-L310)：`ccu._kind()` 识别 `lora_train` / `fizgig_native` / `dataset_caption`，提供单实例分摊 CU 预算判定；`cu_guard` 对 `POOL_TRAINING` 区分 `soft` 温和熔断（立即下发 `save_and_stop`）与 `hard` 余额底线强制熔断（抢占一切立即强停释放）；
- [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py) & [api/app/gpu/scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)：新增 `dataset_caption` 确认游标同步、`lora_train` 与 `fizgig_native` 停止指令重投、热复用切换、批签上传会话、Drive 只读短令牌刷新、空闲/硬时限仲裁、L0 TFE 保活与意外抢占转 `interrupted_resumable`；
- [api/app/gpu/runtime_worker.py](../../api/app/gpu/runtime_worker.py)：注册受控模块 `caption_batch_worker.py` 与 `train_worker.py`；
- [api/app/gpu/model_library.py](../../api/app/gpu/model_library.py#L115-L262)：新增 `copy_and_register_from_drive_file(...)`（仅复制不 move，核验后幂等落库 `model_type="loras"` `ready`）；存在数据集或活跃/可续训 run 时锁定存储账号切换；
- [api/app/local_storage.py](../../api/app/local_storage.py#L49-L58)、[api/app/telegram_notify.py](../../api/app/telegram_notify.py) & [api/app/main.py](../../api/app/main.py#L90-L171)：本地缩略图清理、P1 通知、分片上传路由体长控制与路由/反代挂载（在途分片与解包作业统一由 `watchdog` 基于 `expires_at` / `lease_until` 回收，避免多进程重启互删）。

### 7.2 核心 HTTP API 契约

全部端点要求 `current_user` 登录鉴权与 `owner_id` 严格归属校验；涉及算力派发、异步导入、会话开关、入库与清理的写接口强制要求 `Idempotency-Key`（对应数据库级局部唯一索引）。**用户设置里的「显示炼丹工作台」开关仅控制前端入口显隐，不在后端拒绝正常鉴权后的炼丹 API 请求**（运维级总开关仍可通过 `LORA_TRAINING_ENABLED` 控制）。

| 分类 | 方法与路径 | 说明 |
| :--- | :--- | :--- |
| **数据集管理** | `GET/POST /api/gpu/train/datasets` | 列表 / 创建数据集 |
| | `GET/PATCH/DELETE /api/gpu/train/datasets/{id}` | 详情（含分页图、词频、体检）/ 修改 / 删除（受引用条目软删保护） |
| | `POST /api/gpu/train/datasets/{id}/import/gallery/preview` | 作品库导入预检（识别同账号 vs 跨账号条目与传输策略） |
| | `POST /api/gpu/train/datasets/{id}/import/gallery` | 执行作品库导入（同号 `files.copy`，跨号受控流式转发或按配置拒绝） |
| | `POST /api/gpu/train/datasets/{id}/import/files` | 本地多图上传（含 EXIF 方向矫正、RGBA 合成策略与动图拒绝） |
| | `POST /api/gpu/train/datasets/{id}/import/zip/init` | 幂等初始化大 ZIP 分片异步导入作业（校验总大小与临时盘空间） |
| | `PUT /api/gpu/train/datasets/{id}/import/zip/{import_id}/chunks/{idx}` | 上传单个 ZIP 分片（≤ 64 MiB，支持断片重试） |
| | `POST /api/gpu/train/datasets/{id}/import/zip/{import_id}/complete` | 提交异步解包与 Drive 导入，配合 `GET/DELETE .../imports/{import_id}` 查进度或取消 |
| | `PATCH /api/gpu/train/datasets/{id}/items/{item_id}` | 更新单图标注或 `included`（校验乐观锁 `expected_version`） |
| | `POST /api/gpu/train/datasets/{id}/items/batch-caption-edit` | 批量触发词前置 / 删除高频词 / 查找替换 / 排除（逐条递增 `version`） |
| | `GET /api/gpu/train/datasets/{id}/items/{item_id}/thumb` | 获取 400px 私有 WebP 缩略图 |
| | `POST /api/gpu/train/datasets/{id}/export-zip` | 受控并发流式导出标准 ZIP（图片与 `.txt` 同目录 + `dataset.toml`） |
| **批量打标** | `POST /api/gpu/train/datasets/{id}/caption/preview` | 预检待标项、返回候选算力列表（独立 CPU/T4 vs 空闲 `native` 借用）与推荐 |
| | `POST /api/gpu/train/datasets/{id}/caption/jobs` | 幂等提交 `dataset_caption` 作业（支持续跑未确认项） |
| | `GET /api/gpu/train/caption/runs/{run_id}` | 查看批量打标进度、已确认数、人工编辑冲突项列表与脱敏尾部日志 |
| | `POST /api/gpu/train/caption/runs/{run_id}/resolve-conflicts` | 解决批量打标与人工编辑冲突项（采用新标或保留人工版） |
| | `POST /api/gpu/train/caption/jobs/{job_id}/cancel` | 取消在途批量打标（保留已确认落库结果并释放实例/围栏） |
| **轻炼丹托管** | `GET /api/gpu/train/recipes` | 返回 6 套配方、训练底模目录（支持外链优先）与按 `arch × gpu` 生成的 `capabilities` 矩阵 |
| | `POST /api/gpu/train/runs/preview` | 二次校验参数与互斥约束、显式账号/同规格热机复用检测、单 epoch 耗时与动态 CU 预估 |
| | `POST /api/gpu/train/runs` | 幂等冻结 `manifest.json` 并提交 Headless `lora_train`（支持指定账号、完成后保留策略与复用空闲热机） |
| | `GET /api/gpu/train/runs` & `GET /api/gpu/train/runs/{run_id}` | 列表与详情（8 阶段状态、止损状态、Loss 曲线、脱敏 `tail_log`、检查点/样图/热力图） |
| | `POST /api/gpu/train/runs/{run_id}/stop` | 幂等持久化停止指令（`save_and_stop` 写 `.pause_requested` 或 `force_abort`） |
| | `POST /api/gpu/train/runs/{run_id}/resume` | 幂等从 `latest_verified_state` 派生新 `train_run` 续训 |
| **原生 Fizgig 工作台** | `POST /api/gpu/train/fizgig/sessions/preview` | 预检显式账号、挂载数据集/底模/待修 LoRA、是否可热复用当前 `retained_idle` 实例与动态 CU 费率 |
| | `POST /api/gpu/train/fizgig/sessions` | 幂等启动或热切 `fizgig_native` 会话（同步创建/关联 `train_run`，仅走 Native SSH） |
| | `GET /api/gpu/train/fizgig/sessions/active` & `GET /api/gpu/train/fizgig/sessions/{id}` | 查询会话状态、SSH 隧道就绪态、训练中/空闲倒计时与 Sidecar 已同步产物数 |
| | `POST /api/gpu/train/fizgig/sessions/{id}/handoff` | 签发一次性短时交接令牌，返回可直接打开原生 Fizgig WebUI 的鉴权入口 URL |
| | `POST /api/gpu/train/fizgig/sessions/{id}/close` | 优雅关闭（若在训先写 `.pause_requested` 同步完再毁机；支持 `force=true` 强停） |
| **实例续期（复用既有）** | `PATCH /api/gpu/instances/{instance_id}/retention` | 统一调整 `POOL_TRAINING` 完成后保留策略、空闲倒计时续期（`extend_mode="extend"`）与延长硬时限（`extend_hard_deadline=true`） |
| **产物入库与清理** | `GET /api/gpu/train/runs/{run_id}/samples/{ckpt_id}/{prompt_idx}/thumb` | 获取验证样图或热力图缩略图 |
| | `POST /api/gpu/train/runs/{run_id}/checkpoints/{ckpt_id}/promote` | 幂等入库（仅复制核验后提交模型库 `model_type="loras"` `ready`，不隐式清理） |
| | `POST /api/gpu/train/runs/{run_id}/cleanup-artifacts` | 显式独立清理未入库中间检查点与未被引用的代际 `state` |

---

## 8. 前端 UI 样式体系、信息架构与交互流设计

### 8.1 视觉规范与组件复用原则
- **沿用既有黑白极简设计语言**：严格使用 [styles.css](../../web/src/styles.css#L1-L64) 的 CSS 变量（`--bg`、`--card/--card-2/--card-3`、`--line/--line-strong`、`--primary/--on-primary`、`--workspace-accent`、`--warning`、`--danger`），全量兼容暗色与 `[data-theme="light"]` / `system` 亮色主题。
- **独立 CSS Modules**：新增 `web/src/components/TrainStudio.module.css`（及必要子模块 CSS），**不再继续向 227 KB 的 `gpu.module.css` 追加新大块样式**。
- **最大化复用既有成熟组件**：
  - 基础原语：`Card`、`Segmented`、`InfoTip`（[ui.tsx](../../web/src/components/ui.tsx)）、`ConfirmDialog`、`ToastStack`；
  - 算力与监控：`AccountSelectOptions`（显式选 Colab 计算账号）、`WorkflowGpuSelection`（GPU 规格与动态 CU 费率）、`StageTimelineBar`（8 阶段炼丹时间轴）、`RuntimeTelemetryCard`（VRAM/RAM/SSD 遥测条）、`InstanceCenter` 统一续期弹窗；
  - 标注与看图：`TagCapsuleEditor`（高频词胶囊删除/标签编辑）、`GalleryViewer`（挑丹矩阵样图与热力图灯箱放大对比）、纯 SVG Loss 折线图（同 `CuDailyChart` 轻量风格，不引入重型图表库）。

### 8.2 导航入口与「默认隐藏」前端偏好开关
1. **独立一级 Tab（桌面 + 移动统一）**：在 [route-state.ts](../../web/src/lib/route-state.ts#L1-L94) 与 [App.tsx](../../web/src/App.tsx#L73-L82) 新增一级 Tab **`炼丹`**，路由统一采用：
   - `#/train/datasets`：**数据集工作台**；
   - `#/train/runs`：**轻炼丹任务与产物库**；
   - `#/train/fizgig`：**原生 Fizgig 工作台**。
2. **默认关闭的前端入口开关**：
   - 在「设置 → 常规（`#/settings/general`）」新增用户偏好开关 **「显示炼丹工作台（进阶功能）」**，**默认关闭（`false`）**；
   - 关闭时：桌面顶栏与移动底栏隐藏「炼丹」Tab，且作品库隐藏「加入数据集」快捷动作，保持普通生图用户界面简洁；开启后立即展示完整入口；
   - **权限边界**：该开关**仅控制前端 UI 入口可见性，不在后端做任何能力限制**（若用户通过直接 URL 访问或调用 API，后端正常按登录态与 `owner_id` 放行）。

### 8.3 炼丹工作台四块核心页面布局
1. **顶部常驻「炼丹算力状态条」（跨 3 个子视图共享）**：
   - 紧凑单行发丝框卡片，展示当前唯一 `POOL_TRAINING` 实例槽位状态（无实例 0 CU / 轻炼丹 Epoch 进度 / 原生 Fizgig 就绪与空闲倒计时 / `retained_idle` 热保留倒计时）、账号与 GPU 规格、实时 CU 消耗，以及快捷操作按钮（「打开原生 Fizgig ↗」「续期 / 改保留」「保存早停」「安全释放」）。
2. **视图 1：数据集工作台（`#/train/datasets`）**：
   - **列表态**：3–4 列网格卡片（2×2 拼图封面 + 架构徽标 + 图数/已标比例条 + 体积 + 快捷新建/导出）；
   - **详情态（桌面左密集网格 + 右侧检查器，移动单栏 + 底部抽屉）**：顶部动作条（触发词 + `keep_tokens`、作品库/本地多图/ZIP 分片上传三按钮、白色主按钮「Colab 批量打标」、次按钮「导出 ZIP」、体检与冲突提醒条）；可折叠词频 TOP 胶囊云条；400px WebP 缩略图网格，点击单图在右侧精修 `caption` 或二选一解决批量打标冲突。
3. **视图 2：轻炼丹面板与产物库（`#/train/runs`）**：
   - **新建炼丹表单（三层渐进披露卡片）**：第 1 层 2×3 配方单选卡（附跳转原生 Fizgig 提示）→ 第 2 层核心常显卡（数据集、底模外链/Drive 状态、产物名/触发词、Epoch 与步数换算、验证 Prompt、显式 Colab 账号 + GPU 规格 + CU 预估、完成后策略 `跑完即毁 / 短保留 N 分钟`、软预算与安全硬上限；若检测到同规格空闲热机显示「0 等待热复用」提示）→ 第 3 层原生折叠卡高级参数（不合法组合置灰并挂 `InfoTip`）；
   - **运行与挑丹详情态**：顶部 `StageTimelineBar` + `RuntimeTelemetryCard` + 止损按钮（「保存并早停」/「立即强停」）+ 快捷「续期/改保留」；中部纯 SVG Loss 曲线 + 可折叠脱敏尾部日志；下部 **Checkpoint × Sample Prompt 二维挑丹矩阵**（标明 `轻炼丹 / Repair Studio / 原生训练` 与 `lora_name` 分组，样图点开 `GalleryViewer` 对比，行尾提供「入库模型库」「送入 Repair Studio」「从此代续训」，底部独立提供默认不勾选的「清理未入库中间产物」）。
4. **视图 3：原生 Fizgig 工作台（`#/train/fizgig`）**：
   - **严格对标 [NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)**：主控卡选择显式 Colab 计算账号、GPU 规格、空闲回收预设（`5 / 15 / 30 / 60m`）、开机预挂载清单（数据集 + 架构底模 + 可选待修 LoRA）及「同步 `-state/`（默认关）」开关；未开机显示「预检并启动原生 Fizgig」，存在 `retained_idle` 热机时显示 **「5 秒热切至原生 Fizgig（免重装/免重下底模）」**，就绪后提供白色主按钮 **「新标签打开原生 Fizgig ↗」**、实时 Sidecar 同步计数与下方实时同步产物一键入库列表。
5. **跨页联动**：[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx)（前端开关开启时）支持多选加入数据集；[JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 筛选增加 `打标 / 轻炼丹 / 原生 Fizgig`；[InstanceCenter.tsx](../../web/src/components/InstanceCenter.tsx) 支持展示 `training` 池标签并直接对炼丹实例进行保留策略修改、空闲续期与延长硬时限；顶栏 `GpuStatusPopover` 展示 `training` 池状态；挑丹入库后快捷跳转 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx) 试用。

---

## 9. 安全边界与新增环境变量

### 9.1 安全清单
- **Drive 最小权限与零长效凭据外泄**：仅需既有 `drive.file` 权限；Colab VM（无论轻模式还是原生 Fizgig 模式）永不接触 Refresh Token，上传仅限白名单 Google 域名与控制面代签的 Resumable Session URL；
- **原生 Fizgig 隔离与鉴权**：`fizgig.py --web` 仅绑定回环 `127.0.0.1:8081`，**仅经主机公钥锁定的 Native SSH 隧道**与 Studio 鉴权反代访问，严格绑定 `owner_id`，并支持 `LORA_FIZGIG_NATIVE_ENABLED` 独立关闭；
- **ZIP 分片、Drive 存储治理与跨号流式防护**：严格防 Zip Bomb、路径穿越、符号链接与动图上传；大 ZIP 分片落盘与重启孤儿目录自动清理；`datasets/` 与 `training-runs/` 纳入 `0016` `protected_roots` 防残留清理误删；跨账号作品导入仅走受控流式转发（零落盘、限单次数量与并发）；
- **轻模式零 Shell 注入与日志脱敏**：`train_worker.py` 与 `caption_batch_worker.py` 全部使用参数数组（`shell=False`），文本内容仅写入 TOML/JSON 数据文件；`tail_log` 回传前剥离所有查询串与凭据；
- **权重与校验**：仅放行通过 `.safetensors` 魔数头与 SHA-256 校验的产物入库模型库。

### 9.2 新增环境变量（`.env.example` & `api/app/config.py`）

> 注：前端是否默认显示「炼丹」入口由用户设置中的前端偏好开关控制（默认关，仅控 UI 入口）；下表环境变量用于服务端运维配置与安全上限控制。

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LORA_TRAINING_ENABLED` | `1` | 服务端运维级总开关（默认 `1`；设为 `0` 时服务端全局禁用炼丹路由） |
| `LORA_FIZGIG_NATIVE_ENABLED` | `1` | 原生 Fizgig 交互工作台独立开关（`0` 仅保留轻炼丹 Headless 模式，关闭 8081 反代） |
| `LORA_FIZGIG_COMMIT` | `<pinned-40-sha>` | 经 PoC 验收锁定的 `shootthesound/Fizgig` 40 位 commit SHA |
| `LORA_FIZGIG_PUBLIC_URL` | `""` | 原生 Fizgig 独立反代域名（如 `https://fizgig.example.com`；留空时使用本地独立端口） |
| `LORA_FIZGIG_LISTEN_PORT` | `0` | 原生 Fizgig 本地独立反代端口（`0` 关闭；如 `8791`，由 `PortListenerManager` 托管，Docker 需同步映射） |
| `LORA_FIZGIG_IDLE_RETENTION_MINUTES` | `15` | 原生 Fizgig 无训练且无代理访问时的默认空闲自动回收分钟数（`5..60`） |
| `LORA_TRAIN_MAX_POST_IDLE_MINUTES` | `60` | 轻炼丹完成后保留（`retained_idle`）单次可选最大分钟数（实例中心可按需续期） |
| `LORA_TRAIN_MAX_RUNTIME_MINUTES` | `360` | 单次炼丹/原生会话默认安全硬时限上限（分钟，`30..720`，运行中可在实例中心勾选 `extend_hard_deadline` 延展） |
| `LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES` | `10` | 距安全硬时限提前触发 `.pause_requested` 的缓冲分钟数 |
| `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS` | `360` | 进入优雅停止后的存盘上传截止窗口上限（秒），超时强收 VM |
| `LORA_FIZGIG_MAX_SYNC_FILE_MB` | `4096` | Sidecar 单文件自动回传 Drive 的体积上限（MiB，防原生全微调误传撑爆配额） |
| `LORA_TRAIN_ENV_CACHE_ENABLED` | `0` | **首版默认关闭** Drive 可执行 `venv` 缓存（待锁文件/ABI/校验契约完备后再评估） |
| `LORA_DATASET_MAX_IMAGES` | `500` | 单数据集最大图片数 |
| `LORA_DATASET_MAX_ZIP_MB` | `2048` | 本地 ZIP 分片导入单包体积上限（MiB） |
| `LORA_DATASET_UPLOAD_CHUNK_MB` | `64` | 本地 ZIP 分片上传单片体积上限（MiB，适配 `main.py` 与前置反代 100 MiB 限制） |
| `LORA_DATASET_MAX_EXPORT_MB` | `4096` | 标准 ZIP 导出单包体积上限（MiB）与临时盘预算基线 |
| `LORA_DATASET_EXPORT_MAX_CONCURRENCY` | `2` | 全局同时导出 ZIP 的最大并发数（单用户固定为 `1`） |
| `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT` | `1` | `1` 允许跨 Drive 账号作品走 16 MiB 流式转发导入；`0` 预检直接拒绝 |
| `LORA_CAPTION_BATCH_FLUSH_SIZE` | `5` | 批量打标每完成多少张刷新待确认结果日志 |
| `LORA_CAPTION_MAX_BORROW_IMAGES` | `80` | 推荐借用空闲原生实例而非新建独立 T4 的图量阈值 |

---

## 10. 分期实施路线、离线 Mock 契约与自动化验收标准

> **首版范围边界**：P1–P3 阶段聚焦 Web 工作台与 HTTP API 闭环，**暂不接入 `ccs` CLI（`packages/studio-client`）与 MCP（`api/app/mcp_server.py`）**，待功能充分稳定后再统一规划 CLI/MCP 暴露。

### 10.0 离线 Mock 仿真契约（`GPU_REAL_ENABLED=0`）
为保证全部高危边界零真 GPU 可回归，扩展现有 Mock Provider 与测试夹具支持以下仿真钩子：
- `mock_train_profile`：可编程推进 8 阶段进度、增量 `loss_points`、验证样图缩略图、`tail_log` 与代际 `state/epoch-N` 产出；
- `mock_pause_delay_seconds` / `mock_upload_fault`：注入 `.pause_requested` 延迟、Drive 上传持续失败（触发 360s 优雅窗口截断）与分块 401/410 触发 Session URL 重建；
- `mock_runtime_preempt_at_step`：模拟 Colab 意外抢占（`runtime missing`），验证按是否存在已核验 state 分别转 `interrupted_resumable` 或 `failed`；
- `mock_fizgig_http_server`：本地环回测试桩模拟 `127.0.0.1:8081` HTTP/SSE/WS 与鉴权头检验，覆盖 `fizgig_proxy` 鉴权、handoff JTI 防重放、热切挂起/恢复与双信号空闲回收。

### 阶段 1：一站式数据集工作台 + Colab 批量打标（迁移 `0017_lora_datasets.py`，建议拆 3 个 PR 递进落地）
- **PR 1（数据集基础层 + 安全防护，可立即开工）**：
  - `0017_lora_datasets.py`（含 `train_datasets`、`train_dataset_items`、`train_dataset_imports`、`train_caption_runs` 及 `idempotency_key` 局部唯一索引）；
  - 数据集 CRUD、本地多图标准化上传（EXIF 矫正/RGBA 合成/拒动图）、作品库导入（含同/跨号预检与 16 MiB 流式转发）、单图与批量标签精修（含 `batch-caption-edit` 逐条自增 `version`）及前端数据集基础工作台（含「设置 → 常规」默认关闭入口开关）；
  - `0016` Drive 存储治理联动（`drive_usage` 独立分类、`protected_roots` 保护 `datasets/` 与 `training-runs/`）及 `account_lifecycle.py` 账号绑定清单覆盖数据集。
- **PR 2（可恢复大 ZIP 分片异步导入 + 标准 ZIP 导出）**：
  - 独立分片 `chunks/<idx>.part`（校验 `offset`/`size`/`chunk_sha256`）、`complete` 事务互斥、`worker` 租约处理与 `watchdog` 过期/租约回收（防 `api`/`worker` 独立重启互删在途文件）、磁盘预留预算；
  - 标准同目录 ZIP + `dataset.toml` 导出，并使用**候选 40 位 Fizgig commit** 在解压目录实跑缓存入口验证 `dataset.toml` 与同名 `.txt` 可直接解析。
- **PR 3（Colab 批量打标闭环）**：
  - `caption_batch_worker.py`、CPU WD14 / T4 常驻 `llama-server` 批量打标（含 `anima-dual` 规范拼接）、原生借用二选一、可重放待确认日志、严格末批收口顺序（`acked_seq == final_seq` → 确认子进程退出且清理 → 释放/归还）与冲突解决二次乐观锁。
- **验收门禁**：
  - **离线自动化测试覆盖**：ZIP 攻击边界与分片断点重试/`complete` 互斥/`watchdog` 租约回收、`drive_storage_governance` 不误删 `datasets/`、`account_lifecycle` 阻断有数据集账号的归档/删除、跨 Drive 账号作品导入与拒绝分支、批量打标末批收口/重复回报/控制面重启恢复/与单图及批处理编辑冲突 + `resolve-conflicts` 二次乐观锁、原生借用互斥围栏、前端开关默认关闭不阻断后端 API；
  - **真实 Colab 冒烟**：CPU WD14 扫 30 张图、T4 Qwen3-VL 扫 20 张图增量落库并自动释放实例；用候选 commit 的真实 Fizgig CLI 实跑解压后的导出 ZIP 目录验证缓存读取无误。

### 阶段 2 前置门禁：Fizgig 双形态 Colab 实测 PoC（编码前必过）
- 使用锁定 commit 的 `shootthesound/Fizgig` 在真实 Colab T4 与 L4 上完成第 5.2 节全部 7 项验收：
  1. `uv` 冷启动装环境耗时与精简依赖锁文件定案，冻结 `LORA_FIZGIG_COMMIT`；
  2. Headless CLI 跑通 Anima 分步缓存（`cache_latents` + `cache_text`）与短训、有限 Loss、采样出图、`.pause_requested` 早停耗时、`--resume` 续训，并在原生 ComfyUI 确认 LoRA 生效；
  3. `--web --host 127.0.0.1 --port 8081` 经 Native SSH + 独立 Host/端口反代跑通原生 WebUI、**锁定精确鉴权协议与免密注入方案**、`prefs.json` 注入单文件模型库、Heatmaps 与 Repair Studio 导出；
  4. 同机 Headless ↔ Native WebUI 热切时的显存释放与配置重载。

### 阶段 2：轻炼丹闭环（Anima + 基础续训）+ 原生 Fizgig 工作台 + 同机热复用（迁移 `0018_lora_training_runs.py`）
- **交付范围**：
  - `0018_lora_training_runs.py`（持久化 `drive_account_id`、`actual_spec`、`cu_baseline_at_start`、`pinned_state_folder_id`）、`account_lifecycle` 纳入训练记录、`POOL_TRAINING` 单实例槽位与方案 C 热复用、`allocation_retry.py` 接入 `POOL_TRAINING`（开机全局抢卡 + 仅向上升配 + 拿卡后按实卡重算 `auto` 精度/费率）、`FizgigBackend`（分步缓存、架构名映射与按 `actual_spec` 渲染）、`train_worker.py`（Headless CLI + Native WebUI 双模式、上传/下载凭据分离、Output Sync Sidecar、L1/L2 同机看门狗与本地旧 state 清理）；
  - Native SSH 通用隧道改造（`native_connection.py` / `native_ssh.py` / `native_relay.py` / `port_listeners.py` / `api_access.py`，仅走 Native SSH 不适配 CF 隧道）、`fizgig_proxy.py`、`fizgig_session_service.py`；
  - 实例中心统一续期联动（`instances.py` 完成路径强制以 `instance.data` 为权威源 + `retention()` 支持 `POOL_TRAINING` 完成后保留/空闲续期/`extend_hard_deadline`）、`ccu.py` 按单次负载增量切段记账、`cu_guard.py` 温和/强制熔断、L0 TFE 保活；
  - **Anima 轻炼丹与基础 `--resume` 断点续训闭环**（事务锁定 `pinned_state_folder_id` 防清理竞态）、原生 Fizgig 控制台、在线 Loss/样图/脱敏尾部日志、两段式仅复制挑丹入库（`model_type="loras"`）与独立清理接口。
- **验收门禁**：
  - **离线自动化测试覆盖**：
    - **四池硬隔离、单实例槽位热复用与开机全局抢卡**：确认 `training` 不可被 `reverse` 借用；同用户最多 1 个活跃 `lora_train` 且最多 1 台活跃 `POOL_TRAINING` VM（抢卡排队态同样占槽，取消即释放）；验证 `lora_train → retained_idle → fizgig_native` 热切与空闲 `fizgig_native → 挂起 8081 → lora_train` 进程互斥；验证 `POOL_TRAINING` 开机 503/无卡进入 `allocation_retry` 仅向上升配（显式选号不跨号、自动选号轮换候选号、`fizgig_native` 过滤无 SSH 账号、热复用不进抢卡），以及 T4 升配 L4 后 `precision_mode="auto"` 自动重算为原生 `bf16` 并同步更新 `actual_spec` 与费率；
    - **生命周期、续期、保活与续训引用锁**：验证运行中在实例中心把 `save` 改为 `retain` 不会被旧 `job.policy` 覆盖、优雅窗口超时截断直达强毁绝不进 `retained_idle`、空闲态续期、`extend_hard_deadline` 顺延 `soft_deadline_epoch`、L0 保活触发、`runtime missing` 按已核验 state 迁移为 `interrupted_resumable` 或 `failed`，以及子任务排队期间 `pinned_state_folder_id` 锁定源代际防被清理；
    - **原生 Fizgig 代理与安全边界**：未登录/跨 `owner_id` 拒绝访问、一次性 handoff JTI 防重放、`fizgig.py --web` 进程环境无任何 Drive Access Token、SSH `403/404` 清晰报错且不走 CF 降级、`_refresh_idle` 不误调 ComfyUI `/queue`、`LORA_FIZGIG_NATIVE_ENABLED=0` 拒绝启动与代理、双信号空闲回收（`training_active=true` 时不误杀）；
    - **止损故障注入与单次负载 CU 预算**：Drive 持续上传失败触发优雅窗口超时强制回收、VPS 重启后停止指令幂等重投、保存上传期间触发余额底线强制熔断立即抢占回收、同一 VM 热复用第二轮训练及同账号并发原生 ComfyUI 时 `max_cu_budget` 仅按本轮增量 CU 判定；
    - **凭据过期与存储治理**：首次保存前 OAuth 过期、Sidecar 分块上传期间 401/410 触发重建 Session URL、`drive_storage_governance` 保护 `training-runs/` 与活跃训练底模、`account_lifecycle` 阻断有未清理训练记录的账号归档/删除；
    - **入库与清理边界**：Drive 复制成功后 DB 写入失败幂等重试、重复入库幂等、活跃训练/活跃原生会话/被续训引用状态下清理返回 `409`。
  - **真实 Colab 端到端**：
    - 路径 A（轻炼丹 + 热切）：显式选号发起 Anima Headless 炼丹（外链直拉底模 + 选完成后保留 15 分钟）→ 在线看 Loss/样图/尾部日志 → 完成后 5 秒热切进原生 Fizgig 看 Heatmaps 并在 Repair Studio 调块保存新权重 → 确认 Sidecar 自动同步回 Drive 且可在 Studio 一键入库并在原生 ComfyUI 出图生效；
    - 路径 B（续期、早停与续训）：验证运行中通过「监控 → 实例中心」延长硬时限、主动早停并从 `latest_verified_state` 一键 `--resume` 续训，确认空闲超时或手动关闭自动释放 VM。

### 阶段 3：横向扩展 Krea-2 & MOSS-Image 配方 + 修丹闭环打磨
- **交付范围**：
  - 在 `FizgigBackend` 接入 Krea-2 RAW（含 L4 `auto` 量化 + `--speed_lora` 预览）与 MOSS-Image Base（显式 `--family moss_image` 映射 + 9B TE 分步预缓存与推荐调度）4 套轻炼丹配方及原生工作台一键底模预设（默认外链绑定 + 可选入 Drive）；
  - 打磨 Krea-2 / MOSS-Image 断点续训体验与「挑丹卡片 / 模型库 LoRA → 一键送入原生 Fizgig Repair Studio 精修」快捷链路；
  - 同步补充用户文档（`docs/LORA_TRAINING.md`）并更新 `README.md` 与 `docs/RUNTIME_PROTOCOL.md` 索引。
- **验收门禁**：
  - **跨架构续训与显存实测**：在真实 Colab L4 上分别跑通 Krea-2 与 MOSS-Image 轻炼丹、原生 Fizgig 预览及 Krea-2 `--resume` 续训验收；
  - **全仓回归**：`uv run ruff check api packages/studio-client/src tests`、`uv run pytest -q`、`npm --prefix web run test:contract`、`(cd web && node --test tests/*.test.mjs)`、`npm --prefix web run build` 全绿通过。
