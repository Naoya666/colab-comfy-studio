# Google Drive 存储空间治理中心技术设计方案

> **基线版本**：本文档基于提交 `d152059` 编写（**v2 审计修订稿**），已完整吸纳全部 4 项 P0、2 项 P1 静态评审意见及显式账号防回退约束。方案遵循项目既有安全与架构边界（Google Drive 最小权限 `drive.file`、零 GPU 消耗纯离线/API 治理、`preview_id` 强绑定预演与确认闭环、跨系统持久状态机与重启对账、加密凭据不泄露、有界内存），并与现有 [本地存储治理](../../api/app/local_storage.py)、[原生 ComfyUI 离线工作区管理](NATIVE_COMFYUI_WORKSPACE_MANAGER.md) 和 [CloudFlare-ImgBed 图床集成](../../api/app/imgbed_routes.py) 无缝协同。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与现状痛点

Colab GPU Studio 的主要持久化存储后端是 **Google Drive**（目录位于 `AI-Studio/<owner>/`），涵盖模型权重、原生 ComfyUI 生成的图片与视频、工作流与参考素材、自定义节点归档和 Python 环境缓存。当前项目中关于空间占用与清理的能力高度分散，且存在明显治理盲区：

1. **入口割裂且主次倒置**：
   - 「设置 → 存储与维护」（[SettingsPage.tsx](../../web/src/pages/SettingsPage.tsx) → [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx)）目前仅覆盖 **VPS 本地磁盘**，缺少主存储后端 Google Drive。
   - Drive 全局空间拆解（[drive_usage.py](../../api/app/gpu/drive_usage.py)）藏在「资产 → 模型库」的 [ModelStorageBreakdown.tsx](../../web/src/components/ModelStorageBreakdown.tsx) 中，且**完全只读、不可清理、仅扫描单个默认账号、快照仅驻留进程内存**。
   - 原生环境缓存与孤立插件归档清理位于「原生 ComfyUI → 工作区管理」（[NativeWorkspaceManager.tsx](../../web/src/components/NativeWorkspaceManager.tsx)），侧重启动运维而非全局空间整治。
2. **核心空间大户缺乏治理闭环**：
   - **模型权重**：[model_library.py](../../api/app/gpu/model_library.py) 中 `reference_counts()` 在 Native-unified 重构后返回空字典 `{}`，无法判断哪些大权重已无活跃工作流引用；缺少将模型权重从 Drive 释放并转为 `remote_only`（保留外链条目）的一键能力；`models/` 下未纳入模型库索引的文件（`models_other`）无法下钻查看或清理。
   - **作品图片与视频**：作品页（[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx)）没有空间体积统计、视频/图片占比、按月/工作流/大文件 Top 分布，也没有按保留天数清理未收藏作品或清理已上传外部图床 Drive 原图的能力。
   - **盲区目录**：`native-comfy/input/`（上传过的参考图/视频）和 `studio_other`（`runtime-cache/`、历史残留等）没有查看与清理手段。
3. **回收站不释放配额的体验陷阱**：
   - 当前删除模型（[model_library.py:476](../../api/app/gpu/model_library.py#L476)）、删除作品（[native_outputs.py:2050](../../api/app/gpu/native_outputs.py#L2050)）、删除工作流（[native_workspace.py:789](../../api/app/gpu/native_workspace.py#L789)）均使用 `trashed: true` 移入 Google Drive 回收站。Google Drive 回收站文件在 30 天自动清除前**持续计入账号配额**，且目前 Studio 内没有查看和清空本应用回收站的入口。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **主入口位置** | 放在 **「设置 → 存储与维护」**，升级为双 Tab 统一存储中心：**Google Drive 存储治理（默认首位）** + **VPS 本地存储与数据库（保留现有）**。 |
| **旧入口保留策略** | **完整保留**「资产 → 模型库」的 `ModelStorageBreakdown`（继续承担模型分类可视化与联动筛选）以及「原生 ComfyUI → 工作区管理」的 `NativeWorkspaceManager`（继续承担快捷禁用工作流/插件）；仅做轻量互联跳转，不移除或削弱原有入口。 |
| **优先治理大户** | 第一优先级聚焦 **① 模型权重、② 作品图片与视频、③ Drive 回收站**；同步补齐 `input/`、`models_other`、`studio_other` 盲区并轻量聚合现有缓存/插件治理。 |
| **模型减容方式** | 支持 **「释放 Drive 文件并保留条目（转为 `remote_only`）」**：校验外链可用性与运行占用后删除 Drive 物理权重文件，保留模型库记录、标签、触发词与外部下载源，后续需要时可直接远程加载或一键重下回 Drive。 |
| **作品图床减容方式** | 采用 **方式 A：图床托管态（`drive_offloaded`）**——先实际下载并校验图床远端图片副本可用，再释放 Drive 原图，在 Studio 中保留作品元数据、固定 WebP 缩略图、收藏状态、工作流归属与图床 URL；作品页继续正常展示（带「仅图床托管」角标），并支持幂等拉回 Drive（`stripped` 模式单独勾选确认并明示仅恢复副本）。 |
| **默认删除模式** | 治理中心的所有非回收站清理操作 **默认选中「移入回收站」**（安全可恢复，30 天内可撤回，同时在 UI 明确提示“移入回收站暂不释放配额，可在下方 Studio 回收站统一彻底清空”）；允许用户在确认弹窗中手动切换为 **「永久删除（立即释放 Drive 配额）」**。 |
| **OAuth 权限与归属边界** | 严格保持现有最小权限 `https://www.googleapis.com/auth/drive.file`，**不**请求全盘 `drive` scope。回收站批量清空**仅限**选定 Drive 账号 `AI-Studio/<owner>/` 下可证明归属、明确移入回收站（`explicitlyTrashed=true`）、非文件夹且具备 `ownedByMe=true` 与 `capabilities.canDelete=true` 的普通文件。 |
| **预演绑定与故障恢复** | 所有写操作强制通过带 TTL 的 **`preview_id`** 绑定账号、根目录、动作、删除模式与候选文件集合（执行只可缩小不可扩大）；跨 Drive 与 DB 状态变更落持久化作业明细表，区分 `succeeded / failed / uncertain_reconcile` 并在进程重启后自动对账。 |

---

## 2. 总体架构与核心不变量

### 2.1 三层存储心智模型与入口拓扑

为了避免用户混淆项目涉及的三类存储介质，信息架构明确划分为三层：

1. **Google Drive（持久化主存储，治理重心）** → 位于「设置 → 存储与维护 → **Google Drive**」；与模型库、作品页、原生工作区管理双向联动。
2. **VPS 本地磁盘（缩略图缓存 / 数据库 / 中转目录）** → 位于「设置 → 存储与维护 → **本地磁盘与数据库**」（沿用现有 [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx)）。
3. **Colab VM 临时磁盘（仅运行中实例有效）** → 留在「原生 ComfyUI → 实例磁盘清理弹窗」（沿用现有 [NativeLocalStorageDialog.tsx](../../web/src/components/NativeLocalStorageDialog.tsx)）。

```mermaid
flowchart TB
    subgraph UI["前端入口与联动 (web/src)"]
        Settings["设置 → 存储与维护<br/>Tab1: Google Drive 治理 (主中心)<br/>Tab2: VPS 本地存储 (现有)"]
        ModelsUI["资产 → 模型库 (保留原拆解卡)<br/>+ 前往空间治理 / 单个模型转云端引用"]
        GalleryUI["作品页 (NativeGalleryPanel)<br/>+ 体积统计 / 按大小排序 / 仅图床托管展示 & 拉回"]
        NativeUI["原生 ComfyUI (保留工作区管理)<br/>继续负责工作流与插件离线开关"]
        Topbar["顶栏状态弹窗 (GpuStatusPopover)<br/>配额 >=85% / >=95% 预警直达"]
    end

    subgraph API["控制面后端 (api/app)"]
        DriveRoutes["drive_storage_routes.py<br/>/api/gpu/storage/drive/*"]
        ModelRoutes["model_library_routes.py<br/>+ offload-remote / 三态引用计数"]
        OutRoutes["native_outputs_routes.py<br/>+ 空间聚合 / offloaded 混排 / restore-drive"]
        WsRoutes["native_routes.py (现有)<br/>/workspace/env-cache & orphan-objects"]
    end

    subgraph Core["核心服务层 (api/app/gpu)"]
        Usage["drive_usage.py (升级)<br/>严格账号解析 / 9桶与配额口径分离 / SQLite快照 / 归属核验回收站"]
        Gov["drive_storage_governance.py (新增)<br/>preview_id签发 / 持久化作业状态机 / 启动对账 / 429限流"]
        ModLib["model_library.py (增强)<br/>原生工作流三态引用反查 / offload_to_remote"]
        Outputs["native_outputs.py (增强)<br/>增量索引统计 / drive_offloaded 合并、远端校验与幂等拉回"]
    end

    subgraph Persist["持久化层"]
        DB[("SQLite / Postgres<br/>settings: drive-usage-snapshot:*<br/>drive_cleanup_previews / drive_cleanup_jobs / drive_cleanup_items<br/>native_offloaded_outputs / native_output_redirects")]
        FS["VPS 私有目录<br/>data/native-thumbs-pinned/<owner_hash>/"]
        Drive["Google Drive API v3 (drive.file)<br/>AI-Studio/<owner>/* + 已验归属 trashed"]
        ImgBed["CloudFlare-ImgBed (外部图床实测核验)"]
    end

    Settings --> DriveRoutes
    Settings --> WsRoutes
    ModelsUI --> ModelRoutes
    GalleryUI --> OutRoutes
    Topbar --> DriveRoutes

    DriveRoutes --> Usage
    DriveRoutes --> Gov
    ModelRoutes --> ModLib
    OutRoutes --> Outputs

    Gov --> Usage
    Gov --> ModLib
    Gov --> Outputs
    ModLib --> DB
    Outputs --> DB
    Outputs --> FS
    Outputs <--> ImgBed
    Usage <--> Drive
    Gov <--> Drive
```

### 2.2 核心系统不变量

1. **零 GPU 消耗与零账本越界**：所有 Drive 空间扫描、预演、清理、转 `remote_only`、转 `drive_offloaded`、拉回与回收站清空均由 VPS 直接调用 Google Drive v3 API 完成，绝不触发 Colab 算力分配或 CU 消耗。
2. **显式账号严格绑定，严禁静默回退**：治理接口新增严格解析器 `resolve_explicit_drive_account(repo, owner_id, account_id)`。只要请求显式传入 `account_id`（或 `preview_id` 绑定了 `account_id`），当该账号不存在、被归档、被禁用、Drive 凭据失效或代理目标不可用时，**必须直接返回明确错误码（`409 / 422`），绝不沿用 [drive_usage.py:42](../../api/app/gpu/drive_usage.py#L42) 现有 `resolve_owner_drive_account` 的静默回退逻辑切换到其他 Google 盘**。
3. **`preview_id` 强绑定预演与执行（只缩不扩）**：
   - `POST /cleanup/preview` 生成持久化的 `preview_id`（TTL 默认 10 分钟），冻结 `owner_id`、`resolved_account_id`、`owner_folder_id`、`action`、`delete_mode`、`extra_confirmations`（如 `allow_stripped`、`confirm_references`）以及完整的候选目标列表（含每项 `id`、`drive_file_id`、预期 `size` / `md5` / `version`）。
   - `POST /cleanup/execute` 仅接受 `preview_id` + `confirmed: true` + `Idempotency-Key`（同一 `Idempotency-Key` 幂等返回同一作业结果）。执行器只遍历 `preview_id` 中锁定的候选集并逐项复核最新状态：**只允许跳过已变更、已删除或新受保护的项，绝不允许重扫并扩大删除集合**。
   - 单项破坏性入口（单模型转 `remote_only`、单图释放 Drive 原图）统一要求先签发 `preview_id` 或校验调用方回传的精确资源指纹（`expected_account_id` + `expected_drive_file_id` + `expected_version` + `delete_mode` + `confirmed: true`），不存在绕过契约的后门。
4. **回收站可证明归属与非文件夹硬边界**：
   - 任何回收站清理仅处理同时满足以下全部条件的对象：① 属于选定 `account_id`；② 可证明归属于 `AI-Studio/<owner>/`（父链向上追溯命中 `owner_folder_id`，或 `file_id` 存在于本应用已登记的历史索引/归档记录中）；③ `explicitlyTrashed == true`；④ `mimeType != "application/vnd.google-apps.folder"`（绝不通过批量回收站操作递归删文件夹）；⑤ `ownedByMe == true` 且 `capabilities.canDelete == true`。
   - 任一条件不满足的对象一律标记为 `restricted`，仅只读展示原因并引导用户前往 Google Drive 网页处理。
5. **跨系统持久化状态机与重启对账（绝不静默丢数据）**：
   - 所有跨 Drive + 本地 DB 的变更（模型卸载、作品卸载、批量删除、回收站清空、拉回 Drive）必须先落持久化明细状态，再发起外部写请求。
   - **网络超时/运输异常（`_DriveTransportError`）绝不盲目回滚删除本地托管记录**：标记为 `uncertain_reconcile`，由进程启动收敛器或用户触发对账，通过 Drive `GET /files/{id}?fields=id,trashed,parents` 核实远端真实结果后再推进终态。
   - **谨慎处理 Drive `404` 语义**：Google Drive 对无权访问的对象同样返回 `404`（[Drive 404 错误语义](https://developers.google.com/workspace/drive/api/guides/handle-errors#404_errors)）。因此遇到 `404` 时，先探测账号凭据与 `owner_folder_id` 仍可读且未触发鉴权异常，仅在确认文件确已不在原路径时收敛为已移除；若账号/目录可达性异常，标记 `uncertain_reconcile` 而不是误判成功。
6. **远端副本实测核验前置（防“有链接但已失效”）**：
   - 释放 Drive 作品原图转 `drive_offloaded` 前，必须实际下载图床远端副本并校验 HTTP 200、有效图片解码与尺寸/格式（对 `original` 模式额外核验内容一致性；失败一律跳过并保留 Drive 原图）。
   - `stripped`（去元数据）模式与 `original` 模式严格分离：预演默认不勾选 `stripped`，需显式 `allow_stripped: true` 独立确认，且 UI 明示“仅能拉回不含 ComfyUI 工作流元数据的副本”。
7. **口径诚实与有界内存**：
   - 严格区分全账号配额（`storageQuota.usage`）、Drive 配额（`usageInDrive`）、Drive 回收站（`usageInDriveTrash`）以及文件原始大小（`size`）与配额计费体积（`quotaBytesUsed`）；扫描截断（`truncated == true`）时严禁把差额归类为“非 Studio 文件”，统一标注为「其他服务或未归类占用」。
   - 单文件缩略图生成与图床下载核验逐项流式处理并受 `settings.max_upload_bytes` 约束，避免撑爆 384 MiB 级受限容器。

---

## 3. 存储与数据模型设计

### 3.1 Google Drive 目录分类升级（7 桶 → 9 桶）与双口径计量

对 [drive_usage.py](../../api/app/gpu/drive_usage.py) 的扫描字段与分类规则做向后兼容升级：

- **Drive API 查询字段升级**：
  - 活跃文件列表（`q="trashed = false"`）：`fields="nextPageToken,incompleteSearch,files(id,name,mimeType,size,quotaBytesUsed,parents,modifiedTime,ownedByMe,capabilities(canTrash,canDelete))"`
  - 回收站文件列表（`q="trashed = true"`）：`fields="nextPageToken,incompleteSearch,files(id,name,mimeType,size,quotaBytesUsed,parents,modifiedTime,trashedTime,explicitlyTrashed,ownedByMe,capabilities(canDelete,canUntrash))"`
  - 说明：个人 My Drive 通常**不返回 `trashedTime`**（仅 Shared Drive 填充），因此后端与前端将 `trashed_at` 定义为可空字段，排序与展示回退使用 `modified_at`。
- **双口径计量**：每个分类桶同时统计：
  - `bytes`（`sum(size)`，兼容旧前端与文件原始大小语义）
  - `quota_bytes`（`sum(quotaBytesUsed ?? size)`，反映预计计入 Drive 配额的占用）
  - `count`（文件数）

| 分类 Key | 中文名称 | 匹配路径 / 条件 | 治理动作 |
| :--- | :--- | :--- | :--- |
| `models_indexed` | 模型库已索引 | `models/**` 且 `file_id ∈ gpu_model_library` | 三态引用筛选、转 `remote_only`、删除 |
| `models_other` | models 目录未索引文件 | `models/**`（排除 `native-index/`）且未在模型库索引 | 野文件清单：按大小排序、经 `preview_id` 清理 |
| `native_outputs` | 原生 ComfyUI 作品 | `native-comfy/output/**` | 作品空间画像 + 4 类策略清理 + 图床托管释放 |
| `native_env_cache` | 原生环境缓存 | `native-comfy/env-cache/**` | 复用 `native_workspace` 离线缓存清理 |
| `native_plugins` | 自定义节点归档 | `native-comfy/plugins/**` 与旧版 `custom_nodes/**` | 复用 `native_workspace` 孤立归档清理 + 跳转工作区管理 |
| `native_input` | **原生上传参考素材（新增拆出）** | `native-comfy/input/**` | 输入素材清单 + 离线/非活跃保护清理 |
| `native_workspace` | 原生工作流与配置 | `native-comfy/user/**`、`warmup/**`、`workflows-archived/**` 等 | 体积通常极小（KB 级），跳转工作区管理 |
| `studio_other` | 其他 Studio 残留 | `runtime-cache/**`、旧版 `outputs/**` 及其他顶层目录 | 按子目录聚合 + 父链强校验清理 |
| `studio_trash` | **Studio 回收站（新增独立统计）** | 经归属核验的本应用 `trashed = true` 文件（细分为 `cleanable` 可清空普通文件与 `restricted` 受限/文件夹项） | 回收站明细：恢复 / 单删 / 一键清空可清理普通文件 |

#### 配额总览口径定义（杜绝混用）

- `quota.limit`：Google 账号总配额上限（无限配额为 `null`）
- `quota.usage`：Google 账号**全服务总用量**（含 Drive、Gmail、Google Photos 等）
- `quota.usage_in_drive`：Google Drive 总用量（含活跃与回收站）
- `quota.usage_in_drive_trash`：Google Drive 回收站总用量
- `studio_total_bytes` / `studio_total_quota_bytes`：本次扫描到的 `AI-Studio/<owner>/` 活跃文件合计（前 8 桶）
- `trash_summary`：
  - `verified_cleanable_bytes` / `verified_cleanable_quota_bytes` / `verified_cleanable_count`（已验证归属且可安全批量清空的普通文件）
  - `restricted_bytes` / `restricted_count`（应用可见但为文件夹、隐式 trashed、无权删除或无法证明归属 `AI-Studio/<owner>/` 的回收站项）
  - `unattributed_trash_bytes = max(0, quota.usage_in_drive_trash - studio_visible_trash_quota_bytes)`（仅当未截断时作为参考估算，标注为「其他或未归类回收站占用」）
- `unclassified_usage_bytes = max(0, quota.usage - studio_total_quota_bytes - verified_cleanable_quota_bytes)`：统一展示为 **「其他 Google 服务或未归类占用」**（当 `truncated == true` 时额外显式提示“扫描已达分页上限，部分 Studio 文件亦计入未归类”）。

### 3.2 Drive 扫描快照持久化与严格多账号解析

1. **严格账号解析（修复静默回退）**：
   - 新增 `list_drive_storage_accounts(repo, owner_id)`：列出所有独立 Drive 存储账号（解析 `delegated_to` 去重后，包含账号健康态、别名、是否默认模型库账号）。
   - 新增 `resolve_explicit_drive_account(repo, owner_id, account_id)`：
     - 当 `account_id` 为 `None` 时：仅用于初次打开页面选默认展示账号，解析顺序与现有策略一致，但结果必须明确返回解析到的真实 `account_id` 供后续全部请求显式传递。
     - 当 `account_id` 非空时：**严格校验该账号存在、未归档、已启用且 Drive 凭据健康**；若存在 `delegated_to` 仅在目标明确匹配时放行或在响应中提示实际归属账号；**一旦不可用立即抛出明确错误码（`ACCOUNT_DISABLED` / `ACCOUNT_ARCHIVED` / `DRIVE_ACCOUNT_REAUTH_REQUIRED` / `DRIVE_ACCOUNT_NOT_FOUND`），绝不静默切换到其他账号**。
2. **SQLite 持久化快照**（`settings` 表）：
   - Key：`drive-usage-snapshot:<sha256(owner_id + "\0" + resolved_account_id)[:32]>`
   - 存储 `schema: 2`、`scanned_at`、`account_id`、`account_alias`、`owner_folder_id`、`truncated`、`quota`、`categories`、`trash_summary` 及有界明细索引（单条严格控量 < 512 KB）。

### 3.3 新增数据库表（Alembic `0016_drive_storage_governance.py`）

沿用 [db.py](../../api/app/db.py) 的 `CommonMixin`（`id`, `owner_id`, `project_id`, `state`, `version`, `data`, `created_at`, `updated_at`），新增 5 张轻量表支撑 `drive_offloaded` 托管、旧链接重定向、预演绑定与故障恢复对账：

#### 1. `native_offloaded_outputs`（方式 A 图床托管记录）
- `id`：`String(64)` 主键，确定性 `nfo_<sha256(owner_id + "\0" + file_id)[:32]>`
- `owner_id`：`String(128)`（索引）
- `account_id`：`String(128)`（原 Drive 存储账号 ID）
- `file_id`：`String(200)`（原 Drive `file_id`，唯一索引 `uq_native_offloaded_owner_file(owner_id, file_id)`）
- `state`：`String(64)` — `"offloading"`（过渡态：已写缩略图，待核实 Drive 删除） / `"offloaded"`（已确认托管中） / `"restoring"`（正在拉回 Drive）
- `source_created_at`：`DateTime(timezone=True)`（联合索引 `ix_native_offloaded_owner_source_created`）
- `data`（JSON）：原文件元数据（`filename`, `subfolder`, `path`, `mime`, `original_size`, `width`, `height`, `md5`, `created_at`, `modified_at`, `account_alias`）、`offloaded_at`、`offload_delete_mode`、`pinned_thumb_key`、`imgbed`（含 `upload_mode: "original" | "stripped"`、`verified_at`、`verified_sha256`、`verified_size`、`verified_dimensions`）、`restore_attempt_token`（用于拉回重试幂等）。

#### 2. `native_output_redirects`（拉回 Drive 后的旧 ID 稳定映射）
- `id`：`String(64)` 主键 `nfr_<sha256(owner_id + "\0" + old_file_id)[:32]>`
- `owner_id`：`String(128)`
- `old_file_id`：`String(200)`（唯一索引 `uq_native_redirect_owner_old(owner_id, old_file_id)`）
- `new_file_id`：`String(200)`
- 作用：当 `drive_offloaded` 作品拉回 Drive 获得新 `new_file_id` 后，保留 `old_file_id → new_file_id` 映射，确保旧 `#/gallery?asset=<old_file_id>` 书签/链接与 `GET /api/gpu/native/outputs/{old_file_id}/*` 请求仍可自动定位并重定向到新作品。

#### 3. `drive_cleanup_previews`（带 TTL 的预演快照表）
- `id`：`String(64)` 主键 `dcp_<uuid>`（即 `preview_id`）
- `owner_id`：`String(128)`（索引）
- `account_id`：`String(128)`（强绑定解析后的真实 Drive 账号）
- `state`：`String(64)` — `"active"` / `"consumed"` / `"expired"`
- `expires_at`：`DateTime(timezone=True)`（默认 10 分钟后过期；定期清理过期记录）
- `data`（JSON）：`owner_folder_id`、`action`、`delete_mode`、`params`（含 `allow_stripped`、`confirm_references`）、`warnings`、`protected_skipped_count`、`estimated_bytes`、`estimated_quota_bytes`、`candidates`（有序候选列表，每项锁定 `target_id`、`drive_file_id`、`size`、`quota_bytes`、`md5`、`version`、`upload_mode`、`label`）。

#### 4. `drive_cleanup_jobs`（持久化清理作业主表）
- `id`：`String(64)` 主键 `dcj_<uuid>`
- `owner_id`：`String(128)`（索引）
- `account_id`：`String(128)`
- `preview_id`：`String(64)`（关联 `drive_cleanup_previews.id`）
- `idempotency_key`：`String(200)`（唯一索引 `uq_drive_cleanup_owner_idempotency(owner_id, idempotency_key)`，保证重复提交严格只执行一次）
- `state`：`String(64)` — `"queued"` / `"running"` / `"reconciling"` / `"completed"` / `"completed_with_errors"` / `"needs_reconcile"` / `"failed"`
- `data`（JSON）：`action`、`delete_mode`、`total_count`、`processed_count`、`succeeded_count`、`skipped_count`、`failed_count`、`uncertain_count`、`freed_bytes`、`freed_quota_bytes`、`started_at`、`finished_at`、`error_summary`。

#### 5. `drive_cleanup_items`（逐项持久化状态与故障恢复表）
- `id`：`String(64)` 主键 `dci_<uuid>`
- `owner_id`：`String(128)`
- `job_id`：`String(64)`（索引 `ix_drive_cleanup_items_job_state(job_id, state)`）
- `state`：`String(64)` — `"pending"` / `"in_progress"` / `"succeeded"` / `"skipped"` / `"failed"` / `"uncertain_reconcile"`
- `data`（JSON）：`target_id`、`drive_file_id`、`label`、`bytes`、`quota_bytes`、`expected_fingerprint`、`remote_op`（`trash` / `permanent_delete` / `untrash`）、`attempt_count`、`last_error`、`skip_reason`、`reconcile_note`。

**固定缩略图存储与本地治理联动**：
- 路径：`data/native-thumbs-pinned/<sha256(owner_id)[:20]>/<sha256(file_id)[:32]>.webp`（480px WebP，质量 82，受保护不被 `thumb_cache` 清空）。
- [local_storage.py](../../api/app/local_storage.py) 中的 `pinned_thumb_bytes` 同步计入 `native-thumbs-pinned/`。

### 3.4 模型三态引用反查设计（修复遗漏 `resolved_candidate` 与扫描不全问题）

填补 [model_library.py:334](../../api/app/gpu/model_library.py#L334) `reference_counts()` 的空缺，并按 [model_dependencies.py:1590-1639](../../api/app/gpu/model_dependencies.py#L1590-L1639) 精确采集全部命中路径：

1. **完整命中采集**：
   - 对每个工作流调用 `inspect_workflow(payload, models)` 后，不仅统计 `dep["status"] == "matched"` 对应的 `model_id`，**同时统计 `dep.get("resolved_candidate", {}).get("id")`**（涵盖 `exact_filename`、`path_mismatch` 等通过文件名或 basename 实际命中模型库的候选），以及 `dep.get("candidates")` 中明确单选关联的模型 ID。
   - 区分 `active_references`（来自活跃画布 `comfy` + `warmup`）与 `archived_references`（来自 `workflows-archived`）。
2. **三态引用状态（严禁把“未知”当“0 引用”）**：
   - `referenced`：至少被 1 个活跃工作流直接或通过 `resolved_candidate` 引用。
   - `unreferenced`：本次工作流扫描**完整成功**（无截断、无解析失败/超大跳过工作流、且未发现未归类自定义节点导致的不确定依赖）且无任何直接或候选引用。
   - `unknown`：存在工作流尚未扫描、扫描截断、单个或多个工作流 JSON 解析失败/超大被跳过、或工作流中存在 `manual_review` 无法自动解析的模型加载节点。UI 明确标示「引用状态未知（原因：...）」，**绝不归入「确认无引用」快捷筛选**。
3. **缓存策略**：按 `(owner_id, account_id, workflows_digest, models_digest)` 缓存结果；工作流或模型库变更时自动失效，绝不在普通模型列表请求中同步阻塞全盘扫描。

---

## 4. 核心治理模块详细设计

### 4.1 顶层总览与账号配额卡

1. **账号切换栏**：
   - 列出全部独立 Drive 存储账号；切换账号显式携带 `account_id`（严格模式，失效即报错提示重新授权，绝不静默跳盘）。
2. **双口径配额进度条**：
   - 主条展示 Google 账号配额（`quota.usage` / `quota.limit`），悬停/副行同时标出 `Drive 占用 (usageInDrive)` 与 `全账号占用 (usage)` 的差额（说明 Gmail / 相册等其他 Google 服务）。
   - 分段拆解：
     1. `AI-Studio 活跃数据（预计配额占用）`
     2. `Studio 回收站（已核验可清空）`
     3. `其他 Google 服务或未归类占用`（`truncated == true` 时显示醒目徽章提示“扫描未完整，部分 Studio 文件亦在此项”）
     4. `剩余可用空间`
   - 阈值视觉：使用率 ≥ 85% 黄色预警，≥ 95% 红色告警。
3. **快捷诊断条**：汇总 `已核验可清空 Studio 回收站`、`确认无引用且可转云端模型`、`已核验图床原图可释放`、`30 天前未收藏作品`、`环境缓存 + 孤立插件归档`，点击直达对应模块。

### 4.2 模块 A：模型权重治理（`models/`）

#### A.1 视图与筛选
- 筛选芯片：「全部已落盘模型」「**确认无引用闲置模型（仅 `unreferenced`）**」「引用未知」「可转为云端引用（有外链）」「无外部来源」「按体积倒序」。
- 每行展示：名称、类型、文件大小（及 `quotaBytesUsed` 若有差异）、状态、**三态引用徽章**（`活跃引用 N` / `确认无引用` / `引用未知`）、外链来源状态。

#### A.2 模型卸载转 `remote_only`（含外链可用性与故障恢复）
1. **预演阶段（签发 `preview_id`）**：
   - 校验：`state == "ready"`、`drive_file_id` 非空、`managed_file == True`、不在活跃 `model_downloads` 队列、无其他模型库条目共享同一 `drive_file_id`（若共享，引导先执行 `POST /api/gpu/model-library/deduplicate` 或将共享条目一并纳入本次预演）、且具备有效外部来源（HF / Civitai / URL 或 `external_source`）。
   - **外链可取回校验**：通过现有 `Sources` 适配器做轻量元信息探测（不下载权重体，校验目标 URL/Repo 文件仍存在、无 404/403 失效，且文件大小或已知哈希与当前记录不冲突）；探测失败的条目在预演中直接拦截或标记为不可安全卸载，防止“删完发现外链早挂了”。
   - **运行占用复核**：若当前存在活跃原生 ComfyUI 实例或排队/运行中的 `model-preparation` / 创作任务依赖该模型，预演中标记受保护跳过或发出强告警。
2. **执行阶段（先写状态机，再操作 Drive，支持重启对账）**：
   - 逐项复核 `preview_id` 锁定的 `drive_file_id`、当前无活跃下载/准备任务、模型未被外部修改。
   - **Step 1**：将 `drive_cleanup_items.state = "in_progress"`，并将模型记录标记为过渡态 `state = "offloading"`（记录 `offload_job_id` 与原 `drive_file_id`），此时禁止启动新的模型下载或校验任务。
   - **Step 2**：调用 Drive API 执行 `PATCH trashed=true`（默认）或 `DELETE`（`permanent`）。
   - **Step 3**：
     - 明确成功：模型更新为 `state = "remote_only"`、`drive_file_id = None`、`drive_account_id = None`、`error = None`（保留名称、标签、触发词、下载源、`size`、`sha256`、`relative_path`）；`drive_cleanup_items.state = "succeeded"`。
     - 明确业务失败（如 403 权限不足、400）：模型恢复回 `state = "ready"`，`drive_cleanup_items.state = "failed"`。
     - **网络超时 / 5xx / 异常 404**：保持 `model.state = "offloading"` 与 `item.state = "uncertain_reconcile"`，交由对账任务确认远端文件真实状态（存在且未 trashed → 恢复 `ready`；确已 trashed/已永久删除 → 推进至 `remote_only`）。
3. **`models_other` 未索引野文件清理**：
   - 排除 `models/native-index/`、排除活跃下载目标与所有已索引 `drive_file_id`，执行前逐项重验父链归属 `AI-Studio/<owner>/models/` 后经 `preview_id` 清理。

### 4.3 模块 B：作品图片与视频治理（`native-comfy/output/`）

#### B.1 空间画像（毫秒级基于增量索引计算）
- 核心指标：Drive 活跃作品总大小与预计配额占用、总数；**图片 vs 视频**；**已收藏 vs 未收藏**；**已上传图床仍在 Drive（区分 `original` 与 `stripped` 张数与体积）**；**当前 `drive_offloaded` 图床托管数**。
- 维度榜单：按 **月份 / 工作流 / 子目录** 聚合 + **Top 50 大文件榜**（支持直接勾选发起预演）。

#### B.2 四类批量策略清理（全部走 `preview_id` → `execute`）

| 策略 Action | 参数 | 保护与额外确认 |
| :--- | :--- | :--- |
| `outputs_unfavorited_by_age` | `older_than_days` (`7/14/30/60/90/0`)、`media_type` (`all/image/video`)、`workflow_key`、`subfolder`、`delete_mode` | 强制跳过已收藏作品与正在被活跃任务/上传引用的项。 |
| `outputs_offload_imgbed` | `include_favorited` (`false` 默认)、`allow_stripped` (`false` 默认，**必须独立勾选**)、`older_than_days`、`delete_mode` | 仅处理图片；执行时**逐项实测下载并校验图床远端副本**；`stripped` 项未显式勾选 `allow_stripped: true` 时默认排除。 |
| `outputs_by_selection` | `file_ids`、`delete_mode` | 若含已收藏项，预演标红提醒。 |
| `outputs_offload_single` | 单个 `file_id`、`allow_stripped`、`delete_mode` | 与批量释放完全共享同一预演/核验/状态机实现。 |

#### B.3 方式 A：`drive_offloaded` 远端实测校验、安全落盘与幂等拉回

1. **远端副本实测校验（执行前必过关，绝不只看“有 URL”）**：
   对每张候选图片在 `asset_mutation_lock(owner_id, f"native:{file_id}")` 内执行：
   - 复核 `imgbed` 记录仍有效，且站点匹配（复用 [imgbed_routes.py](../../api/app/imgbed_routes.py) 同源校验与 SSRF 护栏）。
   - **实际下载图床远端图片字节**（受 `settings.max_upload_bytes` 上限保护，而非仅依赖可能误报的 `HEAD`）：
     - 校验 HTTP 200 及响应内容可通过 Pillow `im.verify()` 完整解码为受支持图片格式；
     - 校验解码后宽高与原作品记录一致（当原记录有 `width/height` 且非图床服务端压缩模式时）；
     - 若 `upload_mode == "original"`：优先与原文件 `md5` / `size` 核对（若原记录含 `md5` 且非图床 `server_compress`），不匹配时跳过并提示「远端内容与原图不一致，已保留 Drive 原图」；
     - 若 `upload_mode == "stripped"`：必须满足本次 `preview_id` 已显式授权 `allow_stripped == true`，并记录 `upload_mode: "stripped"` 与远端校验指纹（UI 明确标注“仅图床副本 · 不含工作流元数据”）。
   - 校验未通过一律标记 `skipped`（记入 `remote_unverified_skipped`），**绝对不删除 Drive 原图**。
   - **带宽复用**：若本地无有效缩略图缓存，直接使用刚校验通过的远端图片字节生成 480px WebP 固定缩略图，零重复下载。

2. **跨系统安全状态流转（杜绝超时回滚丢作品）**：
   - **Step 1**：原子写入固定缩略图 `data/native-thumbs-pinned/<owner_hash>/<key>.webp`。失败则中止该项，不触碰 DB 或 Drive。
   - **Step 2**：写入/更新 `native_offloaded_outputs(state="offloading")`，同步更新 `drive_cleanup_items.state = "in_progress"`。
   - **Step 3**：调用 Drive API 删除原文件（默认 `PATCH trashed=true`，或 `DELETE`）。
     - 明确成功：更新 `native_offloaded_outputs.state = "offloaded"`；从活跃快照移除该 `file_id`（保留 `favorites`、`attribution`、`imgbed`）；`drive_cleanup_items.state = "succeeded"`。
     - 明确确定未删（如 403/400 非运输错）：安全回滚删除 `native_offloaded_outputs` 行（仅此时 Drive 确定未动），`drive_cleanup_items.state = "failed"`。
     - **网络超时 / 5xx / 异常 404**：**绝对不删除 `native_offloaded_outputs` 行**！保持 `native_offloaded_outputs.state = "offloading"` 且 `drive_cleanup_items.state = "uncertain_reconcile"`；后续对账检查 Drive：若文件仍在且未 trashed → 删除托管行并标失败（可安全重试）；若已 trashed/不存在（且账号目录健康）→ 推进为 `state = "offloaded"`。

3. **作品页混排、浏览与删除联动**：
   - `list_native_outputs` 合并 Drive 活跃快照与 `native_offloaded_outputs`（`state in {"offloaded", "offloading"}` 均可安全浏览，活跃 Drive 同 `file_id` 优先且自动自愈清理冗余托管行）。
   - 新增筛选 `storage: "all" | "on_drive" | "offloaded"` 与排序 `sort: "newest" | "largest"`；响应附带 `filtered_total_bytes`、`drive_total_bytes`、`offloaded_count`。
   - `drive_offloaded` 卡片带「仅图床托管」角标（若 `stripped` 额外标「无工作流副本」）；`GET .../thumbnail` 读 `native-thumbs-pinned`，`GET .../content` 经后端受控同源出站代理流式返回图床原图。
   - 保护删图床不留空壳：对 `drive_offloaded` 作品点击「删除图床」时阻止直接解绑，引导「先拉回 Drive」或「连同作品记录一并删除」。

4. **幂等拉回 Google Drive（`POST /api/gpu/native/outputs/{file_id}/restore-drive`）**：
   - 持有 `asset_mutation_lock`，为本次拉回分配或复用 `native_offloaded_outputs.data.restore_attempt_token`（UUID）并将状态置为 `restoring`。
   - **超时重试去重**：先按 `appProperties.studio_restore_token == restore_attempt_token` 在目标输出目录查询是否已有上次超时但实际成功的上传文件；命中则直接复用该 `new_file_id`，**绝不重复上传双份文件**。
   - 未命中时，按既有站点核验与 Pillow 严格校验从图床下载图片字节，携带 `appProperties: {"studio_restore_token": token, "studio_origin_file_id": old_file_id}` 上传至原 `subfolder` 目录。
   - **原子迁移与旧链保活**：在同一个 DB 事务中将 `favorites`、`imgbed`、`attribution` 与引用 `native:<old_file_id>` 的工作流封面迁移至 `new_file_id`，写入 `native_output_redirects(old_file_id → new_file_id)`，删除 `native_offloaded_outputs` 行并清理固定缩略图。

### 4.4 模块 C：Studio 回收站管理（严格收紧范围）

1. **只读枚举与归属核验**：
   - 查询选定账号 `q="trashed = true"`（分页上限可配置，超限显式标 `truncated`）。
   - 逐项核验并拆分为两组：
     - **已验证可清理文件（`cleanable`）**：同时满足 `explicitlyTrashed == true` + `mimeType != folder` + `ownedByMe == true` + `capabilities.canDelete == true` + 可证明归属 `AI-Studio/<owner>/`（父链可追溯至 `owner_folder_id` 或匹配本地历史 Studio 索引）。
     - **受限 / 不可自动清空项（`restricted`）**：文件夹、隐式 trashed、非本人所有、无删除权限、或无法证明归属 `AI-Studio/<owner>/` 的应用可见文件。只读展示并标注原因（例如「文件夹，为防误删后代请前往 Google Drive 网页处理」）。
   - 时间显示：优先 `trashedTime`，个人 My Drive 为空时展示 `modifiedTime`（UI 标注为“最后修改时间”）。
   - 差额说明：当 `quota.usage_in_drive_trash` 高于 Studio 可见回收站合计（或扫描截断）时，诚实提示「另有约 X GB 属于其他或未归类回收站占用，受 `drive.file` 最小权限限制，请前往 Google Drive 网页版回收站查看」。
2. **写操作（全部经 `preview_id` 绑定 + 执行前逐项重验）**：
   - `trash_empty` / `trash_delete`：仅限 `cleanable` 列表内文件；执行前再次 `GET /files/{id}` 核验仍满足 `trashed == true`、`explicitlyTrashed == true`、非文件夹、`ownedByMe == true`、`capabilities.canDelete == true` 及归属，不满足则自动 `skipped`。
   - `trash_restore`：支持将 `cleanable` 中选定文件通过 `PATCH {"trashed": false}` 恢复，并同步失效相关缓存。

### 4.5 模块 D：原生缓存、插件归档、输入素材与残留

1. **环境缓存与孤立插件归档**：展示汇总体积与状态，就地复用既有 `DELETE /api/gpu/native/workspace/env-cache` 与 `POST /api/gpu/native/workspace/orphan-objects/cleanup`（严格离线写锁），并提供「打开原生工作区管理」快捷跳转。
2. **`native-comfy/input/` 参考素材治理（增强在线保护）**：
   - 列出上传到 Drive 的历史参考图/视频（按大小或修改时间）。
   - **运行中硬保护**：预演与执行时复核活跃原生 ComfyUI 实例、排队/运行中创作任务与暂存输入引用——**若当前有活跃原生 ComfyUI 实例运行（无法确认用户画布是否仍读取旧素材），默认阻止清理或仅允许清理不在活跃引用中且离线状态下的文件**，不单靠“修改时间 > 24 小时”放行。
3. **`studio_other` 残留目录治理**：
   - 按一级子目录汇总并展示普通文件明细；执行前逐项做父链校验确保位于 `AI-Studio/<owner>/<subpath>` 且非受保护核心目录（绝不删除文件夹本身），走 `preview_id` 绑定清理。

---

## 5. REST API 契约设计

沿用统一响应信封 `ok(data, request)`；只读接口要求 `current_user`，全部预演、清理、卸载、拉回、对账写接口均要求 `admin(user)`。

### 5.1 新增主路由：`api/app/drive_storage_routes.py`（前缀 `/api/gpu/storage/drive`）

| 方法与路径 | 权限 | 说明 |
| :--- | :--- | :--- |
| `GET /accounts` | `current_user` | 列出所有独立 Drive 存储账号（含健康状态与默认推荐账号） |
| `GET /overview` | `current_user` | 获取指定账号（显式传 `account_id` 时严格校验禁回退）的 Drive 总览、双口径配额、9 桶分布、诊断摘要与持久化快照时间；`refresh=true` 强制重扫 |
| `GET /models` | `current_user` | 获取模型空间治理视图（合并 `gpu_model_library` + 三态引用状态 + 外链资格 + `models_other`） |
| `GET /outputs/summary` | `current_user` | 基于 `native_outputs` 增量索引返回作品空间画像（图/视频、收藏/未收藏、`original`/`stripped` 图床可释放、按月/工作流/子目录、Top 50 大文件） |
| `GET /trash` | `current_user` | 返回已验归属的 `cleanable` 回收站文件列表、`restricted` 受限项说明与未归类回收站差额 |
| `GET /misc` | `current_user` | 返回 `native-comfy/input/`（含在线保护状态）与 `studio_other` 子目录明细 |
| `POST /cleanup/preview` | `admin` | **统一预演与签发 `preview_id`**（强绑定账号、根目录、动作、删除模式、额外确认项与候选清单指纹，TTL 10 分钟） |
| `POST /cleanup/execute` | `admin` | **统一执行入口**：仅接受 `{ preview_id, confirmed: true }` + `Idempotency-Key` Header；创建持久化 `drive_cleanup_jobs` + `drive_cleanup_items`，小批量同步收敛，大批量返回 `202` + `job_id` |
| `GET /cleanup/jobs/{job_id}` | `current_user` | 查询作业实时进度、逐项状态统计（`succeeded / skipped / failed / uncertain_reconcile`）与失败/跳过明细 |
| `POST /cleanup/jobs/{job_id}/reconcile` | `admin` | 对存在 `uncertain_reconcile` 项的作业手动触发对账收敛（服务启动时也会自动触发） |

#### 预演与执行契约示例

```json
// POST /api/gpu/storage/drive/cleanup/preview
{
  "account_id": "acct_primary",
  "action": "outputs_offload_imgbed",
  "delete_mode": "trash",
  "params": {
    "include_favorited": false,
    "allow_stripped": false,
    "older_than_days": 0
  }
}

// 200 OK
{
  "preview_id": "dcp_8f2a...",
  "expires_at": "2026-12-10T02:15:00+00:00",
  "account_id": "acct_primary",
  "account_alias": "主力盘",
  "action": "outputs_offload_imgbed",
  "delete_mode": "trash",
  "releases_quota_immediately": false,
  "item_count": 123,
  "estimated_bytes": 541200384,
  "estimated_quota_bytes": 541200384,
  "protected_skipped_count": 47,
  "stripped_excluded_count": 19,
  "warnings": [
    "默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。",
    "另有 19 张去元数据（stripped）上传的作品已默认排除；如需一并释放请单独勾选确认，且拉回时仅能恢复无工作流副本。"
  ],
  "samples": [
    { "id": "1abc...", "label": "2026-12/ComfyUI_00123_.png", "bytes": 4823104, "upload_mode": "original" }
  ]
}
```

```json
// POST /api/gpu/storage/drive/cleanup/execute
// Header: Idempotency-Key: cleanup-dcp_8f2a...
{
  "preview_id": "dcp_8f2a...",
  "confirmed": true
}
```

### 5.2 既有路由增量扩展

1. **模型库路由（[model_library_routes.py](../../api/app/model_library_routes.py)）**：
   - `GET /api/gpu/model-library`：保留既有契约，可选 `include_references=true` 附带 `reference_state`（`referenced | unreferenced | unknown`）与 `reference_count`。
   - `GET /api/gpu/model-library/{model_id}`：附带 `reference_state`、`references`、`can_offload_remote`、`offload_blocked_reason`。
   - `POST /api/gpu/model-library/{model_id}/offload-remote`（`admin`）：底层复用 `drive_storage_governance` 的同一预演与状态机契约（接收 `preview_id` 或精确指纹 `{ expected_account_id, expected_drive_file_id, expected_version, delete_mode, confirmed: true }` + `Idempotency-Key`）。
   - `GET /api/gpu/model-library/drive-usage`：保持向后兼容供 `ModelStorageBreakdown.tsx` 使用，底层共享升级后的 `drive_usage.py`。
2. **原生作品路由（[native_outputs_routes.py](../../api/app/native_outputs_routes.py)）**：
   - `GET /api/gpu/native/outputs`：新增 `storage: "all" | "on_drive" | "offloaded"`、`sort: "newest" | "largest"`；响应新增 `filtered_total_bytes`、`drive_total_bytes`、`offloaded_count`。
   - `GET /api/gpu/native/outputs/{file_id}/*`：自动解析 `native_output_redirects`，保持拉回后旧链接/旧 ID 不失效。
   - `POST /api/gpu/native/outputs/{file_id}/offload-drive`（`admin`）：复用 `preview_id`/指纹校验与远端副本实测验证。
   - `POST /api/gpu/native/outputs/{file_id}/restore-drive`（`admin`）：幂等拉回并原子迁移元数据与旧 ID 映射。
   - `DELETE /api/gpu/native/outputs/{file_id}`：新增可选 `permanent: bool = False`、`delete_imgbed: bool = False`。

---

## 6. 并发安全、故障恢复与安全边界

1. **Drive API 并发与 429 退避**：
   - 批量执行器使用有界线程池（`max_workers = 4`），针对 HTTP `429 / 500 / 502 / 503 / 504` 按 `Retry-After` 或指数退避（1s → 2s → 4s，最多重试 3 次）。
   - 单批超过 30 项自动转后台线程作业（状态持久化在 `drive_cleanup_jobs` / `drive_cleanup_items`，刷新页面不丢进度）。
2. **进程启动自动对账（Startup Reconciler）**：
   - 服务启动时在 [main.py](../../api/app/main.py) lifespan 中注册轻量收敛任务：扫描所有 `state in {"queued", "running", "needs_reconcile"}` 的 `drive_cleanup_jobs`、处于 `offloading` 的模型记录、以及处于 `offloading / restoring` 的 `native_offloaded_outputs`。
   - 对未决项调用 Drive 只读元信息查询进行状态收敛，或标记为 `needs_reconcile` 供用户在治理中心一键重试对账。
3. **运行中资源保护边界**：
   - **在线可执行（带单项复核）**：`trash_empty` / `trash_delete` / `trash_restore`、`outputs_*`、`models_other`（排除活跃下载）、`studio_other`（排除核心目录）。
   - **在线受保护（复核任务/实例占用，无法确认则跳过）**：`models_offload_remote` / `models_delete`（检查活跃下载、准备任务与当前活跃原生实例正在加载的模型）、`native_input`（原生实例运行中默认跳过或要求离线清理）。
   - **严格离线写锁**：`env-cache/` 与 `plugins/objects/` 继续复用 [native_workspace.py](../../api/app/gpu/native_workspace.py) 的 `_offline_write_guard`。
4. **重复提交幂等保证**：
   - `POST /cleanup/execute` 强制要求 `Idempotency-Key`，数据库唯一约束 `uq_drive_cleanup_owner_idempotency` 保证并发或重试提交严格只创建并执行 1 次作业，且同一 `preview_id` 一经消费即标记为 `consumed` 不可二次复用。

---

## 7. 前端交互与页面改造设计

### 7.1 「设置 → 存储与维护」升级（[SettingsPage.tsx](../../web/src/pages/SettingsPage.tsx)）

- 在 `storage` 分区顶部引入双 Tab 分段切换：
  - **Google Drive 存储**（默认）→ `DriveStorageGovernance.tsx`
  - **本地磁盘与数据库** → 现有 `LocalStorageGovernance.tsx`
- 路由哈希（[route-state.ts](../../web/src/lib/route-state.ts)）支持 `#/settings/storage?tab=drive&focus=trash|models|outputs|misc` 与 `#/settings/storage?tab=local`。

### 7.2 `DriveStorageGovernance.tsx` 关键交互

1. **顶部总览卡**：账号选择器（切换报错直出不回退）+ 上次扫描时间 + 「刷新扫描」+ 双口径配额进度条（明示 Drive 用量 vs 全账号用量，截断时展示未完整提示）+ 9 桶分布与快捷诊断条。
2. **四大治理区块**：
   - **① 模型权重治理区**：三态引用徽章与筛选（仅 `unreferenced` 归入「确认无引用」）+ 批量/单个转 `remote_only` + `models_other` 野文件清理。
   - **② 作品图片与视频治理区**：空间画像（含 `original` vs `stripped` 拆分）+ 月份/工作流/子目录/Top 50 大文件切换 + 按天清未收藏 + 释放已上图床原图（`stripped` 独立勾选框，默认不勾选）。
   - **③ Studio 回收站区**：分栏展示「已核验可清空普通文件」与「受限项（文件夹/无权/未验归属）」，个人盘 `trashedTime` 为空时展示最后修改时间；提供恢复、单删、一键清空与未归类回收站差额说明。
   - **④ 缓存、输入素材与残留区**：聚合 `env-cache/`、`plugins/objects/` 状态（就地清理或跳转原生工作区管理）+ `native-comfy/input/`（在线实例运行时显示保护提示）+ `studio_other` 子目录明细。
3. **统一预演确认弹窗（绑定 `preview_id`）**：
   - 展示 `preview_id` 倒计时（过期自动要求重新预演）、账号名、目标件数、预计释放大小/配额、跳过保护数、风险警告与样本列表。
   - 删除模式单选：**默认选中「移入回收站（30 天可恢复，暂不释放配额）」**，可切换「永久删除（立即释放配额，不可恢复）」。
   - 若作业完成后存在 `uncertain_reconcile` 项，展示醒目提示条与「立即对账」按钮。

### 7.3 既有旧入口保留与轻量联动

- **模型库（[ModelStorageBreakdown.tsx](../../web/src/components/ModelStorageBreakdown.tsx) & [ModelDetailDrawer.tsx](../../web/src/components/ModelDetailDrawer.tsx)）**：完整保留原有模型分类堆叠条与 Drive 只读拆解，仅新增「前往空间治理」按钮与详情抽屉内的三态引用展示 + 「释放 Drive 文件（保留条目）」。
- **作品页（[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) & [GalleryViewer.tsx](../../web/src/components/GalleryViewer.tsx)）**：筛选栏旁增加体积汇总、按大小排序、存储态筛选与「空间治理」直达；`drive_offloaded` 作品显示「仅图床托管」角标（`stripped` 附加「无工作流副本」标识）与「拉回 Google Drive」按钮。
- **原生 ComfyUI（[NativeWorkspaceManager.tsx](../../web/src/components/NativeWorkspaceManager.tsx)）**：完整保留全部既有能力，仅在构建缓存页眉增加「前往全局 Drive 空间治理」链接。
- **顶栏状态弹窗（[GpuStatusPopover.tsx](../../web/src/components/GpuStatusPopover.tsx)）**：仅读本地持久化配额快照（零额外 API 扫描），≥85% / ≥95% 时显示紧凑配额预警条直达存储中心。

---

## 8. 分阶段实施计划与测试验收矩阵

### 8.1 稳健的四阶段交付节奏（只读先行，写底座严测后再放开写操作）

| 阶段 | 核心交付范围 | 独立可用价值与风险控制 |
| :--- | :--- | :--- |
| **Phase 1：纯只读基础框架（首批零误删风险交付）** | ① `drive_usage.py` 升级：严格多账号选择 `resolve_explicit_drive_account`（失效直报禁回退）、9 桶 + `size`/`quotaBytesUsed` 双口径、`truncated` 诚实标注、SQLite 持久化快照、**已验证归属的只读 Studio 回收站**（含 `cleanable`/`restricted` 区分与可空 `trashedTime`）；<br>② 设置页「存储与维护」升级为 Drive / 本地双 Tab（只读总览 + 只读回收站视图）；<br>③ 作品页新增体积汇总与按大小排序；顶栏持久化配额预警。 | 先彻底解决“全局空间黑盒、看不到图片占用、看不到回收站占用”的痛点，零数据破坏面。 |
| **Phase 2：写操作安全底座 + Studio 回收站写操作 + 模型权重治理** | ① Alembic `0016` 落地 `drive_cleanup_previews / drive_cleanup_jobs / drive_cleanup_items`、`preview_id` 强绑定契约、幂等执行器、429 退避与进程重启自动对账；<br>② 上线 Studio 回收站清空（仅 `cleanable` 普通文件）与恢复；<br>③ 补齐模型三态引用反查（含 `resolved_candidate.id`）、外链可取回校验、模型转 `remote_only`（过渡态+对账）、批量删除与 `models_other` 清理，联动 `ModelDetailDrawer`。 | 写操作底座一次性筑牢并完成故障演练验收，优先打通「回收站真释放配额」与「闲置大模型瘦身」。 |
| **Phase 3：作品策略清理 + `drive_offloaded` 图床托管闭环** | ① 落地 `native_offloaded_outputs`、`native_output_redirects` 与 `data/native-thumbs-pinned/`；<br>② 上线 `/outputs/summary` 多维画像与 4 类策略清理；<br>③ 上线 `outputs_offload_imgbed`（远端下载实测校验 + `stripped` 独立确认 + 超时不回滚对账）、作品页混排/浏览/筛选、`restore-drive` 幂等拉回与旧 ID 重定向；<br>④ 接入 `local_storage.py` 固定缩略图计量。 | 彻底整治图片/视频空间，同时保证已转存图床的作品继续可浏览、可检索、可安全拉回。 |
| **Phase 4：盲区补齐与联动打磨** | ① 上线 `native-comfy/input/`（带在线实例保护）与 `studio_other`（父链校验）治理；<br>② 治理页聚合 `env-cache/` 与 `plugins/objects/` 状态并支持就地清理或跳转；<br>③ 补齐全部旧入口深链跳转与移动端适配打磨。 | 补齐所有剩余盲区，形成完整闭环。 |

### 8.2 强制测试与验收矩阵（写操作上线前必过）

#### 后端自动化测试（`tests/test_drive_storage_governance.py`）
1. **账号与只读口径验收（Phase 1）**：
   - 显式传入已禁用/已归档/断连的 `account_id` 必须直接报错，**绝不静默回退到账号池其他账号**；
   - `storageQuota.usage`（全服务）与 `usageInDrive` 分离展示、`size` 与 `quotaBytesUsed` 独立累计、`truncated == true` 时差额标为未归类；
   - 个人盘 `trashedTime` 缺失时正常回退 `modifiedTime`；回收站正确区分 `cleanable`（`explicitlyTrashed` + 非文件夹 + `ownedByMe` + `canDelete` + 已验归属）与 `restricted`（文件夹 / 隐式 trashed / 非归属 / 无权删除）。
2. **预演绑定与写底座故障演练（Phase 2 写操作上线前置硬门槛）**：
   - **预演后文件状态变化**：签发 `preview_id` 后模拟文件被修改/新增/新收藏/新进入活跃下载，执行时只跳过受影响项且绝不把新增文件纳入删除；过期或已消费的 `preview_id` 直接拒绝；
   - **Drive 成功但响应超时**：注入 `_DriveTransportError` 模拟 Drive 已删除但 VPS 未收到响应，验证项落为 `uncertain_reconcile`、作品托管记录**绝不误删回滚**、模型保持 `offloading`，随后对账准确收敛到终态；
   - **Drive `404` 语义区分**：账号凭据失活引发的 404 不误判为删除成功，仅在凭据与根目录健康时收敛；
   - **进程重启恢复**：模拟进程中断留下 `running` / `offloading` / `restoring` 中间态，重启后启动对账器能自动完成收敛且无重复删除或悬空记录；
   - **重复提交幂等**：同一 `Idempotency-Key` 并发或顺序提交两次，严格只执行一次清理并返回同一 `job_id`；
   - **回收站范围硬拦截**：尝试将文件夹、隐式 trashed 文件或非 `AI-Studio/<owner>/` 文件传入清理，全部被拒绝或跳过。
3. **模型与作品专项验收（Phase 2–3）**：
   - 模型三态引用：通过 `resolved_candidate.id` 命中的模型标记为 `referenced`（不误报 0 引用）；存在解析失败工作流时标记为 `unknown`（不进入 0 引用筛选）；外链失效时拒绝卸载为 `remote_only`；
   - 图床远端校验与 `stripped` 分离：远端 404 / 非图片内容 / `original` 哈希不匹配均跳过并保留 Drive 原图；未勾选 `allow_stripped` 时自动排除 `stripped` 项；
   - 拉回 Drive 幂等与旧链保活：首次上传超时重试通过 `appProperties.studio_restore_token` 复用已上传文件不产生副本，且旧 `file_id` 通过 `native_output_redirects` 仍可访问；
   - [tests/test_local_storage_governance.py](../../tests/test_local_storage_governance.py) 验证 `native-thumbs-pinned` 计入 `pinned_thumb_bytes` 且不被 `thumb_cache` 清空。

#### 前端测试与静态检查
- `web/tests/` 新增多账号严格切换报错、双口径配额条与截断提示、`preview_id` 倒计时与默认选中「移入回收站」、`stripped` 独立勾选确认、`drive_offloaded` 卡片角标与路由深链单测；
- `npm run build`（TypeScript + Vite 构建）与全量 `pytest` 通过。
