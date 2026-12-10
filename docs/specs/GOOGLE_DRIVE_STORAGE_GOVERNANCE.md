# Google Drive 存储空间治理中心技术设计方案

> **基线版本**：本文档基于提交 `d152059` 编写。方案遵循项目既有安全与架构边界（Google Drive 最小权限 `drive.file`、零 GPU 消耗纯离线/API 治理、先预演 Preview 后确认 Confirm 闭环、加密凭据不泄露、有界内存），并与现有 [本地存储治理](../../api/app/local_storage.py)、[原生 ComfyUI 离线工作区管理](NATIVE_COMFYUI_WORKSPACE_MANAGER.md) 和 [CloudFlare-ImgBed 图床集成](../../api/app/imgbed_routes.py) 无缝协同。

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
| **模型减容方式** | 支持 **「释放 Drive 文件并保留条目（转为 `remote_only`）」**：删除 Drive 物理权重文件，保留模型库记录、标签、触发词与外部下载源，后续需要时可直接远程加载或一键重下回 Drive。 |
| **作品图床减容方式** | 采用 **方式 A：图床托管态（`drive_offloaded`）**——清理已上传外部图床的 Drive 原图以释放 Drive 空间，但在 Studio 中保留作品元数据、固定 WebP 缩略图、收藏状态、工作流归属与图床 URL；作品页继续正常展示（带「仅图床托管」角标，看大图走图床 URL，并支持随时拉回 Drive）。 |
| **默认删除模式** | 治理中心的所有清理操作 **默认选中「移入回收站」**（安全可恢复，30 天内可撤回，同时在 UI 明确提示“移入回收站暂不释放配额，可在下方 Studio 回收站统一彻底清空”）；同时允许用户在确认弹窗中手动切换为 **「永久删除（立即释放 Drive 配额）」**。 |
| **OAuth 权限边界** | 严格保持现有最小权限 `https://www.googleapis.com/auth/drive.file`，**不**请求全盘 `drive` scope；通过查询 `trashed = true` 的本应用文件并逐项调用 `DELETE /files/{fileId}` 实现「清空 Studio 回收站」。 |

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
        ModelRoutes["model_library_routes.py<br/>+ offload-remote / 引用计数增强"]
        OutRoutes["native_outputs_routes.py<br/>+ 空间聚合 / offloaded 混排 / restore-drive"]
        WsRoutes["native_routes.py (现有)<br/>/workspace/env-cache & orphan-objects"]
    end

    subgraph Core["核心服务层 (api/app/gpu)"]
        Usage["drive_usage.py (升级)<br/>多账号扫描 / 9桶拆解 / SQLite快照 / 回收站索引"]
        Gov["drive_storage_governance.py (新增)<br/>Preview预演 / 批量清理执行器 / 429限流 / 保护校验"]
        ModLib["model_library.py (增强)<br/>原生工作流引用反查 / offload_to_remote"]
        Outputs["native_outputs.py (增强)<br/>增量索引统计 / drive_offloaded 合并与拉回"]
    end

    subgraph Persist["持久化层"]
        DB[("SQLite / Postgres<br/>settings: drive-usage-snapshot:*<br/>native_offloaded_outputs (新增表)<br/>gpu_model_library / native-outputs-index")]
        FS["VPS 私有目录<br/>data/native-thumbs-pinned/<owner_hash>/"]
        Drive["Google Drive API v3 (drive.file)<br/>AI-Studio/<owner>/* + trashed=true"]
        ImgBed["CloudFlare-ImgBed (可选外部图床)"]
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

1. **零 GPU 消耗与零账本越界**：所有 Drive 空间扫描、预演、清理、转 `remote_only`、转 `drive_offloaded` 与回收站清空均由 VPS 直接调用 Google Drive v3 API 完成，绝不触发 Colab 算力分配或 CU 消耗。
2. **统一「先预演 → 再确认」安全闭环**：所有具破坏性或批量修改的清理接口均成对提供 `/preview` 与执行端（强制要求 `confirmed: true`）；预演必须返回精确的待操作件数、预计释放字节数、受保护跳过件数、警告列表与样本清单。
3. **最小权限 `drive.file` 兼容**：严禁依赖全盘 `drive` scope 或调用 `files.emptyTrash`；回收站清理仅枚举本应用可见的 `trashed = true` 文件，并逐个校验归属后再执行 `DELETE /files/{id}`。
4. **严格保护运行中资源与用户高价值数据**：
   - 模型：正在下载/校验（`ACTIVE` 状态）或被其他索引行共享同一 `drive_file_id` 的物理文件禁止释放或删除；非 `managed_file` 的外部/历史文件按明确提示与二次确认边界处理。
   - 作品：按时间清理未收藏作品时，已收藏作品强制受保护；转为 `drive_offloaded` 时必须先成功生成并校验固定缩略图 + 写入持久化记录，再操作 Drive 原文件（失败可回滚，不丢记录）。
   - 输入素材与缓存：`native-comfy/env-cache/` 与 `plugins/objects/` 继续复用 [native_workspace.py](../../api/app/gpu/native_workspace.py) 的离线写锁（原生实例运行时禁止写入）；`native-comfy/input/` 清理时跳过活跃/近期运行中任务引用的素材（在线保护窗口，默认最近 24 小时或有活跃原生实例时额外提示）。
5. **批量操作防超时与防限流**：Drive 批量删除/清空使用有界线程池（并发 ≤ 4）、针对 HTTP `429 / 500 / 502 / 503 / 504` 做指数退避重试；大批量任务（超过阈值如 > 50 个文件）以**后台清理作业（Job）+ 轮询进度**执行，避免反代 60s HTTP 超时，且支持部分失败汇总与安全重试。
6. **索引一致性与自动自愈**：任何 Drive 清理完成后，同步更新或失效 `drive_usage` 持久化快照、`native_outputs` 增量索引缓存以及模型库缓存；若用户从回收站恢复了一个此前已 `drive_offloaded` 的原文件，作品列表合并逻辑自动识别同一 `file_id` 并平滑回退为在线 Drive 态，避免重复卡片。

---

## 3. 存储与数据模型设计

### 3.1 Google Drive 目录分类升级（7 桶 → 9 桶）

对 [drive_usage.py](../../api/app/gpu/drive_usage.py) 的分类规则进行向后兼容扩展，补齐 `native_input` 与 `studio_trash`，并保留对每个关键桶的可下钻明细：

| 分类 Key | 中文名称 | 匹配路径 / 条件 | 可下钻明细与主要治理动作 |
| :--- | :--- | :--- | :--- |
| `models_indexed` | 模型库已索引 | `models/**` 且 `file_id ∈ gpu_model_library` | 模型治理列表：0引用筛选、转为 `remote_only`、删除 |
| `models_other` | models 目录未索引文件 | `models/**`（排除 `native-index/`）且未在模型库索引 | 野文件清单：按大小排序、勾选清理 |
| `native_outputs` | 原生 ComfyUI 作品 | `native-comfy/output/**` | 作品空间画像 + 4 类策略清理 + 图床托管释放 |
| `native_env_cache` | 原生环境缓存 | `native-comfy/env-cache/**` | 复用 `native_workspace` 缓存清理 |
| `native_plugins` | 自定义节点归档 | `native-comfy/plugins/**` 与旧版 `custom_nodes/**` | 复用 `native_workspace` 孤立归档清理 + 跳转工作区管理 |
| `native_input` | **原生上传参考素材（新增拆出）** | `native-comfy/input/**` | 输入素材列表：按大小/时间清理过期参考图与视频 |
| `native_workspace` | 原生工作流与配置 | `native-comfy/user/**`、`warmup/**`、`workflows-archived/**` 等其余子目录 | 体积通常极小（KB 级），提供跳转工作区管理 |
| `studio_other` | 其他 Studio 残留 | `runtime-cache/**`、旧版 `outputs/**` 及其他顶层目录 | 按一级/二级子目录汇总 + 展开文件明细与清理 |
| `studio_trash` | **Studio 回收站（新增独立统计）** | `trashed = true`（本应用可见的全部回收站文件，独立于活跃目录合计） | 回收站文件清单：恢复 / 单删 / 一键清空 Studio 回收站 |

> **向后兼容说明**：`studio_total_bytes` 保持为活跃文件（前 8 桶）之和，与原 `ModelStorageBreakdown.tsx` 语义一致；新增顶层字段 `trash_summary`（`studio_trash_bytes`、`studio_trash_count`、`external_trash_bytes = max(0, quota.usage_in_drive_trash - studio_trash_bytes)`）与 `other_drive_bytes = max(0, quota.usage - studio_total_bytes - quota.usage_in_drive_trash)`，支撑总配额进度条的完整四段式拆解。

### 3.2 Drive 扫描快照持久化与多账号支持

当前 `drive_usage.py` 将扫描结果仅存在进程内存 `_CACHE` 中（TTL 5 分钟），服务重启即丢失，且仅支持默认单个 Drive 账号。升级如下：

1. **多账号解析**：
   - 新增 `list_drive_storage_accounts(repo, owner_id)`，返回所有已连接 Google Drive 且未归档/禁用的独立存储账号（剔除 `delegated_to` 代理关系后的真实目标存储账号去重列表），并标注当前默认模型库账号 / 活跃原生租约账号。
   - `collect_drive_usage(..., account_id=None, force_refresh=False)` 支持显式传入 `account_id`。
2. **SQLite 持久化快照**（`settings` 表，零表结构变更）：
   - Key：`drive-usage-snapshot:<sha256(owner_id + "\0" + account_id)[:32]>`
   - 存储内容：
     - `schema: 2`、`scanned_at`、`account_id`、`account_alias`、`truncated`
     - `quota`（`limit`, `usage`, `usage_in_drive`, `usage_in_drive_trash`）
     - `categories`（8 个活跃桶字节数与文件数）
     - `trash_summary`（`studio_trash_bytes`, `studio_trash_count`, `external_trash_bytes`）
     - `subtrees`：仅保留**有界大小**的治理索引摘要（`models_other` 前 500 大项、`native_input` 前 500 项、`studio_other` 按子目录聚合 + 前 500 项、`studio_trash` 前 1000 项；总计严格控制单条 JSON < 512 KB，避免膨胀 SQLite）。
   - 打开「设置 → 存储与维护」时优先秒读持久化快照（展示“上次扫描于 XX 分钟前”），点击「刷新扫描」或执行清理后增量刷新/重新扫描。
3. **扫描分页上限优化**：
   - 将 `_bulk_list_app_entries` 单次全量扫描的安全分页上限从 `25` 页适度放宽至可配置上限（默认 `50` 页，约 50,000 条），同时复用一次扫描请求同时构建活跃树（`trashed = false`），并额外发一次轻量分页查询 `q="trashed = true"` 统计 Studio 回收站（通常条目很少，1~2 页即可完成）。

### 3.3 新增数据库表：`native_offloaded_outputs`（方式 A 核心持久化）

由于用户长期把作品转存图床并释放 Drive 原图后，托管记录可能增长到数千甚至上万条，**不适合**塞进 `settings` 表的单个 JSON 大字段（否则每次增删都要重写整块 JSON）。因此新增独立表，沿用 [db.py](../../api/app/db.py) 的 `CommonMixin` 规范，通过 Alembic 迁移 `migrations/versions/0016_drive_storage_governance.py` 创建：

- **表名**：`native_offloaded_outputs`
- **列定义**：继承 `CommonMixin`（`id`, `owner_id`, `project_id`, `state`, `version`, `data`, `created_at`, `updated_at`），新增索引列与联合索引：
  - `id`：`String(64)` 主键，确定性生成 `nfo_<sha256(owner_id + "\0" + file_id)[:32]>`（保证幂等，不会为同一原文件重复建行）
  - `owner_id`：`String(128)`（索引）
  - `state`：`String(64)` — `"offloaded"`（正常托管中） / `"restoring"`（正在拉回 Drive）
  - `account_id`：`String(128)`（可空，记录原 Drive 账号 ID，用于多账号匹配与拉回默认目标）
  - `file_id`：`String(200)`（原 Google Drive `file_id`，与 `owner_id` 构成唯一索引 `uq_native_offloaded_owner_file`）
  - `source_created_at`：`DateTime(timezone=True)`（原作品创建时间，建立 `ix_native_offloaded_owner_source_created` 索引以支持作品页按时间倒序稳定混排）
  - `data`（JSON）：
    ```json
    {
      "filename": "ComfyUI_00123_.png",
      "subfolder": "2026-12",
      "path": "2026-12/ComfyUI_00123_.png",
      "mime": "image/png",
      "original_size": 4823104,
      "width": 1024,
      "height": 1536,
      "md5": "d41d8cd98f00b204e9800998ecf8427e",
      "modified_at": "2026-12-08T10:20:30+00:00",
      "created_at": "2026-12-08T10:20:30+00:00",
      "account_id": "acct_xxx",
      "account_alias": "主力盘",
      "offloaded_at": "2026-12-10T02:00:00+00:00",
      "offload_delete_mode": "trash",
      "imgbed": {
        "remote_id": "colab-studio/2026-12/ComfyUI_00123_.png",
        "url": "https://img.example.com/file/...",
        "folder": "colab-studio/2026-12",
        "upload_mode": "original",
        "uploaded_at": "2026-12-09T08:00:00+00:00",
        "base_url": "https://img.example.com"
      },
      "pinned_thumb_key": "<sha256(file_id)[:32]>.webp"
    }
    ```

**固定缩略图存储与本地治理联动**：
- 存放路径：`data/native-thumbs-pinned/<sha256(owner_id)[:20]>/<sha256(file_id)[:32]>.webp`（480px WebP，质量 82，**不受 `thumb_cache` 清空影响**）。
- [local_storage.py](../../api/app/local_storage.py) 中的 `pinned_thumb_bytes` 将同时统计 `asset-thumbs-pinned/` 与 `native-thumbs-pinned/`，确保 VPS 本地磁盘占用账目清晰、永不出现孤立无统计目录。

### 3.4 逻辑 ID 不变量与元数据无缝继承

`native_offloaded_outputs` 沿用原 Drive `file_id` 作为对外展示的逻辑作品 `id`，带来以下天然一致性优势：
1. **收藏无缝保留**：现有 `native-output-favorites` 集合以 `file_id` 为键，释放 Drive 原图后收藏不丢。
2. **工作流归属无缝保留**：现有 `native-output-attribution` 以 `file_id` 为键，按工作流筛选和归属徽章继续生效。
3. **工作流封面无缝保留**：若某工作流封面设为 `native:<file_id>`，缩略图接口会优先读取 `native-thumbs-pinned`，封面不会裂图。
4. **深链 URL 不失效**：`#/gallery?asset=<file_id>` 依然可直接打开作品预览。
5. **拉回 Drive 时的原子迁移**：执行「拉回 Drive」时，新上传的文件会得到新 `new_file_id`；后端在同一互斥锁保护下迁移 `favorite`、`imgbed`、`attribution`、以及引用 `native:<old_file_id>` 的工作流封面 `cover_asset_id` 到 `new_file_id`，最后删除 `native_offloaded_outputs` 行与固定缩略图。
6. **回收站恢复自愈**：若用户此前选择「移入回收站」释放原图，随后又在回收站把它恢复回 `native-comfy/output/`，Google Drive 会保持原 `file_id`；`list_native_outputs` 合并两路数据源时，若活跃 Drive 列表已出现相同 `file_id`，自动以 Drive 在线记录为准并后台清理冗余的 `native_offloaded_outputs` 行与固定缩略图。

### 3.5 模型原生工作流引用反查设计

填补 [model_library.py:334](../../api/app/gpu/model_library.py#L334) `reference_counts()` 的空缺：

- **数据来源**：复用 [native_workspace.py](../../api/app/gpu/native_workspace.py) 的活跃工作流（`comfy`）与预热工作流（`warmup`）缓存（不计入已归档 `workflows-archived`，但可单独标注 `archived_reference_count`）。
- **解析逻辑**：遍历缓存的工作流 JSON，调用既有 [model_dependencies.py](../../api/app/gpu/model_dependencies.py) 的 `inspect_workflow(payload, models)` 匹配到 `model_id`，产出：
  - `active_references[model_id]`：`[{ source, path, title }]`
  - `archived_references[model_id]`：`[{ source, path, title }]`
- **性能与缓存**：在 `settings` 或进程内按 `(owner_id, workflows_digest, models_digest)` 缓存反查结果；当工作流增删改、归档/恢复或模型库变更时自动失效。若尚未扫描过工作流（如首次打开），给出“按需计算引用关系”或复用最近一次工作区扫描结果，**绝不在 `GET /api/gpu/model-library` 列表接口上做同步全盘 Drive 网络阻塞**。

---

## 4. 核心治理模块详细设计

### 4.1 顶层总览与账号配额卡

1. **账号切换栏**：
   - 若用户连接了 1 个 Drive 账号，展示账号别名与状态徽章；若连接了多个独立 Drive 存储账号，提供下拉/胶囊切换，并展示各账号的简要已用比例。
2. **四段式配额进度条**：
   - 总量 = `quota.limit`（兼容无限配额账号仅展示绝对体积）。
   - 四段拆解：
     1. `AI-Studio 活跃数据`（`studio_total_bytes`）
     2. `Studio 回收站`（`studio_trash_bytes`）
     3. `网盘其他文件及非本应用回收站`（`quota.usage - studio_total_bytes - studio_trash_bytes`）
     4. `剩余可用空间`
   - 阈值视觉：使用率 ≥ 85% 黄色预警，≥ 95% 红色告警。
3. **快捷诊断条（可释放空间估算）**：
   - 自动汇总当前几项立即可释放的大头：
     - `Studio 回收站可立即释放：X GB`
     - `0 引用可转云端模型：Y GB（N 个）`
     - `已上传图床的 Drive 原图：Z GB（M 张）`
     - `30 天前未收藏作品：W GB（K 项）`
     - `环境缓存 + 孤立插件归档：V GB`
   - 点击任意一项直接平滑滚动/展开到对应治理模块。

### 4.2 模块 A：模型权重治理（`models/`）

#### A.1 视图与筛选能力
- **筛选器**：
  - 快捷预设：「全部已落盘模型」「**0 活跃引用闲置模型**」「**可转为云端引用（有外链）**」「无外部来源（仅手动/本地上传）」「按体积倒序」。
  - 分类筛选：Checkpoint / Diffusion / LoRA / Text Encoder / VAE / ControlNet / Upscale / 其他。
  - 搜索框：按 `display_name` / `filename` / `relative_path` / `tags` 过滤。
- **每行展示**：名称、类型徽章、体积、状态、**活跃工作流引用数**（悬浮/点击展开引用工作流列表）、**是否具备外部下载源**（HF / Civitai / 直链徽章，或「无外链」提示）、操作按钮。

#### A.2 治理动作

1. **单个 / 批量「释放 Drive 文件（转为云端引用 `remote_only`）」**：
   - **前置资格校验**：
     - `state == "ready"` 且 `drive_file_id` 非空；
     - `managed_file` 为真（若为历史非托管外部导入，提示不可自动删除物理文件）；
     - 存在有效可重下外部来源：`source not in {"drive", "upload", "legacy_cache"}`（即具备 `source_url` / `download_url`）或已通过 `external_source` 绑定有效外链；
     - 无处于 `ACTIVE` 状态的 `model_downloads` 任务；
     - 无其他模型库记录共享同一 `drive_file_id`（若存在重复索引，引导先执行既有 `POST /api/gpu/model-library/deduplicate`，或勾选将共享同一物理文件的全部条目一并转 `remote_only`）。
   - **执行步骤**：
     1. 依据用户选择的 `delete_mode`（默认 `trash`，可选 `permanent`）操作 Google Drive 文件（`PATCH trashed=true` 或 `DELETE`）。
     2. 原子更新模型库记录：`state = "remote_only"`、`drive_file_id = None`、`drive_account_id = None`、`error = None`；完整保留 `size`、`sha256`、`display_name`、`tags`、`trigger_words`、`source_url`、`external_source`、`relative_path`。
     3. 失效 `drive_usage` 快照缓存。
   - **无外链模型引导**：在行内提供快捷入口「绑定外部链接」，绑定后立即可转为云端引用；或选择「彻底删除索引与文件」。
2. **批量删除模型（索引 + 物理文件）**：
   - 若被活跃工作流引用，预演结果强制标红警告并列出受影响工作流，需显式 `confirm_references: true`。
   - 支持选择 `delete_mode: "trash" | "permanent"`。
3. **`models_other` 未索引文件清理**：
   - 折叠面板列出 `AI-Studio/<owner>/models/` 中未在模型库登记的文件（相对路径、体积、修改时间）。
   - **安全保护**：自动排除 `models/native-index/` 内部索引目录、排除当前有活跃模型下载任务对应的 `.partial`/传输目标，排除 `drive_file_id` 已被任何模型行引用的文件；支持勾选按 `trash` / `permanent` 清理。

### 4.3 模块 B：作品图片与视频治理（`native-comfy/output/`）

#### B.1 空间画像（毫秒级基于增量索引计算）
复用 [native_outputs.py](../../api/app/gpu/native_outputs.py) 已有的 SQLite 快照 + Changes API 增量索引，汇总以下指标：
- **核心指标卡**：Drive 活跃作品总大小与总数；图片 vs 视频拆分（体积 + 数量）；已收藏 vs 未收藏拆分；**已上传图床且原图仍在 Drive 的可释放体积与张数**（额外标出其中 `upload_mode == "stripped"` 的张数）；**当前仅图床托管（`drive_offloaded`）作品数**。
- **多维分布视图**（切换 Tab）：
  - **按月份**：柱状/条形占比，直观看出历史月份囤积。
  - **按工作流**：每个工作流（含「未归属」）的件数与占用字节数，可一键针对某工作流发起未收藏清理。
  - **按子目录**：`subfolder` 维度体积排行。
  - **Top 50 大文件榜**：按 `size` 降序展示最大作品（带缩略图、尺寸/时长、收藏与图床状态），支持直接多选清理。

#### B.2 四类批量策略清理（全部 Preview → Confirm）

| 策略 Action | 参数 | 安全保护与提示 |
| :--- | :--- | :--- |
| `outputs_unfavorited_by_age` | `older_than_days` (`7/14/30/60/90/0`)、`media_type` (`all/image/video`)、`workflow_key` (可选)、`subfolder` (可选)、`delete_mode` (`trash/permanent`) | **强制跳过已收藏作品**；预演明确显示跳过收藏数、预计释放体积与样本文件名。 |
| `outputs_offload_imgbed` | `include_favorited` (`false` 默认 / `true`)、`older_than_days` (可选)、`delete_mode` (`trash/permanent`) | 仅处理 `mime.startswith("image/")` 且 `imgbed.remote_id && imgbed.url` 完整的在盘作品；若包含 `upload_mode == "stripped"` 的图片，预演明确警示“这些图片上传图床时已去除元数据，删除 Drive 原图后将无法从图床原图提取 ComfyUI 工作流 JSON”。 |
| `outputs_by_selection` | `file_ids`（来自 Top 大文件榜或作品页批量选中）、`delete_mode` (`trash/permanent`) | 若选中包含已收藏作品，预演明确标出数量并需二次确认。 |
| `outputs_offload_single` | 单个 `file_id`、`delete_mode`（在作品详情或批量操作栏也可触发） | 与批量 `outputs_offload_imgbed` 复用同一原子事务逻辑。 |

#### B.3 方式 A：`drive_offloaded`（仅图床托管态）完整闭环

1. **执行释放（Drive → `drive_offloaded`）原子顺序**：
   对每张待释放图片持有 `asset_mutation_lock(owner_id, f"native:{file_id}")`：
   1. 复核 `imgbed` 记录仍有效（`remote_id` 与 `url` 非空），且尚未 `drive_offloaded`。
   2. **先生成固定缩略图**：优先复用已有 `native-thumb-cache` 中的 WebP，若不存在则从 Drive 拉取（或回退从图床拉取）生成 480px WebP 并原子写入 `data/native-thumbs-pinned/<owner_hash>/<key>.webp`。**缩略图落盘失败则中止该项，绝不删 Drive 文件**。
   3. **先写入 `native_offloaded_outputs` 表**（记录完整元数据、原 `file_id`、`original_size`、`imgbed`、`pinned_thumb_key`、`offload_delete_mode`）。
   4. **再删除 Google Drive 原文件**（`PATCH trashed=true` 或 `DELETE`；若 Drive 返回 404 视为已释放）。若 Drive 删除失败且非 404，则回滚删除刚写入的 `native_offloaded_outputs` 行（保留缩略图无害或同步清理）并记入失败明细。
   5. 从 `native_outputs` 内存/持久化活跃快照中移除该 `file_id`（**保留** `favorites`、`attribution`、`imgbed` 映射！）。
2. **作品页混排与浏览体验（[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) & [GalleryViewer.tsx](../../web/src/components/GalleryViewer.tsx)）**：
   - `list_native_outputs` 读取 Drive 活跃快照 + 查询 `native_offloaded_outputs`，按 `file_id` 去重合并（活跃 Drive 优先），统一应用所有筛选（媒体类型、收藏、图床、搜索、子目录、工作流、来源、日期范围，并新增存储态筛选：`all` / `on_drive` / `drive_offloaded`）和排序（新增 `sort=newest | largest`，按体积降序定位大文件）。
   - 返回项新增字段：
     - `drive_offloaded: boolean`
     - `drive_offloaded_at: string | null`
     - `storage_bytes_on_drive: number`（托管态为 `0`，在盘态为 `size`）
   - 缩略图接口 `GET /api/gpu/native/outputs/{file_id}/thumbnail`：命中 `drive_offloaded` 时直接返回 `native-thumbs-pinned` 中的 WebP（若意外缺失则按需从图床重生成）。
   - 原图预览 / 下载接口 `GET /api/gpu/native/outputs/{file_id}/content`：
     - 托管态时通过受控后端出站代理（复用 `CloudFlareImgBedClient` 同源主机校验与 SSRF 护栏）流式拉取图床原图，或前端大图查看器直接展示带「仅图床托管」角标的预览；保持批量打包 ZIP、反推、设为参考图、提取工作流（仅 `upload_mode == "original"` 时可用；`stripped` 模式明确提示无工作流元数据）全部平滑可用。
   - **删除与解绑语义**：
     - 对 `drive_offloaded` 作品点击「删除图床」：阻止直接留空壳（提示“该图已无 Drive 原图，删除图床将同时彻底移除此作品记录”或提供“先拉回 Drive 再删图床”）。
     - 对 `drive_offloaded` 作品点击「从作品库删除」：提供选项「仅移除 Studio 记录（保留图床远端）」或「同时删除图床远端文件」，并清理 `native_offloaded_outputs`、固定缩略图、收藏与归属记录。
3. **拉回 Google Drive（`POST /api/gpu/native/outputs/{file_id}/restore-drive`）**：
   - 持有 `asset_mutation_lock`，复用 [imgbed_routes.py](../../api/app/imgbed_routes.py) 既有 SSRF/站点核验逻辑从图床下载图片字节并经 Pillow 严格校验（格式、尺寸、大小上限）。
   - 上传回 Google Drive `AI-Studio/<owner>/native-comfy/output/<原 subfolder>/<原 filename>`，获得新 `new_file_id`。
   - 原子迁移：`favorites`、`imgbed` 绑定、`attribution` 记录、以及引用 `native:<old_file_id>` 的工作流封面 `cover_asset_id` 全部迁移至 `new_file_id`；将新项插入 `native_outputs` 快照；删除 `native_offloaded_outputs` 行与固定缩略图。
   - 返回更新后的完整作品对象（带新 `id` 及 `replaced_file_id` 供前端无缝替换当前卡片和路由）。

### 4.4 模块 C：Studio 回收站管理

1. **数据读取**：
   - Drive 查询：`q="trashed = true"`，`fields="nextPageToken,files(id,name,mimeType,size,modifiedTime,trashedTime,parents)"`。
   - 展示列表：文件名、推测来源分类（根据父目录 ID 或扩展名粗判：模型权重 / 作品图视频 / 工作流 / 缓存归档 / 其他）、体积、移入回收站时间。
   - **差额说明条**：当 `quota.usage_in_drive_trash > studio_trash_bytes` 时，清晰提示：
     > 「Studio 回收站占用 X GB（可在此一键彻底清空）；另有 Y GB 属于你 Google Drive 中非本应用创建的回收站文件，受最小权限 `drive.file` 限制无法越权操作，请前往 Google Drive 网页版回收站清空。」
2. **操作能力**：
   - **单选 / 多选恢复**：调用 `PATCH /files/{id}` `{"trashed": false}`；恢复后若属于 `native-comfy/output/` 自动触发增量刷新，若属于模型库且原记录已删则提示可在模型库重新扫描或关联。
   - **单选 / 多选永久删除**：预演 → 二次确认 → `DELETE /files/{id}`。
   - **一键清空 Studio 回收站**：预演列出总文件数、总可释放字节数、最大 10 个文件样本 → 明确二次确认（需勾选或确认“永久删除不可恢复”）→ 后台批量 `DELETE /files/{id}`，完成后自动刷新配额与扫描快照。

### 4.5 模块 D：原生缓存、插件归档、输入素材与残留（聚合与盲区补齐）

1. **环境缓存（`native-comfy/env-cache/`）与孤立插件归档（`native-comfy/plugins/objects/`）**：
   - 在存储治理中心展示汇总卡片（份数、总占用、异常偏大/残缺提醒、当前可回收孤立归档体积）。
   - 提供「就地清理」（直接复用既有 `DELETE /api/gpu/native/workspace/env-cache` 与 `POST /api/gpu/native/workspace/orphan-objects/cleanup`，遵守同样的离线写锁）以及「打开原生工作区管理」跳转按钮（前往细粒度禁用/归档工作流与插件）。
2. **`native-comfy/input/` 参考素材治理（新增补齐）**：
   - 列出上传到 Drive 的历史参考图片与参考视频（按大小或修改时间排序），展示总体积与文件数。
   - 支持按保留天数清理（7 / 14 / 30 天前 / 全部，默认保护最近 24 小时内修改的文件，且原生实例运行时给出提示），同样走 Preview → Confirm + `trash / permanent`。
3. **`studio_other` 残留目录治理（新增补齐）**：
   - 按一级子目录（如 `runtime-cache`、旧版 `outputs`、其他未归类目录）分组展示文件数与体积，展开可查看文件清单。
   - 仅允许清理 `AI-Studio/<owner>/` 下的明确文件（通过父链校验，绝不误删 `AI-Studio` 根目录、`<owner>` 根目录或 `models`/`native-comfy` 顶层目录本身），走 Preview → Confirm + `trash / permanent`。

---

## 5. REST API 契约设计

沿用仓库既有统一响应信封 `ok(data, request)`、鉴权口径（只读查询使用 `current_user`，全部写/清理接口与预演均额外要求 `admin(user)`，与 [storage_routes.py](../../api/app/storage_routes.py) 保持一致）。

### 5.1 新增主路由：`api/app/drive_storage_routes.py`（前缀 `/api/gpu/storage/drive`）

| 方法与路径 | 权限 | 说明 |
| :--- | :--- | :--- |
| `GET /accounts` | `current_user` | 列出所有可治理的独立 Drive 存储账号及默认推荐账号 |
| `GET /overview` | `current_user` | 获取指定账号（`account_id` 可选）的 Drive 空间总览（配额四段拆解、9 桶分类、可释放诊断摘要、上次扫描时间）；`refresh=true` 强制重扫，默认优先读 SQLite 持久化快照 |
| `GET /models` | `current_user` | 获取模型空间治理视图（合并 `gpu_model_library` + 原生工作流引用数 + `remote_only` 资格判定 + `models_other` 野文件列表） |
| `GET /outputs/summary` | `current_user` | 基于 `native_outputs` 增量索引返回作品空间画像（图/视频、收藏/未收藏、已上图床可释放、按月/工作流/子目录聚合、Top 大文件榜） |
| `GET /trash` | `current_user` | 获取 Studio 回收站文件清单（分页/排序）与 `external_trash_bytes` 差额 |
| `GET /misc` | `current_user` | 获取 `native-comfy/input/` 文件清单与 `studio_other` 按子目录明细 |
| `POST /cleanup/preview` | `admin` | **统一清理预演入口**：支持所有治理 Action（`models_offload_remote`, `models_delete`, `models_other`, `outputs_unfavorited_by_age`, `outputs_offload_imgbed`, `outputs_by_selection`, `native_input`, `studio_other`, `trash_empty`, `trash_delete`, `trash_restore`），返回件数、预计释放字节、跳过保护数、警告与样本 |
| `POST /cleanup/execute` | `admin` | **统一清理执行入口**（要求 `confirmed: true` + `Idempotency-Key` + `delete_mode: "trash" \| "permanent"`）；小批量（≤ 30 项）同步返回结果，大批量自动转后台作业并返回 `job_id`（`202 Accepted`） |
| `GET /cleanup/jobs/{job_id}` | `current_user` | 查询大批量 Drive 清理后台作业的实时进度（`processed / total / succeeded / failed / skipped / freed_bytes / errors`） |

#### 预演与执行请求/响应示例

```json
// POST /api/gpu/storage/drive/cleanup/preview
{
  "account_id": "acct_xxx",
  "action": "outputs_offload_imgbed",
  "delete_mode": "trash",
  "params": {
    "include_favorited": false,
    "older_than_days": 0
  }
}

// 200 OK
{
  "action": "outputs_offload_imgbed",
  "delete_mode": "trash",
  "releases_quota_immediately": false,
  "item_count": 142,
  "estimated_bytes": 612345678,
  "protected_skipped_count": 28,
  "warnings": [
    "默认「移入回收站」暂不释放 Drive 配额，确认后可在「Studio 回收站」统一彻底清空。",
    "其中 19 张图片上传图床时采用了去除元数据（stripped）模式，释放 Drive 原图后将无法再从图片提取 ComfyUI 工作流。"
  ],
  "samples": [
    { "id": "1abc...", "label": "2026-12/ComfyUI_00123_.png", "bytes": 4823104, "extra": "stripped" }
  ]
}
```

### 5.2 既有路由增量扩展

1. **模型库路由（[model_library_routes.py](../../api/app/model_library_routes.py)）**：
   - `GET /api/gpu/model-library`：继续保留，可选参数 `include_references=true` 返回真实的活跃工作流引用数；`GET /api/gpu/model-library/{model_id}` 返回 `references` 活跃工作流列表与 `can_offload_remote: bool`、`offload_blocked_reason: string | null`。
   - 新增 `POST /api/gpu/model-library/{model_id}/offload-remote`（`admin`，入参 `{ "confirmed": true, "delete_mode": "trash" | "permanent" }`）：供模型库详情抽屉直接对单个模型执行“释放 Drive 文件并转为云端引用”。
   - `DELETE /api/gpu/model-library/{model_id}`：新增可选查询参数 `permanent: bool = False`（默认 `False` 移入回收站，保持完全向后兼容）。
   - `GET /api/gpu/model-library/drive-usage`：继续保留供 `ModelStorageBreakdown.tsx` 使用，底层复用升级后的 `drive_usage.py`（自动享受持久化快照与新字段）。
2. **原生作品路由（[native_outputs_routes.py](../../api/app/native_outputs_routes.py)）**：
   - `GET /api/gpu/native/outputs`：
     - 新增查询参数 `storage: "all" | "on_drive" | "offloaded"`（默认 `"all"`）与 `sort: "newest" | "largest"`（默认 `"newest"`）。
     - 响应新增聚合字段 `filtered_total_bytes`、`drive_total_bytes`、`offloaded_count`（供作品页直接展示轻量空间统计）。
   - 新增 `POST /api/gpu/native/outputs/{file_id}/offload-drive`（`admin`，单图释放 Drive 原图转为图床托管态）。
   - 新增 `POST /api/gpu/native/outputs/{file_id}/restore-drive`（`admin`，从图床拉回原图重新上传至 Drive 并原子迁移元数据）。
   - `DELETE /api/gpu/native/outputs/{file_id}`：新增可选参数 `permanent: bool = False` 与 `delete_imgbed: bool = False`（对 `drive_offloaded` 项显式区分仅删记录还是同时删图床）。

---

## 6. 并发安全、限流与边界条件

1. **Drive API 并发与 429 退避**：
   - 批量清理执行器使用独立有界线程池（`max_workers = 4`），避免压垮 Google Drive per-user QPS 配额或 VPS 内存。
   - 单文件请求遇到 HTTP `429` / `5xx` 时按 `Retry-After` 或指数退避（1s → 2s → 4s，最多重试 3 次）；遇到 `404` 视为幂等已删除计入成功。
   - 单次任务上限：单批操作超过 30 个文件自动转后台线程作业（状态存于内存 + SQLite 轻量作业表/状态，支持前端轮询进度与刷新页面不中断），超过 2000 个文件建议分批执行并在预演时显式提示。
2. **与运行中原生 ComfyUI 实例的互斥边界**：
   - **允许在线执行（无需停机）**：`Studio 回收站清空/恢复`、`作品清理与图床托管释放`、`models_other` 清理（仅校验不在活跃下载队列）、`studio_other` 清理。
   - **受保护校验**：释放已索引模型（`models_offload_remote` / `models_delete`）若当前存在活跃原生实例，预演给出温馨提示“当前有运行中的原生 ComfyUI 实例，如正在使用该模型请勿删除；本操作仅影响 Drive 文件与后续加载”；`env-cache/` 与 `plugins/objects/` 继续强制受限于 [native_workspace.py](../../api/app/gpu/native_workspace.py) 的严格离线写锁。
   - `native-comfy/input/`：默认跳过最近 24 小时内修改的文件；若当前有活跃原生实例或活跃创作提交，预演显式提醒避免误删正在排队的参考图/视频。
3. **路径与父链强校验（防止越权误删）**：
   - 所有按 `file_id` 删除 `models_other`、`native_input`、`studio_other` 的操作，执行前必须先通过父链验证确认该文件严格位于 `AI-Studio/<owner>/<目标子目录>` 内，绝不信任前端传入的任意 `file_id`。
   - 回收站清空/恢复仅对 `trashed == true` 且非根文件夹的对象生效。
4. **图床拉回（`restore-drive`）安全边界**：
   - 严格校验当前已配置的 ImgBed 站点与记录中的 `base_url` 匹配（沿用 `imgbed_routes._assert_matching_site`），禁止任意外部 URL SSRF。
   - 下载字节受 `settings.max_upload_bytes` 上限约束，并经 Pillow `im.verify()` 校验真实 MIME 与宽高后再上传 Drive。
5. **有界内存**：
   - VPS 容器默认内存受限，批量释放 `drive_offloaded` 生成固定缩略图时逐张处理、用完立即释放字节缓冲，不在内存中累积整批原图。

---

## 7. 前端交互与页面改造设计

### 7.1 「设置 → 存储与维护」升级（[SettingsPage.tsx](../../web/src/pages/SettingsPage.tsx)）

- 在 `storage` 分区顶部引入分段切换器（复用现有 `<Segmented>` 组件）：
  - **Google Drive 存储**（默认）→ 新组件 `DriveStorageGovernance.tsx`
  - **本地磁盘与数据库** → 现有 `LocalStorageGovernance.tsx`
- 路由哈希扩展（[route-state.ts](../../web/src/lib/route-state.ts)）：支持 `#/settings/storage` 默认进入 Drive 治理，可选子参数如 `#/settings/storage?tab=drive&focus=trash` / `models` / `outputs` / `local`，方便从模型库、作品页、顶栏状态弹窗精准直达对应治理模块。

### 7.2 `DriveStorageGovernance.tsx` 页面结构

1. **顶部总览卡**：
   - 账号选择器 + 上次扫描时间 + 「刷新扫描」按钮。
   - 四段式配额条 + 9 桶空间堆叠条/图例（点击桶跳转至对应下方区块）。
   - 「可释放空间快捷诊断」胶囊条（回收站 / 0引用可转云端模型 / 已上图床原图 / 30天未收藏 / 缓存归档）。
2. **四大折叠/分组整治区**（桌面端默认展开核心三区，移动端折叠减负）：
   - **① 模型权重治理区**：快捷筛选芯片（`0 活跃引用` / `可转云端引用` / `无外链`）+ 列表多选 + 「释放文件（转云端引用）」与「删除」按钮 + `models_other` 野文件子面板。
   - **② 作品图片与视频治理区**：空间画像（图/视频、收藏/未收藏、已上图床可释放）+ 维度切换（按月 / 按工作流 / 按子目录 / Top 50 大文件）+ 策略清理工具栏（按天清未收藏、一键释放已上图床原图转为托管态）。
   - **③ Studio 回收站区**：体积与文件数 + 非本应用回收站差额说明 + 「一键清空 Studio 回收站」按钮 + 可展开的回收站文件列表（支持勾选恢复或永久删除）。
   - **④ 环境缓存、输入素材与其他残留区**：
     - 环境缓存与孤立插件归档摘要卡（就地清理 + 「打开原生工作区管理」）。
     - `native-comfy/input/` 参考素材列表与按天清理。
     - `studio_other` 按子目录折叠面板与清理。
3. **统一清理确认弹窗（PreviewConfirmModal）**：
   - 清晰展示：目标范围、件数、预计释放空间、跳过的受保护件数、风险警告（如 `stripped` 提示、活跃工作流引用警告）、前 10 条样本清单。
   - **删除模式单选器**（适用所有非回收站清理动作）：
     - `● 移入 Google Drive 回收站（默认，安全可撤回）` — 附小字：“30 天内可在下方「Studio 回收站」恢复；**暂不释放 Drive 配额**，稍后可一键清空回收站真正释放空间。”
     - `○ 永久删除（立即释放 Drive 配额）` — 附红字提示：“跳过回收站且不可恢复。”
   - 大批量后台执行时，弹窗原地切换为进度条（实时轮询 `GET /cleanup/jobs/{job_id}`），完成后展示成功/跳过/失败汇总并刷新总览。

### 7.3 既有业务页面的非侵入式轻量联动（保留全部旧入口）

1. **模型库（[ModelStorageBreakdown.tsx](../../web/src/components/ModelStorageBreakdown.tsx) & [ModelDetailDrawer.tsx](../../web/src/components/ModelDetailDrawer.tsx)）**：
   - `ModelStorageBreakdown` 完整保留现有模型类型堆叠条、点击筛选和 Drive 只读拆解，仅在头部加一个次级按钮「前往空间治理」跳至 `#/settings/storage?tab=drive&focus=models`。
   - `ModelDetailDrawer` 新增展示“被哪些活跃工作流引用”，并为满足条件的已落盘模型增加操作按钮「释放 Drive 文件（保留条目）」。
2. **作品页（[NativeGalleryPanel.tsx](../../web/src/components/NativeGalleryPanel.tsx) & [GalleryViewer.tsx](../../web/src/components/GalleryViewer.tsx)）**：
   - 筛选栏旁新增轻量摘要：`共 X 项 · Drive 占用 Y GB`（若有图床托管项，补充 `· Z 张仅图床托管`），新增「按体积排序」与「存储态筛选（全部 / Drive 原图 / 仅图床托管）」，以及跳转 `#/settings/storage?tab=drive&focus=outputs` 的快捷按钮。
   - 卡片与大图查看器对 `drive_offloaded` 作品显示「仅图床托管」角标，并提供「拉回 Google Drive」按钮；对已上图床且仍在 Drive 的单图，在操作菜单中也提供「释放 Drive 原图（仅留图床）」。
3. **原生 ComfyUI（[NativeWorkspaceManager.tsx](../../web/src/components/NativeWorkspaceManager.tsx)）**：
   - 完整保留现有 3 个 Tab（工作流 / 插件 / 缓存）及全部操作，仅在「构建缓存」页眉加一条轻量链接「查看全局 Drive 空间治理」。
4. **顶栏状态弹窗（[GpuStatusPopover.tsx](../../web/src/components/GpuStatusPopover.tsx)）**：
   - 读取最近一次持久化 Drive 配额快照（不触发重扫）；当配额 ≥ 85% 时显示紧凑配额预警条，点击跳转 `#/settings/storage?tab=drive`。

---

## 8. 分阶段实施计划与测试验收矩阵

### 8.1 分阶段落地节奏

| 阶段 | 核心交付范围 | 独立可用价值 |
| :--- | :--- | :--- |
| **Phase 1：统一框架 + 多账号扫描持久化 + Studio 回收站 + 作品体积可见** | ① 升级 `drive_usage.py`（9 桶 + 多账号 + SQLite 持久化快照 + `studio_trash` 扫描）；<br>② 新增 `drive_storage_routes.py` 基础总览、回收站列表/恢复/清空与异步批处理框架；<br>③ 设置页「存储与维护」升级为 Drive / 本地双 Tab，上线总览卡与 **Studio 回收站一键清空**；<br>④ 作品页新增体积汇总与按大小排序；顶栏配额预警。 | 立刻解决“看不到全局空间”和“删了东西回收站占着配额清不掉”两大最急迫痛点。 |
| **Phase 2：模型权重空间治理** | ① 补齐 `model_library.py` 原生工作流引用反查（带缓存）；<br>② 实现模型单个/批量 `offload_to_remote`（释放文件转为 `remote_only`）与批量删除（支持 `trash / permanent`）；<br>③ 实现 `models_other` 野文件清单与清理；<br>④ 上线治理页「模型权重治理区」及 `ModelDetailDrawer` 联动按钮。 | 精准定位并一键瘦身最大的空间大户（动辄数十 GB 的闲置大模型）。 |
| **Phase 3：作品策略清理 + `drive_offloaded` 图床托管闭环** | ① Alembic `0016_drive_storage_governance.py` 新增 `native_offloaded_outputs` 表与 `native-thumbs-pinned` 目录；<br>② 实现 `/outputs/summary` 多维画像与 4 类策略清理；<br>③ 实现 `outputs_offload_imgbed`（方式 A 原子流转）、作品页混排/浏览/筛选、`restore-drive` 拉回与元数据迁移；<br>④ 接入 `local_storage.py` 固定缩略图计量。 | 彻底解决图片/视频堆积问题，且已转存图床的作品释放 Drive 后依然能在作品页优雅浏览和找回。 |
| **Phase 4：盲区补齐与全链路收尾** | ① 实现 `native-comfy/input/` 与 `studio_other` 列表、父链强校验与清理；<br>② 在治理页聚合展示 `env-cache/` 与 `plugins/objects/` 状态并支持就地清理或跳转；<br>③ 补齐模型库/原生页/作品页的路由深链跳转与移动端响应式打磨。 | 补齐最后两块存储盲区，形成完整的 Google Drive 空间治理闭环。 |

### 8.2 测试与验收清单

- **后端自动化测试（pytest）**：
  - `tests/test_drive_storage_governance.py`：
    - 9 桶分类准确性（`models_indexed` vs `models_other`、`native_input`、`studio_trash`、`external_trash_bytes` 差额计算）与多账号持久化快照读写；
    - 统一 Preview → Confirm 校验（缺少 `confirmed=true` 返回 422、非 admin 返回 403、父链越权 `file_id` 被拒绝）；
    - 默认 `delete_mode="trash"` 与显式 `delete_mode="permanent"` 分别发出 `PATCH trashed=true` 与 `DELETE`；
    - Studio 回收站恢复、单删、一键清空与 429 退避重试、大批量后台作业进度查询；
    - 模型引用反查（活跃工作流 vs 归档工作流）、`offload_to_remote` 成功/无外链拒绝/活跃下载任务拒绝/共享物理文件保护；
    - `drive_offloaded` 全生命周期：缩略图失败回滚不删 Drive、成功后作品页混排与筛选、保留收藏/工作流归属/封面、`stripped` 警告、从回收站恢复自动去重自愈、`restore-drive` 拉回上传与元数据原子迁移、SSRF 站点校验。
  - `tests/test_local_storage_governance.py` 补充验证 `native-thumbs-pinned` 计入 `pinned_thumb_bytes` 且不被 `thumb_cache` 误删。
- **前端测试与静态检查**：
  - `web/tests/` 新增路由深链解析、Drive 四段配额计算、清理预演弹窗默认选中「移入回收站」与 `drive_offloaded` 卡片状态单测；
  - `npm run build`（TypeScript 类型检查 + Vite 打包）与全量 `pytest` 通过。
