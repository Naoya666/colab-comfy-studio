# 原生 ComfyUI 去 FUSE / 去 rclone：Google Drive API v3 持久化改造设计与实施计划

> **状态**：已完成（Phase 0 ~ Phase 6 全部验收通过并发布生产；最后更新：2026-12-13）<br>
> **实施分支**：`feat/native-drive-api-sync`（已合并至 `main` `48cbfa2` 并部署生产 `v0.5.3-48cbfa2`）<br>
> **关联故障记录**：`/home/dev/workspace/infra/issues/bero-colab-l4-reclaim-20261212.md`

---

## 1. 背景与目标

### 1.1 故障背景

2026-12-12 线上复现原生 ComfyUI（NVIDIA L4）在成功获得 Colab 分配后、服务就绪前被 Colab 主动回收（控制面分配列表先变空，随后原 Jupyter 端点返回 404）。经多组受控实验（含空载等待 95s、禁用并发、延迟 40s/90s 挂载 Drive）：

- 仅安装 `fuse3` 和下载 `rclone` 二进制并在 VM 空等 80s 不会触发回收；
- 一旦执行 [native_runtime.py:863](../../api/app/gpu/native_runtime.py) 的 `mount_drive()` 启动 `rclone mount`（FUSE VFS 挂载），无论延迟多久，**均在挂载点生效后的 6–10 秒内分配消失**，此时尚未进入 ComfyUI 拉取阶段，内存（~51 GiB）与磁盘（~232 GiB）均充裕；
- 即使选择本地模型模式（`local`），当前架构仍依赖 `rclone mount` 持久化 `native-comfy/{user,input,output,warmup}`，因此本地模式同样不可用。

此外，[node_persistence.py:575](../../api/app/gpu/node_persistence.py) 的插件归档与 `env-cache` 目前也依赖 `rclone` 二进制（`copyto` / `copy` / `lsf` / `deletefile`）。即使短生命周期 `rclone` 命令暂时未被拦截，长期仍存在随上游策略波动再次失效的风险。

### 1.2 改造目标

将原生 ComfyUI 的持久化层从 **「`rclone mount` FUSE 挂载 + `rclone` CLI」** 彻底迁移为 **「Colab 本地 SSD 工作目录 + 纯 Python Google Drive REST API v3 传输与 SQLite 持久化增量同步」**：

1. **彻底移除 `fuse3` 与 `rclone`**：VM 上不再安装 `fuse3`、不再下载或运行 `rclone` 二进制、不再创建任何 FUSE 挂载点。
2. **100% 兼容现有 Google Drive 目录与数据**：沿用 `AI-Studio/<owner>/native-comfy/{user,input,output,warmup,plugins,env-cache}`，不进行任何破坏性迁移；保持 `drive.file` 最小权限与「多 Colab 算力账号池共享单一主 Drive 账号」架构。
3. **保留并加固全部既有产品与数据安全能力**：
   - 本地模型按需下载（6 路并发 Range 206）与 LRU 自动清理；
   - 作品自动持久化、画廊 Changes API 增量索引与精确工作流归因（Attribution）；
   - 工作流读写、自定义节点归档与 `env-cache` 环境缓存；
   - **全链路统一停机排空保护**（覆盖手动停止、自动闲置停止、调度器释放、Watchdog 清理与域转移，正常释放前未排空绝不销毁 VM）；
   - 原生 API、创作模式、CLI/MCP 与 SillyTavern Relay 接入。
4. **可观测、可提前验证、可安全隔离灰度**：
   - Studio 状态面板展示待同步数、同步失败数与最近同步成功时间；
   - 在 **Phase 2.5** 尽早执行真实 L4 无挂载最小启动验证，提前确认去 rclone/FUSE 后 Colab 存活稳定性；
   - 通过独立 Canary Studio 实例 + 全控制面子目录隔离完成生产前端到端验收，零触碰生产作品与工作流。

### 1.3 明确非目标（首版边界）

- **不做实时双端双向同步**：沿用既有的离线写锁互斥机制（[native.py:398](../../api/app/gpu/native.py)），在线期间由 VM 单向写入，离线期间由 Studio 管理 Drive。
- **不做 VPS（bero）中转临时接收兜底**：bero API 容器内存上限偏紧（1 GiB 曾触发 OOM kill），大文件经 VPS 中转会引入 OOM/带宽风险与双写复杂度；改为 VM 落盘即秒级直传 Drive（比原 `rclone --vfs-write-back 5s` 窗口更短）。
- **不再保留 `drive_mount` 模型直读模式**：该模式强依赖 FUSE 随机读大模型，去 FUSE 后统一收敛至 `local`（按需预热 + 自动磁盘清理）。

---

## 2. 总体架构与核心不变量

### 2.1 架构图

```mermaid
flowchart TB
    subgraph VPS["Studio 控制面 (VPS / Canary 独立部署)"]
        API["Studio API & native.py"]
        DrainGate["统一停机排空闸门\nensure_native_drained()"]
        Lock["离线写锁\nacquire_workspace_write_lock"]
        WS["离线工作区管理\nnative_workspace.py"]
        OutIdx["画廊同步与精确归因\nnative_outputs.py / attribution"]
    end

    subgraph Drive["Google Drive (scope=drive.file)"]
        DModels["models/ (Canary 仅只读)"]
        DUser["<subdir>/user & warmup"]
        DInput["<subdir>/input"]
        DOutput["<subdir>/output"]
        DPlugins["<subdir>/plugins & env-cache"]
    end

    subgraph VM["Colab GPU VM (/content/ai-studio/native)"]
        Client["native_drive_client.py\n(纯 stdlib Drive API v3 + OAuth 自动续期)"]
        Sync["native_drive_sync.py\n(增量同步守护 + 127.0.0.1:5573 Bearer 鉴权)"]
        QueueDB[("sync-queue.db (SQLite WAL)\nfile_baselines + upload_jobs")]
        Persist["node_persistence.py\n(Remote 改用 Drive API)"]
        Models["native_models.py\n(既有 httpx Range6 本地模型下载)"]
        Comfy["ComfyUI (127.0.0.1:8188)\n--user / --input / --output 均指本地 SSD"]
        SSD[("本地 SSD 工作目录\nworkspace/<subdir>/{user,input,output,warmup}")]
        WD["watchdog.py\n(L1 自愈: ComfyUI / Sync / Tunnel)"]
    end

    API <-->|"Native SSH / Tunnel\n/studio_native/state & /drain"| Comfy
    DrainGate -->|"正常停机/调度器/Watchdog 统一先排空"| Comfy
    Lock -.->|"在线互斥"| WS
    WS <-->|"离线 Drive API"| DUser
    WS <-->|"离线 Drive API"| DPlugins
    OutIdx <-->|"Changes API + appProperties"| DOutput

    Comfy <-->|"本地高速读写"| SSD
    Comfy -->|"模型本地读"| Models
    Models <-->|"Drive API / 外链"| DModels
    Comfy -->|"鉴权请求 /status /flush /drain"| Sync
    Sync <--> QueueDB
    Sync <-->|"监听 / 防半写 / SQLite 快照"| SSD
    Sync --> Client
    Persist --> Client
    Client <-->|"Drive API v3\nResumable (308/Range) / PATCH / Download"| Drive
    WD -.->|"PID 保活"| Comfy
    WD -.->|"PID 保活"| Sync
```

### 2.2 核心不变量

1. **零 FUSE / 零 `rclone`**：原生 ComfyUI 整个生命周期（含启动、运行、重启、停机、域转移清理）不再出现 `fuse3`、`fusermount3`、`rclone` 或 `127.0.0.1:5572`。
2. **单写者互斥边界**：延续 [native.py:398](../../api/app/gpu/native.py) 的离线写锁——原生实例活跃/排空/释放/隔离/恢复期间禁止 Studio 离线修改 Drive 工作区；反之离线修改持锁期间禁止原生启动准入。
3. **作品只增不删、禁止隐式覆盖、保留原名、崩溃幂等**：
   - 绝不复用 [runtime_worker.py:2471](../../api/app/gpu/runtime_worker.py) 中 `DriveCache.store()` 的「上传后移走同名旧文件」逻辑；
   - `output/` 上传一律只 `POST` 新建，保留 ComfyUI 原相对路径与文件名；
   - 上传前先在 SQLite `upload_jobs` 中持久化预生成 `pregen_file_id` 与 resumable 会话信息，重启按 `308`/`Range` 续传或复用同一 `fileId`，杜绝崩溃后产生重复作品。
4. **严格保守的云端删除边界**：首版禁止基于本地缺失自动删除 `output/`、`input/`、`user/` 的云端文件；仅显式用户动作（如 `warmup/` 显式删除）或受控版本裁剪（`env-cache/`）可将文件移入 Drive 回收站（`trashed=true`）。
5. **全链路统一停机排空，无绕过路径**：所有正常释放路径（用户手动停止、闲置到期、CU 软熔断、调度器清理、Watchdog 清理、域转移）必须先经统一排空闸门——先止新写、保持通道在线完成 `/flush`、确认持久化后再断 SSH 与调 `provider.delete()`；排空失败或异常则 Fail-Closed 转入 `quarantined`。
6. **长会话 OAuth 自动续期与最小权限/本地隔离**：客户端自动刷新 `refresh_token`，同步控制面 `127.0.0.1:5573` 写接口强制 Bearer Token 鉴权 + 路径白名单，防止同机第三方自定义节点越权调用。
7. **诚实对待异常回收边界**：Colab 强行回收 VM 时控制面无权阻拦，因此通过「作品写完 0s 即刻入队直传 + 工作流保存即刻 `/flush` + SQLite 事务队列 + Studio 实时展示待同步数」将不可抗力丢失窗口压至最低。

---

## 3. 存储布局与 Canary 全控制面隔离

### 3.1 Google Drive 布局与 Canary 隔离规范

根目录仍为 `owner_folder_id`（`AI-Studio/<owner>`），业务子目录由统一解析函数 `native_drive_subdir()` 提供（默认 `native-comfy`，通过环境变量 `NATIVE_DRIVE_SUBDIR` 配置，严格校验 `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`）：

```text
AI-Studio/<owner>/
├── models/                          # 模型库（Canary 环境下严格只读，禁止写入/删除）
└── <native_drive_subdir>/           # 生产默认 native-comfy；Canary 设为 native-comfy-canary
    ├── user/                        # ComfyUI 用户配置、default/workflows/*.json、Manager 配置
    ├── warmup/                      # Studio API 预热工作流 JSON
    ├── input/                       # 用户上传的参考图/视频
    ├── output/                      # ComfyUI 生成作品（只增不删，供画廊 Changes API 索引）
    ├── plugins/                     # head.json / pending.json / disabled.json / history/ / objects/
    └── env-cache/                   # native-env-v4-*.meta.json / *.tar.gz
```

**Canary 独立部署与全控制面隔离要求**（防止验收污染生产数据）：

1. **独立部署 Canary Studio 实例**：验收阶段必须以独立数据库（独立 `DATA_DIR` / SQLite）、独立缩略图与预览缓存目录、独立 `NATIVE_DRIVE_SUBDIR=native-comfy-canary` 运行，**绝不在生产 Studio 实例上直接切换该环境变量**。
2. **控制面全路径收口至 `native_drive_subdir()`**：消除所有硬编码 `"native-comfy"`，并增加写边界校验（确认目标父目录归属于当前 `native_drive_subdir()` 子树，否则拒绝写入）：
   - [native_outputs.py:604](../../api/app/gpu/native_outputs.py)、`:699`、`:843`、`:1880`、`:1895`：画廊扫描、Changes API 增量同步与文件归属校验均使用 `native_drive_subdir()`；同时将 `_LIST_CACHE`、`_SNAPSHOT_META`、`_SCAN_LOCKS`、`_BG_SYNC_INFLIGHT`、`_BG_SYNC_ERRORS` 的缓存键从 `(owner_id, account_id)` 升级为 `(owner_id, account_id, subdir)`。
   - [native_workspace.py:1626](../../api/app/gpu/native_workspace.py)、`:2506`、`:2745`、`:2939`、`:3049`、`:3115`、`:3218`、`:3291`：离线工作流导入、插件管理与缓存清理统一使用 `native_drive_subdir()`。
   - [drive_storage_governance.py:380](../../api/app/gpu/drive_storage_governance.py)、`:1275`、`:1301`、`:1772`：存储治理识别 `native_drive_subdir()`（Canary 模式下仅允许治理 Canary 子目录，保护生产 `native-comfy` 与 `models`）。
   - [drive_outputs_governance.py:1059](../../api/app/gpu/drive_outputs_governance.py)：作品治理统一使用 `native_drive_subdir()`。
   - [drive_usage.py:157](../../api/app/gpu/drive_usage.py)：空间统计识别当前 `native_drive_subdir()`。
3. **生产模型库只读保护**：当 `NATIVE_DRIVE_SUBDIR != "native-comfy"`（Canary 模式）时，VM 侧 `native_models.py` 仅允许从生产 `models/` 下载，禁止任何模型库写回操作。

### 3.2 Colab VM 本地目录布局

```text
/content/ai-studio/native/
├── ComfyUI/                         # 锁定 commit 的官方 ComfyUI（含本地 models/ 与 custom_nodes/）
├── venv/                            # 独立 Python 虚拟环境
├── temp/                            # ComfyUI --temp-directory
├── workspace/                       # 原 FUSE 挂载点 drive/ 的本地 SSD 替代目录
│   └── <native_drive_subdir>/
│       ├── user/                    # --user-directory
│       ├── input/                   # --input-directory（ComfyUI/input 软链指向此处）
│       ├── output/                  # --output-directory
│       └── warmup/                  # API 预热工作流目录
├── drive-auth.json                  # 0600：OAuth 凭据 + owner_folder_id + native_drive_subdir + lease_id
├── sync-token                       # 0600：256-bit 随机 Bearer Token，用于鉴权 127.0.0.1:5573 控制接口
├── sync-queue.db                    # 0600：SQLite WAL 持久化基线与上传任务日志（崩溃安全）
├── sync-state.json                  # 同步守护元数据 (sync_pid, sync_start_id, sync_args, sync_addr)
├── sync-status.json                 # 原子写入：脱敏后的最新同步状态只读摘要
├── sync.log                         # 0600：脱敏后的同步守护日志
├── native_drive_client.py           # 随 bootstrap 下发的 Drive API v3 客户端
├── native_drive_sync.py             # 随 bootstrap 下发的增量同步守护
├── node_persistence.py              # 已去 rclone 的插件/env-cache 持久化模块
├── native_models.py                 # 既有本地模型按需下载与工作流读写模块
└── state.json                       # 原生实例运行态标记
```

---

## 4. 核心模块详细设计

### 4.1 统一 VM 侧 Drive API 客户端（新建 `api/app/gpu/native_drive_client.py`）

- **零第三方依赖**：核心逻辑仅使用 Python 标准库（`urllib.request`、`http.client`、`hashlib`、`threading`、`json`、`sqlite3`），确保在 `venv` 构建完成前即可供 `native_runtime.py` 和 `node_persistence.py` 使用；大文件下载阶段若检测到 `httpx` 可用可启用连接池加速，缺失时无缝回落 `urllib`。
- **OAuth 令牌自动续期**：
  - 读取 `drive-auth.json`（含 `client_id`、`client_secret`、`refresh_token`、`access_token`、`expires_at`、`owner_folder_id`、`native_drive_subdir`、`lease_id`）；
  - 线程安全锁 + 到期前 120s 预刷新；任意请求返回 HTTP `401` 时强制刷新一次并重试；
  - 严格校验 Google 域名白名单（`www.googleapis.com`、`oauth2.googleapis.com`、`*.googleusercontent.com`）；
  - HTTP `429` / `500` / `502` / `503` / `504` 自动指数退避重试（含 jitter）。
- **目录树缓存与防重创建**：进程内 `(parent_id, name) -> folder_id` 缓存 + 路径锁串行化建目录，避免并发上传时在 Drive 建出同名重复目录。
- **官方 Resumable 断点续传协议**：
  - 遵循 [Google Drive Resumable Upload 协议](https://developers.google.com/workspace/drive/api/guides/manage-uploads)：分块大小对齐 256 KiB 整数倍（默认 8 MiB 普通文件 / 64 MiB 大归档）；
  - 中断或崩溃恢复时，先向已持久化的 `upload_session_uri` 发送 `PUT`（`Content-Length: 0`、`Content-Range: bytes */<total_size>`）：
    - 收到 `308 Resume Incomplete`：按返回 `Range: bytes=0-<last>`（若无 `Range` 头则为 0）精确更新 `confirmed_offset` 并从 `<last>+1` 继续上传；
    - 收到 `200`/`201`：说明服务端已接收完毕，直接校验返回的 `id`/`md5Checksum`/`size`；
    - 收到 `404`/`410`（session 过期）：先查 `pregen_file_id` 是否已存在，未存在则用**同一个 `pregen_file_id`** 重新发起 resumable session，保证端到端幂等。
- **四类写入语义（严格隔离）**：

| 场景 | 方法 | Drive API 行为 | 幂等与校验 |
|---|---|---|---|
| **作品输出 (`output/`)** | `upload_new_immutable(relpath, local_path, *, pregen_id, app_props, session_uri, offset)` | `POST /upload/drive/v3/files?uploadType=resumable`（携带预生成 `id`），**绝不覆盖、绝不移入回收站** | 先查 `pregen_id` 是否已落地且 MD5 一致；断点按 `308`/`Range` 续传；完成后校验服务端 `md5Checksum` 与 `size` |
| **可编辑文件 (`user/`, `warmup/`, `plugins/*.json`)** | `upsert_by_file_id(relpath, local_path, *, expected_file_id, expected_md5, pregen_id)` | 有 `expected_file_id` 时先核验远端 `md5Checksum`/`trashed`，一致则 `PATCH /upload/drive/v3/files/{id}?uploadType=resumable` 原地更新；若远端已被他人改动则另存 `.conflict-<ts>` 副本；无 `file_id` 时先查同名唯一文件或以 `pregen_id` 新建 | 保证单文件不堆积同名副本；更新后校验 `md5Checksum` |
| **内容寻址大归档 (`plugins/objects/*.tar.gz`, `env-cache/*`)** | `upload_archive(relpath, local_path, *, chunk_mb=64)` | Resumable 分块上传；上传前检查同名目标 MD5 一致则跳过 | 核对服务端 `md5Checksum`，不一致则失败不标记完成 |
| **受控软删** | `trash_by_file_id(file_id)` | `PATCH /drive/v3/files/{id}` 设置 `{"trashed": true}` | **仅用于** `warmup/` 显式删除与 `env-cache/` 过期版本裁剪 |

### 4.2 插件与环境缓存迁移（改造 `api/app/gpu/node_persistence.py`）

保留 `Remote` 类全部对外方法签名（`available`、`get`、`get_objects`、`put`、`get_env_cache`、`put_env_cache`、`prune_env_cache`），底层完全替换为 `NativeDriveClient`：

- `available()` 检查 `drive-auth.json` 有效即可；
- `get_objects()` 一次性列出 `plugins/objects/` 元数据，并发下载缺失对象并校验 MD5；
- `put()` 对 `.tar.gz` 走 `upload_archive()`（校验远端 MD5），对 JSON 清单（`head.json`/`pending.json`/`disabled.json`）走 `upsert_by_file_id()` 原地覆盖；
- `prune_env_cache(keep=3)` 按版本组（`.meta.json` + `.tar.gz` 成对）裁剪，始终确保保留至少 `keep` 个完整有效恢复点；
- `mcp.py` 随原生 bootstrap 统一下发 `native_drive_client.py`、`native_drive_sync.py` 与 `node_persistence.py`，确保启动早期阶段可无依赖导入。

### 4.3 SQLite 持久化同步队列与崩溃恢复（`sync-queue.db`）

放弃脆弱的纯 JSON manifest，使用本地 SQLite（`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;`）管理文件基线与上传任务生命周期：

```sql
-- 1. 已知远端与本地同步基线
CREATE TABLE file_baselines (
    relpath TEXT PRIMARY KEY,           -- 相对 <subdir> 路径，如 output/ComfyUI_00001_.png
    category TEXT NOT NULL,             -- output | user | warmup | input
    drive_file_id TEXT NOT NULL,
    md5 TEXT NOT NULL,
    size INTEGER NOT NULL,
    remote_modified_time TEXT,
    local_mtime_ns INTEGER NOT NULL,
    updated_at REAL NOT NULL
);

-- 2. 持久化上传任务日志（崩溃安全 + 断点续传 + 幂等）
CREATE TABLE upload_jobs (
    job_id TEXT PRIMARY KEY,
    relpath TEXT NOT NULL,
    category TEXT NOT NULL,
    op TEXT NOT NULL,                   -- upload_new | upsert | delete_explicit
    local_mtime_ns INTEGER NOT NULL,
    local_size INTEGER NOT NULL,
    local_md5 TEXT NOT NULL,
    expected_file_id TEXT,              -- upsert 时记录基线 file_id
    pregen_file_id TEXT,                -- 上传前必须通过 files.generateIds 申请并落盘
    upload_session_uri TEXT,            -- Resumable Upload Location
    confirmed_offset INTEGER NOT NULL DEFAULT 0,
    app_props_json TEXT,                -- 已校验 <= 124 UTF-8 bytes/pair 的紧凑属性
    state TEXT NOT NULL,                -- pending | id_allocated | uploading | verifying | completed | failed
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    drive_file_id TEXT,                 -- 最终确认落地的 Drive File ID
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX idx_upload_jobs_state ON upload_jobs(state, next_retry_at);
CREATE INDEX idx_upload_jobs_relpath ON upload_jobs(relpath, state);
```

**崩溃恢复流程（杜绝重复作品）**：
1. 发现新文件/变更并确认写完后，先在一个 SQLite 事务内插入 `upload_jobs(state='pending')`；
2. 调度上传前，批量调用 `GET /drive/v3/files/generateIds?count=20` 预生成 ID，先事务落盘 `pregen_file_id` 与 `state='id_allocated'`，**之后才发起任何网络上传**；
3. 获取 resumable `Location` 后立刻落盘 `upload_session_uri` 与 `state='uploading'`，每完成一个分块更新 `confirmed_offset`；
4. 若同步守护在上传已成功但未写回 `completed` 前崩溃，Watchdog 拉起新进程后扫描 `state IN ('id_allocated','uploading','verifying')` 的未完成任务：
   - 若有 `upload_session_uri`：发 `308`/`Range` 探针确认服务端实际进度（若已返回 `200/201` 则直接校验完成）；
   - 否则调用 `GET /drive/v3/files/{pregen_file_id}?fields=id,md5Checksum,size,trashed`：若文件已落地且 MD5 一致，直接置 `completed` 并更新 `file_baselines`，绝不重复上传！

### 4.4 开机恢复（Hydrate）与磁盘空间保护

在 ComfyUI 启动前执行：

1. **`user/` 与 `warmup/`（阻塞恢复）**：拉取全量文件（排除 `comfyui*.log` 及 `.db-wal`/`.db-shm`/`.db-journal` 临时文件），写入本地目录并批量入库 `file_baselines`。
2. **`input/`（有界优先恢复 + 磁盘保护后台补齐）**：
   - 按 `modifiedTime` 降序排列远端 `input/` 清单；
   - **开机阶段**：在预算内（默认 `NATIVE_INPUT_HYDRATE_BOOT_MB=512`，超时 `25s`）拉取最新参考素材；
   - **后台补齐阶段**：交由 `native_drive_sync.py` 低优先级异步补齐，但强制受**双重空间熔断**约束：
     1. `input/` 补齐总容量硬上限（默认 `NATIVE_INPUT_HYDRATE_MAX_MB=2048`，即 `2 GiB`）；
     2. 本地 SSD 最小剩余可用空间（默认 `max(local_min_free_gb, 20)` GiB）；一旦可用空间触及阈值或达到容量上限，立即停止后台补齐并在 `/status` 标注 `input_hydrate.paused_reason="disk_budget"`，优先保障模型下载、视频生成与临时文件空间。
3. **`output/`（不下载历史字节）**：仅创建空目录，历史画廊继续由 VPS 侧 `native_outputs.py` 驱动。

### 4.5 运行期增量同步守护（新建 `api/app/gpu/native_drive_sync.py`）

#### 4.5.1 防半写与 SQLite 文件一致性
- **普通文件**：
  1. 扫描 `/proc/[0-9]*/fd` + `fdinfo` 确认无进程以写模式打开该文件；
  2. 连续两次采样（间隔 ≥ 1.0s，大视频/媒体 ≥ 1.5s）文件 `st_size` 和 `st_mtime_ns` 均不变；
  3. 忽略 `.tmp`、`.part`、`.studio-workflow-*.tmp`、`comfyui*.log`、`*.lock` 及任何软链接。
- **SQLite 数据库文件（如插件/用户配置库 `*.db`、`*.sqlite`、`*.sqlite3`）**：
  - 绝不直接读取原文件或仅靠大小稳定判定！
  - 复用 [node_persistence.py:308](../../api/app/gpu/node_persistence.py) 的 `sqlite_snapshot()` 机制：使用只读 URI（`?mode=ro`）+ `sqlite3.backup()` 在临时目录生成事务一致快照，再对快照计算 MD5 与上传，上传完成后删除临时快照；同时彻底忽略伴生的 `-wal`、`-shm`、`-journal` 文件，防止把半截事务库传上云端。

#### 4.5.2 统一且无矛盾的云端删除同步策略（首版规则）

| 目录 | 触发延迟 | 写入方式 | 云端删除策略（严格统一） | 冲突处理 |
|---|---|---|---|---|
| **`output/`** | **0s（写完即入队）** | `upload_new_immutable()` | **禁止同步删除** | 保留原名，不同 `fileId` 共存 |
| **`input/`** | 防抖 `2s` | 基线有 ID 则 `PATCH`，否则新建 | **禁止同步删除**（离线治理负责） | 远端变化时另存 `.conflict-<ts>` |
| **`user/`** | 防抖 `2s` | `upsert_by_file_id()`（SQLite 走快照） | **禁止根据本地缺失自动删除云端文件**（工作流显式删除须走专用鉴权接口或离线管理） | 远端 MD5 变化时保留远端，本地版另存 `.conflict-<ts>` |
| **`warmup/`** | 防抖 `1s`（保存触发 `/flush`） | `upsert_by_file_id()` | **仅允许明确的用户删除操作**（经鉴权 `/delete` 接口移入回收站） | 同 `user/` |
| **`plugins/`** | 按 `Persistence` 事务提交 | `Remote` 改用 Drive API | 保留既有 `head`/`history`/`disabled` 版本管理机制 | 沿用既有 `generation` 机制 |
| **`env-cache/`** | 后台异步上传 | `upload_archive()` | 按版本组（`.meta.json`+`.tar.gz`）安全裁剪，保留 `keep=3` 有效恢复点 | 内容寻址键隔离 |

#### 4.5.3 本地控制接口鉴权与安全边界（`127.0.0.1:5573`）

回环地址本身无法隔离同机运行的第三方 ComfyUI 自定义节点。为此采取严格的进程间鉴权：

- `native_runtime.py` 启动前生成 32 字节随机 `sync_token`，以 `0600` 权限写入 `/content/ai-studio/native/sync-token`（**不注入 ComfyUI 子进程环境变量**，仅由 `native_drive_sync.py`、`studio_native_state.py`、`native_models.py` 与停机脚本按需读取）；
- **所有控制/写接口**（`POST /flush`、`POST /drain`、`POST /delete`）必须校验 `Authorization: Bearer <sync_token>`（`hmac.compare_digest` 恒定时间比较），缺失或错误返回 `401`；
- `/delete` 额外强制校验：仅允许 `category == "warmup"`（或后续显式白名单工作流），拒绝 `..`、绝对路径、软链接与目录越界；
- `GET /status` 同样支持 Bearer 鉴权且响应只含脱敏统计字段，绝不暴露 OAuth token、`upload_session_uri` 或凭据路径。

### 4.6 作品精确归因设计（遵守 Google Drive 124 字节属性限制）

解决「环形缓冲易丢 + `appProperties` 长度限制 + 重名串台」三个问题：

1. **合规的短属性写入（严格 < 124 UTF-8 字节/键值）**：
   Google Drive 官方规定每条 `appProperties` 的 `len(key.encode('utf-8')) + len(value.encode('utf-8')) <= 124`（[官方限制](https://developers.google.com/workspace/drive/api/guides/properties)）。禁止写入可能超长的中文相对路径，改为写入紧凑固定长度字段：
   - `st_l`：短租约标识（`lease_id` 或其 24 位 hex，≤ 36B）
   - `st_rh`：`sha256(normalized_relpath.encode("utf-8")).hexdigest()[:24]`（相对路径短哈希，29B）
   - `st_p`：若关联到 `prompt_id` 则写入（≤ 40B，可选）
   - `st_u`：上传 Unix 秒时间戳（≤ 15B）
2. **双轨归因持久化（Studio DB 主存 + Drive 元数据补偿）**：
   - **主轨（实时落库）**：`native_drive_sync.py` 每次上传完成都将 `(lease_id, relpath, relpath_hash, drive_file_id, md5, uploaded_at)` 写入 `sync-queue.db`；Studio 在轮询历史/完成任务与归因绑定时拉取新确认记录，直接持久化写入 Studio DB 的 [native_output_attribution.py](../../api/app/gpu/native_output_attribution.py) `by_file_id`；
   - **补偿轨（抗回收丢失）**：在 [native_outputs.py:74](../../api/app/gpu/native_outputs.py) 的 `_OUTPUT_ITEM_FIELDS` 中补充拉取 `appProperties`。当画廊通过 Drive Changes API 扫描到尚未绑定 `by_file_id` 的新作品时，若其携带 `st_l` + `st_rh`（或 `st_p`），即与 Studio DB 中已记录的 `(lease_id, relpath_hash)` / `prompt_id` 精确匹配并回填 `by_file_id`——即使 VM 在 Studio 拉取前突然被 Colab 回收，只要文件已上传至 Drive，画廊依然能准确完成归因！
   - `/status` 中的 `recent_uploads` 仅用于 UI 实时展示，不再作为归因唯一依据。

### 4.7 全链路统一停机排空机制（封堵所有直接释放绕过路径）

#### 4.7.1 四类终止语义矩阵

| 终止类型 | 触发场景 | 是否执行排空 | 排空失败/超时处理 |
|---|---|---|---|
| **1. 正常停止** | 用户手动点停止、闲置超时、CU 软熔断（`soft_daily_limit`）、实例域转移 | **强制执行完整排空**（止新写 → 保通道在线 `/drain` → 确认 0 待传 0 错误 → 断 SSH → `provider.delete()`） | **Fail-Closed**：中止释放，实例与租约转入 `quarantined` 保护隔离并推送告警 |
| **2. 强制停止** | 用户对已 `quarantined` 实例二次确认强停，或显式 `force_stop=True` | 跳过排空（UI 明确警告可能丢失未上传数据） | 直接关闭 SSH 并执行 `provider.delete()` |
| **3. 余额硬熔断** | 触及 `hard_balance_floor` 预算硬底线 | 有界快速排空（短超时如 `10s` 尽力刷盘） | 超时后按硬底线优先止损释放，记录未同步文件告警事件 |
| **4. 上游主动回收** | Colab 控制面确认 `runtime_status == "missing"` | 跳过排空（远端 VM 已不存在） | 直接核销租约与实例，记录回收事件 |

#### 4.7.2 统一排空流程 `ensure_native_drained()` 与四处源码封堵

新增控制面统一排空协调器（位于 `api/app/gpu/native.py`，供 `native.py`、`scheduler.py`、`scheduler_watchdog.py`、`instances.py` 共同调用）：

1. **封堵 [instance_routes.py:468](../../api/app/instance_routes.py)**：
   - 手动停止请求（`POST /instances/{id}/stop`）在 `service.stop()` 后，对于正常停止的原生实例**不再立即调用 `close_ssh_session(lease)`**！必须保持 SSH 会话存活以便控制面执行 `/studio_native/sync/drain`；仅当 `force_stop=True`、已确认 `native_sync_drained_at` 或最终进入 `provider.delete()` 前，才统一关闭 SSH 会话。
2. **封堵 [native.py:1704](../../api/app/gpu/native.py)（`protect_lease()`）**：
   - 将 `manual_stop_requested` 从「直接放行销毁」改为「触发排空状态机」：
     - **Step A（止新写）**：立即置 `lease.native_draining = True`（[native_proxy.py](../../api/app/native_proxy.py) 拒绝新画布/API 写入请求）；
     - **Step B（VM 侧排空）**：调用 ComfyUI 扩展新增端点 `POST /studio_native/sync/drain`（内部校验 `lease_id` + `boot_id`，检查 ComfyUI `/queue` 空闲后向 `127.0.0.1:5573/drain` 发鉴权请求：等待活跃写句柄关闭、触发最终扫描与 `/flush` 直到 `uploads_queued == 0`、`uploads_in_progress == 0`、`errored_files == 0`）；
     - **Step C（确认或隔离）**：排空成功则写入 `lease.native_sync_drained_at = now` 并返回放行；若尚在上传中则返回 `True` 继续保护等待（设总排空上限如 180s）；若队列有未恢复错误、同步守护失联且远端仍存活（非 `missing`）或排空超时，则 Fail-Closed 将租约与实例转入 `quarantined`（附明确原因），绝不盲目放行 `provider.delete()`。
3. **封堵 [scheduler.py:2699](../../api/app/gpu/scheduler.py) & `:2751`**：
   - 将判断条件从 `if lease.get("native_ready") and not lease.get("force_stop"):` 升级为：**凡是原生租约（`lease.get("native_comfy")`）且满足「非 `force_stop`、非已确认上游缺失（`remote_deleted`）、非已完成 `native_sync_drained_at`」**，在调用 `provider.delete(handle)` 前都必须经过 `ensure_native_drained()`（包括 `native_draining=True` 阶段）；确认放行后才 `close_ssh_session(lease)` 并调用 `provider.delete()`。
4. **封堵 [scheduler_watchdog.py:181](../../api/app/gpu/scheduler_watchdog.py)**：
   - Watchdog 清理滞留租约在 `provider.delete(handle)` 前同样接入 `ensure_native_drained()`：若为非 `force_stop` 的原生租约且 `observation == "present"`（VM 仍存活）且未标记 `native_sync_drained_at`，必须先尝试排空；排空未完成则延迟重试，排空失败/超时则转 `quarantined` 并通知管理员。
5. **同机清理与域转移（[runtime_worker.py:4249](../../api/app/gpu/runtime_worker.py) & `:4580`）**：
   - 将 `_local_rclone_unsynced_reason()` / `_wait_rclone_drained()` 切换为鉴权调用 `127.0.0.1:5573/flush` 与 `/status`；
   - 顺序为：停 `watchdog.py` → 调 `5573/flush` 复核 → 停 `ComfyUI` → 再次调 `5573/flush` 排空 ComfyUI 退出时落盘文件 → `SIGTERM` 优雅停止同步守护 → 清理 `/content/ai-studio/native`（仍保留防误删残留 FUSE 挂载点的安全检查）。

### 4.8 其余 `5572` 探针、`watchdog.py` 与 `drive_mount` 收敛

- **[native_runtime.py:82](../../api/app/gpu/native_runtime.py) `open_writes()`**：改为扫描 `/content/ai-studio/native/workspace/<subdir>/`（排除 `comfyui*.log` 与 SQLite `-wal`/`-shm`）。
- **[native_runtime.py:156](../../api/app/gpu/native_runtime.py) `probe()` (`/studio_native/state`)**：查询 `127.0.0.1:5573/status`，当 `open_writes` / `uploads_queued` / `uploads_in_progress` / `errored_files` 非零时返回 `busy=True, busy_reason="drive"`，并透出 `drive_sync` 指标对象供前端展示待同步数、失败数与最近同步时间。
- **[native_runtime.py:520](../../api/app/gpu/native_runtime.py) `watchdog.py`**：将监控 `rclone_pid` + `fusermount3` 重挂替换为监控 `sync_pid` 异常退出自动拉起（记入 `sync_restarts`）。
- **[native_models.py:3623](../../api/app/gpu/native_models.py)**：`WORKFLOW_SOURCES` 指向本地 `workspace/<subdir>/...`；`save_workflow()` 落盘后鉴权调 `5573/flush`；`delete_workflow()` 鉴权调 `5573/delete`；移除 `_refresh_workflows_vfs()`。
- **`drive_mount` 模式收敛**：[native.py:77](../../api/app/gpu/native.py) 默认改为 `"local"`，历史落库或入参 `"drive_mount"` 自动平滑归一化为 `"local"` 并记录提示；下线 `_index_models()` 与 `/studio_native/index`；前端移除 `drive_mount` 选项与 VFS 缓存条，新增「Drive 同步状态」卡片；CLI `--storage` 默认并兼容收敛至 `local`。

---

## 5. 异常场景与数据一致性矩阵

| 异常场景 | 潜在风险 | 处理机制 |
|---|---|---|
| **用户正常点击停止 / 闲置到期** | 作品尚在上传但 SSH 被提前关断、GPU 被直接删掉 | `instance_routes.py` 不提前关 SSH；`native.py`、`scheduler.py`、`scheduler_watchdog.py` 全部经 `ensure_native_drained()` 先止新写并 `/drain` 排空，确认后才关 SSH 并删实例；失败转 `quarantined` |
| **Colab 突然强制回收 VM** | 尚在本地未传完的文件随 VM 丢失 | 客观上无法阻止上游强杀；通过「作品 0s 即传 + 工作流保存即 `/flush` + SQLite 队列 + 前端实时显示待同步数」压低丢失窗口，并通过 `appProperties` 补偿画廊归因 |
| **同步守护在上传完成后崩溃** | 重启后重复生成 ID 导致 Drive 出现重复作品 | 上传前已事务落盘 `pregen_file_id` 与 `upload_session_uri`；重启先探 `308`/`Range` 或查 `pregen_file_id` 是否已落地，已落地直接标 `completed` |
| **OAuth Token 1 小时过期** | 长会话上传报 401 | `NativeDriveClient` 内置 `refresh_token` 120s 预刷新 + 401 强制续期重试 |
| **ComfyUI 插件写 SQLite 库** | 直接上传原文件导致云端数据库损坏 | 检测到 `.db`/`.sqlite`/`.sqlite3` 时调用 `sqlite_snapshot()` 生成只读一致性快照后上传，忽略 `-wal`/`-shm`/`-journal` |
| **历史 `input/` 素材过大** | 后台补齐撑爆本地 SSD 导致模型下载或出图失败 | 强制双重硬上限：补齐总量 ≤ `2 GiB` 且本地 SSD 空闲 ≥ `20 GiB`，触发阈值自动暂停补齐 |
| **第三方自定义节点乱调 `5573`** | 恶意或有 Bug 的插件误删云端文件 | `/flush`、`/drain`、`/delete` 强制 `Bearer <sync_token>` 鉴权 + 路径白名单；`sync-token` 仅 `0600` 落盘，不注入 ComfyUI 环境变量 |
| **本地目录被异常清空** | 误删云端全部工作流或作品 | `output/`、`input/`、`user/` 全部**禁止根据本地缺失自动删除云端文件** |
| **离线编辑与在线运行冲突** | 双端覆盖工作流 | 离线写锁在控制面互斥；若用户在 Drive 网页版手工改了文件，`upsert_by_file_id` 发现远端 MD5 变化后保留远端并另存 `.conflict-<ts>` 副本 |

---

## 6. 分阶段实施计划与验收里程碑

新增 **Phase 2.5（真实 L4 无挂载最小启动验证）**，在投入完整同步守护开发前尽早验证去掉 `rclone` + `fuse3` 后 Colab L4 是否能够长期稳定运行。

| 阶段 | 核心内容 | 状态 / 提交 | 预计工期 | 关键验收标准 |
|---|---|---|---|---|
| **Phase 0** | 测试基座与全控制面 Canary 目录隔离 | ✅ 已完成（`41c66a3`） | 0.5~1 天 | 全控制面收口 `native_drive_subdir()` + 缓存键含 `subdir` + Canary 写边界校验 + 内存 Mock Drive v3 API 测试桩就绪 |
| **Phase 1** | 统一 VM 侧 Drive API 客户端 `native_drive_client.py` | ✅ 已完成（`bead3ff`） | 1~1.5 天 | 纯 stdlib 实现；单测覆盖 401 续期、`308`/`Range` 断点续传、预生成 ID 幂等、同名不删旧、冲突副本、MD5 校验、凭据脱敏 |
| **Phase 2** | `node_persistence.py` 插件与 `env-cache` 去 rclone | ✅ 已完成（`6273748`） | 1 天 | 替换 `Remote` 实现、`mcp.py` 下发新模块与 `drive-auth.json`；插件与 `env-cache` 回归单测全绿，零 `rclone` 调用 |
| **Phase 2.5** | **真实 L4 无挂载最小启动验证（新增）** | ✅ 已通过（`7763fdb`） | **0.5 天** | 独立 Canary Studio 双账号真实 NVIDIA L4 无 `fuse3`、无 `rclone` 持续存活 > 30 分钟未被回收，验证记录见下文 |
| **Phase 3** | 本地工作目录与 SQLite 持久化同步守护 `native_drive_sync.py` | ✅ 已完成（`086735e`） | 2 天 | SQLite WAL 队列、崩溃幂等恢复、SQLite 快照上传、防半写、`input/` 双阈值磁盘保护、`5573` Bearer 鉴权、`native_models.py` 对接 + 完整单测 |
| **Phase 4** | 全链路停机排空、探针、Watchdog、清理与精确归因 | ✅ 已完成（`12c7d83`） | 2 天 | `instance_routes.py` / `native.py` / `scheduler.py` / `scheduler_watchdog.py` 统一接入 `ensure_native_drained()`；`runtime_worker.py` 与 `native_runtime.py` 彻底去 `5572`/`rclone`/`fuse3`；`native_outputs.py` 补 `appProperties` 与 `by_file_id` 双轨归因；后端全量 pytest 通过 |
| **Phase 5** | `drive_mount` 收敛、前端同步状态与 CLI/文档更新 | ✅ 已完成（`57c0730`） | 1 天 | 旧 `drive_mount` 平滑迁移至 `local`；前端展示待同步数/失败数/最近同步时间；CLI 兼容；更新 `NATIVE_COMFYUI.md` 与 `RUNTIME_PROTOCOL.md` |
| **Phase 6** | 独立 Canary Studio 真实 L4 生产前全量验收与生产切换 | ✅ 已通过（`48cbfa2`） | 1 天 | 7 项端到端验收全部通过、5 项真机边界问题已修复并补测、零污染复核通过，已合并 `main` 并完成生产首启出图复核 |

### Phase 2.5 真实 L4 无挂载验收记录（2026-12-12）

#### 1. 验收环境与隔离边界
- **验证宿主与部署方式**：`bero` 独立 Canary Compose（项目名 `colab-gpu-studio-canary`，监听 `127.0.0.1:18788`，独立 Docker 网段 `10.231.99.0/24`，不接入 `ai-net` / `sillytavern` / `studio-comfy`）。
- **独立数据与配置**：热备份克隆独立 SQLite 库（清空历史实例/租约/任务并移除 `telegram-notify` 与生产工作区缓存设置），设置 `NATIVE_DRIVE_SUBDIR=native-comfy-canary`、`NATIVE_DISABLE_RCLONE_MOUNT=1`、`NATIVE_COMFY_IDLE_MINUTES=45`、`NATIVE_COMFY_MAX_RUNTIME_MINUTES=90`；启动前校验 `is_models_readonly() == True`，`connection_mode=native_ssh`，`model_storage_mode=local`。
- **离线自动化回归**：新增 `tests/gpu/test_native_mountless_boot.py`（6 项测试覆盖并行/串行无挂载启动、零 `fuse3`/`rclone`、Canary 目录与 `models/` 传递、拒绝 `drive_mount`、无 `5572` 探针），相关 303 项 pytest 回归与 `ruff check` 全部通过（提交 `7763fdb`）。

#### 2. 双账号真机 L4 实测结果

| 维度 | 账号 1（`26153643`，十一） | 账号 2（`2a67d49a`，十五） |
|---|---|---|
| **验收窗口（UTC / 北京时间）** | `14:25:12Z–15:05:01Z`（`22:25–23:05 CST`） | `15:05:28Z–15:42:25Z`（`23:05–23:42 CST`） |
| **Job / Lease / Instance** | `698e733c` / `09630c3f` / `b05e2593` | `e67de134` / `3412deaf`（首轮 503 后重试）/ `022e71bd` |
| **Colab 端点与实测 GPU** | `gpu-l4-s-asso1b0-2675rwv4rcl8o` · `NVIDIA L4 (23034 MiB)` | `gpu-l4-s-asso1c0-1g8o88o02aylw` · `NVIDIA L4 (23034 MiB)` |
| **启动耗时与关键阶段** | 85.1s 就绪（`native_system=0.0s`、`native_drive=0.0s`、`native_models=3.6s`、`native_plugins_restore=1.2s`、`native_python=25.4s`、`native_env_cache=1.4s`、`native_plugins_deps=6.6s`、`comfy_start=26.3s`、`native_tunnel=4.8s`） | ~69s 就绪（`native_system=0.0s`、`native_drive=0.0s`、`native_models=3.2s`、`native_plugins_restore=9.3s`、`native_python=17.5s`、`native_env_cache=8.3s` **命中缓存跳过依赖安装**、`comfy_start=26.1s`、`native_tunnel=4.7s`） |
| **Drive API v3 插件与缓存** | 首次建立 `native-comfy-canary/plugins/` 与 `env-cache/`，`durable=true`、`backup_failed=false`、`generation=3f7a7264...` | 经纯 Drive API v3 恢复 `generation=3f7a7264...` 并命中 `env-cache`，`durable=true`、`backup_failed=false` |
| **实机零 FUSE / 零 rclone 核验** | `fuse3=not-installed`、`which rclone=null`、无 `/content/ai-studio/native/{rclone,drive}`、`rclone_or_fuse_procs=[]`、`fuse_or_studio_mounts=[]`、`mountless_mode=true`、`auth_subdir=native-comfy-canary` | 同左（全部一致），`mountless_mode=true`、`auth_subdir=native-comfy-canary` |
| **持续存活时长与稳定性** | **就绪后 31m 53s / 分配后 36m 16s**（31 次 60s 采样全绿：Colab 分配存在 + `ready=true` + `/system_stats=200`；`comfy_pid=1292`、`watchdog_pid=1461`、`boot_id=22b3b9b9...` 全程零重启） | **分配后 36m 00s / 就绪后约 34m 39s**（所有 60s 采样全绿：Colab 分配存在 + `ready=true` + `/system_stats=200`；`comfy_pid=1235`、`watchdog_pid=1405`、`boot_id=ec693864...` 全程零重启） |
| **停机与释放复核** | 手动停止返回 202，Colab 分配列表归零（`count=0`） | 手动停止返回 202，11s 内 Colab 分配列表归零（`count=0`） |

#### 3. 零污染复核与结论
- [x] **Colab 零残留**：验收结束后复核双账号 `list_runtime_inventory()` 均为 `0`。
- [x] **生产 Drive 零触碰**：验收前后对比 `AI-Studio/owner/native-comfy/` 全部 8 个子目录（`custom_nodes`、`env-cache`、`input`、`output`、`plugins`、`user`、`warmup`、`workflows-archived`）的 `modifiedTime` 完全一致；仅新增隔离目录 `AI-Studio/owner/native-comfy-canary/{env-cache,plugins}`。
- [x] **Canary 彻底清理与生产健康**：已拆除 `colab-gpu-studio-canary` 容器/网络、删除 `/opt/colab-gpu-studio-canary` 及临时镜像 `colab-gpu-studio:canary-p25`；生产 Studio（`v0.5.2-f36b853`，`127.0.0.1:8788`）健康检查 `200` 未受影响。
- **验收结论**：彻底去除 `fuse3` 与 `rclone mount` 后，真实 Colab L4 原生 ComfyUI 在双账号下均恢复 > 30 分钟长时稳定运行，且纯 Drive API v3 插件备份/恢复与 `env-cache` 命中端到端跑通，正式具备进入 **Phase 3** 的全部前提。

### Phase 6 独立 Canary 端到端验收与生产切换记录（2026-12-13）

使用独立部署的 Canary Studio（`colab-gpu-studio-canary`，监听 `127.0.0.1:18788`，独立网段 `10.231.99.0/24`，热备份脱敏 SQLite，不接入 `ai-net`/`sillytavern`/`studio-comfy`，`NATIVE_DRIVE_SUBDIR=native-comfy-canary`，`is_models_readonly() == True`），在真实 Colab NVIDIA L4 上逐项完成 7 项验收：

#### 1. 真机验收发现并即刻闭环的 5 项边界修复（均已补齐单测，全量 `ruff` + `1594 passed`）
1. **`upsert_by_file_id` 快速覆写 `pregen_id` 兼容**（`833f087`）：新建可变文件（如画布工作流）在首次上传落地 `pregen_file_id` 后、重试前被本地迅速覆写（v1→v2）时，改为原地 `PATCH` 更新已落地的 `pregen_file_id`，避免反复触发 `DriveChecksumError`。
2. **同路径后续成功自动覆盖历史 `failed` 记录**（`833f087`）：`SyncQueueStore.mark_job_completed()` 将同 `relpath` 的历史 `failed` 行标为 `superseded`，防止已被新上传覆盖的旧失败持续污染 `errored_files` 与停机排空判定。
3. **`input_hydrate` 状态跨 `hydrate`/`serve` 子进程持久化**（`833f087`）：新增 `sync_meta` 表持久化开机预热统计，使 `serve` 守护与状态卡片准确展示 `boot_completed=true` 及实际恢复计数。
4. **`watchdog.py` 拉起同步守护的 `sync_args` 规范化**（`bd80b23`、`ba595a4`）：`native_drive_sync.py` 写 `sync-state.json` 及 `native_runtime.py` 写 `state.json`/`watchdog.py` 均保留/补齐 `sys.executable` 前缀，彻底修复 `native_drive_sync.py` 被强杀后 `execve` 报 `PermissionError` 无法自愈的问题。
5. **容器间内部 SSH 中继路径放行与长超时 + 域转移等待排空**（`4142375`、`48cbfa2`）：`native_relay.py` 白名单补充 `POST studio_native/sync/drain`（含 195s 长读取超时）与 `GET studio_native/sync/completions`，修复多容器下 `worker`/`watchdog` 调用排空返回 404 的问题；`runtime_worker._local_native_sync_check()` 在 `busy_reason == "drive"` 时先等待 `_wait_drive_sync_drained()` 完成而非提前中止。

#### 2. 七项端到端验收结果

- [x] **1. 长时稳定运行**：
  - 账号 1（`26153643`，`gpu-l4-s-ass1a1-20enobf9yxqez`，`NVIDIA L4 23034 MiB`）：79s 就绪，持续稳定运行 **30m 51s**（27/27 次 60s 采样全绿，`colab_count=1` 零回收）；实机核验 `fuse3=false`、`which rclone=null`、`fuse_mounts=[]`、`sync-token`/`drive-auth.json` 权限 `0600`、`sync-token` 未泄露至 ComfyUI 环境变量、`5573` 无鉴权返回 `401`、SQLite `WAL`。
  - 账号 2（`2a67d49a`，`gpu-l4-s-ase1b1-9012hmaagpu0`，`NVIDIA L4 23034 MiB`）：修复镜像启动，持续稳定运行 **30m 23s**（29/29 次 60s 采样全绿，`colab_count=1` 零回收），实机零 `fuse3` / 零 `rclone`。
- [x] **2. 出图与防覆盖 + 精确归因**：
  - 账号 1 生成 `ComfyUI_00001_.png`（红，`1JsXf2I-6pZ0Q9AZEwMFWF_AFw5Zle_zk`，MD5 `d8f4a42635c7d21a9faa73946d98b4e2`）、`p6_vid_00001_.mp4`（`1u-LeX4ONIvI0jhuG9s57_CXn1DiI4TLx`）与 96.5 MiB 大视频（`1fP-Bc0p9J0TE0FT10iIhpX3TdCRZY-8s`），0s 入队直传，MD5 与 `appProperties`（`st_l`/`st_rh`/`st_u`）均完整。
  - 账号 2 重开新 VM 再次生成同名 `ComfyUI_00001_.png`（蓝，`12sgnBa9RClnqSDQnaOVmxp9lMLRuEyhg`，MD5 `179d426226e934846247b11aa33477b0`），核对旧红图未被覆盖且 `trashed=false`；画廊同时展示两张同名图，分别精确归因至 `warmup:p6_png_red.json` 与 `warmup:p6_png_blue.json`，零串台。
- [x] **3. 工作流与输入素材**：
  - 画布保存并修改 `p6_canvas_wf.json`（v1→v2）、快速覆写 `p6_rapid_edit.json`（v1→2.5s→v2 原地 PATCH 单文件无错误）、导入预热工作流、上传参考图 `p6_ref_input.png`（MD5 `1078490b5f7d68b500da05afabb15c92`）；重开账号 2 VM 后 `user/`、`warmup/`、`input/` 全部字节一致恢复、`output/` 开机不拉历史字节、`input_hydrate.boot_completed=true`。
- [x] **4. 插件与 `env-cache`**：
  - 账号 1 安装自定义节点 `p6_canary_node`（含 `requirements.txt: tabulate==0.9.0`），后台经纯 Drive API v3 归档至 `native-comfy-canary/plugins/`（`durable=true`）；账号 2 启动自动恢复并安装依赖、上传新 `env-cache`（`deps2846543bce82ed2d`）且 `/object_info/P6CanaryNode` 返回 `200`；账号 1 第二轮启动 7.6s 直接命中 `env-cache` 跳过依赖安装。
- [x] **5. 全链路停机排空演练**：
  - **手动停止**：账号 2 在 64 MiB 文件（`p6_stop_drain_64m.mp4`）上传中途触发正常停止，SSH 未提前关闭，经 `native_relay` 完成 `/studio_native/sync/drain` 并记录 `native_sync_drained_at` 后再释放 GPU（`colab_count=0`），Drive 文件 MD5 `a7b28f7864012500da874013aeb1080b` 零丢数。
  - **域转移**：32 MiB 上传中途经 `ensure_native_drained()` 与 `runtime_worker.run_teardown()` 完成排空并清理 `/content/ai-studio/native`，MD5 `438fb3de6cf9e908a134689eed4389ea` 完整落地。
  - **同步失败 Fail-Closed**：账号 1 实测正常停止遇到排空异常转入 `quarantined`（GPU 保持存活不误删），二次确认 `force_stop` 后安全释放；修复 `native_relay` 后在 `worker` 容器内注入 `state='failed'` 实测 `_drain_remote()` 准确经中继返回 `('errored', 'errored_files')`。
- [x] **6. 崩溃与异常恢复演练**：
  - **上传中途强杀续传**：账号 2 在 32 MiB 视频上传至 `8,388,608` 字节时直接 `SIGKILL` 同步守护（`pid 1508`），无任何人工介入，`watchdog.py` 自动拉起新进程（`pid 2215`，`sync_restarts=1`），经 `308`/`Range` 续传至 `33,554,432` 字节完成，Drive 仅存在单一文件 `102-orNMlTP1O3lmj0747UVvVyEVn2BOI`（MD5 `2e528ce46b6c0ae2a1e0232643d2a31d`、零重复）。
  - **强行回收与 `appProperties` 补偿**：在所有 VM 均已终止且清空 `by_file_id` 条目后，刷新画廊成功通过 Drive 文件的 `appProperties`（`st_l` + `st_rh`）自动补偿回填 `12sgnBa9RClnqSDQnaOVmxp9lMLRuEyhg` 归因至 `warmup:p6_png_blue.json`（`bound_via=app_properties_lease`）。
- [x] **7. 零污染核验与生产切换**：
  - 前后对比确认生产 `AI-Studio/owner/native-comfy/`（全部 8 个子目录）与 `models/` 100% 零变动；彻底拆除 Canary 容器、网络、目录与临时镜像；`feat/native-drive-api-sync` 合并至 `main`（`48cbfa2`）并推送远端。
  - `bero` 生产先完成 SQLite 热备（`backups/studio.db.pre-48cbfa2`）与 `docker-compose.yml` 备份，升级发布 `colab-gpu-studio:v0.5.3-48cbfa2`（全部 5 个服务健康，`NATIVE_DRIVE_SUBDIR=native-comfy`）。
  - **生产首启与出图复核**：账号 1 真实 L4 生产首启 222.3s 就绪（无 `fuse3`/无 `rclone`，成功拉回生产 `user/` 367 文件、`warmup/` 11 文件、`input/` 7 文件及 35 个生产自定义节点与 `env-cache`，`drive_sync.ok=true`）；实测生成 `prod_p6_smoke_00001_.png` 立即入库并出现在生产画廊（`1ATmEosuU3VF8nMh1NC-znWx8PM72XRv2`，MD5 `ac88c7dead9f862249ee9ee62cdfb87b` 一致），随后清理测试图并正常排空停机释放（`native_sync_drained_at` 已记录，双账号 Colab 分配归零）。

---

## 7. 受影响文件全景清单

| 类别 | 文件路径 | 变更类型 |
|---|---|---|
| VM Drive API 客户端 | `api/app/gpu/native_drive_client.py` | **新增** |
| VM 增量同步守护（含 SQLite 队列） | `api/app/gpu/native_drive_sync.py` | **新增** |
| 原生运行时引导与 Watchdog | `api/app/gpu/native_runtime.py` | 重点改造 |
| 插件与环境缓存持久化 | `api/app/gpu/node_persistence.py` | 重点改造 |
| 停机排空闸门与全链路释放 | `api/app/gpu/native.py`、`api/app/instance_routes.py`、`api/app/gpu/scheduler.py`、`api/app/gpu/scheduler_watchdog.py`、`api/app/gpu/instances.py` | 重点改造 |
| VM 同机停机与域转移清理 | `api/app/gpu/runtime_worker.py` | 重点改造 |
| 本地模型与工作流读写 | `api/app/gpu/native_models.py` | 中等改造 |
| Bootstrap 模块下发 | `api/app/gpu/mcp.py` | 轻量改造 |
| 画廊、归因与 Canary 控制面隔离 | `api/app/gpu/native_outputs.py`、`api/app/gpu/native_output_attribution.py`、`api/app/gpu/native_workspace.py`、`api/app/gpu/drive_storage_governance.py`、`api/app/gpu/drive_outputs_governance.py`、`api/app/gpu/drive_usage.py` | 中等改造 |
| 重启与代理默认模式收敛 | `api/app/gpu/native_restart.py`、`api/app/native_proxy.py` | 轻量改造 |
| Web 前端同步状态与配置 | `web/src/pages/NativeComfyPage.tsx`、`web/src/components/RuntimeTelemetryCard.tsx`、`web/src/components/InstanceWorkbench.tsx`、`web/src/lib/gpu-api.ts`、`web/src/lib/v020-types.ts` | 中等改造 |
| CLI / MCP 客户端 | `packages/studio-client/src/colab_studio_client/cli.py` | 轻量兼容 |
| 自动化测试 | `tests/gpu/test_native_drive_client.py`、`tests/gpu/test_native_drive_sync.py`、`tests/gpu/test_native_stop_drain.py`、`tests/test_native_comfy.py`、`tests/gpu/test_auto_recovery.py`、`tests/test_native_restart.py`、`tests/test_native_local_models.py` | 新增 + 更新 |
| 运行文档 | `docs/NATIVE_COMFYUI.md`、`docs/RUNTIME_PROTOCOL.md` | 更新 |

---

## 8. 风险与回滚预案

1. **上游回收未知因子风险**：Colab 未公开终止原因，因此引入 **Phase 2.5** 尽早在真实 L4 上验证彻底去除 `rclone` + `fuse3` 后的长时存活；若仍出现回收，可及时转入进一步排查，且去 FUSE/rclone 本身仍是正向架构演进。
2. **数据零污染保障**：Phase 2.5 与 Phase 6 全程在独立 Canary Studio 实例与 `native-comfy-canary` 目录执行，生产 `native-comfy/` 零触碰、生产 `models/` 严格只读。
3. **务实的回滚认知与操作前提**：
   - 必须明确：**旧镜像（`v0.5.2`/`v0.5.3`）本身存在 `rclone mount` 触发 Colab 回收的问题**，因此切回旧版本仅用于恢复旧版代码行为（例如回退控制面 UI/API 回归），**不能保证恢复原生 ComfyUI 的线上可用性**；
   - 任何版本切换或回滚操作执行前，必须先确认所有活跃原生实例的待上传数据均已完成排空持久化（无待传、无隔离态未处理数据）；
   - 由于 Drive 目录布局与插件/工作流格式保持 100% 兼容，前进修复或切换版本均无需数据回迁。
