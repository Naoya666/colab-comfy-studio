# 原生 ComfyUI 去 FUSE / 去 rclone：Google Drive API v3 持久化改造设计与实施计划

> **状态**：设计草案（待评审后进入 Phase 1 实施）  
> **实施分支**：`feat/native-drive-api-sync`（基于 `main` `153ea04` / `v0.5.3`）  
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

将原生 ComfyUI 的持久化层从 **「`rclone mount` FUSE 挂载 + `rclone` CLI」** 彻底迁移为 **「Colab 本地 SSD 工作目录 + 纯 Python Google Drive REST API v3 传输与增量同步」**：

1. **彻底移除 `fuse3` 与 `rclone`**：VM 上不再安装 `fuse3`、不再下载或运行 `rclone` 二进制、不再创建任何 FUSE 挂载点。
2. **100% 兼容现有 Google Drive 目录与数据**：沿用 `AI-Studio/<owner>/native-comfy/{user,input,output,warmup,plugins,env-cache}`，零存量数据迁移；保持 `drive.file` 最小权限与「多 Colab 算力账号池共享单一主 Drive 账号」架构。
3. **保留全部既有产品与数据安全能力**：
   - 本地模型按需下载（6 路并发 Range 206）与 LRU 自动清理；
   - 作品自动持久化、画廊 Changes API 增量索引与工作流归因（Attribution）；
   - 工作流读写、自定义节点归档与 `env-cache` 环境缓存；
   - 正常停机与实例域转移的 **Fail-Closed 排空保护（未同步完绝不销毁 VM）**；
   - 原生 API、创作模式、CLI/MCP 与 SillyTavern Relay 接入。
4. **可观测与可灰度**：Studio 状态面板展示待同步数、同步失败数与最近同步成功时间；支持独立测试子目录（Canary）进行真实 L4 验收，零影响生产作品。

### 1.3 明确非目标（首版边界）

- **不做实时双端双向同步**：沿用既有的离线写锁互斥机制（[native.py:398](../../api/app/gpu/native.py)），在线期间由 VM 单向写入，离线期间由 Studio 管理 Drive。
- **不做 VPS（bero）中转临时接收兜底**：bero API 容器内存上限偏紧（1 GiB 曾触发 OOM kill），大文件经 VPS 中转会引入 OOM/带宽风险与双写复杂度；改为 VM 落盘即秒级直传 Drive（比原 `rclone --vfs-write-back 5s` 窗口更短）。
- **不再保留 `drive_mount` 模型直读模式**：该模式强依赖 FUSE 随机读大模型，去 FUSE 后统一收敛至 `local`（按需预热 + 自动磁盘清理）。

---

## 2. 总体架构与核心不变量

### 2.1 架构图

```mermaid
flowchart TB
    subgraph VPS["Studio 控制面 (VPS / bero)"]
        API["Studio API & native.py"]
        Lock["离线写锁\nacquire_workspace_write_lock"]
        WS["离线工作区管理\nnative_workspace.py"]
        OutIdx["画廊同步与归因\nnative_outputs.py / attribution"]
    end

    subgraph Drive["Google Drive (scope=drive.file)"]
        DModels["models/"]
        DUser["native-comfy/user & warmup"]
        DInput["native-comfy/input"]
        DOutput["native-comfy/output"]
        DPlugins["native-comfy/plugins & env-cache"]
    end

    subgraph VM["Colab GPU VM (/content/ai-studio/native)"]
        Client["native_drive_client.py\n(纯 stdlib Drive API v3 + OAuth 自动续期)"]
        Sync["native_drive_sync.py\n(增量同步守护 + 127.0.0.1:5573)"]
        Persist["node_persistence.py\n(Remote 改用 Drive API)"]
        Models["native_models.py\n(既有 httpx Range6 本地模型下载)"]
        Comfy["ComfyUI (127.0.0.1:8188)\n--user / --input / --output 均指本地 SSD"]
        SSD[("本地 SSD 工作目录\nworkspace/native-comfy/{user,input,output,warmup}")]
        WD["watchdog.py\n(L1 自愈: ComfyUI / Sync / Tunnel)"]
    end

    API <-->|"Native SSH / Tunnel\n/studio_native/state"| Comfy
    Lock -.->|"在线互斥"| WS
    WS <-->|"离线 Drive API"| DUser
    WS <-->|"离线 Drive API"| DPlugins
    OutIdx <-->|"Changes API"| DOutput

    Comfy <-->|"本地高速读写"| SSD
    Comfy -->|"模型本地读"| Models
    Models <-->|"Drive API / 外链"| DModels
    Comfy -->|"探针查询 /status & /flush"| Sync
    Sync <-->|"监听与防半写扫描"| SSD
    Sync --> Client
    Persist --> Client
    Client <-->|"Drive API v3\nResumable Upload / PATCH / Download"| Drive
    WD -.->|"PID 保活"| Comfy
    WD -.->|"PID 保活"| Sync
```

### 2.2 核心不变量

1. **零 FUSE / 零 `rclone`**：原生 ComfyUI 整个生命周期（含启动、运行、重启、停机、域转移清理）不再出现 `fuse3`、`fusermount3`、`rclone` 或 `127.0.0.1:5572`。
2. **单写者互斥边界**：延续 [native.py:398](../../api/app/gpu/native.py) 的离线写锁——原生实例活跃/释放/隔离/恢复期间禁止 Studio 离线修改 Drive 工作区；反之离线修改持锁期间禁止原生启动准入。
3. **作品只增不删、禁止隐式覆盖、保留原名**：
   - 绝不复用 [runtime_worker.py:2471](../../api/app/gpu/runtime_worker.py) 中 `DriveCache.store()` 的「上传后移走同名旧文件」逻辑；
   - `output/` 上传一律只 `POST` 新建，保留 ComfyUI 原相对路径与文件名（保护归因兼容），并利用预生成 `fileId` 实现重试幂等，避免重复上传产生垃圾副本。
4. **可编辑文件按 `fileId` 原地更新与冲突保护**：`user/`、`warmup/` 与 `plugins/*.json` 通过已记录的 `fileId` 执行 media `PATCH`；若更新前检测到远端 `md5Checksum` / `modifiedTime` 与基线不符（意外外部修改），不盲目覆盖，改为另存冲突副本并上报警告。
5. **长会话 OAuth 自动续期与凭据最小暴露**：传输客户端持有 `client_id`、`client_secret`、`refresh_token`（权限 `0600` 落盘 `drive-auth.json`），自动处理 token 1 小时过期与 401 重试；所有日志与错误返回严格脱敏。
6. **诚实对待异常回收边界**：正常停机与域转移必须完成同步排空（Fail-Closed）；但 Colab 强行回收 VM 时控制面无权阻拦，因此策略为「作品落盘即秒级上传、工作流保存即触发刷盘、校验后才标已持久化」，将丢失窗口压至最低。
7. **未排空绝不毁机**：停机与域转移清理前必须确认同步队列为 0、无活跃外部写句柄、无同步错误；若同步守护异常退出且本地仍有脏文件，立即中止清理并保护隔离（`quarantined`）。

---

## 3. 存储布局与数据结构

### 3.1 Google Drive 布局（100% 兼容现有）

根目录仍为 `owner_folder_id`（`AI-Studio/<owner>`），业务子目录通过配置 `native_drive_subdir` 控制（默认 `native-comfy`，灰度验收可设为 `native-comfy-canary`）：

```text
AI-Studio/<owner>/
├── models/                          # 模型库（由 native_models.py 按需下载至本地 SSD）
└── <native_drive_subdir>/           # 默认 native-comfy；测试验收可切换为 native-comfy-canary
    ├── user/                        # ComfyUI 用户配置、default/workflows/*.json、Manager 配置
    ├── warmup/                      # Studio API 预热工作流 JSON
    ├── input/                       # 用户上传的参考图/视频
    ├── output/                      # ComfyUI 生成作品（只增不删，供画廊 Changes API 索引）
    ├── plugins/                     # head.json / pending.json / disabled.json / history/ / objects/
    └── env-cache/                   # native-env-v4-*.meta.json / *.tar.gz
```

### 3.2 Colab VM 本地目录布局

```text
/content/ai-studio/native/
├── ComfyUI/                         # 锁定 commit 的官方 ComfyUI（含本地 models/ 与 custom_nodes/）
├── venv/                            # 独立 Python 虚拟环境
├── temp/                            # ComfyUI --temp-directory
├── workspace/                       # 原 FUSE 挂载点 drive/ 的本地 SSD 替代目录
│   └── native-comfy/
│       ├── user/                    # --user-directory
│       ├── input/                   # --input-directory（ComfyUI/input 软链指向此处）
│       ├── output/                  # --output-directory
│       └── warmup/                  # API 预热工作流目录
├── drive-auth.json                  # 0600：OAuth 凭据 + owner_folder_id + native_drive_subdir
├── sync-manifest.json               # 原子写入：已知文件基线 (relpath -> file_id, md5, size, modified_time, local_mtime)
├── sync-state.json                  # 同步守护元数据 (sync_pid, sync_start_id, sync_args, sync_addr)
├── sync-status.json                 # 原子写入：最新同步状态快照（便于守护短暂重启时降级读取）
├── sync.log                         # 0600：脱敏后的同步守护日志
├── native_drive_client.py           # 随 bootstrap 下发的 Drive API v3 客户端
├── native_drive_sync.py             # 随 bootstrap 下发的增量同步守护
├── node_persistence.py              # 已去 rclone 的插件/env-cache 持久化模块
├── native_models.py                 # 既有本地模型按需下载与工作流读写模块
└── state.json                       # 原生实例运行态标记
```

> **注意**：彻底删除 `drive/`、`vfs-cache/`、`rclone`、`rclone.conf`、`rclone.log`、`rclone-state.json`、`mount-cache.json` 的创建逻辑（清理逻辑保留对旧版残留目录的安全兜底识别，防止跨版本滚动升级时残留旧实例无法处理）。

---

## 4. 核心模块详细设计

### 4.1 统一 VM 侧 Drive API 客户端（新建 `api/app/gpu/native_drive_client.py`）

- **依赖约束**：纯 Python 标准库（`urllib.request`、`http.client`、`hashlib`、`threading`、`json`），**零第三方依赖**，保证在 `venv` 构建完成前即可被 `native_runtime.py` 和 `node_persistence.py` 调用；大文件下载阶段若检测到 `httpx` 可用，可复用连接池加速，缺失时无缝回落 `urllib`。
- **OAuth 令牌管理**：
  - 支持读取 `drive-auth.json`（含 `client_id`、`client_secret`、`refresh_token`、`access_token`、`expires_at`、`owner_folder_id`、`native_drive_subdir`）；
  - 内部维护线程锁与到期前 120s 预刷新机制；任意请求返回 HTTP `401` 时强制刷新一次 token 并重试；
  - 严格校验 Google 域名白名单（`www.googleapis.com`、`oauth2.googleapis.com`、`*.googleusercontent.com`），防止 SSRF/重定向泄漏 token；
  - 429 / 500 / 502 / 503 / 504 自动指数退避重试（含 jitter）。
- **目录树解析与防重创建**：
  - 维护进程内 `(parent_id, name) -> folder_id` 缓存，结合锁串行化同路径创建，防止并发上传同子目录时在 Drive 上建出同名重复文件夹。
- **四类写入语义（严格区分，杜绝误删）**：

| 场景 | 方法 | Drive API 行为 | 幂等与校验 |
|---|---|---|---|
| **作品输出 (`output/`)** | `upload_new_immutable(relpath, local_path, *, pregen_id, app_props)` | `POST /upload/drive/v3/files?uploadType=resumable`（携带预生成 `id`），**绝不覆盖、绝不移入回收站** | 先查预生成 `id` 是否已落地且 MD5 一致，失败重试复用同一 `id`；上传后校验返回 `md5Checksum` 与 `size` |
| **可编辑文件 (`user/`, `warmup/`, `plugins/*.json`)** | `upsert_by_file_id(relpath, local_path, *, expected_file_id, expected_md5)` | 若有 `expected_file_id`：先核验远端 `md5Checksum`/`trashed`，一致则 `PATCH /upload/drive/v3/files/{id}?uploadType=resumable` 原地更新；若远端已被他人改动则另存冲突副本；无 `file_id` 时先查同名唯一文件或用预生成 ID 新建 | 保证单文件不堆积同名副本；更新后校验 `md5Checksum` |
| **内容寻址大归档 (`plugins/objects/*.tar.gz`, `env-cache/*`)** | `upload_archive(relpath, local_path, *, chunk_mb=64)` | Resumable 分块上传（64 MiB chunk，支持断点恢复）；上传前检查同名目标 MD5 一致则直接跳过 | 返回远端 `md5Checksum` 与本地 MD5 比对，不一致则报错不标记成功 |
| **删除（仅白名单范围）** | `trash_by_file_id(file_id)` | `PATCH /drive/v3/files/{id}` 设置 `{"trashed": true}`（软删进回收站，不永久销毁） | 仅用于 `warmup/` 显式删除与 `env-cache` 过期裁剪 |

- **下载能力**：
  - `download_file(file_id, target_path, *, expected_md5=None, multistream=False)`：流式写临时文件 `.part`，校验 `md5Checksum` 后 `os.replace()` 原子发布；
  - `list_tree(folder_id, *, max_depth=8)`：分页拉取子树文件元数据（`id,name,mimeType,size,parents,md5Checksum,modifiedTime,appProperties`），用于开机 Hydrate 与清单比对。

### 4.2 插件与环境缓存迁移（改造 `api/app/gpu/node_persistence.py`）

保留 `Remote` 类的全部公共方法签名，使其对 `Persistence`、`try_restore_env_cache`、`upload-env-cache` 子进程完全透明：

| `Remote` 原方法（rclone） | 新实现（`NativeDriveClient`） |
|---|---|
| `available()` | 检查 `drive-auth.json` 存在且可解析 |
| `get(key, target)` | 按路径查找 `native-comfy/plugins/{key}`，不存在返回 `False`，存在则下载并校验 MD5 |
| `get_objects(names, target_dir)` | 一次性列出 `plugins/objects/` 元数据，使用 `ThreadPoolExecutor(max_workers=6)` 并发下载缺失对象并校验 MD5 |
| `put(source, key)` | `.tar.gz` 走 `upload_archive()`（校验远端 MD5）；清单 JSON（`head.json`/`pending.json` 等）走 `upsert_by_file_id()` 原地覆盖，消除同名重复 JSON |
| `get_env_cache(name, target)` | 按路径查找 `native-comfy/env-cache/{name}`，大包启用多流 Range 并发下载 + MD5 校验 |
| `put_env_cache(source, name, verify=False)` | 走 `upload_archive()`（64 MiB chunk）并核对服务端 MD5（不再需要重新下载整包校验） |
| `prune_env_cache(keep=3)` | 列出 `env-cache/` 元数据按 `modifiedTime` 排序，对旧 schema 与超额条目调用 `trash_by_file_id()` |

> **兼容收益**：所有既有 `plugins/head.json`、`pending.json`、`disabled.json`、`history/`、`objects/` 与 `env-cache/` 文件格式零变更，离线工作区管理（[native_workspace.py](../../api/app/gpu/native_workspace.py)）无需修改协议。

### 4.3 开机恢复（Hydrate）策略

在 `native_runtime.py` 启动 ComfyUI 之前执行（可与 ComfyUI 检出、基础 Python 依赖安装并行，但必须在 `ComfyUI` 启动及 `Persistence.dependencies()` 之前完成 `user/` 恢复）：

1. **`user/` 与 `warmup/`（强一致阻塞恢复）**
   - 列出远端 `native-comfy/user/` 与 `native-comfy/warmup/` 全量文件树（排除 `comfyui.log`、`comfyui_8188.log` 等日志文件，体积通常几百 KB 至数 MB）；
   - 并发下载至本地 `workspace/native-comfy/{user,warmup}`，记录所有文件元数据到 `sync-manifest.json`；
   - 保留旧版 `custom_nodes` 一次性迁移的兼容检查（若检测到远端仍存在历史遗留目录则按原规则处理）。
2. **`input/`（有界优先恢复 + 后台异步补齐）**
   - 列出远端 `native-comfy/input/` 文件树，按 `modifiedTime` 降序排序；
   - **开机阶段**：在预算内（默认上限 `512 MiB`、单阶段最长 `25s`，均可通过环境变量调节）优先并发拉取近期参考素材，保障常用工作流打开即可运行；
   - **运行阶段**：超出预算的剩余历史 `input/` 文件移交 `native_drive_sync.py` 在后台低优先级异步补齐，并在状态接口暴露 `input_hydrate: {total, done, pending, bytes_remaining}`。
   - **按需兜底**：若用户刚上传同名新文件覆盖本地，后台补齐会跳过已存在且本地已修改的文件，绝不覆盖用户新上传素材。
3. **`output/`（不下载历史字节）**
   - 仅创建空目录 `workspace/native-comfy/output/`，不拉取历史作品（历史作品由 VPS 侧 `native_outputs.py` 通过 Drive Changes API 展示在画廊中）。
   - 避免每次开机下载数 GB 历史图片，同时启动时间更快。

### 4.4 运行期增量同步守护（新建 `api/app/gpu/native_drive_sync.py`）

以独立进程随原生 ComfyUI 启动，监听本地回环 `127.0.0.1:5573`（仅本机访问），并定期原子刷新 `sync-status.json`。

#### 4.4.1 防半写与变更检测机制
- **轮询周期**：默认 `1.0s` 扫描本地 `output/`、`user/`、`warmup/`、`input/`（忽略 `.tmp`、`.part`、`.studio-workflow-*.tmp`、`comfyui*.log`、`*.lock` 及软链接）。
- **写入完成判定（防半写核心）**：
  1. 扫描 `/proc/[0-9]*/fd` + `fdinfo`（复用并优化 `open_writes()`），确认没有进程以写模式打开该文件；
  2. 连续两次采样（间隔 ≥ 1.0s，视频类大文件 ≥ 1.5s）文件 `st_size` 和 `st_mtime_ns` 均无变化；
  3. 仅当上述两条件同时满足时，才计算本地 MD5 并推入上传队列。

#### 4.4.2 分目录同步规则

| 目录 | 触发延迟 | 写入方式 | 删除同步策略 | 冲突处理 |
|---|---|---|---|---|
| **`output/`** | **0s（写完即传）** | `upload_new_immutable()`（预生成 `fileId` + 保留原名 + 写 `appProperties`） | **不同步删除**（本地删除不影响 Drive 作品） | 不覆盖，同名文件在 Drive 以不同 `fileId` 共存 |
| **`user/`** | 防抖 `2s` | `upsert_by_file_id()`（按 `fileId` 原地 `PATCH`） | 单文件删除可移入回收站，但启用**批量删除熔断**（单次扫描发现删除超过 5 个文件或 >30% 存量时拒绝传播并告警，防误清空） | 若远端 `md5Checksum` 与 `sync-manifest.json` 不一致，先保留远端不动，将本地版本以 `<stem>.conflict-<ts><ext>` 上传并记录告警 |
| **`warmup/`** | 防抖 `1s`（`save_workflow` 会主动触发 `/flush`） | `upsert_by_file_id()` | 仅对 `native_models.py` 的显式 `delete_workflow` 移入回收站 | 同 `user/` |
| **`input/`** | 防抖 `2s` | 若基线已有 `fileId` 则 `PATCH`，否则新建 | **不同步删除**（素材清理由 Studio 离线治理 `drive_storage_governance.py` 负责） | 远端变化时保留冲突副本 |

#### 4.4.3 本地控制与观测 HTTP 接口（`127.0.0.1:5573`）

- `GET /status`：返回实时同步状态：
  ```json
  {
    "ok": true,
    "pid": 12345,
    "uploads_queued": 0,
    "uploads_in_progress": 0,
    "errored_files": 0,
    "last_error": null,
    "last_sync_at": 1765545000.12,
    "open_writes": false,
    "out_of_space": false,
    "bytes_uploaded": 104857600,
    "input_hydrate": {"total": 20, "done": 20, "pending": 0},
    "recent_uploads": [
      {"relpath": "ComfyUI_00001_.png", "drive_file_id": "1abc...", "md5": "...", "uploaded_at": 1765544998.5}
    ]
  }
  ```
- `POST /flush`（可选参数 `{"path": "...", "timeout": 30}`）：立即触发一次扫描并阻塞等待指定路径或全量上传队列清空，返回最新 `/status`。供：
  - `native_models.py` 的 `save_workflow()` / `delete_workflow()` 在落盘后立刻落入 Drive；
  - 停机 / 域转移前执行确定性排空（drain）。
- `POST /delete`（参数 `{"source": "warmup", "relpath": "..."}`）：供 `native_models.py` 显式删除预热工作流时同步将远端对应 `fileId` 移入回收站。

### 4.5 作品归因（Attribution）与重名兼容设计

由于 [native_output_attribution.py:506](../../api/app/gpu/native_output_attribution.py) 当前依赖 `(subfolder, filename)` 相对路径将 ComfyUI `/history/{prompt_id}` 绑定到 Drive 画廊项，在本地空 `output/` 场景下多次开机可能反复产生 `ComfyUI_00001_.png`：

1. **上传不改名**：同步守护保持 `output/` 相对路径与文件名不变，仅在 Drive 上新建独立 `fileId`，绝不覆盖旧文件；
2. **元数据打标**：上传时在 Drive 文件 `appProperties` 写入 `{"studio_relpath": relpath, "studio_lease_id": lease_id, "studio_uploaded_at": ts}`；
3. **精确 `fileId` 透出与绑定**：
   - 同步守护在 `/status` 的 `recent_uploads`（有界环形缓冲，如最近 200 条）中暴露 `relpath -> {drive_file_id, uploaded_at}`；
   - `/studio_native/state` 透出精简的 `drive_sync` 摘要，并在作品归因/拉取历史时支持通过 `drive_file_id` 直接写入 `by_file_id`（优先于 `by_relpath` 模糊匹配），彻底避免多次开机重名串台。

### 4.6 停机、探针、Watchdog 与域转移全链路替换（替代 `127.0.0.1:5572`）

| 现有位置 | 原 rclone 逻辑 | 新 Drive API 同步逻辑 |
|---|---|---|
| [native_runtime.py:82](../../api/app/gpu/native_runtime.py) `open_writes()` | 扫描 `/content/ai-studio/native/drive/` 写句柄 | 改为扫描 `/content/ai-studio/native/workspace/native-comfy/` 写句柄（同样排除 `comfyui*.log`） |
| [native_runtime.py:156](../../api/app/gpu/native_runtime.py) `probe()` (`/studio_native/state`) | 请求 `127.0.0.1:5572/vfs/stats` 与 `/core/stats` | 请求 `127.0.0.1:5573/status`，当 `open_writes` / `uploads_queued` / `uploads_in_progress` / `errored_files` 任一非零时返回 `busy=True, busy_reason="drive"`，同时在响应中返回 `drive_sync` 指标对象 |
| [native_runtime.py:520](../../api/app/gpu/native_runtime.py) `watchdog.py` L1 自愈 | 检测 `rclone_pid` 死亡后 `fusermount3 -uz` + 重挂 | 检测 `sync_pid` 死亡后直接重拉 `native_drive_sync.py`（无需任何 FUSE 卸载），计数器记入 `sync_restarts`（同时兼容映射旧 UI 提示文案） |
| [runtime_worker.py:4249](../../api/app/gpu/runtime_worker.py) `_local_rclone_unsynced_reason()` & `_wait_rclone_drained()` | 轮询 `5572` 等待 `--vfs-write-back 5s` 排空 | 改为调用 `127.0.0.1:5573/flush` 并轮询 `/status` 等待待传队列与错误为 0；若同步守护已死但存在未上传脏文件，**Fail-Closed 中止清理并保留 VM 供人工核查** |
| [runtime_worker.py:4580](../../api/app/gpu/runtime_worker.py) 实例清理与域转移 | 停 `watchdog` → 查 `5572` → 停 `ComfyUI` → 再查 `5572` → 停 `rclone` → `fusermount3 -u` → 删目录 | 停 `watchdog` → 调 `5573/flush` 复核 → 停 `ComfyUI` → 再调 `5573/flush` 排空关闭时落盘文件 → `SIGTERM` 优雅停止同步守护 → 删目录（保留兼容检测：若宿主机意外存在旧版 FUSE 挂载点仍拒绝盲删） |
| [native_models.py:3623](../../api/app/gpu/native_models.py) 工作流读写 | 路径校验指向 `root/drive/...` + 调 `5572/vfs/refresh` | 路径校验指向 `root/workspace/...`；`save_workflow` 写完后调 `5573/flush`；`delete_workflow` 调 `5573/delete`；`list_workflows(refresh=True)` 仅扫描本地目录（无需 VFS 刷新） |
| [native.py:575](../../api/app/gpu/native.py) 状态判断 | 读取 `state_payload.get("rclone")` | 优先读取 `state_payload.get("drive_sync")`（保留对旧 `rclone` 字段的只读兼容直至老实例全部退场） |

### 4.7 `drive_mount` 模型模式收敛与前端 / CLI 适配

- **后端收敛**：
  - [native.py:77](../../api/app/gpu/native.py) 默认值改为 `"model_storage_mode": "local"`；
  - 读取存量用户配置或历史恢复快照中的 `"drive_mount"` 时，平滑归一化为 `"local"`（记录日志提示已自动迁移），确保不因旧配置阻塞开机；
  - [mcp.py:169](../../api/app/gpu/mcp.py) 始终向原生实例下发 `native_drive_client.py`、`native_drive_sync.py` 以及 `native_models.py` / `model_dependencies.py` / `model_sources.py`；
  - [native_restart.py:264](../../api/app/gpu/native_restart.py) 跳过 `_sync_models` / `_index_models` 快捷方式刷新（在 `local` 模式下本来就是空操作）。
- **前端与客户端**：
  - `NativeComfyPage.tsx`、`RuntimeTelemetryCard.tsx`、`InstanceWorkbench.tsx`：移除 `drive_mount` 切换选项与 VFS 缓存条，新增「Drive 同步状态」指示（已同步 / 同步中 `N` 项 / 失败 `M` 项 + 最近同步时间）；
  - `packages/studio-client` CLI/MCP：`--storage` 默认 `local`，若外部调用传入 `drive_mount` 则返回明确弃用提示或自动按 `local` 处理（保持向后兼容）。

---

## 5. 异常场景与数据一致性矩阵

| 异常场景 | 潜在风险 | 处理机制 |
|---|---|---|
| **正常停机 / 实例域转移** | 刚生成的作品或刚保存的工作流尚在队列中 | 停 `ComfyUI` 前后两次调用 `/flush`，等待队列为 0 且 `errored_files == 0` 才优雅停止同步守护并删目录；超时或有错误时 Fail-Closed 中止清理，实例进入 `quarantined` 保护 |
| **Colab 突然强制回收 VM** | 尚在本地未传完的文件随 VM 丢失 | 客观上无法阻止上游强杀；通过「作品写完 0s 即刻上传 + 工作流保存即刻 `/flush` + 前端实时展示待同步数」将风险窗口压到秒级 |
| **同步守护进程意外崩溃** | 新生成作品停止上传 | `watchdog.py` L1 自动检测 PID 死亡并在同机拉起，新进程加载 `sync-manifest.json` 重新扫描本地目录补传未持久化文件；同时在 `/studio_native/state` 报 `busy` 防止守护宕机期间误关机 |
| **OAuth Access Token 1 小时过期** | 长会话后上传报 401 | `NativeDriveClient` 内置 `refresh_token` 预刷新与 401 自动续期，不依赖启动时的一次性 token |
| **Drive API 429 限流 / 5xx / 网络抖动** | 上传中断或重复创建文件 | 指数退避重试 + 预生成 `fileId` 幂等上传；连续失败计入 `errored_files` 并告警，同时阻塞自动停机以免丢数据 |
| **大视频（几十~数百 MB）写入中** | 上传截断的坏文件 | `fdinfo` 写句柄检测 + 连续两次 `stat` 稳定窗口，确保文件完全落盘后再入队；大文件走 64 MiB 分块 Resumable 上传 + MD5 校验 |
| **本地目录被插件/异常清空** | 把清空误同步到 Drive 删光用户工作流 | `output/` 与 `input/` 默认**只增不删**；`user/` 启用批量删除熔断（超阈值拒删并告警）；删除动作仅移入回收站（`trashed=true`）可人工找回 |
| **离线编辑与在线运行并发冲突** | 双端互相覆盖工作流 | 既有 `acquire_workspace_write_lock` 在控制面严格互斥；若用户手工在 Google Drive 网页版改了文件，`upsert_by_file_id` 检测到远端 MD5 变化后保留双方版本（本地版另存 `.conflict-<ts>`） |

---

## 6. 分阶段实施计划与验收里程碑

遵循**「底层传输 → 插件迁移 → 工作目录同步 → 全链路探针/清理切换 → 模式收敛与 UI → 独立目录真实 L4 验收」**的顺序渐进落地，每个阶段独立可测试、可回滚。

### Phase 0：准备与测试基座（0.5 天）
- **改动**：
  - 增加配置项 `NATIVE_DRIVE_SUBDIR`（默认 `native-comfy`，仅限安全字符白名单，用于 Canary 独立目录验收）；
  - 搭建一套可复用的内存态 Mock Google Drive v3 API 测试桩（支持 `generateIds`、resumable upload、`PATCH` 更新、同名多文件、`401` 刷新、`429/503` 重试、`trashed` 回收站、MD5 校验）。
- **验收标准**：测试桩覆盖核心 Drive API 语义，不影响任何现有线上逻辑。

### Phase 1：统一 VM 侧 Drive API 客户端 `native_drive_client.py`（1~1.5 天）
- **涉及文件**：
  - 新增 `api/app/gpu/native_drive_client.py`
  - 新增 `tests/gpu/test_native_drive_client.py`
- **关键任务**：
  - 实现纯 stdlib 的 `NativeDriveClient`、OAuth 自动刷新、Google 域名校验、目录树缓存与锁防重；
  - 实现 4 类写入方法（`upload_new_immutable`、`upsert_by_file_id`、`upload_archive`、`trash_by_file_id`）及并发下载。
- **验收标准**：单测覆盖 401 自动续期、预生成 ID 断点重传幂等、同名作品不删旧文件、远端冲突保留副本、MD5 不一致 fail-closed、凭据脱敏。

### Phase 2：`node_persistence.py` 插件与环境缓存去 rclone（1 天）
- **涉及文件**：
  - 修改 `api/app/gpu/node_persistence.py`（替换 `Remote` 实现）
  - 修改 `api/app/gpu/mcp.py`（将 `native_drive_client.py` 随 bootstrap 下发）
  - 更新 `tests/test_native_comfy.py` 中 `Remote` 相关测试并新增 Drive API 路径测试
- **验收标准**：插件恢复/提交、`get_objects` 并发拉取、`env-cache` 下载/上传/清理全套单测通过，且不再调用 `rclone` 子进程。

### Phase 3：本地工作目录与增量同步守护 `native_drive_sync.py`（2 天）
- **涉及文件**：
  - 新增 `api/app/gpu/native_drive_sync.py`
  - 修改 `api/app/gpu/native_models.py`（工作流路径改为 `workspace/`，保存/删除对接 `/flush` 与 `/delete`，移除 `_refresh_workflows_vfs`）
  - 新增 `tests/gpu/test_native_drive_sync.py`
- **关键任务**：
  - 实现开机 Hydrate（`user/` + `warmup/` 全量、`input/` 有界优先 + 后台补齐、`output/` 仅建目录）；
  - 实现防半写扫描、分目录同步策略、批量删除熔断、`127.0.0.1:5573` `/status` `/flush` `/delete` 接口、`recent_uploads` 映射记录与优雅退出。
- **验收标准**：模拟大文件持续写入、写完即上传、网络中断重试、远端意外修改冲突副本、守护重启后从 `sync-manifest.json` 续传全部单测通过。

### Phase 4：运行时、探针、Watchdog、清理与归因全链路切换（1.5~2 天）
- **涉及文件**：
  - 修改 `api/app/gpu/native_runtime.py`（移除 `install_rclone`、`mount_drive`、`fuse3` apt 安装、`_index_models`、`/studio_native/index`；写入 `drive-auth.json`；接入 Hydrate、启动 `native_drive_sync.py`、更新 `open_writes()`、`probe()` 与 `watchdog.py`）
  - 修改 `api/app/gpu/runtime_worker.py`（将 `5572` 排空与清理逻辑切换至 `5573` 同步守护，保留旧挂载残留保护检查）
  - 修改 `api/app/gpu/mcp.py`（下发 `native_drive_sync.py`，始终下发本地模型模块）
  - 修改 `api/app/gpu/native.py`、`api/app/gpu/native_restart.py`、`api/app/gpu/native_output_attribution.py`
  - 更新 `tests/test_native_comfy.py`、`tests/gpu/test_auto_recovery.py`、`tests/test_native_restart.py`、`tests/test_native_local_models.py`
- **验收标准**：全量后端 pytest 通过；代码中原生路径不再产生任何 `rclone` 或 `fuse3` 调用。

### Phase 5：`drive_mount` 模型模式收敛、前端与客户端适配（1 天）
- **涉及文件**：
  - 修改 `api/app/gpu/native.py`、`api/app/native_proxy.py`（默认并自动收敛为 `local`）
  - 修改 `web/src/lib/gpu-api.ts`、`web/src/lib/v020-types.ts`、`web/src/pages/NativeComfyPage.tsx`、`web/src/components/RuntimeTelemetryCard.tsx`、`web/src/components/InstanceWorkbench.tsx`
  - 修改 `packages/studio-client/src/colab_studio_client/cli.py`（`--storage` 收敛兼容）
  - 更新 `docs/NATIVE_COMFYUI.md`、`docs/RUNTIME_PROTOCOL.md`
- **验收标准**：前端构建与类型检查通过；同步状态（待上传/失败/最近同步时间）展示正常；旧 `drive_mount` 配置自动平滑过渡至 `local`。

### Phase 6：独立目录真实 L4 验收与上线（1 天）
在独立目录 `NATIVE_DRIVE_SUBDIR=native-comfy-canary` 下使用真实 Colab L4 执行完整端到端验收（每项验收后确认释放测试 GPU）：

1. **冷启动与稳定性验证**：真实 L4 启动原生 ComfyUI，确认 VM 无 `fuse3` / `rclone` 进程，持续稳定运行 ≥ 30 分钟不被 Colab 回收（验证双账号）。
2. **出图与作品持久化**：连续生成 PNG 图片与大体积视频，核对 Drive `native-comfy-canary/output/` 立即入库、MD5 一致、Studio 画廊正常展示且归因准确；重启新 VM 再生成同名 `ComfyUI_00001_.png`，核对历史旧图未被覆盖或移入回收站。
3. **工作流与输入素材**：在 ComfyUI 画布保存/修改工作流、在 Studio 导入预热工作流、上传参考图；正常停机后重开新 VM，核对工作流、设置与参考素材完整恢复。
4. **插件与 `env-cache`**：安装一个自定义节点，触发后台归档与 `env-cache` 上传，重开新 VM 验证插件与环境缓存正常命中恢复。
5. **正常停机 Drain 与域转移**：在作品尚在上传时发起停机/域转移，验证系统正确等待排空或拒绝中断，无未落盘数据丢失。
6. **异常回收演练**：在出图后模拟同步守护被杀（验证 `watchdog.py` 拉起并补传）及 VM 强制终止（验证已标持久化的作品完整、画廊无损坏文件）。
7. **切回生产目录**：验收全部通过后，将 `NATIVE_DRIVE_SUBDIR` 恢复默认 `native-comfy`，合并回 `main` 并发布部署。

---

## 7. 受影响文件全景清单

| 类别 | 文件路径 | 变更类型 |
|---|---|---|
| VM Drive API 客户端 | `api/app/gpu/native_drive_client.py` | **新增** |
| VM 增量同步守护 | `api/app/gpu/native_drive_sync.py` | **新增** |
| 原生运行时引导与 Watchdog | `api/app/gpu/native_runtime.py` | 重点改造 |
| 插件与环境缓存持久化 | `api/app/gpu/node_persistence.py` | 重点改造 |
| 停机排空与域转移清理 | `api/app/gpu/runtime_worker.py` | 重点改造 |
| 本地模型与工作流读写 | `api/app/gpu/native_models.py` | 中等改造 |
| Bootstrap 模块下发 | `api/app/gpu/mcp.py` | 轻量改造 |
| 原生服务控制面与默认模式 | `api/app/gpu/native.py`、`api/app/gpu/native_restart.py`、`api/app/native_proxy.py` | 中等改造 |
| 作品精确 `fileId` 归因 | `api/app/gpu/native_output_attribution.py` | 轻量增强 |
| Web 前端状态与配置 | `web/src/pages/NativeComfyPage.tsx`、`web/src/components/RuntimeTelemetryCard.tsx`、`web/src/components/InstanceWorkbench.tsx`、`web/src/lib/gpu-api.ts`、`web/src/lib/v020-types.ts` | 中等改造 |
| CLI / MCP 客户端 | `packages/studio-client/src/colab_studio_client/cli.py` | 轻量兼容 |
| 自动化测试 | `tests/gpu/test_native_drive_client.py`、`tests/gpu/test_native_drive_sync.py`、`tests/test_native_comfy.py`、`tests/gpu/test_auto_recovery.py`、`tests/test_native_restart.py`、`tests/test_native_local_models.py` | 新增 + 更新 |
| 运行文档 | `docs/NATIVE_COMFYUI.md`、`docs/RUNTIME_PROTOCOL.md` | 更新 |

---

## 8. 风险与回滚预案

1. **最大外部风险**：如故障排查报告所述，Colab 未公开终止原因；若去掉 FUSE 与 `rclone` 后真实 L4 仍被回收，说明还存在其他触发因子（例如特定出站流量模式、SSH/隧道特征等），届时需在 Phase 6 的独立目录测试中继续用分段延迟定位，且此轮去 FUSE/rclone 改造依然是正向架构演进，不浪费投入。
2. **数据零污染保障**：Phase 6 全程在 `native-comfy-canary` 子目录验收，生产目录 `native-comfy/` 在正式上线前完全只读不触碰。
3. **快速回滚**：全部改造集中在分支 `feat/native-drive-api-sync` 独立演进，且 Google Drive 目录结构与插件清单格式 100% 向后兼容；上线后若发现同步器边界缺陷，可直接切回上一镜像版本，无需数据回迁。
