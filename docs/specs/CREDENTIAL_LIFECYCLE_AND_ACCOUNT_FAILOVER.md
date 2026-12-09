# OAuth 凭证健康治理、自动判死与多账号摘流/换号设计方案

> **基线版本**：本文档基于提交 `2f9486a` 编写（**v2 审计修订稿**），适用于 `colab-gpu-studio` 控制面（`api` / `worker` / `watchdog` / `model-worker`）与 Web 前端（`web/src`），建立在既有的多账号目录（`0003_accounts_instances`）、CU 账本与熔断体系（`0007_cu_ledger`）、Telegram 通知（`0008_telegram_notifications`）及 [主动保活和自动恢复机制](GPU_AUTO_RECOVERY.md) 之上。
>
> **文档状态**：v2 已实施。部署与验收记录见 §10。

---

## 1. 背景、问题复盘与目标

### 1.1 生产事件复盘（2026-12-04 `bero` 现场案例）

2026-12-04 生产环境出现典型「凭证在有效期内被外部（如账号卖家或 Google 安全策略）吊销」故障，暴露了现有机制的多处盲区：

1. `10:48:06`（Asia/Shanghai）：`colab cli账号` 自动刷新 `access_token` 成功，本地记录 `expires_at` 至约 `11:47`。
2. `10:49:07` – `10:58:07`：后台 CU 采样正常。
3. `10:59:07` 起：凭证被 Google 侧吊销，但控制面出现以下滞后与误导行为：
   - **长达近 1 小时的判死延迟**：[google.py](../../api/app/gpu/google.py) 仅在 `expires_at <= now + 60` 时才触发 `refresh_token` 刷新。因缓存 token 本地尚未到期，请求持续复用已作废的 `access_token` 并收到 `HTTP 401`，却未主动尝试刷新以确认 `refresh_token` 是否已死（实测此时 `oauth2.googleapis.com/token` 已直接返回 `400 invalid_grant`）。
   - **UI 绿灯误导**：[google.py](../../api/app/gpu/google.py) 的 `status()` 仅校验库内是否存在 `encrypted_refresh_token` 及 `scope` 是否满足要求，账号页继续显示 `已连接`。
   - **日志隐藏根因**：[ccu.py](../../api/app/gpu/ccu.py) 捕获异常后仅打印 `WARNING:app.gpu.ccu:ccu sample failed for account 79d32579: ColabError`，隐藏了底层的 `http_status=401` 与 `error_code=colab_auth_failed`。
   - **持续空转与模糊告警**：CU 轮询持续按 5 分钟间隔发起注定失败的请求，前端仅提示“最近查询失败”，Telegram 发出的是通用的“CU 余额连续采样失败（请检查授权或网络）”，无法第一时间区分“瞬时网络抖动”与“凭证失效”。

### 1.2 现状代码断层盘点

| 层面 | 现有代码位置 | 现状与缺口 |
| :--- | :--- | :--- |
| **Token 刷新、锁与 401 重试** | [google.py](../../api/app/gpu/google.py) `access_token()`<br>[db.py:321](../../api/app/db.py#L321) `upload_lock()`<br>[colab.py](../../api/app/gpu/colab.py) `_tunnel_request()` / `_request()`<br>[drive.py](../../api/app/gpu/drive.py) `_request()` / `_media_download()` | 仅凭本地 `expires_at` 刷新；上游返回 `HTTP 401` 时不触发强制刷新，也不区分“access token 偶发提前失效”、“客户端配置异常”与“`refresh_token` 过期/被撤销”；`upload_lock()` 为非阻塞锁，需外层退避等待。 |
| **多表写回与版本并发** | [repository.py:683](../../api/app/gpu/repository.py#L683) `Repository.update()` | 每次 `Repository.update()` 都会开启独立事务，无法保证凭证写回、账号投影、CCU 快照与告警入队的原子性，也缺乏按 `(id, version)` 的双向乐观并发守卫。 |
| **凭证状态投影与解耦** | [google.py:364](../../api/app/gpu/google.py#L364) `status()`<br>[accounts.py](../../api/app/gpu/accounts.py) `_status()` / `_public()`<br>[AccountDirectory.tsx](../../web/src/components/AccountDirectory.tsx) | `accounts.py` 已预留 `needs_reauth` 状态与 `last_error_code`/`last_checked_at`，但 `google.py` 从未持久化失效状态；前端 `authStatus()` 判定 `connected` 优先于 `message`。若用单一聚合字段给调度器读取，又会破坏 Colab 与 Drive 解耦。 |
| **多账号调度与恢复** | [instances.py:383](../../api/app/gpu/instances.py#L383) `_account_legal()`<br>[allocation_retry.py:363](../../api/app/gpu/allocation_retry.py#L363) `_account_row_usable()`<br>[recovery.py:589](../../api/app/gpu/recovery.py#L589) `_account_available_in_tx()`<br>[account_admission.py](../../api/app/gpu/account_admission.py)（原 v1 `admission.py`） / [model_transfer_colab.py](../../api/app/gpu/model_transfer_colab.py) | `instances.py`、`allocation_retry.py`、`recovery.py` 均已读取 `account.data["auth_status"]` 并默认兜底 `"connected"`，但全链路从未向 `gpu_accounts.data` 回写过按用途拆分的健康态；失效号仍会被选中撞墙。 |
| **后台采样与快照响应** | [ccu.py:214](../../api/app/gpu/ccu.py#L214) `sample_account_balance()`<br>[ccu.py:695](../../api/app/gpu/ccu.py#L695) `sample_and_record()`<br>[ccu.py:811](../../api/app/gpu/ccu.py#L811) `balance_snapshots()` | 采样异常返回 `None` 会导致 `sample_and_record()` 当轮即覆盖为 `sample_failed`；`balance_snapshots()` 过滤 `not colab_connected` 会导致失效账号的历史余额从响应中消失。 |
| **运行中租约清理与阻塞** | [scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)<br>[scheduler.py:318](../../api/app/gpu/scheduler.py#L318) `_lease_blocks()`<br>[native.py:590-605](../../api/app/gpu/native.py#L590-L605) | 清理遇 `401/invalid_grant` 会无限卡在 `cleanup_pending`；而直接转 `quarantined` 后，`_lease_blocks()` 与 `native.py` 会跨账号全局阻塞备号开机与原生启动。 |
| **换号、归档与存储绑定** | [accounts.py](../../api/app/gpu/accounts.py) `delete()`<br>[model_library.py:95](../../api/app/gpu/model_library.py#L95) `storage_settings()`<br>[model_transfer_colab.py:53](../../api/app/gpu/model_transfer_colab.py#L53) `transfer_settings_id()` | 缺少软归档折叠和一键换号迁移；模型库独立存储账号与云端下载算力账号均存于 `gpu_files` 的 SHA-256 键下，若归档前未盘点保护模型库 Drive 存储账号，会导致已有模型索引失联。 |

### 1.3 设计目标与核心决策矩阵

| 维度 | 目标决策 |
| :--- | :--- |
| **数据库变更** | **零 Alembic DDL 迁移**：全部新增状态保存在既有的 `gpu_credentials.data`、`gpu_accounts.data`、`gpu_instances.data`、`gpu_leases.data`、`settings.data` JSON 列中；配套明确的同镜像同步发布与回滚兼容验收规范（§8.4）。 |
| **刷新模式分离与单飞并发** | 显式区分 `normal`（到期刷新）、`recover_401`（401 恢复，必传 `failed_token`）与 `manual_probe`（人工复检）；基于非阻塞 `upload_lock()` 构建带超时轮询的跨进程单飞锁，并对 429/5xx/超时瞬时失败做短窗共享退避。 |
| **双向版本守卫与单事务写回** | 刷新**成功与失败**均在单事务内按 `(credential.id, version == observed_version)` 条件写回，原子同步 `gpu_credentials`、`gpu_accounts` 分用途镜像、`ccu` 快照与告警入队，绝不允许旧请求覆盖新导入凭据。 |
| **错误精细分层** | 严格区分三类非健康态：① `client_misconfigured`（`invalid_client` / `unauthorized_client` / `deleted_client`，配置修复即可恢复，绝不诱导核销实例）；② `reauth_required` + `reauth_policy_expired`（`invalid_grant` + `invalid_rapt` 会话策略到期，重登即可恢复）；③ `reauth_required` + `token_expired_or_revoked`（标准 `invalid_grant` 等）。`429` / `5xx` / 超时绝不改写健康态。 |
| **按用途分列解耦** | `gpu_accounts.data` 独立镜像 `colab_auth_state` / `colab_connected` 与 `drive_auth_state` / `drive_connected`；调度与业务按实际依赖分别校验 Colab 与解析后的 Drive 账号，彻底防止共享 Drive 故障连坐健康算力号或纯 Drive 号误过算力筛选。 |
| **当轮 CCU 不覆写 & 保留历史余额** | `sample_account_balance()` 返回结构化采样结果，首次发现吊销当轮即跳过 `sample_failed` 写回；`balance_snapshots()` 保留未归档失效账号的历史快照供前端展示，同时暂停后续周期网络请求。 |
| **凭证失效隔离不阻塞备号** | 仅 `token_expired_or_revoked` 触发的运行中实例清理中止进入 `quarantined(credential_revoked)`，**放行其他健康账号接管普通生图与原生 ComfyUI 启动**，终结运行中任务；若原号重授权恢复，自动切回 `cleanup_pending` 重检远端释放；用户也可在实例中心人工核销。 |
| **安全归档与一键换号迁移** | 盘点全部 5 类绑定（含 `gpu_files` 中的 `model_library_storage` 与 `model_transfer`）；模型库存在索引时**硬拦截**归档或清空对应 Drive 账号凭据；`/replace` 原子迁移算力与委托绑定、保留原 `auto_start`/`gpu` 策略并支持继承共享 Drive。 |

---

## 2. 总体架构与核心不变量

### 2.1 系统协作与状态流转

```mermaid
flowchart TB
    subgraph Req["Google API 调用入口"]
        Colab["GoogleColabProvider<br/>_tunnel_request / _request"]
        Drive["DriveStorage<br/>_request / _media_download"]
        Check["手动探活接口<br/>POST /accounts/{id}/auth/check"]
    end

    subgraph Auth["凭证健康核心 (api/app/gpu/google.py)"]
        Tok["access_token(purpose, refresh_mode, failed_token)"]
        Lock["单飞刷新锁 (upload_lock 10s退避 + 进程锁)<br/>+ 5s 瞬时失败共享退避"]
        Refresh["POST oauth2.googleapis.com/token"]
        Classify{"OAuth 错误分类"}
        Commit["单事务原子提交 commit_credential_refresh_result()<br/>双向 (id, version) 条件守卫<br/>1. 更新 gpu_credentials.data<br/>2. 同步 gpu_accounts 分用途镜像<br/>3. 同步 ccu 快照 (仅 colab 非健康)<br/>4. enqueue_in_tx 分级 TG 告警"]
    end

    subgraph Consumers["下游消费与治理"]
        CCU["ccu.py 结构化采样<br/>当轮不覆写 sample_failed<br/>后续跳过空转, 响应保留历史余额"]
        Sched["按用途分列选号 / 摘流<br/>仅校验所需 purpose (colab / drive)<br/>自动跳过非健康与已归档账号"]
        Watch["scheduler_watchdog.py<br/>revoked 停止清理死循环 -> quarantined(credential_revoked)<br/>不阻塞备号; 原号恢复后自动重检清理"]
        Lifecycle["AccountService 换号与归档<br/>全量 5 类绑定盘点 (保护模型库 Drive)<br/>replace 原子迁移 / archive 折叠"]
        UI["前端展示<br/>AccountDirectory / ComputePage<br/>GpuStatusPopover / InstanceCenter / 默认绑定页"]
    end

    Colab -->|"首次 401 (recover_401)"| Tok
    Drive -->|"首次 401 (recover_401)"| Tok
    Check -->|"manual_probe"| Tok
    Tok --> Lock --> Refresh --> Classify
    Classify -->|"200 OK"| Commit
    Classify -->|"invalid_client 等 -> client_misconfigured"| Commit
    Classify -->|"invalid_grant (区分 invalid_rapt) -> reauth_required"| Commit
    Classify -->|"5xx / 429 / 超时 / 断网"| Transient["记录 5s 共享退避, 不改健康态"]

    Commit --> CCU
    Commit --> Sched
    Commit --> Watch
    Commit --> UI
    Lifecycle --> UI
```

```mermaid
stateDiagram-v2
    [*] --> not_connected: 创建账号目录
    not_connected --> healthy: OAuth / Colab CLI 授权或导入成功
    healthy --> healthy: 到期刷新 / 401 单次刷新自愈
    healthy --> client_misconfigured: Refresh 返回 invalid_client / unauthorized_client / deleted_client
    healthy --> reauth_required: Refresh 返回 invalid_grant (区分 invalid_rapt) / access_denied
    client_misconfigured --> healthy: 修复 OAuth 配置后 manual_probe 刷新成功 / 重新授权
    reauth_required --> healthy: 重新授权 / 导入新凭证 / manual_probe 刷新成功
    healthy --> not_connected: 用户主动解除授权
    client_misconfigured --> not_connected: 用户主动解除授权
    reauth_required --> not_connected: 用户主动解除授权
    healthy --> archived: 用户归档(默认仅清本地令牌, 模型库有索引时拦截)
    reauth_required --> archived: 换号迁移后归档 / 一键归档
    client_misconfigured --> archived: 用户归档
    not_connected --> archived: 用户归档
    archived --> not_connected: 取消归档(回到 disabled, 需重授权)
```

### 2.2 八条核心不变量

1. **零密钥与脱敏不变量**：任何持久化字段、API 响应、容器日志与 Telegram 通知中**绝不**出现 `access_token`、`refresh_token`、`client_secret` 或 Google 原始响应正文；仅记录经过正则白名单校验的 `oauth_error` / `oauth_error_subtype` 与数值型 `http_status`。
2. **瞬时故障零误判不变量**：`httpx.HTTPError`（连接/读写超时、代理中断）、`HTTP 429`、`HTTP 5xx` 以及无法解析为已知白名单错误码的异常，**绝不**改写凭证 `auth_state`。
3. **双向版本守卫与单事务原子不变量**：刷新**成功与失败**写回均在同一数据库事务内验证 `(credential.id, version == observed_version)` 且 `not revoked`，并原子更新 `gpu_credentials`、`gpu_accounts` 分用途镜像、`ccu` 快照与通知入队；旧请求晚到**绝不**覆盖刚导入的新凭据。
4. **按用途严格解耦不变量**：`colab` 与 `drive` 各自维护独立健康态与账号表镜像；共享 Drive 失效绝不把健康 Colab 算力号标记为不可用，纯 Drive 账号绝不通过算力调度筛选。
5. **历史资产与模型库存储零破坏不变量**：凭证判死、换号迁移或归档**绝不**删除历史 `gpu_jobs`、`gpu_instances`、`gpu_ccu_ledger`、`gpu_instance_usage_segments` 与作品记录；当模型库存在模型索引时，**硬禁止**归档或清空其绑定的 Drive 存储账号凭据。
6. **显式绑定零静默跨身份不变量**：自动选号模式自动跳过非健康与已归档账号；用户或 API 显式指定了失效账号时，**绝不**静默切到其他账号扣费，而是快速失败并给出换号引导。
7. **配置错误与凭证吊销分治不变量**：`client_misconfigured`（客户端配置异常）与 `reauth_policy_expired`（`invalid_rapt` 会话策略到期）仅暂停使用并提示修复/重登，**不**引导用户盲目核销放弃仍在运行的远端实例；仅确认 `token_expired_or_revoked` 才进入 `credential_revoked` 隔离并开放人工核销，且原号恢复授权后自动重检远端清理。
8. **备号接管零死锁不变量**：旧号上因 `credential_revoked` 产生的隔离实例/租约**绝不**阻塞其他健康备号承接新算力任务或启动新的原生 ComfyUI 会话，同时仍阻止旧号被误归档/误删除，直至人工核销或原号重授权清理完成。

---

## 3. 数据模型与状态契约（零 Alembic 迁移）

### 3.1 凭证级健康字段（`gpu_credentials.data`）

在 `purpose in {"colab", "drive"}` 的凭证记录 JSON 中新增以下可选字段（历史数据缺失时按 `healthy` 兼容）：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `auth_state` | `"healthy" \| "reauth_required" \| "client_misconfigured"` | 凭证实时健康态。缺失默认 `"healthy"`。 |
| `auth_subreason` | `"token_expired_or_revoked" \| "reauth_policy_expired" \| "scope_insufficient" \| "oauth_client_misconfigured" \| None` | 细分原因枚举，用于决定 UI 文案、TG 告警级别以及是否允许实例核销。 |
| `auth_error_code` | `str \| None` | 脱敏 OAuth 错误码，如 `"invalid_grant"`、`"invalid_client"`、`"unauthorized_client"`、`"access_denied"`。 |
| `auth_error_subtype` | `str \| None` | 脱敏子错误码（白名单正则校验），如 `"invalid_rapt"`。 |
| `auth_error_message` | `str \| None` | 由后端按 `(auth_state, auth_subreason, auth_error_code)` 映射生成的标准中文提示，绝非上游原文。 |
| `auth_failed_at` | `float \| None` | 首次进入非健康态的 Unix 时间戳（秒）。 |
| `auth_checked_at` | `float \| None` | 最近一次刷新成功、探活成功或确认非健康的 Unix 时间戳（秒）。 |
| `auth_failure_count` | `int` | 连续确认非健康次数（成功刷新或重授权时归零）。 |

### 3.2 账号级分用途镜像与归档字段（`gpu_accounts.data`）

为彻底守住 Colab 与 Drive 解耦，同时兼容 [instances.py:383](../../api/app/gpu/instances.py#L383)、[allocation_retry.py:363](../../api/app/gpu/allocation_retry.py#L363)、[recovery.py:589](../../api/app/gpu/recovery.py#L589) 的事务内纯表扫描，`gpu_accounts.data` 按用途分列维护同步镜像：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `colab_auth_state` | `"healthy" \| "reauth_required" \| "client_misconfigured" \| "not_connected"` | **仅反映本账号 `colab` 凭证状态**（缺失时由读取层兼容推导）。 |
| `colab_connected` | `bool` | 当且仅当 `colab_auth_state == "healthy"` 时为 `True`。 |
| `drive_auth_state` | `"healthy" \| "reauth_required" \| "client_misconfigured" \| "not_connected"` | **仅反映本账号自有 `drive` 凭证状态**（不含委托目标账号）。 |
| `drive_connected` | `bool` | 当且仅当 `drive_auth_state == "healthy"` 时为 `True`。 |
| `auth_status` | `"connected" \| "needs_reauth" \| "not_connected"` | **仅供向后兼容旧版调度代码读取的算力镜像**：仅由 `colab_auth_state` 推导（`healthy -> "connected"`、`reauth_required/client_misconfigured -> "needs_reauth"`、`not_connected -> "not_connected"`），**绝不混入 Drive 状态**。 |
| `connected` | `bool` | **仅供向后兼容旧版调度代码读取的算力镜像**：严格等于 `colab_connected`（`colab` 未连接或失效即为 `False`）。 |
| `last_error_code` | `str \| None` | 最近一次授权错误码（含用途前缀，如 `"colab_invalid_grant"` / `"drive_invalid_grant"`），已有 `PUBLIC_FIELDS` 白名单字段。 |
| `last_checked_at` | `str \| None` | ISO-8601 UTC 时间戳，已有 `PUBLIC_FIELDS` 白名单字段。 |
| `archived` | `bool` | 默认 `False`。归档后强制 `enabled=False`、`allow_allocation=False`。 |
| `archived_at` | `str \| None` | 归档时间（ISO-8601 UTC）。 |
| `archived_reason` | `str \| None` | `"credential_revoked"` / `"replaced_by_new_account"` / `"manual"`。 |
| `replaced_by_account_id` | `str \| None` | 经一键换号迁移归档时记录接替的新账号 ID。 |

> **关键设计修正**：旧版 `gpu_accounts` 行在升级初期可能尚未写入 `colab_auth_state` / `colab_connected`。因此新代码在事务内判定时，**优先**读取 `colab_auth_state`（若存在），若缺失则联合查询 `gpu_credentials` 表兜底；同时在每次授权、导入、刷新、判死、解除授权时，在**同一事务**内补写分用途镜像字段。

### 3.3 `GoogleService.status()` 与 `AccountService._public()` 契约

1. **`GoogleService.status()` 单用途结构（`colab` / `drive`）**：
   ```json
   {
     "connected": false,
     "configured": true,
     "auth_state": "reauth_required",
     "auth_subreason": "token_expired_or_revoked",
     "reauth_required": true,
     "client_misconfigured": false,
     "error_code": "invalid_grant",
     "error_subtype": null,
     "message": "Google 授权已过期或被撤销（invalid_grant），请重新授权或更换账号",
     "failed_at": 1796353147.0,
     "checked_at": 1796353147.0,
     "expires_at": 0,
     "auth_channel": "colab_cli",
     "cli_available": true
   }
   ```
   - 当 `auth_state in {"reauth_required", "client_misconfigured"}` 时，**`connected` 必须为 `False`**，同时保留 `auth_channel`（以便 UI 在解除/归档确认弹窗保留 CLI 提示）。
   - `AccountService._status()` 汇总给 UI 展示的账号总状态优先级（仅用于展示，**不用于调度过滤**）：
     1. `archived is True` → `"archived"`
     2. `enabled is False` → `"disabled"`
     3. 自有 `colab` 或自有 `drive` 为 `client_misconfigured` → `"client_misconfigured"`
     4. 自有 `colab` 或自有/委托 `drive` 为 `reauth_required` 或存在 `message` → `"needs_reauth"`（若是委托 Drive 失效而自有 Colab 健康，额外在 `authorization.drive` 中标注 `delegated_reauth_required: true`，前端明确提示「共享 Drive 账号授权已失效，本账号 Colab 算力本身正常」）
     5. 任意凭证 `connected is True` → `"connected"`
     6. 否则 → `"not_connected"`

   `AccountService.PUBLIC_FIELDS` 新增：`colab_auth_state`、`drive_auth_state`、`archived`、`archived_at`、`archived_reason`、`replaced_by_account_id`。

### 3.4 CCU 快照契约（`SettingRow` `ccu:*`）

当 `colab` 凭证进入 `reauth_required` 或 `client_misconfigured` 时，在同一事务中更新其 `ccu:<hash>` 快照：

```json
{
  "sampled_at": 1796353087.27,
  "balance": 4066.982662,
  "rate_hourly": 0.0,
  "assignments": 0,
  "error": "reauth_required",
  "error_subreason": "token_expired_or_revoked",
  "error_code": "invalid_grant",
  "error_at": 1796353147.0,
  "consecutive_failures": 0,
  "attempted_at": 1796353147.0
}
```

- `error` 值为 `"reauth_required"` 或 `"client_misconfigured"`（彻底与瞬时 `"sample_failed"` 区分），完整保留 `balance` 与 `sampled_at`。

---

## 4. 底层自动判死、错误分层与单飞刷新自愈机制

### 4.1 Google OAuth Refresh 错误精准分层表

在 [google.py](../../api/app/gpu/google.py) 新增 `_parse_oauth_error(response) -> tuple[str | None, str | None]`：仅在 `Content-Type` 为 JSON 时解析顶层 `error` 与 `error_subtype`，并严格用正则 `^[a-z0-9_]{1,64}$` 校验，绝不落库或透传 `error_description` 原文。

| HTTP 状态码 | `error` / `error_subtype` | 归属 `auth_state` | `auth_subreason` | 动作与实例策略 |
| :--- | :--- | :--- | :--- | :--- |
| `400` / `401` | `invalid_client` / `unauthorized_client` / `deleted_client` | **`client_misconfigured`** | `oauth_client_misconfigured` | 暂停自动采样与调度；发「OAuth 客户端配置异常」告警；**不**触发运行中实例核销引导，提示修复 OAuth 配置后探活恢复。 |
| `400` / `401` | `invalid_grant` 且 `error_subtype == "invalid_rapt"` | **`reauth_required`** | `reauth_policy_expired` | 暂停自动采样与调度；发「Google 会话策略到期，需重新登录验证」告警；运行中实例暂停清理重试但不默认诱导放弃核销，优先引导重新授权以恢复清理。 |
| `400` / `401` | `invalid_grant`（无 `invalid_rapt`） | **`reauth_required`** | `token_expired_or_revoked` | 立刻判死；发高优 `account_auth_revoked` 告警；运行中实例清理转入 `quarantined(credential_revoked)`（不阻塞备号，支持原号重授权重检或人工核销）。 |
| `403` | `access_denied` / `invalid_scope` | **`reauth_required`** | `scope_insufficient` | 暂停采样与调度；提示权限不足需重新授权。 |
| `400` / `401` / `403` | 未知值或非 JSON 响应（如代理/WAF HTML 页） | **保持原态** | — | 保守按瞬时失败处理，绝不误杀有效凭据。 |
| `429` / `500`–`599` / `httpx.HTTPError` | 任意 | **保持原态** | — | 瞬时异常，进入 5s 单飞共享退避，不改写凭证健康态。 |

异常类层次（均继承现有 `GoogleOAuthError`，保持全量调用兼容）：
- `GoogleAuthStateError(GoogleOAuthError)`：基类，携带 `auth_state`、`auth_subreason`、`oauth_error`、`oauth_error_subtype`、`http_status`、`purpose`、`account_id`。
  - `GoogleCredentialRevokedError(GoogleAuthStateError)`：用于 `auth_state == "reauth_required"`（可据 `auth_subreason` 细分 `token_expired_or_revoked` / `reauth_policy_expired` / `scope_insufficient`）。
  - `GoogleOAuthClientMisconfiguredError(GoogleAuthStateError)`：用于 `auth_state == "client_misconfigured"`。
- `GoogleTransientRefreshError(GoogleOAuthError)`：用于 `429` / `5xx` / 超时 / 共享退避命中。

### 4.2 三种刷新模式、单飞锁等待实现与双向版本守卫

扩展 [google.py](../../api/app/gpu/google.py) `access_token()` 签名，彻底消除 `force_refresh` 与 `failed_token` 的语义冲突：

```python
RefreshMode = Literal["normal", "recover_401", "manual_probe"]

def access_token(
    self,
    purpose: str,
    *,
    refresh_mode: RefreshMode = "normal",
    failed_token: str | None = None,
) -> str:
```

#### (1) 三种模式的精确语义

| 模式 | 调用场景 | `failed_token` | 遇 DB 非 `healthy` 时 | DB token 已更新且未临期时 | 遇 5s 瞬时退避窗时 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`normal`** | 常规请求取 token | 忽略 | **立即短路**抛 `GoogleAuthStateError`（零网络请求） | 直接返回（未临期不刷新） | 若需到期刷新则共享瞬时错误 |
| **`recover_401`** | 上游返回 `HTTP 401` 后自愈 | **必填**（触发 401 的旧 token） | **立即短路**抛 `GoogleAuthStateError`（防并发 401 反复打 Google） | 若 `db_token != failed_token` 且 `expires_at > now + 60`，直接返回新 token（并发复用） | 直接共享瞬时错误，不再重复请求 Google |
| **`manual_probe`** | 用户手动点击「检测连接」 | 忽略 | **允许穿透**，强制向 Google 发起 1 次真实刷新复检 | **不跳过**，强制向 Google 发起 1 次真实刷新（验证 `refresh_token` 活性） | 绕过 5s 瞬时退避，受路由层 `10s` 冷却保护 |

#### (2) 跨进程单飞锁实现（解决 `upload_lock` 非阻塞问题）

鉴于 [db.py:321](../../api/app/db.py#L321) 的 `upload_lock()` 为非阻塞锁（`pg_try_advisory_lock` / `fcntl.LOCK_NB`），复刻 [ccu.py:650-662](../../api/app/gpu/ccu.py#L650-L662) 的成熟模式新增 `_acquire_refresh_lock(store, identity, timeout=10.0)`：

1. 先获取同进程按 `identity = f"google-oauth-refresh:{owner_id}:{account_id}:{purpose}"` 粒度的 `threading.Lock`（拦截同进程并发线程争用文件描述符/连接）；
2. 进入带 `deadline = time.monotonic() + timeout` 的循环，尝试 `with store.upload_lock(identity) as acquired:`：
   - 获取成功则进入临界区；
   - 未获取且未超时则 `time.sleep(0.05)` 退避重试；
   - 超过 `timeout`（10s）仍未获得锁则抛出 `GoogleTransientRefreshError("Google OAuth 刷新等待锁超时，请稍后重试")`（绝不误判凭证失效）。

#### (3) 瞬时失败的并发共享退避（429 / 5xx / 超时）

在进程内维护 `_TRANSIENT_REFRESH_BACKOFF: dict[tuple[str, str | None, str], tuple[float, str]]`（TTL `5.0s`），同时将 `last_transient_refresh_failed_at`（float）轻量记录于内存中（跨进程场景若需同步，可在不触发写放大前提下优先依赖 10s 单飞锁顺序化 + 5s 内存窗口；或仅在 `429` 时将 `retry_after` 写入轻量 `SettingRow` / 内存表）：
- 首个拿到单飞锁的刷新请求若遇到 `429` / `5xx` / 超时，写入 `(now + 5.0, error_code)` 后释放锁；
- 排队等待的并发 `recover_401` 请求紧接着拿锁后，发现处于 5s 退避窗内且 `refresh_mode != "manual_probe"`，直接抛出 `GoogleTransientRefreshError`，避免并发雪崩放大上游 `429`/超时。

#### (4) 双向版本守卫与单事务原子提交

拿到单飞锁并完成 Double-Check 后，记录 `cred_id = credential["id"]` 与 `observed_version = credential["version"]`，随后**在锁外或锁内仅持短网络超时（10s）**调用 `POST https://oauth2.googleapis.com/token`（注：刷新调用在单飞锁内执行以保证严格单飞，但**不持有**数据库写事务锁 `db_lock`，避免网络 IO 阻塞 SQLite 读写）。

收到 Google 响应后，调用 `Repository.commit_credential_refresh_result(...)`，在**单个 `with self.store.db_lock(), self.store.Session.begin() as session:` 事务**（SQLite 执行 `BEGIN IMMEDIATE`，PostgreSQL 执行 `SELECT ... FOR UPDATE`）内完成：

1. **条件加载与双向版本校验（成功 & 失败分支统一执行）**：
   - 查询 `row = session.get(GpuCredentialRow, cred_id)`（加行锁）；
   - 若 `row is None` 或 `(row.data or {}).get("revoked") is True` 或 `row.version != observed_version`：
     - **无论本次刷新是 200 成功还是 400 失败，一律放弃写回！**
     - 若新行存在且未撤销且 `auth_state == "healthy"`，解密返回新 `access_token`（让旧请求平滑复用新导入/并发刷新的凭据）；否则按最新行状态抛出 `GoogleAuthStateError`。
2. **刷新成功（200）原子写回**：
   - 更新 `row.data`：`encrypted_access_token`、（若有返回）`encrypted_refresh_token`、`expires_at`、`auth_state="healthy"`、`auth_subreason=None`、`auth_error_code=None`、`auth_error_subtype=None`、`auth_error_message=None`、`auth_failed_at=None`、`auth_checked_at=now`、`auth_failure_count=0`，`row.version += 1`。
   - 同步更新 `GpuAccountRow.data` 中对应用途镜像（如 `colab_auth_state="healthy"`, `colab_connected=True`, `auth_status="connected"`, `connected=True`, `last_checked_at=now_iso`，并清除对应用途的 `last_error_code`）。
   - 若此前该账号 `purpose == "colab"` 处于 `reauth_required`（且本次成功恢复），在同一事务内：
     - 清除 `ccu:<hash>` 快照的 `error` / `error_subreason` / `error_code` / `error_at`；
     - 将该账号下 `state == "quarantined"` 且 `quarantine_reason == "credential_revoked"` 的实例与租约重入 `cleanup_pending`（`delete_attempts=0`，交由 watchdog 重新探测远端，见 §6.3）。
3. **确认非健康态（`client_misconfigured` / `reauth_required`）原子写回**：
   - 更新 `row.data`：`auth_state`、`auth_subreason`、`auth_error_code`、`auth_error_subtype`、`auth_error_message`、`auth_failed_at = prev or now`、`auth_checked_at = now`、`auth_failure_count += 1`、`expires_at = 0`，`row.version += 1`。
   - 同步更新 `GpuAccountRow.data` 中对应用途镜像（如 `colab_auth_state=auth_state`, `colab_connected=False`, `auth_status="needs_reauth"`, `connected=False`, `last_error_code=f"{purpose}_{oauth_error}"`, `last_checked_at=now_iso`）。
   - 若 `purpose == "colab"`：同步更新 `SettingRow` 中 `ccu:<hash>` 快照，写入 `error=auth_state`、`error_subreason`、`error_code=oauth_error`、`error_at=now`、`attempted_at=now`、`consecutive_failures=0`，**保留既有 `balance` 与 `sampled_at`**。
   - 在同一事务内调用 `telegram_notify.enqueue_in_tx(session, ...)` 入队分级告警（见 §5.3）。
4. **事务提交后**：立即失效当前进程 `_TOKEN_CACHE`（刷新成功则写入新缓存，上限 `60s`）。

### 4.3 `GoogleColabProvider` 与 `DriveStorage` 的 `401` 单次刷新闭环

1. **Colab 侧（[colab.py](../../api/app/gpu/colab.py)）**：
   - 在 `_tunnel_request()` 和 `_request()` 统一抽取 `_execute_with_auth_retry()`：
     - 首次通过 `token = self._access_token(phase)`（`refresh_mode="normal"`）发请求；
     - 若收到 `HTTP 401`（Google 鉴权早于业务执行，对 `mutating=True` 同样无远端副作用）：
       - 调用 `new_token = self.google.access_token("colab", refresh_mode="recover_401", failed_token=token)`；
       - 若抛出 `GoogleOAuthClientMisconfiguredError` → 包装为 `ColabError(..., error_code="colab_client_misconfigured", category="auth", http_status=401, remote_state_unknown=False)`；
       - 若抛出 `GoogleCredentialRevokedError` → 包装为 `ColabError(..., error_code="colab_auth_revoked" if subreason == "token_expired_or_revoked" else "colab_reauth_required", category="auth", http_status=401, remote_state_unknown=False)`；
       - 若刷新成功 → 携带 `new_token` 重发原请求 **1 次**；第 2 次仍 `401` 则不再刷新，按 `colab_auth_failed` 报错。
     - `HTTP 403` 不自动判死，保持现有 `colab_auth_failed`。
2. **Drive 侧（[drive.py](../../api/app/gpu/drive.py)）**：
   - `_request()`（可重放内存载荷请求）与 `_media_download()` 收到 `HTTP 401` 时，调用 `self.google.access_token("drive", refresh_mode="recover_401", failed_token=token)` 并重发 1 次；命中非健康态时同样失效 `drive_usage` / `native_outputs` 缓存。

### 4.4 手动「检测连接」端点

- `POST /api/gpu/accounts/{account_id}/auth/check`（需 `Idempotency-Key` 或 `10s` 同账号冷却防抖）
- 请求体：`{"purpose": "all" | "colab" | "drive"}`（默认 `"all"`，仅探测已存在未撤销凭证的用途）
- 执行逻辑：
  - 对目标用途显式传入 **`refresh_mode="manual_probe"`** 调用 `access_token()`，确保无论本地 `expires_at` 是否未到期、无论 DB 当前是否为 `reauth_required`/`client_misconfigured`，均执行 1 次真实刷新探测；
  - 若 `colab` 刷新成功，附带执行 1 次只读 `provider.subscription()` 刷新最新 CU 余额；若 `drive` 刷新成功，执行 1 次轻量 `GET /drive/v3/about?fields=user` 探测；
  - 返回最新账号投影与探活摘要（`colab_ok`、`drive_ok`、`balance`、`auth_state`、`auth_subreason`、`error_code`）。

---

## 5. 停止空转、当轮 CCU 保护、日志与告警分级

### 5.1 解决“首次发现吊销当轮覆写 `sample_failed`”与“手动刷新丢历史余额”

1. **结构化采样返回（修正 [ccu.py:206-223](../../api/app/gpu/ccu.py#L206-L223) 与 [ccu.py:695-725](../../api/app/gpu/ccu.py#L695-L725)）**：
   - `sample_account_balance()` 返回带显式状态标记的字典，而不再将所有异常都压成 `None`：
     - 成功：`{"status": "ok", "balance": ..., "rate": ..., "assignments": ..., "at": ...}`
     - 认证状态变更/失效（捕获 `GoogleAuthStateError` 或 `ColabError` 且 `error_code in {"colab_auth_revoked", "colab_reauth_required", "colab_client_misconfigured"}`）：
       `{"status": "auth_invalid", "auth_state": ..., "error_code": ..., "at": ...}`
     - 瞬时失败（超时 / 503 / 429 / 未知异常）：`{"status": "transient_error", "error_code": ..., "at": ...}`
   - `sample_and_record()` 兼容处理（同时兼容单测注入的旧版 `sampler` 返回 `dict | None`）：
     - 若返回 `status == "auth_invalid"`：**立即退出，绝不写回 `error="sample_failed"`、绝不递增 `consecutive_failures`、绝不调用 `notify_cu_sample_failed_in_tx()`**——完整保留单事务内刚刚落库的 `reauth_required` / `client_misconfigured` 快照与历史余额。
     - 仅当返回 `status == "transient_error"` 或旧式 `None` 时，才按既有逻辑累计 `consecutive_failures` 并在 `>= 3` 时触发 `notify_cu_sample_failed_in_tx()`。
2. **后续轮次停止空转**：
   - `monitored_accounts()` 排除 `archived=True` 的账号（除非仍有未核销活动/隔离租约）。
   - `tick_ccu()` 与 `balance_snapshots()` 采样循环只对 `colab_auth_state == "healthy"` 的账号调用 `sample_and_record()`，彻底停止对已判死账号的 5 分钟空转。
3. **手动刷新响应保留历史快照（修正 [ccu.py:811-820](../../api/app/gpu/ccu.py#L811-L820)）**：
   - `snapshots()` 为每个账号附带 `colab_auth_state`、`colab_auth_subreason`、`balance_stale`（当 `colab_auth_state != "healthy"` 且 `balance is not None` 时为 `True`）。
   - `balance_snapshots()` 的返回过滤条件修订为：
     ```python
     return {
         key: value
         for key, value in current.items()
         if value.get("colab_connected")
         or value.get("colab_auth_state") in {"reauth_required", "client_misconfigured"}
     }
     ```
     既排除从未授权过 Colab 的纯 Drive 账号与已归档账号，又**确保失效账号的历史余额快照稳定保留在接口响应中**。
4. **`cu_guard.py` 余额汇总口径**：
   - 汇总字段区分 `usable_balance`（仅健康且启用、未归档账号的可用余额）与 `stale_balance`（未归档失效账号的最后已知余额），前端总余额卡片默认展示 `usable_balance`，避免 4066 CU 失效余额造成可用假象。

### 5.2 日志脱敏与诊断增强

- [ccu.py:222](../../api/app/gpu/ccu.py#L222) 日志改为记录安全结构化诊断字段：
  ```python
  log.warning(
      "ccu sample failed for account %s: exc=%s code=%s category=%s http_status=%s",
      account_id[:8], type(exc).__name__,
      getattr(exc, "error_code", None), getattr(exc, "category", None), getattr(exc, "http_status", None),
  )
  ```
- `google.py` 在单事务判死时记录：
  ```python
  log.warning(
      "google oauth credential state=%s subreason=%s account=%s purpose=%s http_status=%s oauth_error=%s subtype=%s",
      auth_state, auth_subreason, (self.account_id or "default")[:8], purpose,
      response.status_code, oauth_error, oauth_error_subtype,
  )
  ```

### 5.3 Telegram 告警分级与冷却（[telegram_notify.py](../../api/app/telegram_notify.py)）

| 告警场景 | 触发条件 | Dedupe Key | 冷却时长 | 通知内容与引导 |
| :--- | :--- | :--- | :--- | :--- |
| **`account_auth_revoked`**（`account_fatal` 开关） | `token_expired_or_revoked` 确认落库 | `auth_revoked:{account_id}:{purpose}` | `86400s`（重授权/归档后重置） | 账号别名、用途、错误码（`invalid_grant`）、**当前剩余可用 Colab 账号数**（`>0` 说明已自动摘流由备号承接；`=0` 升级高亮无可用算力号）、跳转设置页。 |
| **`account_reauth_policy`**（`account_fatal` 开关） | `reauth_policy_expired`（`invalid_rapt`）或 `scope_insufficient` | `auth_policy:{account_id}:{purpose}` | `86400s` | 提示「Google 会话策略到期 / 权限不足，请重新登录验证恢复原号」，**不**建议放弃原号。 |
| **`oauth_client_misconfigured`**（`account_fatal` 开关） | `client_misconfigured`（`invalid_client` 等） | `oauth_client_cfg:{owner_id}:{purpose}`（按 owner 聚合防多号刷屏） | `3600s` | 提示「OAuth 客户端配置异常（如 `invalid_client`），可能影响共用此配置的多个账号，请检查 OAuth 设置后点击检测连接」。 |
| **`cu_sample_failed`**（`cu_fuse` 开关） | 仅针对 `healthy` 账号连续 `>= 3` 次瞬时采样失败 | `cu_sample_failed:{account_id}` | `3600s` | 仅反映网络/上游 5xx 波动，不再与凭证失效混淆。 |
| **`instance_auth_lost`**（`cleanup_failed` 开关） | 清理运行中实例遇 `token_expired_or_revoked` | `instance_auth_lost:{instance_id}` | `86400s` | 提示因账号凭证已失效无法确认远端停止，已中止清理死循环并放行备号接管，可重授权原号自动清理或在实例中心人工核销。 |

---

## 6. 按用途解耦的多账号摘流与运行中租约收口

### 6.1 按用途拆分的统一可用性判定（单一事实来源）

新建轻量公共模块 `api/app/gpu/account_health.py`，暴露两个独立判定函数，严格杜绝 Colab 与 Drive 互相污染：

```python
def is_colab_account_schedulable(
    account_row: Mapping[str, Any],
    *,
    require_allow_allocation: bool = True,
    colab_credential: Mapping[str, Any] | None = None,
    project_id: str | None = None,
) -> tuple[bool, str | None]:
    """仅校验 Colab 算力维度，返回 (usable, reject_code)。"""

def is_drive_account_usable(
    storage_account_row: Mapping[str, Any],
    *,
    drive_credential: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """仅校验解析后的 Drive 存储账号维度，返回 (usable, reject_code)。"""
```

**操作级依赖校验矩阵**：

| 业务入口 | 校验 Colab 算力账号？ | 校验解析后的 Drive 存储账号？ | 失败错误码 |
| :--- | :---: | :---: | :--- |
| CU 采样、纯算力 `runtimes`/`specs` 探活 | 是 | **否** | `ACCOUNT_COLAB_REAUTH_REQUIRED` / `OAUTH_CLIENT_MISCONFIGURED` |
| 创作生图 / 批量任务 / 图片反推（无需 Drive 读写时） | 是 | 仅在本次任务需要读写 Drive 模型/输出时 | 分别返回 Colab 或 Drive 独立错误码 |
| 原生 ComfyUI 启动（需同步插件/模型/输出盘） | 是 | 是（校验 `resolve_drive_account_id(colab_acct)`） | Colab 失效返 `ACCOUNT_COLAB_*`；共享 Drive 失效返 `DRIVE_ACCOUNT_REAUTH_REQUIRED`（**绝不摘流健康 Colab 号**） |
| 模型库浏览 / 原生作品库 / Drive 空间查询 | **否** | 是 | `DRIVE_ACCOUNT_REAUTH_REQUIRED` |
| 模型云端下载（`colab_cpu` 模式） | 是（下载算力号） | 是（模型库存储号） | 各自独立报错 |

全链路 7 处调用点改造：
1. [account_admission.py](../../api/app/gpu/account_admission.py)（原 v1 `admission.py`）`_validate_allocation()`：自动选号仅筛选 `is_colab_account_schedulable() == True` 的账号；全池均为非健康时返回 `ALL_ACCOUNTS_REAUTH_REQUIRED`（409）；显式指定失效号返 `ACCOUNT_COLAB_REAUTH_REQUIRED` / `ACCOUNT_ARCHIVED`（409）。
2. [instances.py:379](../../api/app/gpu/instances.py#L379) `_account_legal()`：优先读 `colab_auth_state`（缺省回退联合查凭证），不再被 Drive 失效或纯 Drive 号误导；自动排序偏好拥有健康余额快照的账号。
3. [allocation_retry.py:359](../../api/app/gpu/allocation_retry.py#L359) `_account_row_usable()` & `_colab_connected_account_ids_in_tx()`：明确排除 `auth_state != "healthy"` 与 `archived=True`；`ACCOUNT_FATAL_CODES` 补充 `"colab_auth_revoked"`、`"colab_reauth_required"`、`"colab_client_misconfigured"`、`"ACCOUNT_COLAB_REAUTH_REQUIRED"`、`"ACCOUNT_ARCHIVED"`。
4. [recovery.py:581](../../api/app/gpu/recovery.py#L581) `_account_available_in_tx()`：统一调用 `is_colab_account_schedulable()`；L3 自动恢复遇原号失效且允许自动选号时无缝切备号。
5. [native_api.py](../../api/app/native_api.py)（原 v1 另含 `creation_api.py`，v2 已移除）：显式绑定的 `account_id` 失效时快速失败并给出换号引导；`account_id is None` 时按健康可用池自动选号。
6. [model_transfer_colab.py](../../api/app/gpu/model_transfer_colab.py)：过滤 `colab_auth_state != "healthy"` 与 `archived=True`。
7. [native_config.py:500](../../api/app/gpu/native_config.py#L500)：`eligible_accounts` 仅统计健康、未归档、允许分配的 Colab 账号。

### 6.2 关键边界：运行中实例/租约遇凭证失效的隔离、备号放行、任务收尾与恢复重检

针对审计指出的 [scheduler.py:318](../../api/app/gpu/scheduler.py#L318) 与 [native.py:590-605](../../api/app/gpu/native.py#L590-L605) 阻塞问题，做如下完整闭环设计：

#### (1) 按原因分治隔离策略
- 若清理阶段捕获 **`GoogleOAuthClientMisconfiguredError`** 或 **`reauth_policy_expired`**（`invalid_rapt`）：
  - **不**将其标记为 `credential_revoked` 放弃，也不引导人工核销；
  - 将 `cleanup_next_epoch` 拉长至低频退避（如 `30m`，避免空转刷日志），发出对应配置/重验证告警，提醒用户修复 OAuth 配置或重登后自动恢复清理。
- 若清理阶段捕获 **`token_expired_or_revoked`**：
  - 立即中止 `cleanup_pending` 无限重试；
  - 将实例与租约转为 `state="quarantined"`，并写入明确区分字段：`quarantine_reason="credential_revoked"`、`remote_delete_unconfirmed=True`、`auth_lost_at=now`；
  - 关闭对应 CU 使用段（`close_instance_session(..., reason="credential_revoked")`），停止估算时长无限增长；
  - 发出 1 条 `instance_auth_lost` 告警。

#### (2) 活动任务终态收尾
- 若凭证失效发生在任务处于 `preparing` / `loading` / `running` 阶段，worker 侧后续控制面交互（心跳、状态轮询、保活）捕获到 `colab_auth_revoked` 时：
  - 将该活动任务原子流转为终态 `failed`（`error_code="colab_auth_revoked"`，提示“所属 Colab 账号授权已失效，任务已中止”），清掉 `instance.current_job_id`；
  - 若该任务开启了自动选号重试且存在健康备号，可按既有失败重试/用户重提流程在备号重新执行，不永久卡死在 `running`。

#### (3) 放行备号接管（解除全局容量与原生域阻塞）
- **调度器全局容量检查（[scheduler.py:318-323](../../api/app/gpu/scheduler.py#L318-L323)）**：
  - 新增 helper：
    ```python
    @staticmethod
    def _is_auth_lost_quarantined(row: Mapping[str, Any]) -> bool:
        return row.get("state") == "quarantined" and row.get("quarantine_reason") == "credential_revoked"
    ```
  - `_has_capacity_blocker(job)` 检查租约时，**跳过 `_is_auth_lost_quarantined(lease)` 且属于不同账号的隔离租约**（普通数据保护隔离 `unsynced_data` 保持全局阻塞不变）；
  - `_lease_blocks()` 在判定“同实例防重入”及“旧账号自身是否仍有未处理资源”时保持有效，确保旧号在未核销/未清理前不能被误归档或误删除。
- **原生 ComfyUI 启动准入（[native.py:598-605](../../api/app/gpu/native.py#L598-L605)）**：
  - 遍历 `POOL_NATIVE` 隔离实例时：
    - 若为普通数据保护隔离（`quarantine_reason != "credential_revoked"`）→ 维持 `409 NATIVE_ACTIVE` 阻塞；
    - 若为 `credential_revoked` 隔离 → **当本次目标启动账号与隔离实例所属 `account_id` 不同且健康时，允许放行启动新原生会话**（并在启动响应中返回 `warnings: ["旧账号仍有 1 台凭证失效隔离记录待核销"]`）；同一失效账号则已被 §6.1 拦截。

#### (4) 原号恢复重检 & 人工核销双出口
- **出口 A（原号重新授权恢复 — 自动重检清理）**：如 §4.2(4) 所述，一旦原账号 `colab` 凭证经重新授权/导入/探活重回 `healthy`，同一事务内将该账号下所有 `quarantine_reason == "credential_revoked"` 的实例与租约重置为 `cleanup_pending`（`delete_attempts=0`, `cleanup_next_epoch=now`），交由 `scheduler_watchdog.py` 立刻向 Google 执行 `inspect()` + `delete()`，确认远端销毁后正式落入 `deleted`。
- **出口 B（人工本地核销 — 放弃旧号止损）**：提供 `POST /api/gpu/instances/{instance_id}/acknowledge-auth-lost`（幂等，仅允许 `state == "quarantined"` 且 `quarantine_reason == "credential_revoked"` 调用）。核销后实例与租约落入 `deleted`，但**如实写入 `remote_delete_source="local_writeoff_auth_lost"` 与 `runtime_deleted=False`**（绝不伪造远端删除确认），同时解锁旧账号的归档与删除。

---

## 7. 换号、停用归档与默认绑定迁移体验

### 7.1 全量绑定盘点端点：`GET /api/gpu/accounts/{account_id}/bindings`

精准扫描全部 **5 类** 持久化引用（修正 v1 遗漏模型库存储绑定及键名不准确的问题）：

| `kind` | 存储位置与真实记录键 | 所属维度 | 是否支持切回自动池 (`null`) | 归档/删除阻断规则 |
| :--- | :--- | :---: | :---: | :--- |
| `creation_api` | `settings` 表 `creation-api:{owner_id}` (`policy.account_id` / `account_id`) | Colab 算力 | 是 | 需迁移或显式 `clear_bindings=true` |
| `native_api` | `settings` 表 `native-api:{owner_id}` (`policy.account_id` / `account_id`) | Colab 算力 | 是 | 需迁移或显式 `clear_bindings=true` |
| `model_transfer` | `gpu_files` 表 `transfer_settings_id(owner)`（即 `sha256("model-transfer-settings:{owner}")`） | Colab 算力 | 是 | 需迁移或显式 `clear_bindings=true` |
| `drive_dependents` | `gpu_accounts` 表其他活跃账号的 `drive_account_id` | Drive 存储 | 否（需改绑或切独立盘） | 有活跃依赖账号时硬拦截 `409 ACCOUNT_DRIVE_IN_USE` |
| **`model_library_storage`** | `gpu_files` 表 `sha256("model-storage:{owner}")`（`kind="model_library_storage"`，以及当其为 `None` 时 `ModelLibraryService.storage_account()` 兜底指向的 `default_account_id(owner)`） | Drive 存储 | 仅 `model_count == 0` 时 | **`model_count > 0` 时硬拦截 `409 MODEL_LIBRARY_STORAGE_IN_USE`，禁止归档、删除或清除其 Drive 凭据**（对齐 [model_library.py:105-106](../../api/app/gpu/model_library.py#L105-L106)） |

响应示例：
```json
{
  "account_id": "79d32579-8523-4a7b-8412-207ef363973c",
  "active_instances": 0,
  "quarantined_auth_lost_instances": 0,
  "bindings": [
    {
      "kind": "creation_api",
      "label": "创作 API 默认算力账号",
      "storage": "settings",
      "record_id": "creation-api:owner",
      "purpose": "colab",
      "supports_auto_pool": true,
      "blocking": false
    },
    {
      "kind": "model_transfer",
      "label": "模型库云端下载专用账号",
      "storage": "gpu_files",
      "record_id": "<sha256(model-transfer-settings:owner)>",
      "purpose": "colab",
      "supports_auto_pool": true,
      "blocking": false
    },
    {
      "kind": "model_library_storage",
      "label": "模型库 Google Drive 存储账号",
      "storage": "gpu_files",
      "record_id": "<sha256(model-storage:owner)>",
      "purpose": "drive",
      "model_count": 109,
      "supports_auto_pool": false,
      "blocking": true,
      "block_reason": "已有 109 项模型索引，须先迁移文件与索引，不能直接归档或清除 Drive 凭据"
    }
  ],
  "drive_dependents": []
}
```

### 7.2 归档与取消归档：`POST /api/gpu/accounts/{account_id}/archive` & `/unarchive`

- **归档前置校验（按顺序强拦截）**：
  1. 存在活动实例/租约（含未核销的 `quarantined` 实例）→ `409 ACCOUNT_HAS_ACTIVE_RESOURCES`（若全为 `credential_revoked` 隔离实例，前端提示先在实例中心核销或重授权清理）。
  2. 命中 `model_library_storage` 且 `model_count > 0` → **`409 MODEL_LIBRARY_STORAGE_IN_USE`**（绝对禁止清除原 Drive 凭据，防止 109 项模型索引失联）。
  3. 存在活跃 `drive_dependents` → `409 ACCOUNT_DRIVE_IN_USE`。
  4. 存在未迁移的算力默认绑定（`creation_api` / `native_api` / `model_transfer`）且请求未携带 `clear_bindings: true` → `409 ACCOUNT_HAS_BINDINGS`（携带绑定列表引导走 `/replace`）。
- **归档执行动作**（幂等，单事务 + `admission_lock`）：
  - 默认 `revoke_remote=False`（外购/CLI 凭证不向 Google 发吊销请求），清除本地加密令牌（`revoked=True`, `disconnect_status="archived_local_only"`）；
  - 更新 `gpu_accounts.data`：`archived=True`, `archived_at=now_iso`, `archived_reason=...`, `enabled=False`, `allow_allocation=False`, `colab_auth_state="not_connected"`, `colab_connected=False`, `drive_auth_state="not_connected"`, `drive_connected=False`, `auth_status="not_connected"`, `connected=False`；
  - 若 `clear_bindings=true` 且无模型索引阻断，清理对应算力默认绑定；
  - **完整保留**账号行、历史 `gpu_jobs`、`gpu_instances`、`gpu_ccu_ledger`、`gpu_instance_usage_segments`；清理 `cu-anomalies` 残留项，彻底停止采样与通知。
- **取消归档**：将 `archived=False`（保持 `enabled=False`, `not_connected`），需重新授权并手动启用。

### 7.3 一键换号迁移：`POST /api/gpu/accounts/{source_account_id}/replace`

- **请求体**（需 `Idempotency-Key`）：
  ```json
  {
    "target_account_id": "new-account-uuid-or-null",
    "migrate_kinds": ["creation_api", "native_api", "model_transfer", "drive_dependents"],
    "copy_account_settings": {
      "drive_account_id": true,
      "allow_allocation": true,
      "projects": true,
      "workflows": true
    },
    "archive_source": true,
    "revoke_remote": false
  }
  ```
- **合法性校验**：
  - `target_account_id` 非 `null` 时：目标必须存在、未归档、已启用；迁移算力类绑定时校验 `colab_auth_state == "healthy"`；迁移 `drive_dependents` 时校验目标拥有健康独立 Drive 凭据（非链式委托）。
  - 若 `migrate_kinds` 包含 `model_library_storage` 且 `model_count > 0` → 拒绝直接改写，返回 `409 MODEL_LIBRARY_STORAGE_IN_USE`（提示需先迁移文件与索引）；仅 `model_count == 0` 时允许迁移 `model_library_storage`。
  - `target_account_id` 为 `null` 时，仅允许将 `supports_auto_pool == true` 的算力绑定切回自动池（`account_id=None`）。
  - `archive_source=true` 时，叠加 7.2 的全部归档前置校验（含活动资源与模型库保护）。
- **原子执行（`admission_lock` + 单 DB 事务）**：
  1. 迁移 `creation-api:{owner_id}` 与 `native-api:{owner_id}` 的 `account_id`（**完整保留既有 `auto_start` 与 `gpu` 策略**，避免旧 `delete()` 清空配置）；
  2. 迁移 `gpu_files` 中 `transfer_settings_id(owner)` 的 `account_id`；
  3. 批量迁移 `drive_dependents` 的 `drive_account_id`；
  4. 若勾选 `copy_account_settings.drive_account_id` 且新算力号无独立 Drive、旧算力号复用了共享 `drive账号`，自动继承同一 `drive_account_id`；
  5. 若 `archive_source=true`，将旧号归档并写入 `replaced_by_account_id`、`archived_reason="replaced_by_new_account"`；
  6. 失效 `native_outputs` 与 `drive_usage` 缓存，返回迁移明细。

### 7.4 前端 UI 改造方案

| 页面 / 组件 | 改造内容 |
| :--- | :--- |
| [AccountDirectory.tsx](../../web/src/components/AccountDirectory.tsx) | 1. 修复 `authStatus()`：优先判断 `client_misconfigured` → `'client_misconfigured'`、`reauth_required` → `'needs_reauth'`，绝不再把失效凭据显示为「已连接」。<br>2. 非健康态卡片顶部按原因分层提示：<br>   - `token_expired_or_revoked`：红条「Colab 授权已过期或被撤销（invalid_grant）· 已暂停采样与调度」，主按钮 **「重新 CLI 授权 / 导入」**、**「一键换号迁移」**、**「归档旧号」** + 辅助 **「检测连接」**；<br>   - `reauth_policy_expired`：橙条「Google 会话策略到期，需重新登录验证」，主按钮 **「重新授权」** + **「检测连接」**；<br>   - `client_misconfigured`：橙条「OAuth 客户端配置异常（invalid_client），请检查 OAuth 设置」，主按钮 **「检查 OAuth 配置」** + **「检测连接」**。<br>3. 列表底部新增默认折叠的 **「已归档账号（N）」** 区块。<br>4. 新增 **「一键换号迁移」弹窗**：自动加载 `/bindings`，清晰标注可自动迁移项与阻断项（如模型库 109 项索引保护），支持选择已有健康号 / 现场新建并导入 CLI 凭据 / 切回自动池。 |
| [GpuStatusPopover.tsx](../../web/src/components/GpuStatusPopover.tsx) & 顶栏 | 存在非健康未归档账号时顶栏显示告警徽点，弹层顶部提示具体受影响用途与快捷跳转。 |
| [ComputePage.tsx](../../web/src/pages/ComputePage.tsx) | 顶部“当前剩余 CU”默认展示健康账号 `usable_balance`，下方次要行显示失效账号历史余额 `stale_balance`；单账号明细清晰区分「授权已失效 · 暂停更新（保留最后余额与时间）」、「OAuth 配置异常 · 暂停更新」与「最近查询失败（瞬时）」。 |
| [NativeApiSettings.tsx](../../web/src/components/NativeApiSettings.tsx) / 创作 API / 模型下载设置 | 当前绑定的默认 `account_id` 失效或已归档时，下拉框旁标红警示并提供一键切换或改为「跟随自动账号池」。 |
| [InstanceCenter.tsx](../../web/src/components/InstanceCenter.tsx) | 仅当 `state == "quarantined"` 且 `quarantine_reason == "credential_revoked"` 时，显示「账号凭证已失效 · 无法确认远端释放」专属卡片，同时提供两个明确出口：**「前往重授权以恢复自动清理」** 与 **「确认放弃并本地核销」**。 |

---

## 8. 安全、多进程一致性与升级/回滚策略

### 8.1 多容器进程间的缓存与状态一致性

生产 `docker-compose.yml` 同时运行 `api`、`worker`、`watchdog`、`model-worker` 四个进程，各自持有独立的 `_TOKEN_CACHE`（[google.py:65](../../api/app/gpu/google.py#L65)）：
1. 进程内 `_TOKEN_CACHE` 单条 TTL 上限从 `300s` 缩短为 **`60s`**，且存储 `(access_token, cache_until, cred_version)`。
2. 任一进程遇到 `HTTP 401` 时无条件穿透内存缓存，通过 `refresh_mode="recover_401"` + 跨进程单飞锁 + DB 重读与最新状态（已重授权或已判死）立即对齐。
3. 所有调度选号与 `tick_ccu` 健康判定均直接读 DB，不依赖进程内 `_TOKEN_CACHE`。

### 8.2 并发 401 风暴与竞态防护

- 多个并发请求同时命中 `401` 时，全部通过 `_acquire_refresh_lock(..., timeout=10.0)` 串行化：
  - 首个请求刷新成功 → 后续排队请求拿锁后发现 DB 中 `access_token != failed_token` 且未临期，直接复用新 token（全程仅发 1 次 Google Refresh）；
  - 首个请求确认 `invalid_grant` / `client_misconfigured` → 原子写库并入队 1 条告警，后续排队请求拿锁后发现 DB 已非 `healthy`，因 `refresh_mode == "recover_401"` 立即短路抛错，**零重复 Google 请求、零重复告警**；
  - 首个请求遇到 `429` / 超时 / `5xx` → 写入 5s 共享退避窗口，后续排队请求直接共享瞬时失败，不放大上游抖动；
  - 刷新在途期间用户完成了重新授权（`version` 递增）→ 无论旧刷新返回 200 还是 400，双向版本守卫都会放弃写回并直接采用新凭据。

### 8.3 安全与离线测试约束

- `oauth_error` 与 `oauth_error_subtype` 严格经 `^[a-z0-9_]{1,64}$` 校验后落库和打日志，绝不记录 Google 原始响应正文、`error_description` 或任何密钥材料。
- 在 `STUDIO_OFFLINE_TEST=1` / `PYTEST_CURRENT_TEST` 下绝不访问真实 Google 端点，全部并发、锁、事务与故障路径均通过 mock `httpx.Client` / SQLite 测试库离线覆盖。

### 8.4 零 DDL 下的滚动升级与回滚兼容策略

虽然本方案零 Alembic DDL 变更，但旧版进程（`2f9486a`）仍按 `encrypted_refresh_token + scope` 推导 `connected`，且不识别 `auth_state`、`quarantine_reason="credential_revoked"` 或 `archived`。因此明确如下发布与回滚约束：

1. **生产发布约束（同镜像同步切换）**：
   - 单机 Compose 部署（如 `bero`）升级时必须一次性重建全部四个应用容器（`api`、`worker`、`watchdog`、`model-worker`），禁止新旧镜像混跑共用同一数据库。
   - 若未来存在多节点滚动发布场景，提供环境变量开关 `CREDENTIAL_HEALTH_V2_WRITE`（默认 `"1"`；滚动升级阶段可先设 `"0"` 让全部节点先具备新字段**兼容读**能力，待全节点切换完成后再置 `"1"` 开启判死写入与新隔离态）。
2. **回滚兼容与清理检查表**：
   - **调度安全**：新版写入 `gpu_accounts.data` 的 `connected=False`、`auth_status="needs_reauth"` 与 `archived` 附带的 `enabled=False, allow_allocation=False`，在回滚到旧版后仍会被旧版 `instances.py` / `allocation_retry.py` / `recovery.py` 正确拦在调度门外，**不会**把已失效或已归档账号误放回算力池。
   - **UI 与轮询退化**：回滚后旧版 `google.py:status()` 不识别 `auth_state`，会将仍保留 `encrypted_refresh_token` 的失效账号重新显示为 `connected=True` 并恢复 5 分钟采样（表现为回退到升级前原有行为，无数据损坏）；已归档账号因已清空本地令牌且 `enabled=False`，在旧版中安全显示为「已停用 · 未连接」。
   - **隔离实例回滚前置项**：若回滚前存在 `quarantine_reason="credential_revoked"` 的隔离实例，回滚后旧版 `scheduler.py` / `native.py` 会将其重新视为全局阻塞项。因此回滚前应在实例中心完成核销（或回滚后使用旧版强制停止/人工清理恢复）。

---

## 9. 分阶段实施计划与回归测试矩阵

### 9.1 分阶段实施路线

| 阶段 | 范围与核心交付 | 涉及主要文件 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **Phase 1：单飞判死、事务原子写回与 CCU 止损** | 1. `google.py` + `repository.py`：三种 `refresh_mode`、`_acquire_refresh_lock(10s)`、5s 瞬时共享退避、错误三层分类、`commit_credential_refresh_result()` 双向版本守卫单事务原子写入、`status()` 返回细化健康态。<br>2. `colab.py` & `drive.py`：`401` 单次 `recover_401` 重试闭环。<br>3. `ccu.py` & `cu_guard.py`：结构化采样返回值（当轮不覆写 `sample_failed`）、停止后续空转、`balance_snapshots()` 保留失效账号历史余额、拆出 `usable_balance`/`stale_balance`、脱敏日志增强。<br>4. `telegram_notify.py`：分级告警（`account_auth_revoked` / `account_reauth_policy` / `oauth_client_misconfigured`）。 | `api/app/gpu/google.py`<br>`api/app/gpu/repository.py`<br>`api/app/gpu/colab.py`<br>`api/app/gpu/drive.py`<br>`api/app/gpu/ccu.py`<br>`api/app/gpu/cu_guard.py`<br>`api/app/telegram_notify.py` | 从 `tick_ccu()` / `balance_snapshots()` 真实入口触发 401+`invalid_grant` 后，当轮即落库 `reauth_required` 且不被覆写为 `sample_failed`、历史余额保留在响应中、发出 1 条分级告警；旧刷新成功晚到不覆盖新凭据；503/429 不误判。 |
| **Phase 2：按用途摘流、租约收口与探活接口** | 1. 新建 `account_health.py` 按用途拆分判定并接入全部 7 处选号/准入/恢复/中继入口。<br>2. `scheduler_watchdog.py` + `scheduler.py` + `native.py`：按错误分层处理清理中止；`credential_revoked` 隔离不阻塞其他健康备号开机与原生启动；运行中任务终态收尾；原号恢复后自动切回 `cleanup_pending` 重检。<br>3. `instance_routes.py`：`POST /api/gpu/instances/{id}/acknowledge-auth-lost`。<br>4. `account_routes.py`：`POST /api/gpu/accounts/{id}/auth/check`（走 `manual_probe`）。 | `api/app/gpu/account_health.py`<br>`api/app/admission.py`<br>`api/app/gpu/instances.py`<br>`api/app/gpu/allocation_retry.py`<br>`api/app/gpu/recovery.py`<br>`api/app/creation_api.py`<br>`api/app/native_api.py`<br>`api/app/gpu/model_transfer_colab.py`<br>`api/app/gpu/native_config.py`<br>`api/app/gpu/scheduler_watchdog.py`<br>`api/app/gpu/scheduler.py`<br>`api/app/gpu/native.py`<br>`api/app/instance_routes.py`<br>`api/app/account_routes.py` | 共享 Drive 失效不连坐健康 Colab 算力号；旧号存在未核销 `credential_revoked` 隔离实例时，备号普通生图与原生 ComfyUI 均能正常开机；原号重授权后自动清理隔离实例；`manual_probe` 在 token 未到期时仍强制实测 `refresh_token`。 |
| **Phase 3：全量绑定保护、归档、一键换号迁移与 UI** | 1. `accounts.py` & `account_routes.py`：全量 5 类 `/bindings`（含 `gpu_files` 中的 `model_library_storage` 与 `model_transfer`）、`/archive` & `/unarchive`（有模型索引时硬拦截保护）、`/replace` 原子换号迁移。<br>2. 前端：`AccountDirectory.tsx` 分层状态条/已归档折叠/换号弹窗、`ComputePage.tsx` 余额拆分展示、`GpuStatusPopover.tsx` 顶栏告警、`InstanceCenter.tsx` 核销入口、各默认绑定下拉框警示。 | `api/app/gpu/accounts.py`<br>`api/app/account_routes.py`<br>`web/src/components/AccountDirectory.tsx`<br>`web/src/components/GpuStatusPopover.tsx`<br>`web/src/pages/ComputePage.tsx`<br>`web/src/components/NativeApiSettings.tsx`<br>`web/src/components/InstanceCenter.tsx`<br>`web/src/lib/gpu-api.ts` | 端到端闭环：模型库有索引时成功拦住误归档 Drive 号；算力号吊销后一键换号迁移完整保留 `auto_start`/`gpu` 并继承原共享 Drive；旧号归档折叠且历史账本完整保留。 |

### 9.2 核心回归测试矩阵（离线全覆盖）

| 编号 | 测试场景 | 预期结果 |
| :--- | :--- | :--- |
| **T1** | 未到期 `access_token` 调 `/tun/m/ccu-info` 返回 401，`recover_401` 刷新返回 200 新 token，重发 200 | 自动自愈，凭证保持 `healthy`，不发告警，CCU 正常记账 |
| **T2** | **从实际入口 `tick_ccu()` / `balance_snapshots()` 触发**：未到期 token 401 + refresh 返回 `400 invalid_grant` | 当轮即原子落库 `reauth_required(token_expired_or_revoked)`，`gpu_accounts` 同步 `colab_connected=False`，最终 `ccu` 快照 `error=="reauth_required"`（**绝不被覆写为 `sample_failed`**），`consecutive_failures==0`，历史 `balance` 仍在 `balance_snapshots()` 响应中，且仅发 `account_auth_revoked`（不发 `cu_sample_failed`） |
| **T3** | 401 后刷新遇到 `503` / `ReadTimeout` / `429` 或非 JSON HTML 错误页 | **绝不**改写 `auth_state`，保持 `healthy`；5s 窗口内并发 `recover_401` 共享瞬时失败不连环打 Google |
| **T4** | 并发 5 个 `recover_401` 请求同时命中 401（含模拟 `upload_lock` 争用退避） | 单飞锁保证仅向 Google 发 1 次刷新：成功则 5 个复用新 token；失败则其余 4 个短路抛错，仅发 1 条告警 |
| **T5** | **双向版本守卫竞态**：A 持旧凭据 `v=10` 发起刷新，在途期间 B 导入新凭据使 `v=11`；分别验证 A 返回 `200 OK` 与 `400 invalid_grant` 两种情况 | 两种情况下 A 均检测 `version != 10` 放弃写回，新凭据（含新 `refresh_token` 与 `healthy` 状态）完全不受覆盖 |
| **T6** | 手动探活 `POST /auth/check`（`manual_probe`）：分别在「本地未到期但远端已吊销」与「本地为 `reauth_required` 但已修复」时调用 | 均不跳过刷新，实际请求 Google Token 端点并准确刷新本地状态与余额 |
| **T7** | **按用途解耦验证**：① 共享 `drive账号` 进入 `reauth_required`，依赖它的算力号 `colab` 保持健康；② 仅授权 Drive 未授权 Colab 的账号 | ① 算力号 `colab_auth_state=="healthy"`，纯算力检查/本地模式不误摘流，仅 Drive 操作报 `DRIVE_ACCOUNT_REAUTH_REQUIRED`；② 纯 Drive 号 `colab_connected==False`，绝不通过算力选号 |
| **T8** | **错误分层验证**：① refresh 返回 `invalid_client`；② refresh 返回 `invalid_grant` + `error_subtype="invalid_rapt"` | ① 落库 `client_misconfigured`，发配置告警，运行中实例不进入 `credential_revoked` 核销态；② 落库 `reauth_required(reauth_policy_expired)`，优先提示重登验证而非放弃账号 |
| **T9** | 双号池（主号 `reauth_required`，备号 `healthy`）：提交自动选号任务 & L3 自动恢复；单号池全失效 | 双号池自动跳过主号选中备号；显式指定主号返 `409 ACCOUNT_COLAB_REAUTH_REQUIRED`；全池失效返 `409 ALL_ACCOUNTS_REAUTH_REQUIRED` |
| **T10a** | 运行中实例清理遇 `token_expired_or_revoked` + 运行中任务心跳遇 401 判死 | 活动任务立即终态 `failed(colab_auth_revoked)`，清理中止进入 `quarantined(credential_revoked)`，关闭 CU 段，发 `instance_auth_lost`；人工调用 `acknowledge-auth-lost` 后转为 `deleted(local_writeoff_auth_lost, runtime_deleted=False)` 并解锁归档 |
| **T10b** | **备号接管不阻塞**：旧号存在 `quarantined(credential_revoked)` 实例且**尚未人工核销**，备号收到普通生图任务与原生 ComfyUI 启动请求 | 普通生图与原生 ComfyUI 均成功在备号开机（不被 `_has_capacity_blocker` 与 `native.py` 阻塞）；旧号本身仍因有隔离资源被阻止归档/删除 |
| **T10c** | **原号恢复重检**：旧号存在 `quarantined(credential_revoked)` 实例，用户重新授权旧号恢复 `healthy` | 事务内自动将该隔离实例重入 `cleanup_pending`，watchdog 自动探测远端并确认删除 |
| **T11** | **模型库存储保护 & 换号迁移**：① 对绑定了 `model_library_storage`（`model_count > 0`）的 Drive 号执行 `/archive` 或 `/replace`；② 对算力号执行 `/replace` 迁移 `creation_api`/`native_api`/`model_transfer` + 继承共享 Drive + 归档旧号 | ① 返回 `409 MODEL_LIBRARY_STORAGE_IN_USE`，绝不清除其 Drive 凭据；② 原 `auto_start`/`gpu` 策略完整保留，新号自动继承共享 `drive_account_id`，旧号归档折叠且历史 `gpu_ccu_ledger`/`gpu_jobs` 完整可读 |
| **T12** | 旧号重新授权后再次运行 `tick_ccu()` 与调度 | 自动清除 `reauth_required`、`ccu` 快照恢复实时采样、告警冷却重置、重新进入可用算力池 |
| **T13** | **零 DDL 升级与回滚兼容**：模拟数据库已写入新版 `auth_state` / `colab_connected=False` / `archived=True` 后由旧版逻辑读取 | 旧版调度不会选中已失效或已归档账号；已归档账号因 `enabled=False` 且无本地令牌保持安全静默 |


## 10. 实施与验收记录

- 本地回归覆盖真实余额采样入口、401 单飞、瞬时错误退避、刷新回包与新授权的版本竞态、按用途摘流、租约核销及重授权后的远端复核。离线调度测试覆盖原生启动和备用账号分配。
- 2026-12-04 在 `bero` 同步部署 `api`、`worker`、`watchdog` 和 `model-worker`。部署前通过 SQLite 在线备份并验证完整性。
- 在隔离数据库使用现有失效凭据复现 Google Colab 实际返回 401，OAuth Token 端点实际返回 400 `invalid_grant`。生产接口保留最后余额，将其计入 `stale_balance`，并拒绝显式使用该 Colab 账号。
- 生产共享 Drive 的强制刷新和只读探活通过。113 项存量模型索引触发归档与解除授权保护。隔离测试账号通过绑定盘点、幂等换号、归档和取消归档验收。
- `bero` 当时的算力池缺少第二个健康的 Colab 账号。备用实例分配和原生启动在离线调度中验收。
