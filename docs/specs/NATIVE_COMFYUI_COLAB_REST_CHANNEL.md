# 原生 ComfyUI 官方 Colab REST API 抢卡通道设计方案

> 状态：**已上线并完成真机验收（2026-12-27 `bero` / 镜像 `colab-gpu-studio:v0.6.0-5cc9b37`）**
>
> 日期：2026-12-27
>
> 适用范围：原生 ComfyUI 启动与排队抢卡（Web UI / HTTP API / `ccs` Agent CLI / Agent MCP）

---

## 1. 背景、实测前置结论与范围边界

### 1.1 问题背景

近期 Google Colab CLI 隧道（`https://colab.research.google.com/tun/m/assign`）申请 A100 / G4（RTX PRO 6000）/ L4 等中高阶 GPU 时频繁出现无货或限流，而 Google 面向 AI Agent 推出的官方 **Colab REST API**（`https://colaboratory.googleapis.com/v1beta/runtimes`）走独立 GCP 网关与严格按用户/项目计次的配额控制，成为另一条独立的官方开卡入口。

### 1.2 2026-12-27 `bero` 生产环境实机验证记录

已在 `bero` 上使用自建 GCP Web OAuth（启用 `colaboratory.googleapis.com`）对 Pro 账号完成端到端验证（测试后已释放，`GET /v1beta/runtimes` 为 `{}`）：

| 验证项 | 实测结果 | 对架构设计的直接约束 |
| :--- | :--- | :--- |
| `GET /v1beta/subscription` | HTTP 200，仅返回 `{"name":"subscription","tier":"SUBSCRIPTION_TIER_PRO"}` | **无实时剩余 CU 与消耗速率**；CU 余额查询与熔断必须继续依赖同账号 CLI 底座（`/tun/m/ccu-info`） |
| `GET /v1beta/runtimespecs` | HTTP 200，Pro 可见且 `eligible=true` 含 `T4`、`L4`、`A100`（标/高）、`G4`、`V5E1`、`V6E1` | 可通过 REST 接口查询账号资格 |
| `POST /v1beta/runtimes`（T4） | `5.14s` 就绪，返回 `.prod.r.colab.dev` 代理 URL 与 1h `connectionInfo.token` | 代理域完全落在现有 `PROXY_SUFFIXES` 受信任白名单内 |
| `GET/POST /api/kernels` + WSS | HTTP 200/201，执行正常，VM 内置 `/usr/sbin/sshd -D -e` 已自启 | 可直接复用标准 Jupyter WSS 引导与 `stdin` 加密取钥，无需走 `/mcp` 的 1 MiB 截断通道 |
| 直连 `/colab/ssh`（Native SSH） | `wss://<proxy>/colab/ssh` `0.16s` 建连，`asyncssh` + `known_hosts` `0.71s` 握手成功，`forward_local_port` 通过 | **REST API 开出的卡原生 100% 兼容现有 Native SSH 传输层**，无需 Cloudflare Tunnel 或网页接管 |
| `GET /v1beta/runtimes/{id}` 续签 | 返回相同 `url`、刷新 `token` 与顺延后的 ISO `expireTime` | 需在 `colab.py` 解析并缓存 `expireTime`，避免频繁重复拉取 |
| `/mcp` 端点对照 | `serverInfo={"name":"StatelessServer","version":"ESF"}`，10 个工具与 `/v1beta` 1:1 映射 | `/mcp` 与 `/v1beta/runtimes` 同网关、同配额、同显卡池；抢卡走 REST 异步 LRO 更可控 |
| 纯 `colaboratory` Token 调 `/tun/m/*` | 返回 HTTP 401 | CLI 隧道与 REST API 鉴权彻底隔离，必须在同一账号下拆分两个独立凭据槽位 |
| 连续 6 次 L4 压测（4h 累计第 4~9 次） | 1.5h 内单号共发 9 次 POST（5 次 `NO_RUNTIMES` + 4 次 `SUCCESS`，其中后 3 次连续抢到 L4，耗时稳在 `31~33s`），**全程零 `429`** | **`NO_RUNTIMES` 不可作为本地 8 次/4h 硬拦截依据（会制造假限流）**；默认采用“1 分钟发包间隔节流 + 账本分口径观测（成功 vs 尝试）+ 上游真实 429 动态冷却 + 单次任务预算上限”，严格本地 4h/24h 硬上限改为可选开关；间隔按“两次 POST 发起最小间隔”计算而非结束后干等 |
| 同号跨通道可见性（REST 开卡 → CLI `/tun/m/assignments` 与 `ccu-info`） | `POST /v1beta/runtimes` 开出 T4（`4.62s` 就绪，`runtimes/poc-...`）后，同账号 CLI `GET /tun/m/assignments` **立即出现 1 条记录**，其 `endpoint`（`gpu-t4-s-...`）**≠ REST `runtimeId`**，但 `runtimeProxyInfo.url` 与 REST `connectionInfo.url` 的 `proxy_host_hash` **100% 精确一致**；同时 `ccu-info` 实时变为 `assignmentsCount=1, rate=1.32`；`DELETE /v1beta/runtimes/{id}` 后双端同时清零 | **§4.5 的 `proxy_host_hash` 跨通道去重为必选项**：否则孤儿巡检与「外部接管」必定把运行中的 REST 实例误判为孤儿/外部实例；同时印证决策 A，CLI `ccu-info` 可实时观测 REST 实例的 CU 消耗速率 |

> **已完成的前置实测结论（2026-12-27 `bero` 验证通过）**：同一 Google 账号下 REST API 开出的实例会实时出现在 `GET /tun/m/assignments` 中且 `endpoint != runtimeId`，必须通过 §4.5 的 `proxy_host_hash`（16 位 SHA-256 主机摘要）完成跨通道去重与外部接管过滤。

### 1.3 已拍板的范围与核心决策

- **决策 A（强依赖 CLI 底座）**：每个算力账号必须以 **Colab CLI 授权** 为基础底座；**官方 REST API（Web OAuth）** 作为同账号的可选附加抢卡通道，禁止在无 CLI 底座的账号上启用 REST 抢卡。
- **决策 B（首版聚焦 Native ComfyUI）**：仅在 **Native ComfyUI 启动与自动排队抢卡**（含 Web、HTTP API、`ccs` CLI、Agent MCP）暴露 `colab_cli` / `colab_rest` 双通道；图生文反推（可复用原生 ComfyUI 热实例）、LoRA 训练与 Google Drive 跨账号迁移（仅需 CPU）保持 CLI 通道不变。
- **决策 C（GPU 自动恢复保持原状）**：[recovery.py](../../api/app/gpu/recovery.py) 的自动恢复继续默认回退走 **CLI 隧道**，不自动消耗稀缺的 REST API 配额。
- **决策 D（显式二选一，不自动混切）**：启动与排队抢卡时由用户或 Agent 显式指定通道（默认 `colab_cli`，可选 `colab_rest`），CLI 失败**绝不静默切 REST**，REST 失败也**绝不静默切 CLI**。

---

## 2. 总体架构与核心不变量

```mermaid
flowchart TB
    subgraph Callers["调用入口（显式指定 allocation_channel: colab_cli | colab_rest）"]
        WebUI["NativeComfyPage.tsx<br/>启动页 / REST 抢卡配置"]
        AgentCLI["ccs CLI<br/>native start --channel cli|rest"]
        AgentMCP["Agent MCP<br/>native_start(channel='cli'|'rest')"]
    end

    subgraph Account["同一算力账号的双凭据模型（强校验同 google_sub）"]
        CredCLI["purpose='colab'<br/>Colab CLI 底座（必选）<br/>CU 余额 / 速率 / 熔断 / CLI 抢卡"]
        CredREST["purpose='colab_rest'<br/>Web OAuth（可选附加）<br/>官方 REST API 抢卡"]
        CredDrive["purpose='drive'<br/>独立或复用 Drive 存储"]
    end

    subgraph ControlPlane["调度与配额控制面"]
        Admit["native_admission.py<br/>强校验 CLI 底座 + 实时 CU + Drive<br/>REST 通道追加校验 colab_rest + 本地配额<br/>跨通道会话复用严格冲突拒绝"]
        RetryCLI["CLI 抢卡策略<br/>allocation-retry:&lt;owner&gt;<br/>支持升降配 / 高频间隔"]
        RetryREST["REST 专属抢卡策略 + 幂等观测账本<br/>allocation-retry-rest:&lt;owner&gt;<br/>锁定目标规格（无升降配）<br/>1m 发包节流 · 上游 429 动态冷却 · 可选严格软上限"]
    end

    subgraph Provider["GoogleColabProvider（租约固化通道具有最高权威）"]
        ChCLI["CLI 隧道<br/>colab.research.google.com/tun/m/*"]
        ChREST["官方 REST API<br/>colaboratory.googleapis.com/v1beta/*"]
    end

    subgraph Runtime["统一代理直连运行时（开卡后下游链路完全一致）"]
        JupWSS["MCPGPUExecutor 直连 Jupyter WSS<br/>4 MiB 通道 + 客户端加密 stdin 取钥"]
        SSH["ColabSshTunnelManager / CF Tunnel<br/>wss://&lt;proxy&gt;/colab/ssh (HostKey Pin)"]
        KeepAlive["native_keepalive.py (L0+L1)<br/>REST 走 Jupyter Proxy + Token 续签"]
        Comfy["Colab VM 内 ComfyUI 127.0.0.1:8188"]
    end

    WebUI & AgentCLI & AgentMCP --> Admit
    Admit --> CredCLI & CredDrive
    Admit -. "仅 colab_rest" .-> CredREST
    Admit --> RetryCLI & RetryREST
    RetryCLI --> ChCLI
    RetryREST --> ChREST
    ChCLI & ChREST --> JupWSS & SSH & KeepAlive --> Comfy
```

### 核心不变量

1. **凭据不互相覆盖**：`purpose="colab"` 恒定代表 CLI 隧道凭据；`purpose="colab_rest"` 恒定代表官方 REST API Web OAuth 凭据。所有 Web OAuth 旧入口禁止继续写入 `purpose="colab"`。
2. **强主体一致与不可跨号覆盖（Fail-Closed）**：同一账号槽位的 `colab` 与 `colab_rest` 必须具备可验证且完全相同的 `google_sub`（严禁以 `email` 兜底）；存在活跃或未释放租约时禁止跨主体重授权。
3. **租约固化通道拥有最高权威，历史租约零误删**：
   - 新建任务/实例/租约显式写入不可变字段 `allocation_channel`（`"colab_cli"` 或 `"colab_rest"`）；
   - **历史缺省 `allocation_channel` 的存量租约严禁一刀切默认 `"colab_cli"`**，必须按 §4.1.1 证据判定规则归类，无法确证通道的非终态租约一律拒绝确认删除（防 GPU 持续扣费）；
   - `GoogleColabProvider` 收到 `lease` 时，租约通道优先级高于实例默认参数，冲突直接抛出 `ColabError`。
4. **独立解绑不连坐同项目 Drive**：由于 `colab_rest` 与 `drive` 共用同一 GCP Web OAuth 项目，单独解绑 `colab_rest` **默认仅销毁本地凭据（`revoke_remote=False`）**，避免 Google 项目级撤销把 Drive Token 一并作废。
5. **REST 通道严格锁定目标规格 & 账本幂等不制造假限流**：REST 通道候选规格恒定为 `[requested_spec]`（无升降配）；账本按 `(owner_id, request_id)` 唯一约束幂等记账并**分开统计成功创建与失败尝试**，默认以 1 分钟发包节流 + 上游真实 `429` 动态冷却 + 单次任务预算上限为主，避免把 `NO_RUNTIMES` 误算作 4h/24h 硬耗尽而提前掐断本来能出卡的请求。
6. **凭据零泄露**：不把 `connectionInfo.token`、原始 `proxy_url`、OAuth Token、完整回调链接写入日志、事件、前端持久存储、安全库存或 MCP/CLI 返回体。

---

## 3. 双凭据授权模型与账号管理页改造

### 3.1 凭据槽位与 OAuth Scope 定义

扩展 [account_health.py](../../api/app/gpu/account_health.py#L77-L80) 与 [google.py](../../api/app/gpu/google.py)：

| `purpose` | 通道定位 | OAuth 客户端来源 | 请求 Scopes（均为非敏感范围） | 账号必需性 |
| :--- | :--- | :--- | :--- | :--- |
| `colab` | **基础算力底座（CLI 隧道）** | 内置 `google-colab-cli` 客户端 | `openid` `userinfo.profile` `userinfo.email` `colaboratory` | **必选**（算力号底座） |
| `colab_rest` | **额外抢卡通道（官方 REST API）** | 自建 GCP Web OAuth 应用 | `openid` `email` `https://www.googleapis.com/auth/colaboratory` | **可选附加**（依赖同账号已连 `colab`） |
| `drive` | 模型库与作品存储 | 自建 GCP Web OAuth 应用 | `openid` `https://www.googleapis.com/auth/drive.file` | 独立授权或复用其他 Drive 主账号 |

### 3.2 同账号 Google 主体强一致校验（修复 P0-3）

遵循 Google OpenID Connect 规范，**仅以不可变的 `google_sub` 作为身份唯一标识**（`email` 仅用于脱敏展示，严禁用于身份兜底判定）：

1. **主体提取与落库**：
   - 在 `colab`（CLI）与 `colab_rest`（Web OAuth）换票完成时，必须取得权威 `google_sub`（优先通过 Google `https://openidconnect.googleapis.com/v1/userinfo` 接口使用刚换取的 Access Token 校验并获取 `sub` 与 `email`，或校验签发后的 `id_token` 并以 `userinfo` 为准）；
   - 将 `google_sub`、脱敏展示用的 `google_email` 以及 CLI 凭据的 `credential_version` 落库；
   - **任一方无法获取非空 `google_sub` 时一律拒绝绑定（Fail-Closed）**，返回 `422 GOOGLE_IDENTITY_UNAVAILABLE`。
2. **存量 CLI 凭据回填**：
   - 对历史已授权但尚未存储 `google_sub` 的 CLI `colab` 凭据，在发起或完成 `colab_rest` 授权前，用现有 CLI Access Token 请求一次 `userinfo` 回填 `google_sub`；回填失败则拒绝绑定 `colab_rest` 并提示先重新完成 CLI 授权。
3. **禁止新旧主体混拼 Refresh Token（修复 [google.py:691](../../api/app/gpu/google.py#L691)）**：
   - `_persist_web_oauth_tokens()` 中若 Google 未返回新的 `refresh_token`，**仅允许在 `new_google_sub == old.get("google_sub")`（且均非空）时复用旧 `refresh_token`**；主体不一致或缺失 `google_sub` 一律报错 `409 GOOGLE_REFRESH_TOKEN_REQUIRED`，杜绝“新账号 access_token + 旧账号 refresh_token”混拼。
4. **并发换号与活跃租约防线（原子事务校验）**：
   - 发起 `colab_rest` 授权前，要求该账号具备健康的 `colab` CLI 凭据（否则 `409 COLAB_CLI_BASE_REQUIRED`），并在 `_oauth_state` 中固化 `expected_cli_sub` 与 `expected_cli_cred_id`；
   - `colab_rest` 换票落库时，在数据库事务内 `SELECT ... FOR UPDATE` 锁定账号行及当前 `colab` 凭据行，再次原子校验：
     - `colab` CLI 凭据仍存在、未撤销且 `google_sub == new_google_sub`（否则丢弃新票，返回 `409 ACCOUNT_IDENTITY_MISMATCH`）；
   - **活跃/清理中租约锁主体**：当账号存在任何未释放（`creating`、`active`、`idle`、`releasing`、`deleting`、`cleanup_pending`、`quarantined`）的 `colab` 或 `colab_rest` 租约时，**禁止对该账号完成跨主体（`new_google_sub != current_google_sub`）的重授权**，返回 `409 ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED`，直到所有租约释放确认完成；
   - 当账号无未释放租约且用户用新 Google 主体重新完成 CLI 授权时，在同一事务内将旧主体的 `colab_rest` 凭据标记为 `reauth_required`（`subreason="identity_mismatch"`）并清除其 token 缓存。
5. **凭据失效隔离与恢复清理按租约所属凭据分流（修复 [credential_lifecycle.py:269](../../api/app/gpu/credential_lifecycle.py#L269)）**：
   - `handle_lease_auth_failure()` 与 `_resume_cleanup()` 不再写死检查 `purpose="colab"`，而是通过 `lease_credential_purpose(lease)` 判定该租约绑定的是 `"colab"` 还是 `"colab_rest"`（历史 `colab_rest_legacy` 绑定原 `"colab"`），只在该租约对应凭据失效时隔离该租约，且仅在该凭据重新健康时自动恢复其 `cleanup_pending` / `quarantined` 清理任务。

### 3.3 解绑隔离与同 GCP 项目 OAuth 撤销保护（修复 P0-2）

根据 Google OAuth2 规范，调用 `https://oauth2.googleapis.com/revoke` 会撤销**同一用户授予该 GCP OAuth 项目的全部 Scope**，会连带作废同项目下的 Drive 授权。因此制定如下硬规则：

1. **单独解绑默认仅本地销毁**：
   - `POST /api/gpu/accounts/{account_id}/auth/disconnect` 针对 `purpose="colab_rest"` 时，**默认 `revoke_remote=False`**（仅清空本地加密令牌、置 `revoked=True` 并失效缓存，绝不调用远端 `revoke`）；
   - 新 Drive 授权通过自身的 `openid` 和 userinfo 记录主体。旧授权缺少主体时，不借用同槽 CLI 的身份。同项目下其他 Web OAuth 授权与 Drive 主体相同或无法排除关联时，单独解绑 Drive 默认仅清除本地凭据。整号解绑、删除和归档也在清除凭据前判断关联风险。
2. **显式项目级远端撤销保护**：
   - 若用户显式传入 `revoke_remote=True` 解绑 `colab_rest` 或 `drive` 且同 GCP 项目下存在该 `google_sub` 的其他活跃 Web OAuth 凭据，要求显式确认 `confirm_project_scope_revoke=true`（前端弹强告警说明将同时失效同项目下的 Drive 与 REST API 授权），远端撤销成功后同步将同项目同 `google_sub` 的受影响凭据置为 `reauth_required`；
   - 若存在未释放的 `colab_rest` 租约，禁止解绑 `colab_rest`（返回 `409 ACCOUNT_ACTIVE_LEASE_EXISTS`）。
3. **全链路纳入 `colab_rest`**：
   - [oauth_config_routes.py:133](../../api/app/oauth_config_routes.py#L133) `_connected()` 纳入 `"colab_rest"`（修改/清除 Web OAuth 应用配置前必须统计并保护已连的 `colab_rest` 凭据）；
   - 账号归档、删除、[accounts.py](../../api/app/gpu/accounts.py#L509-L610) 批量清理与迁移保护均纳入 `"colab_rest"`；
   - 记录 Web OAuth `client_id` 及其提取出的 **`gcp_project_number`**（Google OAuth `client_id` 标准前缀 `<digits>-*.apps.googleusercontent.com`）到 `colab_rest` 凭据元数据，用于配置变更核对与项目级配额聚合。

### 3.4 旧版 Web OAuth 入口收口与存量兼容（修复 P1-9）

- **关闭旧入口覆盖 CLI 主槽位**：
  - [account_routes.py:232](../../api/app/account_routes.py#L232) `POST /api/gpu/accounts/{account_id}/auth/{purpose}/start` 仅允许 `purpose in {"colab_rest", "drive"}`；对 `purpose == "colab"` 返回 `422 COLAB_WEB_OAUTH_PURPOSE_MOVED`（提示 CLI 授权请走 `/auth/colab-cli/start`，REST API 请走 `/auth/colab_rest/start`）；
  - [main.py:811](../../api/app/main.py#L811) 历史 `/auth/google/start` 同样禁止以 `purpose="colab"` 发起 Web OAuth（仅允许 `drive` 或 `colab_rest`），防止任何旧接口绕过前端继续覆盖 CLI 底座。
- **存量历史 `web_oauth`（`purpose="colab"`）处理**：
  - 不做静默删除；若检测到账号主槽位 `purpose="colab"` 的凭据 `auth_channel == "web_oauth"`：
    - 若该账号仍有未释放的历史 REST 租约，锁定并保护该凭据用于完成 `inspect` / `delete`（见 §4.1.1）；
    - 无未释放租约时，在账号页显式提示“该账号主槽位为旧版实验性 Web OAuth，请先完成 Colab CLI 授权作为底座，再在「官方 REST API」栏独立绑定”。

### 3.5 授权探活与账号管理页 UI 改造

- 授权完成及 `POST /api/gpu/accounts/{account_id}/auth/check` 检测 `colab_rest` 时，执行只读探活：`GET /v1beta/subscription` + `GET /v1beta/runtimespecs`（**零创建配额消耗**）；
  - 上游返回 `403 SERVICE_DISABLED` 时，解析 `metadata.activationUrl` 并返回错误码 `COLAB_REST_API_DISABLED` 与直跳启用链接。
- **账号授权页（[AccountDirectory.tsx](../../web/src/components/AccountDirectory.tsx)、[ColabCliAuthDialog.tsx](../../web/src/components/ColabCliAuthDialog.tsx)）**：
  - 删除 `ColabCliAuthDialog.tsx` 底部折叠的“使用自建 Web OAuth 授权 Colab（实验性）”；
  - 账号卡片清晰并列展示三项独立状态与操作：**Colab CLI（基础底座）**、**官方 REST API（额外抢卡通道 + 4h/24h 实测统计：`成功 X · 尝试 Y` 及 429 冷却状态）**、**Google Drive（存储）**；
  - 底部 Web OAuth 应用配置区更新说明文案为“Drive 存储与官方 REST API 抢卡通道共用（需在 GCP 启用 Drive API 与 Colaboratory API）”。

---

## 4. 底层运行链路改造

### 4.1 历史租约安全判定与 `GoogleColabProvider` 显式路由（修复 P0-1 & P1-1 & P1-3）

#### 4.1.1 历史缺省通道租约判定规则（严禁默认 CLI 导致误删！）

统一在 [colab.py](../../api/app/gpu/colab.py) 中实现 `resolve_lease_allocation_channel(lease, *, colab_credential=None)`：

| 租约状态 / 证据 | 判定结果 | 行为约束 |
| :--- | :--- | :--- |
| `lease["allocation_channel"]` 为 `"colab_cli"` 或 `"colab_rest"` | 直接采用该显式值 | **最高权威**，不可被 Provider 构造参数覆盖 |
| 缺省 `allocation_channel`，但存在 `tunnel_endpoint` / `tunnel_nbh` / `tunnel_assign_params` / `runtime_origin == "external_adopted"` / `operation_name` 以 `operations/tunnel-` 开头 | `"colab_cli"` | 确定性 CLI 隧道租约 |
| 缺省 `allocation_channel`，但存在非 `operations/tunnel-` 的 `operation_name`（或 `allocation_confirmed is True` 且无任何 tunnel 字段，或关联账号当前 `purpose="colab"` 凭据为 `web_oauth`） | `"colab_rest_legacy"` | **走 REST API 分支并使用原 `purpose="colab"` 凭据完成 `inspect` / `delete`**，确保零漏删 |
| 缺省 `allocation_channel` 且无以上任一证据，同时 `create_attempts > 0` 或存在 `handle`（非终态） | `"unknown"` | **`inspect` 返回 `allocation_unknown=True`、`delete` 返回 `False`（绝不确认删除）**，转入待核验防止远端 GPU 持续扣费 |
| 缺省 `allocation_channel` 且确认从未发起分配（`create_attempts == 0` 且无 `handle`） | `"colab_cli"` | 仅未发过创建的空壳记录可安全按 CLI 处理 |

#### 4.1.2 `GoogleColabProvider` 通道优先级与冲突拒绝

- `GoogleColabProvider.__init__` 增加 `allocation_channel: Literal["colab_cli", "colab_rest"] | None = None`。
- 路由判定规则（**严禁使用 `OR` 覆盖租约**）：
  - **有 `lease` 参数的操作（`create` / `inspect` / `connection_info` / `_resolve_proxy_credentials` / `keep_alive` / `delete`）**：以 `resolve_lease_allocation_channel(lease)` 为唯一权威；若同时显式传入了 `self.allocation_channel` 且两者不一致（如 CLI Provider 被传入 REST lease），立即抛出 `ColabError("租约通道与 Provider 通道不一致", error_code="colab_channel_mismatch")`（Fail-Closed）；
  - **无 `lease` 参数的操作（`list_specs` / `subscription` / `list_runtimes` / `list_runtime_inventory`）**：严格按 `self.allocation_channel`（未传则兼容现有逻辑）；
  - **凭据用途映射**：`"colab_cli"` → `purpose="colab"`；`"colab_rest"` → `purpose="colab_rest"`；`"colab_rest_legacy"` → `purpose="colab"`。
- **Provider 工厂透传（修复 [compute.py:975](../../api/app/gpu/compute.py#L975)）**：
  - `default_provider_factory(job, ...)` 从 `job.get("allocation_channel") or (job.get("execution_policy") or {}).get("allocation_channel")` 读取并显式传给 `GoogleColabProvider(..., allocation_channel=...)`，确保无 `lease` 阶段的 `list_specs()` 与首次 `create()` 严格命中正确入口。

### 4.2 `connectionInfo.expireTime` 缓存、续签与 `proxy_host_hash`

- 在 [colab.py](../../api/app/gpu/colab.py#L1359-L1366) `_resolve_proxy_credentials()` 的 REST 分支中：
  - 实现 `_parse_rfc3339_epoch(expire_time)`（兼容纳秒精度如 `.684755935Z`），计算 `exp_ts = max(time.time() + 60, parsed - 60)`；
  - 返回 `patch = {"proxy_url": url, "encrypted_proxy_token": encrypt_secret(token), "proxy_token_expires_at": exp_ts, "proxy_host_hash": _proxy_host_hash(url)}`；
  - 并在 `inspect()` 首次确认 `ready=True` 时同步持久化上述字段与 `allocation_confirmed=True`；
  - 代理 Token 缓存命中与过期前自动续签（180s/480s）与 CLI 隧道路径完全对齐。

### 4.3 `MCPGPUExecutor` 解耦 `tunnel_endpoint`

修改 [mcp.py](../../api/app/gpu/mcp.py#L1230-L1970)：
- 将 `_tunnel_lease(handle)` 升级为 `_direct_proxy_lease(handle)`：当租约属于 `colab_cli`（具 `tunnel_endpoint`）**或** `colab_rest`（已确认具备 `runtime_name` / `allocation_confirmed`）时，统一走直连 Jupyter API + WSS 通道；
- 代理刷新委托给 `GoogleColabProvider(..., allocation_channel=lease_channel)._resolve_proxy_credentials(lease)` 并回写 `patch`；
- 由此 REST API 开出的卡完整支持 **4 MiB 单 WS 流式传输** 与 **客户端加密一次性 `stdin` 取钥通道**，完全绕开 `/mcp` 的 1 MiB 截断限制。

### 4.4 Native SSH、Cloudflare 模式一致性与 L0/L1 保活（修复 P1-4 & P1-5）

1. **Native SSH（[native_ssh.py:150](../../api/app/gpu/native_ssh.py#L150)）**：`_credentials()` 按 `resolve_lease_allocation_channel(lease)` 构造 `GoogleColabProvider`，其余 `proxy_host` 白名单、`/colab/ssh` WS 握手、`known_hosts` 主机公钥绑定与端口转发直接复用。
2. **SSH 与 Cloudflare Tunnel 模式准入一致性（修复 [scheduler_instances.py:136](../../api/app/gpu/scheduler_instances.py#L136)）**：
   - REST 通道支持 Native ComfyUI 下的两种连接模式（默认 `native_ssh` 与存量 `cloudflare_tunnel`）；
   - 在 `scheduler_instances.py` 中，只要 `job` 的 `allocation_channel == "colab_rest"`，**无论连接模式是 `native_ssh` 还是 `cloudflare_tunnel`**，一律走统一的 `native_admission` 实时校验选号链路（CLI 底座 + 实时 CU > 0 + `colab_rest` 凭据 + 本地配额预检），禁止在 `cloudflare_tunnel` 模式下跳过实时校验。
3. **活跃租约 L0 + L1 保活全链路修复（修复 [native_keepalive.py:199](../../api/app/gpu/native_keepalive.py#L199)）**：
   - [native_keepalive.py](../../api/app/gpu/native_keepalive.py#L199) 的 `keepalive_active_lease()`（L0 保活）原有守卫 `or not lease.get("tunnel_endpoint"): return None` 会导致所有 REST 活跃租约彻底失去 L0 保活；
   - 修正为：当 `lease_channel == "colab_rest"` 且租约已 `allocation_confirmed` 时放行进入保活，调用 `GoogleColabProvider(..., allocation_channel="colab_rest").keep_alive(lease, run_kernel_exec=False, tfe_only=False)`（仅发轻量 `GET /api/kernels/{id}` 探测并按需刷新即将过期的代理 Token，跳过 TFE）；
   - L1 保活（`keepalive_native_lease`）同样传入 `allocation_channel`，周期执行 Jupyter `1 + 1` kernel exec 心跳与代理 Token 续签。
   - **重要验收项**：实机验收必须覆盖一次持续运行观察，验证无 TFE 仅靠 Jupyter proxy + kernel exec 心跳的 REST 租约保活稳定性。

### 4.5 孤儿巡检与跨通道安全去重（修复 P1-6）

修改 [colab.py:669](../../api/app/gpu/colab.py#L669)、[ccu.py:342](../../api/app/gpu/ccu.py#L342) 与 [native_external_adoption.py](../../api/app/gpu/native_external_adoption.py)：
- **不暴露原始 `proxy_url`**：在 `GoogleColabProvider.list_runtime_inventory()` 内部对每条远端记录计算不可逆脱敏指纹 `proxy_host_hash = sha256(proxy_host(url)).hexdigest()[:16]`（仅存 16 位十六进制哈希，无 URL/Token 泄露风险）；
- **双端巡检**：`ccu.py` 巡检账号时，除 CLI 隧道外，若该账号有健康的 `colab_rest` 凭据，追加一次只读 `GET /v1beta/runtimes`（零创建配额消耗）；
- **跨通道去重**：本地库存索引新增 `active_proxy_host_hashes`（取自活跃租约已持久化的 `proxy_host_hash`）。若前置实测确认 REST 开出的实例会出现在 `/tun/m/assignments` 中，则无论巡检还是「外部接管发现」均可通过 `proxy_host_hash` 精准识别为已纳管的 Studio REST 实例，杜绝孤儿误报或重复接管；若前置实测确认两者互不可见，该指纹仍作为纵深防线保留且零副作用。

### 4.6 已有会话复用与跨通道冲突规则（修复 P1-2）

修改 [native_admission.py:331](../../api/app/gpu/native_admission.py#L331)：
- 引导失败的待命原机重试须匹配原通道、账号与规格，继续校验授权、Drive 和 CU。仅在接管原租约时跳过新建配额检查，原机不可用时拒绝接管。
- `evaluate_existing_native_session()` 与 `evaluate_standby_retry_candidate()` 新增 `requested_channel` 校验：
  - 若当前已存在运行中/启动中/失败待命的原生会话，且其通道 `source_channel != requested_channel`：
    - **显式启动（Web / CLI / MCP）**：返回 `409 NATIVE_ACTIVE`（“当前已有通过「Colab CLI / 官方 REST API」启动的原生会话，请先停止旧实例后再切换抢卡通道”），绝不把 CLI 会话静默当成 REST 启动结果返回；
    - **Native API Key 自动唤醒场景**：调用方未显式传 `allocation_channel` 时，允许沿用当前活跃原生会话（不因默认通道阻断正常出图 API）。

---

## 5. REST API 专属自动轮询抢卡与幂等观测 / 节流账本（修复 P0-4 & P1-7 & 吸收 9 次实测结论）

### 5.1 独立配置模型与预算优先级

在 [allocation_retry.py](../../api/app/gpu/allocation_retry.py) 新增独立设置命名空间 `allocation-retry-rest:<owner_id>`（完全独立于 CLI 的 `allocation-retry:<owner_id>`）：

| 配置字段 | 类型 / 约束 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `false` | 是否开启 REST API 通道自动排队抢卡 |
| `min_post_interval_seconds` | `int` (`15..300`) | `32` | **同账号两次 `POST /v1beta/runtimes` 发起之间的最小间隔**（非“结束后再等”；实测单次 LRO 约 32s，结束后短停数秒即可发起下一轮，天然守住 `≤ 2次/min` 且速度翻倍） |
| `retry_cooldown_seconds` | `int` (`2..60`) | `5` | 同账号上一次 LRO 结束到下一次发起的最小喘息间隔（防止上游秒失败时紧贴高频重发） |
| `max_total_attempts` | `int` (`1..40`) | `10` | 单次启动任务允许消耗的 **总 REST 创建尝试上限**（防无限空转） |
| `max_attempts_per_account` | `int` (`1..20`) | `6` | 单次启动任务在 **单个账号** 上最多尝试次数 |
| `enforce_local_window_limits` | `bool` | `false` | **是否启用严格本地 4h / 24h 硬拦截**（默认 `false`，避免基于本地猜测提前掐断本来能出卡的请求；以 Google 上游真实 `429` 冷却为准） |
| `local_window_count_mode` | `succeeded_only` \| `all_attempts` | `succeeded_only` | 仅在 `enforce_local_window_limits=true` 时生效：4h/24h 硬拦截按“仅成功创建”还是“全部尝试”计次 |
| `quota_per_user_per_minute` | `int` (`1..10`) | `2` | 1 分钟速率防突刺阈值（单 Google 主体，始终用于发包节流） |
| `quota_per_user_per_4hours` | `int` (`1..32`) | `8` | 4 小时参考阈值（用于 UI/CLI 展示；仅 `enforce_local_window_limits=true` 时硬拦截） |
| `quota_per_user_per_day` | `int` (`1..100`) | `20` | 24 小时参考阈值（用于 UI/CLI 展示；仅 `enforce_local_window_limits=true` 时硬拦截） |
| `quota_per_project_per_minute` | `int` (`1..100`) | `20` | 项目级 1 分钟速率防突刺阈值（同 GCP 项目，始终用于多号并发节流） |

> **实测依据与配额声明**：2026-12-27 在 `bero` 上单账号 1.5 小时内连续发出 9 次 `POST /v1beta/runtimes`（5 次 `NO_RUNTIMES` + 4 次成功，其中后 3 次连续抢到 L4）全程零 `429`。因此 `8 / 20` 默认作为 **观测参考值与可选硬护栏**，实际限额以各自 GCP 控制台（Quotas & System Limits）和上游真实 `429 RESOURCE_EXHAUSTED` 响应为准。

**硬规则与预算优先级**：
1. **严格锁定规格**：无 `gpu_pool`、无自动升配、无自动降配；候选规格恒定为 `[requested_spec]`。
2. **与单次请求参数 `max_allocation_attempts` 的优先级**：
   - 未开启 `enabled=false` 时：单次启动固定只执行 `1` 次即时尝试（仍受 1 分钟节流、活跃 429 冷却与账本记录约束）；
   - 开启 `enabled=true` 时：
     - 若请求未传 `max_allocation_attempts` → 使用 `rest_cfg.max_total_attempts`；
     - 若请求显式传入 `max_allocation_attempts` → `effective_max_attempts = min(int(max_allocation_attempts), rest_cfg.max_total_attempts)`（单次请求可更保守，不可突破全局安全上限）。
   - 任务及单账号预算均按账本里的唯一创建请求预占，成功和失败汇总使用同一账本。规格查询等创建前检查不消耗创建预算，连续三次可重试的检查失败后停止，遇到 429 至少等待 65 秒。
3. **错误码严格区分（修复 P1-7）**：
   - `COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED`：达到本任务的 `effective_max_attempts`（或所有候选账号均达到 `max_attempts_per_account`）预算上限；
   - `COLAB_REST_QUOTA_EXHAUSTED`：开启 `enforce_local_window_limits=true` 后候选账号 4h / 24h 本地硬上限全部耗尽，或所有候选账号均进入上游长冷却；
   - `COLAB_REST_RATE_LIMITED`：上游持续返回 `429 RESOURCE_EXHAUSTED` 限流导致本任务无法继续；
   - `COLAB_REST_API_DISABLED`：GCP 项目未启用 `colaboratory.googleapis.com`（403 `SERVICE_DISABLED`）。

### 5.2 幂等配额账本表结构与状态机（修复 P0-4）

通过 Alembic 迁移新增表 `colab_rest_quota_events`（兼容 SQLite 与 PostgreSQL）：

| 字段 | 类型 / 约束 | 说明 |
| :--- | :--- | :--- |
| `id` | `TEXT PK` | 事件 UUID |
| `owner_id` | `TEXT NOT NULL` | Studio 用户 ID |
| `request_id` | `TEXT NOT NULL` | 本次 `POST /v1beta/runtimes` 的 UUID4，**联合唯一约束 `UNIQUE (owner_id, request_id)`** |
| `lease_id` | `TEXT NOT NULL INDEX` | 关联租约 ID |
| `job_id` | `TEXT NOT NULL INDEX` | 关联启动任务 ID |
| `account_id` | `TEXT NOT NULL INDEX` | Studio 本地算力账号 ID |
| `google_sub` | `TEXT NOT NULL INDEX` | **真实 Google 账号主体 ID**（跨本地多槽位同 Google 号合并统计与冷却） |
| `gcp_project_key` | `TEXT NOT NULL INDEX` | **GCP 项目标识**（从 Web OAuth `client_id` 前缀提取 `<gcp_project_number>`，无法提取时退化为 `sha256(client_id)[:16]`） |
| `spec_id` | `TEXT NOT NULL` | 目标规格（如 `G4:SHAPE_STANDARD`） |
| `state` | `TEXT NOT NULL INDEX` | 状态机：`reserved` / `sent` / `succeeded` / `no_runtimes` / `rate_limited_user` / `rate_limited_project` / `failed_before_send` / `failed_unknown` |
| `reserved_at_epoch` | `DOUBLE NOT NULL INDEX` | 预占时间（1 分钟滑动窗基准，发出后同步 `sent_at_epoch`） |
| `sent_at_epoch` | `DOUBLE NULL` | 实际发出 `POST /v1beta/runtimes` 时间 |
| `finished_at_epoch` | `DOUBLE NULL` | 终态完成时间（含 LRO 异步返回时间，用于 `retry_cooldown_seconds` 判定） |
| `cooldown_until_epoch` | `DOUBLE NULL INDEX` | 收到上游 `429` 时写入的动态冷却截止时间（按 `state` 区分作用域） |

#### 状态流转、分口径统计与异常恢复规则

1. **发送前原子预占（防并发超发 & 防幂等重复计次）**：
   - 在事务内按 `google_sub` 与 `gcp_project_key` 检查 1 分钟发包窗、活跃 `429` 冷却、同号 `min_post_interval_seconds` / `retry_cooldown_seconds`（及可选的 4h/24h 硬拦截）；
   - 使用 `INSERT ... ON CONFLICT (owner_id, request_id) DO NOTHING` 写入 `state="reserved"`：
     - 命中已有同 `request_id` 行（重放 / 崩溃恢复重进 / `DEADLINE_EXCEEDED` 重试同一 UUID）时复用原行，**绝不重复计次**；
     - [colab.py:513](../../api/app/gpu/colab.py#L513) 的 401 刷新重试共享同一个 `request_id`，**不重复计次**。
2. **明确发包边界与崩溃恢复**：
   - 真正发出 HTTP `POST /v1beta/runtimes` 之前失败（Token 刷新失败、参数异常、建连前中止）→ 更新为 `state="failed_before_send"`，立即释放 1 分钟占位；
   - 首次请求在取得连接前发生 `PoolTimeout` 时释放预占。401 刷新后的第二次请求若等待连接超时，保留第一次请求的计数。重放和读取响应超时继续按远端结果未知处理。
   - 一旦发出 `POST /v1beta/runtimes` → 标记 `state="sent"`、`sent_at_epoch=now`；
   - **发送后崩溃 / 响应丢失**：行停留在 `reserved` 或 `sent`（对账后标为 `failed_unknown`），**保守计入 1 分钟发包窗与尝试计数**，不释放占位；
   - **Operation 异步终态回写**：
     - 成功就绪 → `succeeded`；
     - `NO_RUNTIMES` → `no_runtimes`；
     - 创建直接返回和轮询取得的 Operation 共用限流判定。错误码 8 需结合限流原因或配额信息判断。创建被明确拒绝后的 404 保留原始分配错误，避免触发运行时回收恢复。
     - 上游返回 `429 RESOURCE_EXHAUSTED` → 解析 `ErrorInfo` / 配额指标区分作用域，并采用**渐进退避冷却**（同窗口第 1 次 429 冷却 `65s`，连续第 2 次 `300s`，第 3 次及以上 `900s`）：
       - 项目级限流（含 per-project / project 标识）→ `state="rate_limited_project"`（冷却同 `gcp_project_key` 下所有账号）；
       - 用户级或未细分限流 → `state="rate_limited_user"`（冷却同 `google_sub`）。
3. **分口径统计视图（含 2s 钟偏余量）**：
   - **1 分钟发包防突刺（始终生效）**：`62s` 内 `state != "failed_before_send"` 的计数，单 `google_sub` `< quota_per_user_per_minute` 且同 `gcp_project_key` `< quota_per_project_per_minute`；
   - **4h / 24h 双口径观测（始终记录并透出）**：分别统计 `window_4h_succeeded` / `window_4h_attempts`、`window_24h_succeeded` / `window_24h_attempts`；
   - **可选 4h / 24h 硬拦截**：仅当 `enforce_local_window_limits=true` 时，按 `local_window_count_mode`（默认 `succeeded_only`）校验是否低于 `quota_per_user_per_4hours` / `quota_per_user_per_day`；
   - 自动清理：定期清理 `reserved_at_epoch < now - 48 * 3600` 的历史记录。

### 5.3 多账号轮转调度与自动恢复隔离

- **候选过滤**：启用 + 健康 CLI 底座 + CU > 0 且未触底线熔断 + Drive 可用 + 规格策略允许 `requested_spec` + 健康 `colab_rest`（同 `google_sub`）+ 未达本任务 `max_attempts_per_account`。
- **多账号并发节流与优先级排序**：
  - `min_post_interval_seconds` 与 `retry_cooldown_seconds` 仅约束**同一 `google_sub`**；多账号轮询时，不同 `google_sub` 之间无需互相干等 32s（只受项目级 `quota_per_project_per_minute` 保护）；
  - 筛出当前放行的立即可用账号，按 `(4h成功数 ASC, 4h尝试数 ASC, 最近发送时间 ASC [LRU], CU余额 DESC)` 排序；同一 `google_sub` 对应多个本地槽位时，先检查各项目配额，优先选可用或最早解锁的槽位，单轮只调度其一。
- **精确等待与早停**：
  - 全受 1 分钟窗 / `min_post_interval_seconds` / `retry_cooldown_seconds` / 短 429 冷却（`≤ 300s`）阻塞 → 精确计算所有候选账号中最早解锁时刻 `next_ready_at`，置为 `waiting_for_capacity`。首次创建前的等待也通过 `allocation_retry.next_retry_at` 公开任务倒计时，已用次数为 0。
  - 达到本任务尝试预算 → 立即早停返回 `COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED`；
  - 所有候选账号均触发长 429 冷却（`> 300s`）或（在开启 `enforce_local_window_limits=true` 时）全部耗尽 4h/24h 硬上限 → 立即早停返回 `COLAB_REST_RATE_LIMITED` / `COLAB_REST_QUOTA_EXHAUSTED` 并给出预计最早恢复时刻。
- **GPU 自动恢复隔离**：[recovery.py](../../api/app/gpu/recovery.py) 建单恒定写入 `allocation_channel="colab_cli"`。

---

## 6. HTTP API、Web UI、Agent CLI 与 Agent MCP 契约

### 6.1 新增 / 扩展 HTTP 接口

| 路由 | 方法 | 变更说明 |
| :--- | :--- | :--- |
| `/api/gpu/accounts/{account_id}/auth/colab_rest/start` | `POST` | 发起官方 REST API（Web OAuth）授权，要求同账号已连 CLI 并已取得 `google_sub` |
| `/api/gpu/accounts/{account_id}/auth/colab_rest/complete` | `POST` | 换票、原子复核 `google_sub` 一致性、只读探活（含 `SERVICE_DISABLED` 解析） |
| `/api/gpu/accounts/{account_id}/auth/check` | `POST` | 支持 `purpose="colab_rest"` 单独探测 |
| `/api/gpu/accounts/{account_id}/auth/disconnect` | `POST` | 支持 `purpose="colab_rest"`，默认 `revoke_remote=False`；显式远端撤销需 `confirm_project_scope_revoke=true` |
| `/api/gpu/accounts` | `GET` | 每条账号的 `authorization` 新增 `colab_rest` 状态块与 `rest_quota` 快照（1m 计数、4h/24h 分口径 `succeeded` 与 `attempts`、参考上限、活跃 429 冷却及最早恢复时间） |
| `/api/gpu/settings/allocation-retry-rest` | `GET` / `PUT` | 读取与保存 REST API 专属抢卡策略（含 `min_post_interval_seconds`、`retry_cooldown_seconds`、预算上限与可选严格本地软上限开关） |
| `/api/gpu/compute/rest-quota` | `GET` | 返回当前用户各账号（按 `google_sub` 合并标注）及各 `gcp_project_key` 的实时观测计数、参考配额与 429 冷却状态 |
| `/api/gpu/native/start` | `POST` | 新增可选 `allocation_channel: "colab_cli" \| "colab_rest"`（默认 `"colab_cli"`）；REST 模式锁定 `spec` 不做升降配 |
| `/api/gpu/native/status` | `GET` | 返回当前会话/任务的 `allocation_channel`、`rest_quota_summary` 及排队轮次/预计下次尝试时间 |

### 6.2 Web UI 变更清单

1. **账号与授权页（[AccountDirectory.tsx](../../web/src/components/AccountDirectory.tsx)）**：并列展示 CLI 底座、官方 REST API 通道（含估算剩余配额）与 Drive；移除实验性标记及 `ColabCliAuthDialog.tsx` 底部折叠；解绑 REST 默认本地清除并明确提示项目级远端撤销风险。
2. **原生 ComfyUI 启动页（[NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)）**：新增显式分段选择「Colab CLI 隧道（默认） | 官方 REST API」；切到 REST 时展示各账号 REST 状态与估算配额、明确提示“锁定所选规格，不做升/降配”、挂载独立 REST 排队抢卡配置入口；状态卡片标注实际通道徽标。
3. **算力设置页（[AllocationRetrySettings.tsx](../../web/src/components/AllocationRetrySettings.tsx)）**：拆分为「CLI 隧道抢卡设置」与「官方 REST API 抢卡与配额设置」两个独立分区/页签。

### 6.3 Agent CLI（`ccs`）与 Agent MCP 契约（含 `service.py` 摘要层，修复 P1-8）

修改 `packages/studio-client` 下全部 4 个核心模块：
- [client.py](../../packages/studio-client/src/colab_studio_client/client.py)：`native_start()` 透传 `allocation_channel`；新增 `rest_quota()`、`rest_retry_settings()`、`update_rest_retry_settings()`。
- [service.py](../../packages/studio-client/src/colab_studio_client/service.py#L1355)：
  - `summarize_account_row()` 透出 `colab_rest_connected`、`colab_rest_auth_state`、`rest_quota`；
  - `summarize_job_row()` 与 `summarize_native_status()` 透出 `allocation_channel`、`rest_quota_summary` 及 REST 轮询状态（区分预算耗尽 vs 配额耗尽）；
  - `summarize_allocation_retry()` 支持 REST 通道字段。
- [cli.py](../../packages/studio-client/src/colab_studio_client/cli.py)：
  - `ccs native start --channel {cli,rest}`（默认 `cli`，映射为 `colab_cli` / `colab_rest`）；
  - 新增 `ccs native quota`（查看 REST 通道各账号与项目估算配额及最早恢复时间）；
  - `ccs accounts list`、`ccs status`、`ccs native status` 通过 `service.py` 自动透出双通道与配额信息。
- [mcp_server.py](../../packages/studio-client/src/colab_studio_client/mcp_server.py#L1214-L1290)：
  - `native_start(...)` 新增 `channel: Literal["cli", "rest"] = "cli"`，并在描述中明确告知 Agent 双通道差异、无升降配约束及先看 `rest_quota` 的调用准则；
  - `studio_status` / `native_status` 摘要透出 `rest_channels`（已绑数、立即可用数、4h/24h 成功与尝试汇总、活跃 429 冷却及最早恢复时间）与当前实例 `allocation_channel`。
- **文档与 Skill 同步**：更新 [OAUTH_SETUP.md](../OAUTH_SETUP.md)、[AGENT_CLI.md](../AGENT_CLI.md)、[AGENT_MCP.md](../AGENT_MCP.md) 与 [.agents/skills/studio-generate/SKILL.md](../../.agents/skills/studio-generate/SKILL.md)。

---

## 7. 分阶段实施与验收计划

### 阶段拆分

1. **阶段 1：双凭据模型、强主体校验、安全解绑与旧入口收口**
   - `account_health.py`、`google.py`、`credential_lifecycle.py`、`accounts.py`、`account_routes.py`、`oauth_config_routes.py`、`main.py`；
   - 覆盖 `purpose="colab_rest"`、强 `google_sub` 一致性与活跃租约换号锁、禁止跨主体复用旧 refresh_token、默认本地解绑不连坐 Drive、关闭旧 Web OAuth `purpose="colab"` 入口、`403 SERVICE_DISABLED` 解析。
2. **阶段 2：底层运行链路、历史租约兼容、保活与孤儿去重**
   - 先在 `bero` 完成“同号双绑后 REST 开卡是否可见于 `/tun/m/assignments`”只读验证；
   - `colab.py`（`resolve_lease_allocation_channel` 历史租约保护、租约最高权威冲突拒绝、`expireTime` 缓存续签、`proxy_host_hash`）、`compute.py`（Provider 工厂透传）、`mcp.py`（解耦 `tunnel_endpoint`）、`native_ssh.py`、`native_keepalive.py`（L0+L1 覆盖 REST 租约）、`ccu.py`、`native_external_adoption.py`。
3. **阶段 3：幂等配额账本、REST 专属抢卡、准入与会话复用保护**
   - Alembic 迁移新增 `colab_rest_quota_events`（含 `UNIQUE(owner_id, request_id)`、`google_sub`、`gcp_project_key`）；
   - `allocation_retry.py`（独立设置、无升降配、状态机、崩溃保守占位、401 不重复计次、账号级/项目级 429 冷却、多账号 LRU 轮转、区分预算耗尽与配额耗尽错误码）；
   - `native.py`、`native_admission.py`（跨通道已有会话冲突 409）、`scheduler_instances.py`（SSH 与 Cloudflare 模式下 REST 准入一致）、`scheduler_allocation.py`、`recovery.py`（自动恢复恒回退 CLI）。
4. **阶段 4：Web UI、Agent CLI（`ccs`）、Agent MCP 与文档**
   - `AccountDirectory.tsx`、`ColabCliAuthDialog.tsx`、`NativeComfyPage.tsx`、`AllocationRetrySettings.tsx` 及前端契约测试；
   - `packages/studio-client`（`client.py`、`service.py`、`cli.py`、`mcp_server.py`）与单元测试；
   - 更新 `OAUTH_SETUP.md`、`AGENT_CLI.md`、`AGENT_MCP.md`、`studio-generate/SKILL.md`。

### 验收清单（补齐所有 P0/P1 回归场景）

- **离线自动化测试**：
  1. **历史租约零误删（P0-1）**：模拟无 `tunnel_endpoint`、无 `allocation_channel` 的历史 REST 租约（含 `test_colab_contract.py:302` 同形态）与无法判定通道的存量租约，验证 `inspect`/`delete` 走 REST 远端删除或返回 `unknown/False`，严禁 0 请求返回 `True`；
  2. **解绑隔离（P0-2）**：单独解绑 `colab_rest` 时不触发远端 `revoke`，同账号 Drive Token 保持健康；修改 OAuth 应用配置时正确识别并保护 `colab_rest`；
  3. **主体一致性与生命周期（P0-3）**：缺失 `google_sub` 拒绑；`email` 相同但 `sub` 不同拒绑；无新 `refresh_token` 且 `sub` 变化拒混拼；活跃 REST 租约存在时禁止 CLI 跨主体换号；`colab_rest` 失效时 `handle_lease_auth_failure()` 仅隔离 REST 租约、重授后恢复清理；
  4. **幂等账本、非假限流与崩溃恢复（P0-4 + 9 次实测结论）**：同 `request_id` 重放与 401 刷新重试仅记 1 次；发包前失败释放占位；崩溃残留 `reserved` 保守计入 1 分钟窗口；同 `google_sub` 多本地账号合并统计与冷却；默认 `enforce_local_window_limits=false` 下超过 8 次 `NO_RUNTIMES` 不误判限流，而上游 `429` 触发用户级/项目级渐进冷却；开启 `enforce_local_window_limits=true` 时分别验证 `succeeded_only` 与 `all_attempts` 口径；验证 `min_post_interval_seconds` 按两次 POST 发起时间计算且多账号间不互相阻塞；预算耗尽、本地硬配额耗尽与上游 429 返回不同错误码；
  5. **路由、复用、保活与执行（P1）**：Provider 显式通道与租约冲突报错；已有 CLI 会话时 REST 启动返回 `409 NATIVE_ACTIVE`；`default_provider_factory` 正确透传通道；CF 与 SSH 模式下 REST 准入一致；`keepalive_active_lease`（L0）覆盖无 `tunnel_endpoint` 的 REST 活跃租约；`MCPGPUExecutor` 支持 REST 租约的客户端加密 `stdin` 取钥；旧 `/auth/google/start` 拒绝 `purpose="colab"`；
  6. **CLI / MCP 契约**：覆盖 `service.py` 摘要、`ccs native start --channel rest`、`ccs native quota` 与 MCP `native_start(channel="rest")`。
- **生产真机验收（`bero`）**：
  1. 同账号双绑 `colab`（CLI）+ `colab_rest`（REST），验证余额采样正常、串号拦截生效、解绑 REST 不影响 Drive；
  2. 实测 REST 开出的实例在 `/tun/m/assignments` 中的可见性，并验证孤儿巡检与「外部接管」均不误报；
  3. 通过 Native 启动页选 `官方 REST API` 开卡，完整跑通：配额记账 → Native SSH 就绪 → ComfyUI 出图同步 Drive → 长跑观察 L0/L1 保活与 Token 续签 → 停止并确认 `GET /v1beta/runtimes` 清零。

---

## 8. 实施交付与 `bero` 生产真机验收记录（2026-12-27）

### 8.1 交付提交清单

| 阶段 | 提交 | 核心交付 |
| :--- | :--- | :--- |
| 阶段 1 | `332f80f` | `colab_rest` 独立凭据槽位、强 `google_sub` 主体校验、活跃租约换号锁、默认本地解绑不连坐 Drive、旧入口收口与回归测试（`tests/gpu/test_colab_rest_phase1_auth.py`） |
| 阶段 2 | `31c3599` | 历史租约安全通道归类、`GoogleColabProvider` 显式路由与冲突拒绝、`expireTime` 解析与续签、`MCPGPUExecutor` / `Native SSH` / L0+L1 保活、`proxy_host_hash` 双端巡检与外部接管去重（`tests/gpu/test_colab_rest_phase2_runtime.py`） |
| 阶段 3 | `8e4e174` | Alembic 迁移 `0022_colab_rest_quota_events`、幂等配额账本与渐进 429 冷却、REST 专属抢卡与预算控制、跨通道会话冲突 `409 NATIVE_ACTIVE`、自动恢复恒回退 CLI（`tests/gpu/test_colab_rest_phase3_quota_retry.py`） |
| 阶段 4 | `f244076` | Web UI（账号管理、Native 启动页通道切换、独立 REST 抢卡与配额设置）、`StudioClient` / `ccs` CLI（`--channel cli\|rest`、`ccs native quota`） / MCP 工具同步与文档更新（`tests/test_colab_rest_phase4_client_mcp.py`、`web/tests/colab-rest-channel.test.mjs`） |
| 真机验收 P0 修复 | `5cc9b37` | 修复 REST `inspect()` 在 `reclaim_check` 时回写令牌触发乐观锁 `stale` 导致正常停机卡死的缺陷，并补齐回归测试 |

### 8.2 `bero` 真机验收结果（镜像 `colab-gpu-studio:v0.6.0-5cc9b37`，Alembic `0022_colab_rest_quota_events`）

测试环境：单算力 Pro 账号（`十五（黑五99刀pro）`，余额 `200.0 CU`）+ 独立 Drive 存储账号（`drive账号`），规格 `Tesla T4 · SHAPE_STANDARD`。

| 验收项 | 结果 | 实测证据 |
| :--- | :--- | :--- |
| 双凭据授权与只读探活 | 通过 | `colab`（CLI）与 `colab_rest`（REST）均为 `healthy`，`google_sub_group` 与脱敏邮箱强一致，CLI 余额实时采样 `200.0 CU`，只读探活不消耗创建配额 |
| REST 启动、配额记账与 Native SSH | 通过 | `ccs native start --gpu T4 --channel rest --storage local --wait`：REST 分配 **1.4s**（就绪 5.6s）、`Native SSH`（`/colab/ssh` + 3 枚主机公钥）**4.5s**、冷启至 ComfyUI 就绪总耗时 **2m53s**；`colab_rest_quota_events` 幂等落库 `succeeded` 1 条，`ccs native quota` 显示 `window_4h_succeeded=1 / attempts=1` |
| 跨通道会话冲突与 Provider 护栏 | 通过 | REST 会话活跃期间发起 `--channel cli` 启动被拒绝返回 `409 NATIVE_ACTIVE`；CLI Provider 收到 REST 租约抛出 `ColabError(colab_channel_mismatch)` |
| 跨通道孤儿巡检 & 外部接管去重 | 通过 | 运行期 CCU 实时观测到 `assignments=1`、`live_rate=1.32 CU/h`，零新增孤儿告警；`GET /api/gpu/native/external-runtimes` 返回 `items: []`（`proxy_host_hash` 去重生效） |
| 端到端出图 & Drive 自动同步 | 通过 | `Anima Chosen Irises 胶片颗粒插画.json` 拉取 5 个模型（61.7s，全部 SHA-256 校验）并在 T4 推理出图（`768×1024`，12 步，48.7s），1.05 MB PNG 自动同步至 Drive 图库（`errored_files=0`） |
| L0 / L1 保活 & 代理 Token 续签 | 通过 | L0 `keepalive_active_lease` 返回 `ok=True, tfe=skipped, proxy=ok` 并持久化；L1 Jupyter `1+1` kernel exec 返回 `ok=True, kernel_exec=ok`；`GET /v1beta/runtimes/{id}` 成功刷新令牌并顺延 `proxy_token_expires_at`（`proxy_host_hash` 不变） |
| 正常停机 & 双端清零 | 修复后通过 | 热更 `5cc9b37` 后 4 秒内完成正常停机清理（`delete_attempts=1`、`remote_delete_source=cleanup_provider_confirmation`），`gpu_leases` / `gpu_instances` 归零，远端 `GET /v1beta/runtimes` 与 `GET /tun/m/assignments` 双端均返回 `[]`，`release_unverified=False` |

> **单算力号环境豁免说明**：因 `bero` 仅持有 1 个有效算力账号且 Drive 绑定在独立存储账号，跨 Google 账号串号绑定实测、多算力号 LRU 轮转及在线解绑 REST 对同账号 Drive 的隔离验证已在阶段 1/3 离线自动化测试中完整覆盖，本次真机验收跳过上述破坏性/多号场景以避免重复授权。

### 8.3 真机验收捕获的 P0 缺陷与修复复盘（`5cc9b37`）

- **现场现象**：向运行中的 REST T4 发起常规停止（`ccs instances stop`）后，Drive 同步已排空（`native_sync_drained_at` 已写入），但实例持续停留在 `releasing`、任务停留在 `cleaning_up` 且 `delete_attempts=0`。
- **根因定位**：`Scheduler._inspect_runtime()` 先持有 `lease_snapshot`（带 `version=N`），随后调用 `provider.inspect(handle)`（传入 `inspection_lease_id`）。CLI 分支在 `reclaim_check=True` 时保持严格只读，而 REST 分支的 `inspect()` 每次都会回写 `encrypted_proxy_token` 与 `proxy_token_expires_at`，使数据库中的 `lease.version` 自增为 `N+1`；随后的 `apply_runtime_inspection()` 乐观锁校验 `lease.version != lease_snapshot.get("version", 0)` 恒定失败返回 `stale`，导致 `_cleanup()` 在进入 `provider.delete()` 前无限提前返回。
- **修复措施**：
  1. [colab.py](../../api/app/gpu/colab.py)：REST 分支 `inspect()` 在 `reclaim_check=True` 时严格保持只读（禁止调用 `_persist_lease_patch`），且已 `allocation_confirmed=True` 时跳过多余的 Operation 查询；非 `reclaim_check` 场景仅在令牌缺失或临期（≤300s）时刷新持久化。
  2. [scheduler_core.py](../../api/app/gpu/scheduler_core.py) 与 [native_health.py](../../api/app/gpu/native_health.py)：`_inspect_runtime()` 与 `runtime_deleted()` 显式透传 `allocation_channel` 与 `inspection_lease_id`。
  3. [test_colab_rest_phase2_runtime.py](../../tests/gpu/test_colab_rest_phase2_runtime.py)：新增 `test_rest_reclaim_inspect_is_readonly_and_does_not_stale_scheduler_inspection` 回归测试（相关 40 项 pytest 与 ruff 检查全绿），并在 `bero` 部署 `colab-gpu-studio:v0.6.0-5cc9b37` 完成正常停机与双端清零闭环验证。
