# 原生 ComfyUI「连接配置」与 Native SSH 传输层设计方案

> 状态：**最终设计稿（待实现与验收）**
>
> 日期：2026-12-05
>
> Native SSH 要求通过 CLI 隧道授权的 Colab 账号，并在准入时确认剩余 CU 大于 0。方案包含独立中继、逐请求认证、会话代次校验、有限的启动重试预算和 SSH 主机公钥绑定。

---

## 1. 背景、痛点与实测观察边界

### 1.1 现有方案的痛点

当前原生 ComfyUI（见 [NATIVE_COMFYUI.md](../NATIVE_COMFYUI.md)）在数据通道上强制依赖 Cloudflare Named Tunnel + Zero Trust Access：

1. **配置门槛高**：用户需额外准备 Cloudflare 托管域名、开通 Zero Trust（通常需要外币卡/PayPal）、手动创建 Named Tunnel、配置 Public Hostname、创建 Access Service Token 与 Self-hosted Application。
2. **第三方隧道特征风险**：Colab VM 初始化需下载并常驻运行 `cloudflared`（[native_runtime.py](../../api/app/gpu/native_runtime.py#L794-L810)、[native_runtime.py](../../api/app/gpu/native_runtime.py#L1373-L1386)），具有明显的第三方内网穿透特征。
3. **第三方中继限制**：Cloudflare 免费套餐限制单次请求上传体积（约 100 MB），且 BIC/WAF 曾导致代理请求 403，需要在网关改写 UA（[native_proxy.py](../../api/app/native_proxy.py#L643-L649)）。

### 1.2 实验观察记录（与产品承诺严格区分）

Google 官方 `google-colab-cli`（本项目 `requirements.lock` 已引入 `0.8.0`）通过 `wss://<proxy_url>/colab/ssh` 桥接 Colab VM 内置 `/usr/sbin/sshd`，原生支持 VS Code Remote-SSH 与标准 `ssh -L`（SSH `direct-tcpip`）端口转发。

2026-12-05 已在 `bero` 服务器使用单个 **Colab Pro（CLI 隧道凭证）账号 + Tesla T4（15360 MiB）** 完成一次独立 POC 验证（测试后已释放，`remaining_assignments=0`）：

| 实验观测项 | 单次 Pro/T4 观测结果 | 工程启示 |
| --- | --- | --- |
| T4 分配与内置 `sshd` | 分配耗时 `3.18s`，VM 默认运行 `/usr/sbin/sshd -D -e`，未禁 `AllowTcpForwarding` | VM 侧无需安装 `sshd` 或 `cloudflared` |
| `/colab/ssh` 握手（双栈 vs IPv4） | 未强制 IPv4 时首次握手 20s 超时；强制 IPv4 后稳定连通（WS `962ms` + SSH `1037ms`） | 直连场景复用 [mcp.py](../../api/app/gpu/mcp.py#L51-L60) 的 IPv4 策略，并设独立超时与重试 |
| 纯 Python 转发（`asyncssh + websockets`） | `127.0.0.1:0 -> 127.0.0.1:8188` 转发模拟 `aiohttp` 服务成功 | Docker 镜像无需 `openssh-client`，零子进程 |
| HTTP 延迟与并发 | 串行 10 次 `/system_stats` RTT `169.7–374.0ms`（均 `191.3ms`）；20 并发 `20/20` 成功（`355.9ms`） | 单条 SSH 通道可支撑并发前端资源加载 |
| 上传 / 下载与 WS | 20 MiB 下载 `5.13 MiB/s`、10 MiB 上传 `3.60 MiB/s`、2 MiB 二进制 WS 往返 `1350ms`（均通过 SHA256/逐字节校验） | 可承载出图、上传及 `/ws` 潜空间预览 |
| 并发 `/colab/ssh` 限制 | 在该 Pro 运行时上第 2 条连接立即返回 `HTTP 429 {"error":"already-active-session"}` | CLI 说明上限随档位变化。Studio 对每个运行时持有一条连接 |
| Token 刷新与重连 | `/tun/m/assignments` 签发新 3600s token；关闭旧连接 `0.3s` 后立即重连成功（全程 `2.07s`） | 支持断连快恢复与空闲窗口平滑切线 |

> 该次 Pro/T4 实验验证了基础传输与吞吐。Token 到期、API 重启、建连与停止并发、同一租约域内复用和旧 CF 会话升级按 §10 验收。0 CU 和 v1beta 账号按准入拒绝场景验收。

---

## 2. 总体架构与核心不变量

### 2.1 双模式架构与网络边界

```mermaid
flowchart TB
    Client["浏览器 / SillyTavern / API 客户端"]
    RevProxy["公网反向代理 (Nginx / Caddy)<br/>仅转发至 api:8788"]

    subgraph ApiProc["api 容器 (单进程独占 Native SSH 隧道所有权)"]
        PubPort["8788 (映射到宿主机)<br/>Studio API + NativeGateway"]
        IntPort["18789 (独立监听，Compose 不发布)<br/>控制面路由白名单 + 逐请求 HMAC"]
        Mgr["ColabSshTunnelManager<br/>单飞共享建连 · 代次 Fencing<br/>Host Key Pinning · 周期对账"]
    end

    Worker["worker / watchdog 容器<br/>(httpx.Auth 逐请求动态签名)"]

    subgraph ModeSSH["模式 A: Native SSH (新部署默认)"]
        ColabSSHD["Colab VM 内置 sshd<br/>wss://&lt;proxy_url&gt;/colab/ssh"]
    end

    subgraph ModeCF["模式 B: Cloudflare Tunnel (存量默认保留)"]
        CFEdge["Cloudflare Zero Trust Edge<br/>Access Service Auth"]
        CFDaemon["Colab VM 内 cloudflared"]
    end

    Comfy["Colab VM 内 ComfyUI<br/>127.0.0.1:8188"]

    Client -->|"HTTPS / WS"| RevProxy --> PubPort
    PubPort -->|"Native SSH: 进程内直连 127.0.0.1:port"| Mgr
    Worker -->|"Native SSH: Docker 内网 api:18789"| IntPort --> Mgr
    Mgr -->|"SSH direct-tcpip over WS (IPv4 + HostKey Pin)"| ColabSSHD --> Comfy

    PubPort -.->|"CF Tunnel: 公网 HTTPS + CF-Access"| CFEdge
    Worker -.->|"CF Tunnel: 公网 HTTPS + CF-Access"| CFEdge
    CFEdge -.-> CFDaemon -.-> Comfy
```

### 2.2 核心不变量

1. **单 API 进程单会话所有权**：首版明确仅支持**单 `api` worker 进程**（与当前 `uvicorn app.main:app` 单进程及 `PortListenerManager` 一致）。全系统仅由该 `api` 进程的 `ColabSshTunnelManager` 对每个 `lease_id` 持有唯一 `/colab/ssh` 连接；`worker`/`watchdog` 绝不直连 `/colab/ssh`。
2. **独立监听与逐请求认证**。中继默认监听容器的 `0.0.0.0:18789` 或本机的 `127.0.0.1:18789`，Compose 不发布该端口。认证和路由白名单按 §5.2 执行。
3. **软排空与强制断流严格分离**：
   - `native_draining=True`（软排空）**保持 SSH 隧道存活**，仅拒绝新的写入请求，允许既有 ComfyUI 队列、Drive VFS 上传与 `watchdog` 探测平稳完成；
   - 域转出、强停或租约终止时切断对应的 SSH 会话。会话由持久化的租约 ID、域代次和原生 bootstrap job ID 共同标识。旧会话的关闭通知和墓碑仅作用于该会话。
4. **全路径模式固化与互斥**：普通启动（`_admit_locked`）、域转入（[transfer.py](../../api/app/gpu/transfer.py)）、自动恢复（[recovery.py](../../api/app/gpu/recovery.py)）以及配置保存/清除（`PUT/DELETE /setup`）全部在 `dispatch_lock` 下复核并固化 `native_connection_mode`。历史缺失该字段的 `job`/`lease` 一律固定视为 `"cloudflare_tunnel"`；域转出至创作域时清理旧模式与旧主机公钥。
5. **端到端身份绑定（Fail-Closed）**：
   - 校验 `proxy_url` 必须属于受信任 Colab 代理域白名单且走标准 CA 校验的 HTTPS/WSS；
   - 通过 §4.3 的完整控制面状态链路绑定该会话的 `sshd` 主机公钥。SSH 握手必须通过 `known_hosts` 校验。
   - 远端 `/studio_native/state` 必须返回匹配的 `lease_id`；`model_channel` 两端严格按同一个 `lease["native_connection_mode"]` 派生。

---

## 3. 配置模型与向后兼容策略

### 3.1 配置项定义

修改 [config.py](../../api/app/config.py) 与 [native_config.py](../../api/app/gpu/native_config.py)：

| 配置项 | DB 字段（`settings: native-setup:<owner>`） | 环境变量 | 允许值 | 默认值 |
| --- | --- | --- | --- | --- |
| 连接方式 | `connection_mode` | `NATIVE_COMFY_CONNECTION_MODE` | `"native_ssh"` / `"cloudflare_tunnel"` | 见 §3.2 兼容规则 |
| 原生网页域名 | `native_comfy_url` | `NATIVE_COMFY_URL` | 独立 HTTPS 或本机 `.localhost`（可留空） | `""` |
| ComfyUI 版本 | `native_comfy_commit` | `NATIVE_COMFY_COMMIT` | 40 位官方 Commit SHA | `RECOMMENDED_COMFY_COMMIT` |
| CF 内部隧道域名 | `native_comfy_backend_url` | `NATIVE_COMFY_BACKEND_URL` | 仅 `cloudflare_tunnel` 必填 | `""` |
| CF Access 凭据 | `access_client_id` / `encrypted_access_client_secret` | `NATIVE_COMFY_ACCESS_FILE` | 仅 `cloudflare_tunnel` 必填 | `""` |
| CF Tunnel Token | `encrypted_tunnel_token` | `NATIVE_COMFY_TUNNEL_TOKEN_FILE` | 仅 `cloudflare_tunnel` 必填 | `""` |
| 内部中继监听端口 | — | `STUDIO_INTERNAL_RELAY_PORT` | `1024–65535`（设为 `0` 禁用） | `18789` |
| 内部中继基址（可选） | — | `STUDIO_INTERNAL_RELAY_URL` | 覆盖自动发现地址（如 `http://api:18789`） | 自动发现（见 §5.3） |

### 3.2 存量部署兼容推断规则

`native_config.resolve()` 解析 `connection_mode` 的严格顺序：

1. 若 DB 记录存在且包含合法 `connection_mode` → 使用 DB 值（`source = "encrypted_database"`）；
2. 否则若环境变量 `NATIVE_COMFY_CONNECTION_MODE` 非空且合法 → 使用环境变量（`source = "environment"`）；
3. 否则若检测到**存量 Cloudflare 配置**（老 DB 记录无 `connection_mode` 但含 `native_comfy_backend_url`，或 `.env` 配置了 `NATIVE_COMFY_BACKEND_URL` / `NATIVE_COMFY_TUNNEL_TOKEN_FILE`）→ **自动保持 `"cloudflare_tunnel"`**（`source = "inferred_legacy"`）；
4. 否则（全新部署）→ 默认 **`"native_ssh"`**（`source = "default"`）。

在 `native_ssh` 模式下，若 `native_comfy_commit` 未显式设置，默认采用内置 `RECOMMENDED_COMFY_COMMIT`（`source = "default"`）。

### 3.3 `save_setup()` 与 `clear_setup()` 锁保护

- **配置保存（`PUT /api/gpu/native/setup`）**：
  - 在 `dispatch_lock` 下检查：若目标 `connection_mode` 与当前生效 `connection_mode` 不同（或 `cloudflare_tunnel` 下 CF 凭据变更），且存在活跃原生租约、未终态原生启动任务、或正在转入原生域的实例（复用完整活跃检查，而非仅查 `active_lease`），一律拒绝 `409 NATIVE_SETUP_LOCKED`。
  - 切到 `native_ssh` 保存时保留历史 CF 加密凭据。Native SSH 就绪和准入校验仅解析本模式所需配置，保存的 CF 凭据解密错误在 CF 配置检查中报告。
- **配置清除（`DELETE /api/gpu/native/setup`）**：
  - 在 [native_config.py:669](../../api/app/gpu/native_config.py#L669) 的 `clear_setup()` 中，同样对比清除前后生效的 `connection_mode`（`current.connection_mode != fallback.connection_mode`）以及 CF 凭据变化；任一变化且存在活跃原生会话/转入任务时，返回 `409 NATIVE_SETUP_LOCKED`。

---

## 4. `ColabSshTunnelManager` 详细设计（新增 `api/app/gpu/native_ssh.py`）

### 4.1 依赖与打包

- [pyproject.toml](../../pyproject.toml) 新增纯 Python 依赖 `asyncssh>=2.21,<3`（同步更新 `requirements.lock`）。
- [Dockerfile](../../Dockerfile) 不安装 `openssh-client`，不派生外部子进程（保持 `pids_limit: 128` 安全余量）。
- 导入 `asyncssh` 时局部过滤 `cryptography>=50` 触发的 `DSA is deprecated` 告警。

### 4.2 单飞共享建连与启动截止时间

```python
@dataclass
class SshTunnelEntry:
    session_ref: NativeSshSessionRef  # §4.5 的持久化会话标识
    owner_id: str
    account_id: str
    local_port: int
    created_at: float
    token_expires_at: float
    ws: Any
    conn: Any
    listener: Any
    pump_tasks: tuple[asyncio.Task, asyncio.Task]
    closed_event: asyncio.Event

@dataclass
class SshTunnelAttemptState:
    session_ref: NativeSshSessionRef
    task: asyncio.Task          # 共享单飞后台建连任务，不随单次 HTTP 轮询取消
    status: str                 # "connecting" | "ready" | "retryable_error" | "terminal_error"
    error_code: str | None = None
    error_message: str | None = None
    http_status: int | None = None
    updated_at: float = 0.0
```

- `ensure_tunnel(repo, session_ref, *, wait_timeout=6.0)` 先校验当前会话及强制断流状态，再返回健康隧道或复用该会话唯一的后台建连任务。调用方用 `asyncio.shield()` 等待最多 6 秒，超时返回 `pending`，共享握手继续执行。
- 后台单轮上限为 25 秒，覆盖凭据刷新、WS 握手、SSH 握手和退避。单次 WS 上限 10 秒，SSH 上限 8 秒，每轮最多退避重试两次（0.8 秒、2 秒），401 的强制刷新仅重试一次。超出单轮预算返回 `retryable_error`，保留最近一次具体错误码。终态错误立即上报。
- 首次就绪使用独立的 **60 秒累计预算**。scheduler 在首次探测前将 `native_proxy_wait_started` 持久化，取该时间加 60 秒与既有 job / lease 截止时间中的最早值。进程重启、轮询及新一轮握手沿用同一截止时间。API 针对未就绪会话从 DB 读取同一截止时间，凭据刷新、握手、健康探针及其重试均受剩余预算约束。预算耗尽时取消该启动会话的握手，保留最后一个结构化原因，按 §6.5 清理。
- 已就绪会话遇到暂时断线，后续访问可在会话仍有效时触发受限重连。返回可重试错误或由浏览器重建 WS，已发出的写请求沿用既有幂等和结果核对机制。终态身份错误关闭对应转发并上报，实例由现有停止、隔离及回收流程处理。

### 4.3 Colab 握手与 SSH 主机密钥绑定

1. **代理目标白名单校验**：
   - 在发起 WS 握手前，校验 `proxy_url` 必须为 `https://`，且主机名匹配受信任 Colab 代理后缀（如 `.prod.r.colab.dev` / `.colab.googleusercontent.com`，支持离线测试注入本地 mock），拒绝任意外部/内网主机（防 SSRF）。
   - 使用系统默认 CA 校验 TLS 证书，拒绝握手重定向。按 [Colab CLI 的握手契约](https://github.com/googlecolab/google-colab-cli/blob/v0.8.0/docs/06_ssh_access.md#behavior) 构造 `/colab/ssh` 请求并发送临时公钥、代理 token 与客户端标识。直连 IPv4 策略复用 [mcp.py](../../api/app/gpu/mcp.py#L51-L60)，本地只转发至 VM 的 `127.0.0.1:8188`。
2. **可信控制面主机密钥采集与绑定**：
   - [native_runtime.py](../../api/app/gpu/native_runtime.py) 在新启动及已启动进程复用路径上，从 VM 读取 `/etc/ssh/ssh_host_*_key.pub`。只接受受支持类型的公开密钥，最多 4 条、总长 ≤ 4 KiB。将 `ssh_host_pubkeys` 交给 [runtime_worker.py](../../api/app/gpu/runtime_worker.py#L3597) 写入最终 `status.json`。`native-ready.json` 可携带同一证据供诊断。
   - [runtime_worker._status()](../../api/app/gpu/runtime_worker.py#L163) 的状态合并、[build_poll_code()](../../api/app/gpu/mcp.py#L386) 的状态白名单以及 [MCPExecutor.poll()](../../api/app/gpu/mcp.py#L1537) 的 `evidence` 白名单都保留该字段。
   - [scheduler.py](../../api/app/gpu/scheduler.py#L1694) 校验执行 ID、当前会话标识及公钥格式，使用带会话条件的更新将公钥写入租约，再调用 `probe_ready()`。同一会话的公钥不可变，换代后按新 bootstrap 重新采集。
   - `ColabSshTunnelManager` 建连时构造内存 `known_hosts`：将 `lease["ssh_host_pubkeys"]` 组装为 `colab-runtime <type> <b64>` 交由 `asyncssh.import_known_hosts(...)` 校验。
   - **Fail-Closed 原则**：若 `lease["ssh_host_pubkeys"]` 缺失或校验失败，立即返回终态错误 `NATIVE_SSH_HOSTKEY_MISMATCH` / `NATIVE_SSH_HOSTKEY_MISSING`，**绝不回退到 `known_hosts=None`**。
3. **凭据与密钥脱敏**：
   - 每次建连在内存生成一次性临时 `ed25519` 客户端密钥对（不落盘）；
   - 任何异常日志、事件记录与 HTTP 错误响应均严格脱敏，绝不输出 `proxy_token`、查询串完整 URL 或私钥材料。

### 4.4 错误分级与处理

| 上游状态 / 异常 | 状态分级 | 错误码 | 调度层 / 网关行为 |
| --- | --- | --- | --- |
| `HTTP 403` | **`terminal_error`** | `NATIVE_SSH_FORBIDDEN` | 权限被拒（常见于账号档位/策略限制），开机阶段**立即失败并进入释放清理**，提示检查账号额度或切回 Cloudflare Tunnel |
| `HTTP 404` | **`terminal_error`** | `NATIVE_SSH_UNSUPPORTED` | 当前运行时未开放 `/colab/ssh`，开机阶段**立即失败并进入释放清理**，提示切回 Cloudflare Tunnel |
| 主机密钥缺失或不匹配 | **`terminal_error`** | `NATIVE_SSH_HOSTKEY_MISSING` / `NATIVE_SSH_HOSTKEY_MISMATCH` | 安全校验失败，立即终止启动并清理 |
| `HTTP 429` | **`retryable_error`** | `NATIVE_SSH_SESSION_LIMIT` | 在预算内清理本地残留句柄后退避重试。若响应携带 `limit`，错误提示使用返回值 |
| `HTTP 401` | **`retryable_error`** | `NATIVE_SSH_AUTH_REFRESH` | 强制 `force_refresh=True` 刷新 `proxy_token` 后重试 1 次 |
| `HTTP 502` / 握手超时 | **`retryable_error`** | `NATIVE_SSH_TRANSIENT` | 运行时 `sshd` 刚启动或网络抖动，退避重试 |

### 4.5 软排空、强制断流与会话代次

1. **禁止在软排空时断流**：
   - 租约进入 `native_draining=True` 但仍处于 `state in {"active", "idle"}`、未 `force_stop` 且未 `transferring` 时，**允许**继续使用和按需重连 SSH 隧道，确保进行中的 ComfyUI 任务、Drive VFS 写入与 `watchdog` 探测顺利收尾。
2. **强制断流条件**：
   - 租约状态变为 `releasing` / `deleting` / `deleted` / `quarantined`；
   - 或实例进入域转出 `transferring`（`from_pool == "native"`）；
   - 或实例已进入 `releasing` / `deleted` / `quarantined`，或租约/实例已有 `force_stop=True`。普通手动停止可能先更新实例状态。
   - 启动阶段确定失败时，先将该次 bootstrap 标记为进入清理，再关闭其会话。正常软排空期间保留通道供队列和 Drive 同步收尾。
3. **会话标识与关闭语义**：
   - `NativeSshSessionRef` 由持久化的 `lease_id`、`domain_generation` 和 `native_bootstrap_job_id` 组成。沿用实例域转移的 `domain_generation`，首次进入且历史无代次时取 0。同域 bootstrap 重试使用新的 job ID。同一租约的域转出再转入及同域重试均得到新会话标识。
   - 建连与关闭共用每租约的锁。状态变更提交后发送 `close_lease(session_ref)`，它按完整标识取消该次建连、关闭监听器及两端连接，并记录该会话的短时关闭标记。重复和迟到通知幂等。新会话开始握手前等待管理器确认同一运行时的旧连接已关闭。
   - 在返回现有端口、开始握手、发布新端口前回查 DB，确认会话标识仍匹配且可转发。发布前与关闭操作在同一租约锁内复核。DB 里的会话与状态是最终依据，API 重启或短时关闭标记到期后仍须执行相同校验。
4. **周期对账补偿**：
   - API 每 20 秒核对所有已发布连接和未完成建连任务。租约消失、会话换代或进入强制断流状态时关闭对应旧会话，补偿关闭通知丢失。关闭通知可用时，直接触发断流。
5. **3600s Token 刷新策略**：
   - 接近 TTL（如 `now >= token_expires_at - 480`）时，仅在同时确认 `/queue` 空闲、`active_writes` 为空且当前无活跃浏览器上传/生成流时才主动切线刷新 token；若正在执行任务或上传，绝不主动打断，由断流后的被动重连或任务结束后再切线。

---

## 5. 独立中继与逐请求动态签名

### 5.1 独立内网监听服务（不共用公网 `8788`）

- 在 [main.py](../../api/app/main.py#L91-L122) `lifespan` 中，随 `api` 启动一个独立的轻量内部 ASGI 服务器（复用现有 `PortListenerManager` 的 `uvicorn.Server` 嵌入式启动模式）：
  - **Docker 环境**（检测到 `/.dockerenv` 或显式配置）：监听 `0.0.0.0:${STUDIO_INTERNAL_RELAY_PORT:-18789}`。[Compose 示例](../../docker-compose.example.yml) 只发布 Studio 的 `8788`。默认 Docker bridge 允许宿主机和同一网络内的容器访问中继端口。公网反代的 upstream 只配置 `8788`，部署验收从公网入口确认中继路由不可达。中继对所有来源执行相同的认证。[Docker bridge 网络文档](https://docs.docker.com/engine/network/drivers/bridge/#overview)
  - **本机非 Docker 多进程部署**：强制仅绑定 `127.0.0.1:${STUDIO_INTERNAL_RELAY_PORT:-18789}`。
  - `STUDIO_INTERNAL_RELAY_PORT=0` 时关闭中继监听和地址公告，仅支持 §6.1 的单进程调用路径。

### 5.2 收窄路由白名单 + 逐请求防重放 HMAC

内部路由统一以 `/_internal/native-ssh/{lease_id}/{domain_generation}/{native_bootstrap_job_id}` 为前缀，使 §4.5 的会话标识随路径一起签名。

| 路由后缀 | 允许方法 | 用途 |
| --- | --- | --- |
| `/ensure` | `POST` | 查询或触发共享建连。返回 `ready`、`pending`、`retryable_error` 或 `terminal_error`，附错误码及可展示的脱敏原因 |
| `/close` | `POST` | 幂等关闭指定会话，成功或已关闭均返回 204 |
| `/proxy/{subpath:path}` | 仅白名单匹配 | 转发控制面 HTTP 请求。隧道未就绪时返回结构化 503，调用方按自身截止时间处理 |

**`/proxy/` 控制面路由白名单**：
- `GET`: `/system_stats`、`/queue`、`/studio_native/state`、`/studio_native/plugin-telemetry`、`/studio_native/models/inventory`、`/studio_native/models/prepare/{id}`、`/object_info`、`/object_info/{node}`、`/models/{category}`、`/manager/queue/status`、`/v2/manager/queue/status`
- `POST`: `/studio_native/index`、`/studio_native/models/catalog`、`/studio_native/models/prepare`、`/studio_native/models/restore`、`/v2/manager/reboot`、`/manager/reboot`、`/free`

中继保留对应路由所需的模型通道与重启操作头，并为 VM 请求生成与其目标一致的 `Host` 和 `Origin`。中继认证头、客户端 Cookie 与任意转发头均在转发前移除。

**逐请求动态签名（`httpx.Auth` 实现，彻底解决固定 `headers` 复用冲突）**：
- 新增 `InternalRelayAuth(httpx.Auth)`，在 `auth_flow(request)` 中对**每一次实际发出的 HTTP 请求**动态计算并注入请求头：
  - `X-Studio-Internal-Ts`: 当前 Unix 秒级时间戳
  - `X-Studio-Internal-Nonce`: 16 字节随机 hex
  - `X-Studio-Internal-Auth`: `HMAC-SHA256(key=ENCRYPTION_KEY, msg=f"native-ssh-relay:v1\n{method}\n{path}\n{query}\n{sha256(body)}\n{ts}\n{nonce}")`
- 服务端校验：
  1. `|now - ts| <= 30s`；
  2. 对照签名使用实际发出的原始路径、查询串和请求体字节。按控制面请求体上限读取并计算 `sha256(body)`，用 `hmac.compare_digest` 核对签名。
  3. 签名通过后原子检查并记录 `(ts, nonce)`，至少保留到 `ts + 30s`。表满时拒绝请求，避免提前驱逐尚在有效窗口的条目。
  4. `/ensure` 和 `/proxy` 只接受 DB 中当前且可转发的 Native SSH 会话。软排空按 §2.2 放行既有监测和收尾操作。
  5. `/close` 使用独立状态规则。当前会话仅在 DB 已提交强制断流或启动清理状态后可关闭，仍正常可用则返回 409。已换代或租约已删除时只清理匹配旧标识的本地连接和任务，随后返回 204。

### 5.3 零 Compose 改动的地址自动发现

- `api` 在内部监听启动成功后，把实际端口、Docker 地址、本机回环地址及启动时间原子写入共享卷 `settings.data_dir / ".internal-relay.json"`。
- `worker` / `watchdog` 解析顺序：
  1. 显式 `STUDIO_INTERNAL_RELAY_URL`；
  2. `.internal-relay.json` 中记录的地址（Docker 环境优先 `docker_url`，本机优先 `loopback_url`）；
  3. 回退 `http://api:18789` / `http://127.0.0.1:18789`。

---

## 6. 全路径代码协同改造清单

### 6.1 `api/app/gpu/native.py` 与 `api/app/native_model_api.py`

- **按调用方解析传输**：
  - 保留 `backend(repo, owner)` 的 Cloudflare 兼容接口。共享目标类型 `NativeBackendTarget` 含基址、固定头、`httpx.Auth`、模式和会话标识。
  - API 异步请求在主事件循环 `await ensure_tunnel(...)`，直接访问回环端口。`/status` 在线程池读取 DB 快照，回到异步 handler 后再解析隧道。遥测、工作流和其他异步控制面请求走同一解析路径。
  - API 内同步调用（如 `native_restart.submit()` 的预检查）在线程池中走当前进程的回环中继，以 `InternalRelayAuth` 为每次请求签名。API 单进程运行且明确关闭中继时，线程池通过 `asyncio.run_coroutine_threadsafe()` 向 API 主事件循环提交端口查询。线程在等待期间不得持有调度锁，等待超时按 §4.2 处理。多进程部署若缺少中继，预检报告配置失败。
  - `worker` 和 `watchdog` 通过 §5.2 中继地址的 `/proxy` 路径访问，逐请求传递 `InternalRelayAuth`。调用点包括 `ready()`、`protect_lease()`、`busy_state()`、`sync_plugins()`、重启和恢复。所有内部 HTTP 客户端显式关闭环境代理和重定向。
- **`model_channel()` / `model_channel_for()` 绑定租约模式**：
  - 统一接受 `lease` 或 `connection_mode`；解析当前租约的 `native_connection_mode`（历史缺字段固定视为 `"cloudflare_tunnel"`）：
    - `"cloudflare_tunnel"`：`HMAC(tunnel_token, "native-models:" + lease_id)`；
    - `"native_ssh"`：`HMAC(ENCRYPTION_KEY, "native-models-ssh:" + lease_id)`；
  - 同步更新 [native_model_api.py:62-67](../../api/app/native_model_api.py#L62-L67)，将 `lease` 的模式透传给 `model_channel_for()`，确保 `api`、`worker`、`recovery` 与 Colab VM 侧完全一致。
- **结构化就绪探针 `probe_ready(repo, owner, lease=None)`**：
  - `cloudflare_tunnel`：保持现有 7 路并发探针（5 路无凭据 Access 校验 + `/system_stats` + `/studio_native/state`）；
  - `native_ssh`：
    1. 检查 `lease.get("ssh_host_pubkeys")` 已由控制面回传（缺失时返回 `terminal_error: NATIVE_SSH_HOSTKEY_MISSING`）；
    2. 调用 §5.2 的 `POST /ensure`。服务端最多等待 6 秒，客户端最多等待 8 秒，两者均服从剩余启动预算。原样传回四种结构化状态及错误码。调度器保留最近一次具体可重试错误，并在累计截止前继续探测。
    3. 建连就绪后，通过带 `InternalRelayAuth` 的客户端在剩余预算内并发请求 `/system_stats` 与 `/studio_native/state`。状态响应须明确返回匹配的 `lease_id`。`protect_lease()` 也执行同样的身份校验，缺失或不匹配按状态未知处理。
  - 保留 `ready_for()` 兼容接口（内部委托 `probe_ready()`），供历史测试兼容；调度器主路径调用 `probe_ready()` 处理终态快速失败。

### 6.2 全入口模式固化与启动凭据

| 入口路径 | 涉及文件 | 改造动作 |
| --- | --- | --- |
| 普通原生启动及待命重试 | [native.py](../../api/app/gpu/native.py#L522-L786)、[scheduler.py](../../api/app/gpu/scheduler.py) | 在 `dispatch_lock` 下解析并固化模式到 job 的 `execution_policy` 和 `snapshot`。创建或认领租约时写入同一模式、域代次以及本次 `native_bootstrap_job_id`，随后才提交 VM bootstrap |
| 创作域 → 原生域 | [transfer.py](../../api/app/gpu/transfer.py#L233-L273) | 按目标模式复核账号资格。在域转入事务内将模式和本次会话标识一起固化到 bootstrap job 与租约，随后启动 VM 服务 |
| 原生域 → 创作域 | [transfer.py](../../api/app/gpu/transfer.py) | 提交转出及 `native_ready=False` 后，关闭转出前的完整会话标识。转出完成后清除租约上的旧模式和主机公钥 |
| L3 自动恢复 | [recovery.py](../../api/app/gpu/recovery.py) | 在恢复计划快照记录源会话模式。恢复 bootstrap 继承它并执行该模式的准入规则，随后按普通启动写入新租约 |
| 历史 job / lease | 全模块统一 `resolve_lease_connection_mode()` | 升级前缺少模式字段的记录视为 `cloudflare_tunnel` |

[`runtime_secrets()`](../../api/app/gpu/native.py#L805) 在 MCP 执行前从 job 和当前租约获取固化模式，校验二者一致，将模式以 `connection_mode` 写入 `native_secrets`。Native SSH 分支跳过 CF Token 的读取、解密和传送。本地模型模式使用固化模式派生 `model_channel`，VM 只接收派生值。Cloudflare 分支沿用既有凭据组装逻辑。

### 6.3 Native SSH 账号准入

手选启动、API 自动开机、自动选账号、分配重试、域转入和 L3 自动恢复共用账号资格检查。Native SSH 要求 Colab CLI 隧道凭证、既有 Drive 授权，以及**已确认大于 0 的 CU 余额**。v1beta 凭据和 CU 余额小于或等于 0 的账号禁止准入。Cloudflare 模式沿用既有的账号资格与 CU 限额检查。 [Colab 使用限制](https://research.google.com/colaboratory/faq.html#limitations)

| 条件 | 资格结果与服务器错误码 |
| --- | --- |
| CLI 隧道凭证、Drive 就绪、成功采样且余额为有限正数 | 可准入。实际 SSH 能力仍由首次握手确认 |
| v1beta 凭证 | HTTP 409，`NATIVE_SSH_CLI_REQUIRED` |
| 成功采样且余额 ≤ 0 | HTTP 409，`NATIVE_SSH_CU_REQUIRED` |
| 余额未采样、过期、采样失败或数据无效 | HTTP 503，`NATIVE_SSH_CU_UNVERIFIED`，提示刷新余额后再试 |

- 预检和前端读取现有 [CU 余额快照](../../api/app/gpu/ccu.py#L377)，无采样错误且采样时间在过去 5 分钟内的记录有效。自动选择先过滤明确不合格的候选，再按现有策略排序。最终选择的账号在新分配请求或域转入提交前，复用 [CU 采样](../../api/app/gpu/ccu.py#L692) 核验一次成功的实时余额。采样在调度/DB 锁外进行，提交前在锁内复核账号、模式和采样版本，任何选中账号变化均重新核验。快照用于预检和候选筛选，实际准入以实时核验为准。
- 手选或域转入失败返回对应错误。自动选卡和分配重试跳过不合格的候选。全部候选确认无正余额时返回 `NATIVE_SSH_CU_REQUIRED`。存在待确认的候选时返回 `NATIVE_SSH_CU_UNVERIFIED`。各入口在这两类失败上均不发起 GPU 分配或域转入。
- 余额门禁作用于新准入。运行中的会话继续由既有 CU 熔断和回收机制管理，断线后重连同一会话沿用 §4.2。

### 6.4 [api/app/gpu/native_runtime.py](../../api/app/gpu/native_runtime.py) 与 [api/app/gpu/mcp.py](../../api/app/gpu/mcp.py)

- `native_runtime.run()`：
  - 读取 `connection_mode = secret.get("connection_mode", "cloudflare_tunnel")`；
  - `native_ssh` 模式下：跳过 `install_cloudflared()`、跳过启动 `cloudflared`、跳过 `wait_for_tunnel()`；`state.json` 记录 `"connection_mode": "native_ssh"`、`"tunnel_binary": None`；`WATCHDOG` 自动跳过 L1 `cloudflared` 守护；
  - 按 §4.3 读取本机 SSH 主机公钥并交给 runtime worker 写入最终状态。
- `runtime_worker.py`、`build_poll_code()` 与 `MCPExecutor.poll()` 按 §4.3 保留最终状态中的公钥字段。

### 6.5 [api/app/native_proxy.py](../../api/app/native_proxy.py) 与 [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py)

- `native_proxy.py`：
  - `NativeGateway` 在 `native_ssh` 模式下异步向 `app.state.native_ssh_tunnels` 获取本地端口；
  - WebSocket 上游 URL 转换由 `url.replace("https://", "wss://", 1)` 改为 `re.sub(r"^http", "ws", url, count=1)`；
  - 既有鉴权、Origin 校验、弱鉴权短码、Manager 路径封禁等安全边界保持不变。
- `scheduler.py`：
  - 在调用 `probe_ready()` 前持久化公钥和 §4.2 的探测起始时间。
  - 终态错误立即进入 `_begin_failure(...)`。累计预算耗尽时返回 `NATIVE_SSH_START_TIMEOUT`，附最后一次结构化错误码。两条路径均关闭该次隧道，新分配的 GPU 走现有释放流程。复用实例走既有失败清理，只有拆除校验通过才可保留为待命实例。
  - [scheduler.py](../../api/app/gpu/scheduler.py#L2890) 按固化模式上报失败。Cloudflare 路径沿用既有超时行为。

---

## 7. API 契约设计

### 7.1 `GET /api/gpu/native/setup`

在既有字段基础上增量扩展（向后兼容）：
- `connection_mode`: `"native_ssh" | "cloudflare_tunnel"`
- `connection_configured`: `bool`（`configured`、`tunnel_configured` 保持同步别名）
- `sources.connection_mode`: `"encrypted_database" | "environment" | "inferred_legacy" | "default"`
- `prerequisites` 新增：
  - `native_ssh_supported` 为本机传输能力布尔值，表示 `asyncssh` 可用且可生成临时 `ed25519` 密钥。
  - `cli_tunnel_ready_accounts` 为支持 CLI 隧道且 Colab 与 Drive 均就绪的账号数。
  - `native_ssh_eligible_accounts` 为当前快照确认满足 §6.3 的账号数。`native_ssh_account_eligibility` 按当前用户的账号 ID 返回资格和原因码，供手选列表、自动开机配置和预检显示。后端执行启动时复核资格。

### 7.2 `PUT /api/gpu/native/setup` & `DELETE /api/gpu/native/setup`

- `PUT` 支持 `connection_mode`；选 `native_ssh` 时 CF 字段均为可选且不覆盖已存 CF 加密凭据。
- `DELETE` 清除 DB 覆写并回退环境变量/默认值；若导致生效 `connection_mode` 或 CF 凭据变更且有活跃原生会话/转入任务，返回 `409 NATIVE_SETUP_LOCKED`。

### 7.3 `POST /api/gpu/native/setup/diagnose`

支持可选请求体 `{"connection_mode": "native_ssh" | "cloudflare_tunnel"}`，按模式执行零成本免开机预检：

| 检查项 ID | `Native SSH` 模式 | `Cloudflare Tunnel` 模式 |
| --- | --- | --- |
| `real_gpu` | 检查 `GPU_REAL_ENABLED=1` | 检查 `GPU_REAL_ENABLED=1` |
| `google_accounts` | 按 §6.3 快照判定。任一账号满足资格则通过，否则返回 `fail` 并显示凭证、余额耗尽或余额未确认的具体原因。远端 `/colab/ssh` 能力待首次握手验证 | 检查 Colab + Drive 就绪账号 |
| `native_ssh_runtime` | 检查 `asyncssh` 可导入且可生成 `ed25519` 密钥。跨进程部署检查中继监听和可达性，单进程部署检查进程内管理器 | — |
| `comfy_commit` | 检查 40 位 Commit SHA | 检查 40 位 Commit SHA |
| `tunnel_token` | — | 检查 Named Tunnel Token 格式 |
| `cf_access` | — | 并发探测未鉴权拦截 + Service Token 穿透 |
| `web_ui_url` | 已填 `NATIVE_COMFY_URL` 时检查 DNS/HTTPS/反代 Host 透传；留空则提示仅 API 模式 | 同左 |

### 7.4 `GET /api/gpu/native/status`

新增 `connection_mode`（配置模式）与 `active_connection_mode`（当前活跃租约固化模式，停止时为 `null`）。

---

## 8. 前端「连接配置」UI 与交互设计

涉及文件：[NativeSetupWizard.tsx](../../web/src/components/NativeSetupWizard.tsx)、[native-setup.ts](../../web/src/lib/native-setup.ts)、[NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)、[gpu.module.css](../../web/src/gpu.module.css)。

1. **命名与入口**：
   - 入口按钮统一更名为：**「连接配置」**（仅 API 模式下可显示 `连接配置 · 仅 API`；未完成 CF 配置时高亮主按钮）。
   - 弹窗主标题更名为：**「原生 ComfyUI 连接配置」**。
   - 弹窗顶部提供模式切换卡：
   - **`Native SSH`（默认）**：使用 Colab CLI 隧道，需 CLI 授权和正 CU 余额。
     - **`Cloudflare Tunnel`（标签：传统模式）**：保留给存量部署或需兜底时使用。
2. **动态步骤流**：
   - **选 `Native SSH`（3 步）**：`1. 前置检查`（显示账号资格和远端 SSH 能力待验证的状态）→ `2. 入口与版本`（复用原网页域名/仅 API 切换、Nginx/Caddy 配置模板、ComfyUI 版本）→ `3. 保存预检`。
   - **选 `Cloudflare Tunnel`（完整保留原 5 步指导配置页）**：`1. 前置检查` → `2. CF 隧道` → `3. CF Access` → `4. 入口与版本` → `5. 保存预检`。
3. **主页面同步（[NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)）**：
   - 移除硬编码的“尚未完成 Cloudflare 隧道与凭据配置”提示，按 `connection_mode` 动态展示；
   - 在就绪状态栏展示当前生效的 `Native SSH` / `Cloudflare Tunnel` 标签；
   - Native SSH 的手选表单将不合格的账号置为不可选，并显示原因。自动启动和域转入在没有符合条件的账号时禁用对应动作。余额耗尽提示补充 CU，余额无法确认提示刷新。服务端拒绝时展示对应错误码的用户提示。

---

## 9. 安全边界与回退预案

### 9.1 安全边界清单

- **公网入口**采用 §5.1 的独立监听与反代配置。宿主机和同一 bridge 的所有客户端均须通过中继认证。
- **请求鉴权与防重放**：每条内部中继请求使用 `ENCRYPTION_KEY` 逐请求动态 HMAC 签名（含 body SHA-256 + 30s 时间窗 + `nonce` 去重），并受控制面方法/路径白名单约束。
- **远端身份认证**：`proxy_url` 域名白名单 + CA TLS 校验 + 租约级 `ssh_host_pubkeys` 强 pinning（fail-closed）+ `/studio_native/state` `lease_id` 强绑定。
- **账号准入**依据 §6.3 在服务端执行。实际运行仍遵守 [Colab 使用限制](https://research.google.com/colaboratory/faq.html#limitations)。

### 9.2 回退预案

- **运行时切换回退（推荐）**：停止当前原生实例 → 在「连接配置」切换为 `Cloudflare Tunnel` 并保存（原加密 CF 凭据已保留）→ 重新启动即可切回 CF 链路。
- **版本回滚至旧镜像**：
  1. **必须先停止并确认释放所有运行中的 `native_ssh` 原生租约**（旧镜像不识别 `native_ssh` 模式且无内部中继）；
  2. 确认存在有效的 Cloudflare Tunnel + Access 配置（DB 加密配置或 `.env` + `./secrets/*`）；
  3. 再回滚旧 Docker 镜像并重启 `api`/`worker`/`watchdog`。数据库表结构、Drive 目录与模型索引均无需回迁。

---

## 10. 测试与端到端验收清单

### 10.1 离线自动化测试（`pytest` + 前端测试）

1. **配置与兼容测试**：全新环境默认 `native_ssh`；老 DB / `.env` 自动推断 `cloudflare_tunnel`；切换模式保留 CF 凭据；`PUT` 与 `DELETE /setup` 在活跃会话/域转入期间均触发 `409 NATIVE_SETUP_LOCKED`。
2. **隧道管理器与内部中继测试（新增 `tests/test_native_ssh.py`）**：
   - 本地 `asyncssh.create_server` + 本地 WS-to-TCP 桥接（纯离线）：
     - 覆盖 VM 最终 `status.json`、MCP 投影、租约落库及主机密钥校验的完整公钥链路。缺失、篡改、旧执行或旧会话回传均拒绝；
     - `proxy_url` 非白名单域拒绝（防 SSRF）；
     - 单飞共享建连：多并发请求不重复建连，单次轮询短超时不取消后台握手；
     - `403` / `404` 触发终态清理。连续 `429` / `502` 在累计截止时间内结束并保留最后一个错误。worker 重启沿用原截止时间，已就绪实例的暂时断线按重连路径处理；
     - 软排空期间保留监测通道，强制断流拒绝迟到握手。覆盖丢失或重复的关闭通知、短时间内用同一租约转出再转入、旧关闭通知及旧握手落在新一代会话期间；
     - 逐请求签名通过。重放、篡改 path/query/body、过期时间戳、非白名单路径均拒绝。认证后的旧会话请求只能清理匹配的旧连接。
3. **全入口覆盖测试**。验证普通启动 `job → lease → native_secrets` 的模式传递和零 CF 凭据启动，覆盖状态、同步重启、域转移、L3 自动恢复的 `POST /studio_native/models/restore` 与进度轮询，以及两种模式的模型通道。
4. **准入回归测试**。手选、API 自动开机、自动选择、分配重试、域转入、L3 自动恢复均拒绝 0 CU、负余额、无法确认余额和 v1beta 凭据。余额确认大于 0 后可重新准入。余额从正数降至 0 后，排队中的任务在实际分配前被拒绝。失败场景断言没有 GPU 分配或域转入副作用。覆盖 Cloudflare 既有 CU 检查。
5. **前端单测与构建**。覆盖双模式步骤、资格禁用、余额状态和错误提示，执行 `npm run build`、`npm run test:contract`、`node --test`。

### 10.2 真机端到端验收（`bero` + Tesla T4）

| 序号 | 验收场景 | 通过标准 |
| --- | --- | --- |
| 1 | `Native SSH` 零 CF 凭据开机 | 预检通过；跳过 `cloudflared` 安装；`ssh_host_pubkeys` 成功绑定；ComfyUI 就绪 |
| 2 | 网页 UI + WS 出图 + 酒馆 API | 独立域名打开官方节点编辑器、`/ws` 正常出图与预览；酒馆短码 `/object_info`、`/prompt`、`/view` 全部正常 |
| 3 | 本地模型准备 & 重启原生 ComfyUI | `model_channel` 校验通过；点击「重启原生 ComfyUI」后服务恢复正常 |
| 4 | 60 分钟 Token 到期窗口（含上传/生成中） | 任务进行中不主动打断；空闲或断流后自动刷新 token 重连恢复 |
| 5 | `api` 容器重启恢复 | 重启 `colab-gpu-studio-api-1` 后不重开 GPU，浏览器刷新与 `watchdog` 探测自动重建 SSH 隧道恢复 |
| 6 | 首次建连与手动停止并发 | 建连过程中立刻点停止，触发代次 fencing 与清理，无僵尸隧道、Colab `remaining_assignments=0` |
| 7 | 域转入 / 转出 / 同租约再转入 | 依次验证首次就绪、旧连接关闭、模式及公钥清理、新会话可立即建连和迟到通知不影响新会话 |
| 8 | 存量 CF 升级与完整回归 | 已有 CF 配置升级后默认保持 `Cloudflare Tunnel` 且全功能无回归；可平滑切到 `Native SSH` 再切回 |
| 9 | 实际网络拓扑 | worker 和 watchdog 经签名访问中继。Studio 和 ComfyUI 的公网入口均只反代 `8788`，从这两个入口访问中继路由均被拒绝 |
