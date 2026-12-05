# 原生 ComfyUI「连接配置」与 Native SSH 传输层设计方案

> 状态：**已修订（待最终确认后实施，暂未修改业务代码）**  
> 日期：2026-12-05  
> 修订说明：根据代码级安全与架构审计意见，补齐了逐请求中继签名、独立内网监听、软排空/强制断流分离与代次防竞态、域转入/清除配置全路径模式固化、账号资格统一与 0 CU 告警口径、单飞共享建连与结构化错误透传、以及基于可信控制面的 SSH 主机密钥绑定（Host Key Pinning）。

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
| `/colab/ssh` 握手（双栈 vs IPv4） | 未强制 IPv4 时首次握手 20s 超时；强制 IPv4 后稳定连通（WS `962ms` + SSH `1037ms`） | **必须强制 IPv4**（复用 [mcp.py](../../api/app/gpu/mcp.py#L51-L60) 策略）并设独立超时/重试 |
| 纯 Python 转发（`asyncssh + websockets`） | `127.0.0.1:0 -> 127.0.0.1:8188` 转发模拟 `aiohttp` 服务成功 | Docker 镜像无需 `openssh-client`，零子进程 |
| HTTP 延迟与并发 | 串行 10 次 `/system_stats` RTT `169.7–374.0ms`（均 `191.3ms`）；20 并发 `20/20` 成功（`355.9ms`） | 单条 SSH 通道可支撑并发前端资源加载 |
| 上传 / 下载与 WS | 20 MiB 下载 `5.13 MiB/s`、10 MiB 上传 `3.60 MiB/s`、2 MiB 二进制 WS 往返 `1350ms`（均通过 SHA256/逐字节校验） | 可承载出图、上传及 `/ws` 潜空间预览 |
| 并发 `/colab/ssh` 限制 | 在该 Pro 运行时上第 2 条连接立即返回 `HTTP 429 {"error":"already-active-session"}` | 官方 CLI 说明上限随档位变化（1–5），系统必须按**单运行时单会话**设计 |
| Token 刷新与重连 | `/tun/m/assignments` 签发新 3600s token；关闭旧连接 `0.3s` 后立即重连成功（全程 `2.07s`） | 支持断连快恢复与空闲窗口平滑切线 |

> **观察边界声明（非全量产品承诺）**：上述结果仅证明单个 Pro/T4 运行时上的基础链路与吞吐可行；尚未验证 **60 分钟 token 到期时正在上传/生成、API 容器重启恢复、首次建连与停止并发、免费/0 CU 账号、v1beta 账号以及旧 CF 会话平滑升级** 等场景，这些均列入 §10 端到端验收硬门槛。

---

## 2. 总体架构与核心不变量

### 2.1 双模式架构与网络边界

```mermaid
flowchart TB
    Client["浏览器 / SillyTavern / API 客户端"]
    RevProxy["公网反向代理 (Nginx / Caddy)<br/>仅转发至 api:8788"]

    subgraph ApiProc["api 容器 (单进程独占 Native SSH 隧道所有权)"]
        PubPort["8788 (映射到宿主机)<br/>Studio API + NativeGateway"]
        IntPort["18789 (仅内网监听, 不映射到宿主机)<br/>控制面受限白名单中继 + 逐请求 HMAC"]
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
2. **网络层与密码学双重隔离**：内部中继监听在**独立仅内网端口**（默认容器 `0.0.0.0:18789`、本机 `127.0.0.1:18789`，Compose 不映射到宿主机），并强制逐请求 HMAC-SHA256 签名（绑定方法、路径、查询串、请求体哈希、时间戳、随机 `nonce` 防重放）+ 显式控制面路由白名单。
3. **软排空与强制断流严格分离**：
   - `native_draining=True`（软排空）**保持 SSH 隧道存活**，仅拒绝新的写入请求，允许既有 ComfyUI 队列、Drive VFS 上传与 `watchdog` 探测平稳完成；
   - 仅当进入**强制断流态**（域转出 `transferring`、手动强停 `force_stop`、`releasing`/`deleting`/`deleted`/`quarantined`）时，才立即切断 SSH 隧道并标记墓碑代次。
4. **全路径模式固化与互斥**：普通启动（`_admit_locked`）、域转入（[transfer.py](../../api/app/gpu/transfer.py)）、自动恢复（[recovery.py](../../api/app/gpu/recovery.py)）以及配置保存/清除（`PUT/DELETE /setup`）全部在 `dispatch_lock` 下复核并固化 `native_connection_mode`。历史缺失该字段的 `job`/`lease` 一律固定视为 `"cloudflare_tunnel"`；域转出至创作域时清理旧模式与旧主机公钥。
5. **端到端身份绑定（Fail-Closed）**：
   - 校验 `proxy_url` 必须属于受信任 Colab 代理域白名单且走标准 CA 校验的 HTTPS/WSS；
   - 强制通过可信 Colab 控制面（`status.json -> build_poll_code -> lease["ssh_host_pubkeys"]`）绑定该租约的 `sshd` 主机公钥，`asyncssh` 做精确 `known_hosts` pinning，缺失公钥时 fail-closed，不静默降级 `known_hosts=None`；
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

### 3.2 存量部署兼容推断规则（已确认）

`native_config.resolve()` 解析 `connection_mode` 的严格顺序：

1. 若 DB 记录存在且包含合法 `connection_mode` → 使用 DB 值（`source = "encrypted_database"`）；
2. 否则若环境变量 `NATIVE_COMFY_CONNECTION_MODE` 非空且合法 → 使用环境变量（`source = "environment"`）；
3. 否则若检测到**存量 Cloudflare 配置**（老 DB 记录无 `connection_mode` 但含 `native_comfy_backend_url`，或 `.env` 配置了 `NATIVE_COMFY_BACKEND_URL` / `NATIVE_COMFY_TUNNEL_TOKEN_FILE`）→ **自动保持 `"cloudflare_tunnel"`**（`source = "inferred_legacy"`）；
4. 否则（全新部署）→ 默认 **`"native_ssh"`**（`source = "default"`）。

在 `native_ssh` 模式下，若 `native_comfy_commit` 未显式设置，默认采用内置 `RECOMMENDED_COMFY_COMMIT`（`source = "default"`）。

### 3.3 `save_setup()` 与 `clear_setup()` 锁保护（修复 P1-4）

- **配置保存（`PUT /api/gpu/native/setup`）**：
  - 在 `dispatch_lock` 下检查：若目标 `connection_mode` 与当前生效 `connection_mode` 不同（或 `cloudflare_tunnel` 下 CF 凭据变更），且存在活跃原生租约、未终态原生启动任务、或正在转入原生域的实例（复用完整活跃检查，而非仅查 `active_lease`），一律拒绝 `409 NATIVE_SETUP_LOCKED`。
  - 切到 `native_ssh` 保存时，保留库中历史 CF 加密凭据不清空，便于随时切回。
- **配置清除（`DELETE /api/gpu/native/setup`）**：
  - 在 [native_config.py:669](../../api/app/gpu/native_config.py#L669) 的 `clear_setup()` 中，同样对比清除前后生效的 `connection_mode`（`current.connection_mode != fallback.connection_mode`）以及 CF 凭据变化；任一变化且存在活跃原生会话/转入任务时，返回 `409 NATIVE_SETUP_LOCKED`。

---

## 4. `ColabSshTunnelManager` 详细设计（新增 `api/app/gpu/native_ssh.py`）

### 4.1 依赖与打包

- [pyproject.toml](../../pyproject.toml) 新增纯 Python 依赖 `asyncssh>=2.21,<3`（同步更新 `requirements.lock`）。
- [Dockerfile](../../Dockerfile) 不安装 `openssh-client`，不派生外部子进程（保持 `pids_limit: 128` 安全余量）。
- 导入 `asyncssh` 时局部过滤 `cryptography>=50` 触发的 `DSA is deprecated` 告警。

### 4.2 单飞共享建连与独立超时预算（修复 P1-6）

```python
@dataclass
class SshTunnelEntry:
    lease_id: str
    tunnel_generation: int      # 单调递增代次，用于 fencing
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
    lease_id: str
    tunnel_generation: int
    task: asyncio.Task          # 共享单飞后台建连任务，不随单次 HTTP 轮询取消
    status: str                 # "connecting" | "ready" | "retryable_error" | "terminal_error"
    error_code: str | None = None
    error_message: str | None = None
    http_status: int | None = None
    updated_at: float = 0.0
```

**关键机制**：
- `ensure_tunnel(repo, lease, *, wait_timeout: float = 6.0)`：
  - 若已有健康 `SshTunnelEntry` 且代次匹配 → 立即返回 `("ready", f"http://127.0.0.1:{entry.local_port}", None)`；
  - 若该租约已被标记强制关闭（墓碑/代次过期）→ 立即拒绝，绝不重建；
  - 否则启动（或复用已存在的）**单飞后台建连任务 `attempt.task`**，当前调用方仅使用 `asyncio.wait_for(asyncio.shield(attempt.task), timeout=wait_timeout)` 等待最多 `wait_timeout` 秒（如 `ready()` 轮询为 6s，避免触发 8s HTTP 客户端超时），**超时返回 `pending` 但绝不取消后台正在进行的握手**！
- **后台建连任务总预算**：
  - 单次 WS 握手超时 `10s`，单次 SSH 握手超时 `8s`；
  - 可重试错误（`502` / 握手超时 / `429` / `401` 刷新 token 后）退避重试最多 2 次（`0.8s → 2.0s`），单轮建连总时限上限 **`25s`**；
  - 超过 25s 记为 `retryable_error`（下次轮询可触发新一轮尝试）；遇到确定性终态错误记为 `terminal_error` 并直接上报调度层。

### 4.3 SSH 主机密钥绑定与安全校验（做法 A，修复 P2-2）

1. **代理目标白名单校验**：
   - 在发起 WS 握手前，校验 `proxy_url` 必须为 `https://`，且主机名匹配受信任 Colab 代理后缀（如 `.prod.r.colab.dev` / `.colab.googleusercontent.com`，支持离线测试注入本地 mock），拒绝任意外部/内网主机（防 SSRF）。
   - 使用系统默认 CA 严格校验 TLS 证书，禁止跳过证书验证。
2. **可信控制面主机密钥采集与绑定**：
   - 在 [native_runtime.py](../../api/app/gpu/native_runtime.py) 启动完成写 `status.json`（及 `native-ready.json`）前，从 Colab VM 读取 `/etc/ssh/ssh_host_ed25519_key.pub`（以及回退的 `ecdsa`/`rsa` 公钥，严格只读 `.pub`，校验标准 `<key-type> <base64>` 语法，最多 4 条、总长 ≤ 4 KiB），输出字段 `"ssh_host_pubkeys": [...]`。
   - [mcp.py:386](../../api/app/gpu/mcp.py#L386)（`build_poll_code`）将 `"ssh_host_pubkeys"` 加入受控状态字段白名单（与现有的 `vm_baseline_digest` 完全一致）。
   - [scheduler.py:1699](../../api/app/gpu/scheduler.py#L1699) 在调用 `ready_for()` 之前，先将 `result["ssh_host_pubkeys"]` 持久化到 `lease["ssh_host_pubkeys"]`（同租约不可变）。
   - `ColabSshTunnelManager` 建连时构造内存 `known_hosts`：将 `lease["ssh_host_pubkeys"]` 组装为 `colab-runtime <type> <b64>` 交由 `asyncssh.import_known_hosts(...)` 校验。
   - **Fail-Closed 原则**：若 `lease["ssh_host_pubkeys"]` 缺失或校验失败，立即返回终态错误 `NATIVE_SSH_HOSTKEY_MISMATCH` / `NATIVE_SSH_HOSTKEY_MISSING`，**绝不回退到 `known_hosts=None`**。
3. **凭据与密钥脱敏**：
   - 每次建连在内存生成一次性临时 `ed25519` 客户端密钥对（不落盘）；
   - 任何异常日志、事件记录与 HTTP 错误响应均严格脱敏，绝不输出 `proxy_token`、查询串完整 URL 或私钥材料。

### 4.4 错误分级矩阵（对齐官方 CLI v0.8.0，修复 P1-6）

| 上游状态 / 异常 | 状态分级 | 错误码 | 调度层 / 网关行为 |
| --- | --- | --- | --- |
| `HTTP 403` | **`terminal_error`** | `NATIVE_SSH_FORBIDDEN` | 权限被拒（常见于账号档位/策略限制），开机阶段**立即失败并进入释放清理**，提示检查账号额度或切回 Cloudflare Tunnel |
| `HTTP 404` | **`terminal_error`** | `NATIVE_SSH_UNSUPPORTED` | 当前运行时未开放 `/colab/ssh`，开机阶段**立即失败并进入释放清理**，提示切回 Cloudflare Tunnel |
| 主机密钥缺失或不匹配 | **`terminal_error`** | `NATIVE_SSH_HOSTKEY_MISMATCH` | 安全校验失败，立即终止并释放清理 |
| `HTTP 429` | **`retryable_error`** | `NATIVE_SSH_SESSION_LIMIT` | 解析 JSON body 中的 `limit`（官方 CLI 定义随档位 1–5 变化），关闭本地残留句柄退避重试；持续失败提示存在其他活跃 SSH 会话占用 |
| `HTTP 401` | **`retryable_error`** | `NATIVE_SSH_AUTH_REFRESH` | 强制 `force_refresh=True` 刷新 `proxy_token` 后重试 1 次 |
| `HTTP 502` / 握手超时 | **`retryable_error`** | `NATIVE_SSH_TRANSIENT` | 运行时 `sshd` 刚启动或网络抖动，退避重试 |

### 4.5 软排空、强制断流、代次 Fencing 与周期对账（修复 P1-3）

1. **禁止在软排空时断流**：
   - 租约进入 `native_draining=True` 但仍处于 `state in {"active", "idle"}`、未 `force_stop` 且未 `transferring` 时，**允许**继续使用和按需重连 SSH 隧道，确保进行中的 ComfyUI 任务、Drive VFS 写入与 `watchdog` 探测顺利收尾。
2. **强制断流条件（触发 `close_lease(lease_id)`）**：
   - 租约状态变为 `releasing` / `deleting` / `deleted` / `quarantined`；
   - 或实例进入域转出 `transferring`（`from_pool == "native"`）；
   - 或 `lease.get("force_stop") is True` / `instance.get("force_stop") is True`。
3. **防建连与关闭竞态（Fencing + 发布前二次复核）**：
   - 管理器为每个 `lease_id` 维护状态与代次：`close_lease(lease_id)` 立即递增代次、将该 `lease_id` 写入内存 `closed_tombstones`（TTL 10 分钟）、取消正在进行的 `attempt.task` 并关闭 `listener + conn + ws`；
   - 后台建连任务在完成 SSH 握手、**准备将 `SshTunnelEntry` 登记发布前**，在 `lease_lock` 内：
     1. 校验代次未变且不在 `closed_tombstones`；
     2. 回查 DB 最新 `lease` 与 `instance` 确认未进入任何强制断流条件；
     3. 若已进入强制断流态，立即关闭刚建立的 `listener + conn + ws` 并放弃发布。
4. **周期对账补偿**：
   - `api` 进程内运行轻量对账协程（每 20 秒一次）：扫描内存中所有活跃 `SshTunnelEntry`，对照 DB 最新租约与实例状态；若发现租约已消失、已进入强制断流态或已切换 `owner_job_id`，自动执行 `close_lease()`，彻底兜底“best-effort 关闭通知丢失”的场景。
5. **3600s Token 刷新策略**：
   - 接近 TTL（如 `now >= token_expires_at - 480`）时，仅在同时确认 `/queue` 空闲、`active_writes` 为空且当前无活跃浏览器上传/生成流时才主动切线刷新 token；若正在执行任务或上传，绝不主动打断，由断流后的被动重连或任务结束后再切线。

---

## 5. 独立内网中继与逐请求动态签名（修复 P1-1、P1-2）

### 5.1 独立内网监听服务（不共用公网 `8788`）

- 在 [main.py](../../api/app/main.py#L91-L122) `lifespan` 中，随 `api` 启动一个独立的轻量内部 ASGI 服务器（复用现有 `PortListenerManager` 的 `uvicorn.Server` 嵌入式启动模式）：
  - **Docker 环境**（检测到 `/.dockerenv` 或显式配置）：监听 `0.0.0.0:${STUDIO_INTERNAL_RELAY_PORT:-18789}`；[docker-compose.example.yml](../../docker-compose.example.yml) **不把 `18789` 写入 `ports:`**，公网反代与宿主机网络均无法访问，仅同一 Docker 网络内的 `worker`/`watchdog` 可直连 `http://api:18789`。
  - **本机非 Docker 多进程部署**：强制仅绑定 `127.0.0.1:${STUDIO_INTERNAL_RELAY_PORT:-18789}`。
  - 若 `STUDIO_INTERNAL_RELAY_PORT=0`（如离线单元测试或单进程模式），不启外部监听。

### 5.2 收窄路由白名单 + 逐请求防重放 HMAC

内部监听服务**仅暴露以下明确路由**（移除 `ALL /{subpath:path}` 通配）：

| 路由 | 允许方法 | 用途 |
| --- | --- | --- |
| `/_internal/native-ssh/{lease_id}/ensure` | `POST` | 触发或查询单飞建连状态，返回结构化三态 JSON（`ready` / `pending` / `terminal_error` + 错误码） |
| `/_internal/native-ssh/{lease_id}/close` | `POST` | 强制关闭该租约隧道并写入墓碑 |
| `/_internal/native-ssh/{lease_id}/proxy/{subpath:path}` | 仅白名单匹配 | 按下表白名单透传控制面 HTTP 请求 |

**`/proxy/` 控制面路由白名单**：
- `GET`: `/system_stats`、`/queue`、`/studio_native/state`、`/studio_native/plugin-telemetry`、`/studio_native/models/inventory`、`/studio_native/models/prepare/{id}`、`/object_info`、`/object_info/{node}`、`/models/{category}`、`/manager/queue/status`、`/v2/manager/queue/status`
- `POST`: `/studio_native/index`、`/studio_native/models/catalog`、`/studio_native/models/prepare`、`/v2/manager/reboot`、`/manager/reboot`、`/free`

**逐请求动态签名（`httpx.Auth` 实现，彻底解决固定 `headers` 复用冲突）**：
- 新增 `InternalRelayAuth(httpx.Auth)`，在 `auth_flow(request)` 中对**每一次实际发出的 HTTP 请求**动态计算并注入请求头：
  - `X-Studio-Internal-Ts`: 当前 Unix 秒级时间戳
  - `X-Studio-Internal-Nonce`: 16 字节随机 hex
  - `X-Studio-Internal-Auth`: `HMAC-SHA256(key=ENCRYPTION_KEY, msg=f"native-ssh-relay:v1\n{method}\n{path}\n{query}\n{sha256(body)}\n{ts}\n{nonce}")`
- 服务端校验：
  1. `|now - ts| <= 30s`；
  2. 内存 LRU/时间窗去重表检查 `(ts, nonce)` 未出现过（防重放，尤其是 `POST /v2/manager/reboot`、`/free`、`/close` 等变更请求）；
  3. 完整读取请求体计算 `sha256(body)` 并用 `hmac.compare_digest` 核对签名；
  4. 校验 `lease_id` 合法、未处于强制断流态且 `native_connection_mode == "native_ssh"`。

### 5.3 零 Compose 改动的地址自动发现

- `api` 在内部监听启动成功后，向共享卷 `settings.data_dir / ".internal-relay.json"` 原子写入 `{ "port": 18789, "docker_url": "http://api:18789", "loopback_url": "http://127.0.0.1:18789", "started_at": ... }`；
- `worker` / `watchdog` 解析顺序：
  1. 显式 `STUDIO_INTERNAL_RELAY_URL`；
  2. `.internal-relay.json` 中记录的地址（Docker 环境优先 `docker_url`，本机优先 `loopback_url`）；
  3. 回退 `http://api:18789` / `http://127.0.0.1:18789`。

---

## 6. 全路径代码协同改造清单

### 6.1 `api/app/gpu/native.py` 与 `api/app/native_model_api.py`

- **重构后端客户端获取抽象**：
  - 保留 `backend(repo, owner)` 兼容旧调用与既有单测（针对 `cloudflare_tunnel` 返回 `(url, cf_headers)`）；
  - 新增统一传输解析 `native_client_config(repo, owner, lease=None) -> NativeBackendTarget(base_url, static_headers, auth, mode, lease_id)`：
    - `cloudflare_tunnel`：`auth=None`，`static_headers=CF-Access 头`；
    - `native_ssh`（`api` 进程内异步路径）：由 `await ensure_tunnel(...)` 直接返回 `base_url="http://127.0.0.1:<port>"`、`static_headers={}`、`auth=None`；
    - `native_ssh`（`worker`/`watchdog` 跨进程同步路径）：返回 `base_url="<relay_url>/_internal/native-ssh/<lease_id>/proxy"`、`static_headers={}`、`auth=InternalRelayAuth(...)`，让 `ready()`、`protect_lease()`、`busy_state()`、`sync_plugins()`、`native_restart.py`、`recovery.py` 自动对每次请求逐条签名。
- **`model_channel()` / `model_channel_for()` 绑定租约模式（修复 P1-1）**：
  - 统一接受 `lease` 或 `connection_mode`；解析当前租约的 `native_connection_mode`（历史缺字段固定视为 `"cloudflare_tunnel"`）：
    - `"cloudflare_tunnel"`：`HMAC(tunnel_token, "native-models:" + lease_id)`；
    - `"native_ssh"`：`HMAC(ENCRYPTION_KEY, "native-models-ssh:" + lease_id)`；
  - 同步更新 [native_model_api.py:62-67](../../api/app/native_model_api.py#L62-L67)，将 `lease` 的模式透传给 `model_channel_for()`，确保 `api`、`worker`、`recovery` 与 Colab VM 侧完全一致。
- **结构化就绪探针 `probe_ready(repo, owner, lease=None)`（修复 P1-6）**：
  - `cloudflare_tunnel`：保持现有 7 路并发探针（5 路无凭据 Access 校验 + `/system_stats` + `/studio_native/state`）；
  - `native_ssh`：
    1. 检查 `lease.get("ssh_host_pubkeys")` 已由控制面回传（缺失时返回 `terminal_error: NATIVE_SSH_HOSTKEY_MISSING`）；
    2. 调用内部中继 `POST /_internal/native-ssh/{lease_id}/ensure`（6s 短超时）：
       - 若返回 `terminal_error`（`403`/`404`/主机密钥不匹配）→ 立即向调度器返回 `terminal_error`；
       - 若返回 `pending` / `retryable_error` → 返回 `pending` 等待下次 tick；
    3. 建连就绪后通过带 `InternalRelayAuth` 的客户端并发请求 `/system_stats` 与 `/studio_native/state`，并强校验 `state["lease_id"] == lease["id"]`。
  - 保留 `ready_for()` 兼容接口（内部委托 `probe_ready()`），供历史测试兼容；调度器主路径调用 `probe_ready()` 处理终态快速失败。

### 6.2 全入口租约模式固化与清理（修复 P1-4）

| 入口路径 | 涉及文件 | 改造动作 |
| --- | --- | --- |
| 普通原生启动 | [native.py](../../api/app/gpu/native.py#L522-L786) (`_validate_admit_request`, `_admit_locked`) | 在 `dispatch_lock` 下解析并固化 `native_connection_mode` 到 `job["execution_policy"]` 与 `job["snapshot"]` |
| 创作域 → 原生域转入 | [transfer.py](../../api/app/gpu/transfer.py#L233-L273) (`_check_native_config_and_drive`) 与 [L1325-L1395](../../api/app/gpu/transfer.py#L1325-L1395) | 改为按生效 `connection_mode` 分支校验（`native_ssh` 不再要求 CF URL/Token，改为校验账号资格）；在 `dispatch_lock` 事务内把 `native_connection_mode` 固化到 `boot_payload` 与 `lease` |
| 原生域 → 创作域转出 | [transfer.py](../../api/app/gpu/transfer.py)（原生拆除流程） | 原子置 `native_ready=False` 后立即调用 `close_lease()` 强制断流；转出完成后清理 `lease` 上的 `native_connection_mode` 与 `ssh_host_pubkeys` |
| 自动恢复（L3 Recovery） | [recovery.py](../../api/app/gpu/recovery.py) | 创建恢复 bootstrap job 时，显式继承原实例或当前生效的 `native_connection_mode` 并固化 |
| 历史未带字段的旧 job / 旧 lease | 全模块统一 helper `resolve_lease_connection_mode(lease, job)` | 缺字段一律固定返回 `"cloudflare_tunnel"`，不随新默认值漂移 |

### 6.3 账号资格统一与 0 CU 告警策略（修复 P1-5，已确认）

抽离共享账号资格检查 `check_native_ssh_account_eligibility(repo, owner_id, account_id)`，在 **手选账号、自动选账号（[allocation_retry.py:476](../../api/app/gpu/allocation_retry.py#L476)）、失败重试、域转入（[transfer.py:233](../../api/app/gpu/transfer.py#L233)）** 四处统一调用：

1. **硬资格要求（拦截不兼容凭证）**：
   - 在 `native_ssh` 模式下，要求候选账号已连接 Google Colab 且为 **CLI 隧道凭证**（`_is_cli_tunnel() == True`）；若为尚未验证 `/colab/ssh` 的 `v1beta` 凭据账号，在自动选择时跳过，手选或域转入时明确报错并提示使用 CLI 授权或切回 `Cloudflare Tunnel`。
2. **免费 / 0 CU 账号策略（已确认：允许但显著告警）**：
   - 不硬拦截无正 CU 余额（Free 档）账号，但在以下三处展示明确告警：
     - 「连接配置 → 前置检查 / 预检结果」：标注当前就绪账号中哪些无正 CU 余额，提示 Google Colab FAQ 对免费运行时限制 SSH 与以 Web UI 为主的使用，可能触发 `403`/`404` 或运行时中止；
     - 「原生 ComfyUI」启动页：选中或仅剩 0 CU 账号时显示醒目告警条；
     - 若开机握手实际收到 `403`/`404`，立即走 §4.4 `terminal_error` 快速失败并释放 GPU，避免长时间空转。

### 6.4 [api/app/gpu/native_runtime.py](../../api/app/gpu/native_runtime.py) 与 [api/app/gpu/mcp.py](../../api/app/gpu/mcp.py)

- `native_runtime.run()`：
  - 读取 `connection_mode = secret.get("connection_mode", "cloudflare_tunnel")`；
  - `native_ssh` 模式下：跳过 `install_cloudflared()`、跳过启动 `cloudflared`、跳过 `wait_for_tunnel()`；`state.json` 记录 `"connection_mode": "native_ssh"`、`"tunnel_binary": None`；`WATCHDOG` 自动跳过 L1 `cloudflared` 守护；
  - 采集 VM 本地 `/etc/ssh/ssh_host_*_key.pub`（只读 `.pub`、严格格式与长度校验）写入 `status.json` 的 `ssh_host_pubkeys`（及 `native-ready.json`）。
- `mcp.py`：`build_poll_code()` 白名单新增 `ssh_host_pubkeys`（限制最多 4 条、总长 ≤ 4 KiB）。

### 6.5 [api/app/native_proxy.py](../../api/app/native_proxy.py) 与 [api/app/gpu/scheduler.py](../../api/app/gpu/scheduler.py)

- `native_proxy.py`：
  - `NativeGateway` 在 `native_ssh` 模式下异步向 `app.state.native_ssh_tunnels` 获取本地端口；
  - WebSocket 上游 URL 转换由 `url.replace("https://", "wss://", 1)` 改为 `re.sub(r"^http", "ws", url, count=1)`；
  - 既有鉴权、Origin 校验、弱鉴权短码、Manager 路径封禁等安全边界保持不变。
- `scheduler.py`：
  - 在调用 `probe_ready()` 前持久化 `lease["ssh_host_pubkeys"]`；
  - 若 `probe_ready()` 返回 `terminal_error`（如 `NATIVE_SSH_FORBIDDEN` / `NATIVE_SSH_UNSUPPORTED` / `NATIVE_SSH_HOSTKEY_MISMATCH`），**立即调用 `_begin_failure(...)` 进入清理流程**，不等到整机超时；
  - [scheduler.py:2891](../../api/app/gpu/scheduler.py#L2891) 的 `native_tunnel` 超时错误文案按 `native_connection_mode` 分支，不再在 `native_ssh` 模式下提示排查 Cloudflare。

---

## 7. API 契约设计

### 7.1 `GET /api/gpu/native/setup`

在既有字段基础上增量扩展（向后兼容）：
- `connection_mode`: `"native_ssh" | "cloudflare_tunnel"`
- `connection_configured`: `bool`（`configured`、`tunnel_configured` 保持同步别名）
- `sources.connection_mode`: `"encrypted_database" | "environment" | "inferred_legacy" | "default"`
- `prerequisites` 新增：
  - `native_ssh_supported`: `bool`（`asyncssh` 可用且可生成临时 `ed25519` 密钥）
  - `cli_tunnel_ready_accounts`: `int`（支持 CLI 隧道且 Colab+Drive 就绪的账号数）
  - `paid_balance_ready_accounts`: `int`（其中已知正 CU 余额账号数，供前端对 0 CU 账号展示显著告警）

### 7.2 `PUT /api/gpu/native/setup` & `DELETE /api/gpu/native/setup`

- `PUT` 支持 `connection_mode`；选 `native_ssh` 时 CF 字段均为可选且不覆盖已存 CF 加密凭据。
- `DELETE` 清除 DB 覆写并回退环境变量/默认值；若导致生效 `connection_mode` 或 CF 凭据变更且有活跃原生会话/转入任务，返回 `409 NATIVE_SETUP_LOCKED`。

### 7.3 `POST /api/gpu/native/setup/diagnose`

支持可选请求体 `{"connection_mode": "native_ssh" | "cloudflare_tunnel"}`，按模式执行零成本免开机预检：

| 检查项 ID | `Native SSH` 模式 | `Cloudflare Tunnel` 模式 |
| --- | --- | --- |
| `real_gpu` | 检查 `GPU_REAL_ENABLED=1` | 检查 `GPU_REAL_ENABLED=1` |
| `google_accounts` | 检查就绪账号；若无 CLI 隧道账号则 `fail`；若仅有 0 CU 余额账号则 `warn`（显著提示 Colab FAQ 限制）；并注明远端 `/colab/ssh` 能力为**待首次开机握手验证** | 检查 Colab + Drive 就绪账号 |
| `native_ssh_runtime` | 检查 `asyncssh` 可导入且可生成 `ed25519` 密钥，同时检查内部中继监听已就绪 | — |
| `comfy_commit` | 检查 40 位 Commit SHA | 检查 40 位 Commit SHA |
| `tunnel_token` | — | 检查 Named Tunnel Token 格式 |
| `cf_access` | — | 并发探测未鉴权拦截 + Service Token 穿透 |
| `web_ui_url` | 已填 `NATIVE_COMFY_URL` 时检查 DNS/HTTPS/反代 Host 透传；留空则提示仅 API 模式 | 同左 |

### 7.4 `GET /api/gpu/native/status`

新增 `connection_mode`（配置模式）与 `active_connection_mode`（当前活跃租约固化模式，停止时为 `null`）。

---

## 8. 前端「连接配置」UI 与交互设计（已确认命名）

涉及文件：[NativeSetupWizard.tsx](../../web/src/components/NativeSetupWizard.tsx)、[native-setup.ts](../../web/src/lib/native-setup.ts)、[NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)、[gpu.module.css](../../web/src/gpu.module.css)。

1. **命名与入口**：
   - 入口按钮统一更名为：**「连接配置」**（仅 API 模式下可显示 `连接配置 · 仅 API`；未完成 CF 配置时高亮主按钮）。
   - 弹窗主标题更名为：**「原生 ComfyUI 连接配置」**。
   - 弹窗顶部提供模式切换卡：
     - **`Native SSH`（默认，标签：推荐 · 免配置）**：Colab 官方原生直连，免 Cloudflare、免外币卡、免在 Colab 安装第三方隧道。
     - **`Cloudflare Tunnel`（标签：传统模式）**：保留给存量部署或需兜底时使用。
2. **动态步骤流**：
   - **选 `Native SSH`（3 步）**：`1. 前置检查`（含免费/0 CU 账号显著告警与“远端 SSH 能力在首次开机验证”说明）→ `2. 入口与版本`（复用原网页域名/仅 API 切换、Nginx/Caddy 配置模板、ComfyUI 版本）→ `3. 保存预检`。
   - **选 `Cloudflare Tunnel`（完整保留原 5 步指导配置页）**：`1. 前置检查` → `2. CF 隧道` → `3. CF Access` → `4. 入口与版本` → `5. 保存预检`。
3. **主页面同步（[NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx)）**：
   - 移除硬编码的“尚未完成 Cloudflare 隧道与凭据配置”提示，按 `connection_mode` 动态展示；
   - 在就绪状态栏展示当前生效的 `Native SSH` / `Cloudflare Tunnel` 标签；
   - 在启动表单中，当模式为 `Native SSH` 且所选账号（或全部候选账号）无正 CU 余额时，展示醒目的 Colab FAQ 限制告警条（允许继续启动）。

---

## 9. 安全边界与回退预案

### 9.1 安全边界清单

- **公网隔离**：内部中继只绑独立内网端口 `18789`，Compose 不映射到宿主机；公网反代仅转发 `8788`。
- **请求鉴权与防重放**：每条内部中继请求使用 `ENCRYPTION_KEY` 逐请求动态 HMAC 签名（含 body SHA-256 + 30s 时间窗 + `nonce` 去重），并受控制面方法/路径白名单约束。
- **远端身份认证**：`proxy_url` 域名白名单 + CA TLS 校验 + 租约级 `ssh_host_pubkeys` 强 pinning（fail-closed）+ `/studio_native/state` `lease_id` 强绑定。
- **合规客观提示**：`Native SSH` 消除第三方穿透进程特征，但仍受 Google Colab ToS/FAQ 约束（尤其是免费/0 CU 运行时），UI 与文档均如实提示。

### 9.2 回退预案（修复 P2-1）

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
     - Host Key Pinning 正常通过 & 公钥篡改/缺失时 fail-closed 拒绝；
     - `proxy_url` 非白名单域拒绝（防 SSRF）；
     - 单飞共享建连：多并发请求不重复建连，单次轮询短超时不取消后台握手；
     - `403`/`404` 返回 `terminal_error` 使调度器立即进入清理；`429`/`502`/`401` 按策略退避重试；
     - 软排空（`native_draining=True`）期间隧道保持可读可探测；强制断流（域转出/强停/`releasing`）立即断流且代次 fencing 拦截迟到握手；周期对账自动清理失联僵尸隧道；
     - 独立内网中继：逐请求 `InternalRelayAuth` 正常通过；重放同 `nonce`、篡改 path/query/body、过期时间戳、非白名单路径均返回 401/403/404。
3. **全入口覆盖测试**：普通启动、创作域→原生域转入、原生域→创作域转出清理、L3 自动恢复、`model_channel` 双模式一致、无 `tunnel_token` 时 `native_runtime.py` 跳过 `cloudflared` 且输出 `ssh_host_pubkeys`、账号资格统一过滤（拒绝未验证 `v1beta`，允许并告警 0 CU 账号）。
4. **前端单测与构建**：`NativeSetupWizard` 双模式步骤流与校验、`npm run build`、`npm run test:contract`、`node --test`。

### 10.2 真机端到端验收（`bero` + Tesla T4）

| 序号 | 验收场景 | 通过标准 |
| --- | --- | --- |
| 1 | `Native SSH` 零 CF 凭据开机 | 预检通过；跳过 `cloudflared` 安装；`ssh_host_pubkeys` 成功绑定；ComfyUI 就绪 |
| 2 | 网页 UI + WS 出图 + 酒馆 API | 独立域名打开官方节点编辑器、`/ws` 正常出图与预览；酒馆短码 `/object_info`、`/prompt`、`/view` 全部正常 |
| 3 | 本地模型准备 & 重启原生 ComfyUI | `model_channel` 校验通过；点击「重启原生 ComfyUI」后服务恢复正常 |
| 4 | 60 分钟 Token 到期窗口（含上传/生成中） | 任务进行中不主动打断；空闲或断流后自动刷新 token 重连恢复 |
| 5 | `api` 容器重启恢复 | 重启 `colab-gpu-studio-api-1` 后不重开 GPU，浏览器刷新与 `watchdog` 探测自动重建 SSH 隧道恢复 |
| 6 | 首次建连与手动停止并发 | 建连过程中立刻点停止，触发代次 fencing 与清理，无僵尸隧道、Colab `remaining_assignments=0` |
| 7 | 域转入 / 转出 | 创作域 T4 转入原生域按 `native_ssh` 正常就绪；转出回创作域瞬间断流并清理模式与主机公钥 |
| 8 | 存量 CF 升级与完整回归 | 已有 CF 配置升级后默认保持 `Cloudflare Tunnel` 且全功能无回归；可平滑切到 `Native SSH` 再切回 |
