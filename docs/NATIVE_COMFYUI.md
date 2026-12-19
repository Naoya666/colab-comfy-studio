# 原生 ComfyUI 部署、配置与接入指南

v2 将整个 Colab GPU Studio 统一架构于 **原生 ComfyUI** 之上：Colab 实例直接运行锁定 commit 的官方 ComfyUI（含内置 `--enable-manager`），无需复刻官方节点编辑器或封装专有工作流格式；Studio 的 **「创作」快捷表单**、**「原生 ComfyUI」官方画布**、**「资产 → 工作流」可视化管理** 与 **原生中继 API（SillyTavern 等）** 均直连同一套原生运行时与 Google Drive 工作区。

---

## 1. 传输模式与连接配置

在 Studio **「原生 ComfyUI → 连接配置」** 可视化配置传输方式、ComfyUI 提交 SHA 及可选公网域名，并执行免开机预检（`POST /api/gpu/native/setup/diagnose`）：

### 1.1 Native SSH（全新部署默认 · 推荐）

无需配置 Cloudflare Tunnel 或 Access 凭据，直接通过 Colab CLI 隧道建立 SSH 端口转发：

1. 在「设置 → 账号与授权」开启真实 Colab GPU（`GPU_REAL_ENABLED=1`），完成 **Colab CLI 授权**与 **Google Drive 授权**，确保至少一个算力账号余额大于 `0`；
2. 选用推荐的官方 ComfyUI 40 位提交 SHA（需支持 `--enable-manager` 与 `manager_requirements.txt`）；
3. **独立 HTTPS 域名（`NATIVE_COMFY_URL`）**：如需在浏览器打开官方节点编辑器画布，配置独立 HTTPS 域名并反代至 Studio `8788` 端口（示例见 [native-comfy.nginx.conf.example](deploy/native-comfy.nginx.conf.example)）；**若留空，仍可使用「创作」快捷表单与原生中继 API**；
4. **内部中继（多容器部署）**：`api` 进程持有 SSH 连接并校验 Colab VM 主机公钥；`worker` 与 `watchdog` 通过内部中继端口 `STUDIO_INTERNAL_RELAY_PORT`（默认 `18789`）发送签名控制请求。**切勿将 `18789` 暴露至公网**。单进程一体化运行可设 `STUDIO_INTERNAL_RELAY_PORT=0`。

### 1.2 Cloudflare Tunnel（兼容既有部署）

沿用已有 Named Tunnel 与 Cloudflare Access Service Auth：

1. 为 VPS 配置两个独立 HTTPS 域名（例如 `studio.example.com` 与 `comfy.example.com`），均反代至 Studio API `8788`，保留原始 `Host`、原始编码路径、WebSocket Upgrade 并关闭代理缓冲（参考 [native-comfy.nginx.conf.example](deploy/native-comfy.nginx.conf.example)）；
2. 在 Cloudflare 创建 Named Tunnel，绑定内部域名 `NATIVE_COMFY_BACKEND_URL`（origin 为 Colab 本机 `http://127.0.0.1:8188`），并配置独立 **Access Service Auth** 策略（仅放行网关 Service Token，**禁止**对 `/manager/*`、`/v2/*`、`/customnode/*` 或 `/api/*` 设置 Bypass）；
3. 将 Tunnel Token 与 Access Service Token 放入宿主 `./secrets/`（只读挂载到 `/run/studio-secrets`，目录 `0700`、文件 `0600`、对容器 UID `10001` 可读），或在网页「连接配置」加密保存。

---

## 2. 模型存储模式与下载加速

原生 ComfyUI 已彻底去除 `rclone` / FUSE 挂载，全链路统一为 **本地 SSD 模式（`local`）+ Google Drive API v3 增量同步**（历史配置或入参中的 `drive_mount` 会自动平滑归一化为 `local`）：

- **本地 SSD 模型权重（`local`）**：权重下载并校验至 **Colab 实例本地 SSD**（`/content/ai-studio/native/ComfyUI/models`，**不占用 VPS 磁盘**）。默认启用 **6 路并发 HTTP Range 206 分段下载（`range6`）**，下载完成后原子发布并自动刷新 ComfyUI 文件列表；支持下载前自动 LRU 空间清理（`NATIVE_COMFY_LOCAL_AUTO_CLEANUP=true`，`NATIVE_COMFY_LOCAL_MIN_FREE_GB=20`）。
- **纯 Python Drive API v3 工作区持久化**：工作流（`user/`、`warmup/`）、参考图（`input/`）、作品输出（`output/`）、自定义节点归档（`plugins/`）与环境缓存（`env-cache/`）均在 Colab 本地 SSD 高速读写，并由独立同步守护进程 `native_drive_sync.py` 通过 Google Drive REST API v3（Resumable 断点续传 + SQLite WAL 持久化队列 + OAuth 自动续期）增量同步至 Drive，无需安装 `fuse3` 或 `rclone`。

### 下载源优先级与模型预热

- 在 **「设置 → 算力与调度」** 可随时热切换 **云盘优先（`drive_first`）** 或 **外链优先（`external_first`）**，运行中的原生会话会实时热同步该策略；
- 启动实例后可在「原生 ComfyUI」页或「创作」页触发 **模型预热**（`POST /api/gpu/native/model-preparation`）：
  - 支持传入 `workflow_ref`（直接读取 Drive 工作流）或内联工作流 JSON 及显式 `dependencies`；
  - 同实例并发请求自动去重合并下载，预热期间暂停空闲回收计时；
  - 内置 11 套预设工作流自带完整公开 HF 源元数据，也可结合统一模型库（[MODEL_LIBRARY.md](MODEL_LIBRARY.md)）预先免 GPU 入库至 Drive；
- 需要重载插件或刷新运行时状态时，可点击 **「重启原生 ComfyUI」**（`POST /api/gpu/native/restart`），在确认队列与 Drive 同步空闲后，**不释放当前 GPU 实例**且保留本地模型缓存的前提下重载 ComfyUI 进程。

---

## 3. Drive 目录布局、离线工作区与插件持久化

所有原生用户数据保存在绑定 Google Drive 账号的 `AI-Studio/<owner>/` 目录下（仅使用最小 `drive.file` 权限）：

```text
AI-Studio/<owner>/
  models/
    by-sha256/<前两位>/<SHA-256>    # 统一模型库内容寻址权重
    library-uploads/                # 浏览器分块直传原文件
  <NATIVE_DRIVE_SUBDIR>/            # 生产默认 native-comfy；Canary 隔离可设为 native-comfy-canary
    user/                           # 原生工作流（default/workflows/）、前端与 Manager 配置（开启加密后新密文落于 _enc_workflows/ 与 _enc/）
    workflows-archived/             # 离线工作区归档工作流（开启加密后新密文落于 _enc/）
    warmup/                         # 可选自定义预热/API 工作流目录（开启加密后新密文落于 _enc/）
    input/                          # 参考图与上传素材（开机优先恢复 + 磁盘保护后台补齐；开启加密后落于 _enc/ 或按 ephemeral 不上云）
    output/                         # 原生图片/视频产出（只增不删、0s 即传、供画廊 Changes API 索引；开启加密后落于 _enc/YYYY-MM/）
    plugins/                        # 自定义节点不可变归档对象、head/pending 清单与最近 20 版历史
    env-cache/                      # 增量 Python site-packages 环境缓存（加速冷启动）
```

- **本地 SSD 工作区与同步守护**：Colab VM 本地使用 `/content/ai-studio/native/workspace/<subdir>/{user,input,output,warmup}` 作为 ComfyUI 读写目录。开机前先将 `user/`、`warmup/` 与预算内的最新 `input/` 恢复至本地 SSD，运行期由 `native_drive_sync.py`（SQLite WAL 队列 + 预生成 `fileId` 幂等续传 + SQLite 数据库只读快照上传 + `127.0.0.1:5573` Bearer 鉴权控制面）实时同步回 Drive；Studio 界面实时展示待同步数、同步失败数与最近同步成功时间。

- **内置 ComfyUI-Manager**：Colab 初始化阶段在同 Python 环境下安装 `manager_requirements.txt` 并以 `--enable-manager` 启动；通过启动日志与 `/v2/manager/queue/status` 双重校验后才宣告就绪。
- **自定义节点持久化**：第三方插件在 Colab 本地 SSD 执行，后台稳定 30 秒后自动归档校验写入 `native-comfy/plugins/`，新实例按归档高速恢复并锁定 `torch/triton/nvidia-*` 约束；支持按 64 位 `generation` 精确回滚。详见 [CUSTOM_NODES_PERSISTENCE.md](CUSTOM_NODES_PERSISTENCE.md)。
- **离线工作区管理（免开 GPU）**：原生实例停止时，可在网页直接管理 Drive 工作流分类/收藏/归档、分析跨工作流插件依赖图、离线停用重型插件跳过冷启动加载、回滚插件快照、查看启动插件 `import` 耗时遥测，并清理异常 `env-cache` 与孤立归档。详见 [NATIVE_COMFYUI_WORKSPACE_MANAGER.md](specs/NATIVE_COMFYUI_WORKSPACE_MANAGER.md)。
- **冷启动加速开关（`NATIVE_*`）**：内置并行系统/插件恢复、二进制跳过快速扫描、`uv` 依赖合并与批量安装、`.dist-info` 精确增量 `env-cache` 等多阶段优化（默认全开，可在 `.env` 按项置 `0` 回退）。详见 [启动优化 V1](specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION.md) · [启动优化 V2](specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION_V2.md)。

---

## 4. 快捷创作、工作流管理与产出归因

- **资产 → 工作流（可视化管理）**：支持在线/离线导入 ComfyUI 工作流 JSON、带元数据 PNG 图片、URL 抓取与一键导入 11 套内置预设；支持架构分类、分页封面选择（来自原生作品库）、节点图预览、模型依赖检查、API 绑定与 SillyTavern 模板导出；VPS SQLite 持久化工作流索引与按 `modifiedTime` 增量解析缓存，配合前端 SWR 实现切页秒开。
- **创作（快捷表单直连原生）**：从 Drive 原生工作流自动解析可调表单（正负提示词、分辨率/比例、多阶段采样器、Shift/CLIP Skip、参考图 `LoadImage`、LoRA 强度、一键生图前高清放大开关、JSON 提示词检测与自定义钉选节点输入），直连在线原生 ComfyUI 提交出图，结果直接落盘 Drive `native-comfy/output`，不额外占用 VPS 空间。
- **产出归因与原生作品库**：`output/` 作品写完即刻以只增不删方式直传 Drive，并附带紧凑 `appProperties`（`st_l` / `st_rh` / `st_p` / `st_u`）；结合快捷创作提交、代理工作流指纹匹配、实时 `by_file_id` 落库与画廊 Changes API 元数据补偿，自动记录每张作品的来源工作流与入口（`quick-create` / `canvas` / `relay`），支持自动设置工作流默认封面、多选来源筛选与增量 Drive 同步。

---

## 5. 专用 API 接入与 SillyTavern {#专用-api-接入}

在 **「原生 ComfyUI → API 设置」** 支持 **三档鉴权并存** 与 **三种路由形态**（同端口子路径 / 独立 HTTPS 域名 / `1024–65535` 独立监听端口）：

| 鉴权档位 | 接入地址示例 | 适用场景与安全边界 |
| --- | --- | --- |
| **强鉴权（默认，专用 API Key）** | `<SITE_URL>/comfy/native` 或 `<NATIVE_COMFY_URL>`（携带 `Authorization: Bearer <Key>`） | 服务端程序或支持自定义请求头的客户端；支持单 Key 工作流白名单授权与随时撤销；每 Key 限速 20 次/分钟、最多 4 个在途任务 |
| **弱鉴权（URL 路径短码，免中继推荐）** | `<SITE_URL>/comfy/n/<短码>` 或 `<NATIVE_COMFY_URL>/t/<短码>` | **SillyTavern / 柏宝绘**等不支持自定义请求头的插件直接填入 URL 即可连通，无需 Nginx 中继；支持一键重置短码 |
| **免鉴权（本机 / 受信内网）** | `<SITE_URL>/comfy/native` 或独立本地端口（如 `http://127.0.0.1:8188`） | 本机或同宿主机容器直连；默认仅放行回环源 IP，可按需开启局域网/容器私网与 Origin 白名单 |

### SillyTavern 接入要点 {#sillytavern}

- **推荐方式（免中继）**：在「原生 ComfyUI → API 设置」启用弱鉴权路径短码，将 `<SITE_URL>/comfy/n/<短码>` 填入 SillyTavern ComfyUI 插件地址；在「资产 → 工作流」为目标工作流点击 **「导出酒馆模板」**（`GET /api/gpu/native/workflows/export-tavern`），即可生成包含 `%prompt%` / `%negative_prompt%` / `%seed%` / `%width%` / `%height%` 占位符及固定提示词的模板。
- **传统方式（Nginx 中继注入 Bearer Key）**：如仅开放强鉴权，可参考 [sillytavern-comfy.nginx.conf.example](deploy/sillytavern-comfy.nginx.conf.example) 在本机中继注入 `Authorization: Bearer <Key>`。
- **安全隔离**：弱鉴权与免鉴权模式放开标准 ComfyUI 完整推理链路（`/prompt`、`/history`、`/view`、`/upload/image`、`/object_info`、`/system_stats`、`/queue`、`/interrupt`、`/ws`），同时**硬性封禁** `/manager/*`、`/v2/manager/*`、`/customnode/*` 等节点管理与高危接口。
- **按需自动开机**：在「API 设置」开启自动启动并保存目标账号、GPU 规格、存储模式与超时参数后，有效 `POST /prompt` 可自动拉起实例；网关最多等待 25 秒，超时返回 `503 NATIVE_STARTING` 提示后台仍在初始化。
- **显存、磁盘与 Drive 同步监控**：
  - 原生页面与运行监控实时显示 VRAM / RAM / 磁盘余量及 **Drive 同步状态**（待同步数、同步失败数、最近同步成功时间），点击 **「释放显存与节点缓存」**（`POST /api/gpu/native/free-memory`）执行 ComfyUI `/free` 卸载驻留模型，不重启进程、不删磁盘权重；
  - 开启 `auto_free_on_workflow_switch` 后，外部 API 切换不同工作流或模型且队列空闲时自动先执行 `/free`，防止跨架构切换 OOM。

---

## 6. 会话生命周期、保活与自动恢复

### 手动接管外部 Colab 实例（`NATIVE_EXTERNAL_ADOPTION_ENABLED=1`）

当无法通过 Studio 自动分配卡或希望复用自己在 Colab 网页里已连好的 GPU 时，可在 **「原生 ComfyUI → 接管外部实例」** 将同一 Google 算力账号下的空白外部 GPU 运行时交由 Studio 完全接管（不申请新卡，全程零 `/tun/m/assign` 请求）：

1. **前置条件**：在 `.env` 开启 `NATIVE_EXTERNAL_ADOPTION_ENABLED=1` 并重启服务；算力账号已完成 **Colab CLI 授权**、绑定了可用的 **Google Drive 账号**、CU 余额高于底线且当前原生槽位无冲突任务。
2. **开卡与发现**：在浏览器登录同一 Google 账号打开 Colab，新建**空白 Notebook** 并连接原生支持的 GPU（如 L4 / T4 / A100 / H100 / G4，不运行其他业务代码）；回到 Studio 选择该算力账号，点击 **「查找外部实例」**（只读查询，120 秒内有效，不默认预选、不后台轮询）。
3. **单选与完全接管**：核对 GPU 型号、内存档位、endpoint 尾号与关联 Drive 工作区，手动点选目标行并确认 **「完全接管并启动」**。接管生效后建议关闭 Colab 网页标签页（**不要点击「断开连接并删除运行时」**），避免浏览器与 Studio 并发操作同一台 VM。
4. **生命周期与安全边界**：Studio 在选中 VM 上创建独立内核（不借用浏览器内核）、建立 Native SSH、同步 Drive 工作区并启动 ComfyUI，页面卡片标记 **「外部接管 · 完全管理」**。后续同机重启、保活、凭据轮换、CU 计费与控费停机排空均按标准原生流程执行；启动失败支持原地重试或立即停止，**严禁**回落到自动新开卡、换号重抢或 L3 跨机恢复。详细设计与脱敏实机验收记录见 [手动接管外部 Colab 实例](specs/NATIVE_COMFYUI_EXTERNAL_RUNTIME_ADOPTION.md)。

- **灵活超时控制与统一停机排空**：启动时可自定义任意正整数分钟的「空闲回收时间」（默认 `NATIVE_COMFY_IDLE_MINUTES=120`）与「会话上限时间」（默认 `NATIVE_COMFY_MAX_RUNTIME_MINUTES=720`）。回收判定综合检查 `/queue`、ComfyUI-Manager 安装队列、模型预热活动、Drive API 同步守护队列（`127.0.0.1:5573`）与持久目录写句柄；所有正常停止、闲置到期、CU 软熔断与域转移路径统一经 `ensure_native_drained()` 先止新写并保持通道在线完成 `/studio_native/sync/drain` 确认 0 待传 0 错误后才关闭 SSH 并释放 GPU，排空失败则 Fail-Closed 转入 `quarantined` 保护隔离。
- **CU 熔断联动**：触及今日总上限（温和熔断）时会话进入排空模式等待既有队列与同步完成后平滑释放；触及账号余额底线（强制熔断）时执行有界快速排空后优先止损释放。
- **L0–L3 保活与恢复**：
  - **L0（默认开启）**：看门狗周期发送轻量 Colab TFE `keep-alive` 与内核保活，零额外算力成本；
  - **L1 / L2（默认开启）**：Colab 同机守护进程自动恢复异常退出的隧道、Drive 同步守护（`native_drive_sync.py`）或 ComfyUI 进程；
  - **L3（按需开启 `GPU_AUTO_RECOVERY_ENABLED=1`）**：当长驻原生实例被 Colab 意外回收时，在严格遵守原账号、原规格与 CU 熔断边界的前提下自动跨机重建继任实例并回拉所需模型。详见 [GPU_AUTO_RECOVERY.md](specs/GPU_AUTO_RECOVERY.md)。

---

## 7. Google Drive 客户端加密模式（默认关闭，可选）

Studio 支持基于 `.cgsenc` v1 统一对称加密（AES-256-GCM + HKDF-SHA256，64 KiB 流式分块）的 **Google Drive 客户端加密模式**，默认关闭，未启用用户完全沿用原有明文同步与零额外开销。

- **信任边界**：**Google Drive 客户端加密，VPS 和运行中的可信 Colab 可解密**。Google Drive 静态存储中不再暴露受保护文件的内容、原始文件名、路径、提示词、缩略图或 `st_*` 业务属性（对象统一以 `<uuid>.cgsenc` 存储，仅保留 `cgs_enc="1"`、`cgs_cat`、`cgs_kid` 属性）；模型库（`models/`）、插件归档（`plugins/`）、`env-cache/`、`datasets/` 与 `training-runs/` 不在加密范围内。
- **启用与密钥备份闭环**：
  1. 在 **「设置 → 存储与维护 → Google Drive 客户端加密」** 完成本人近期重认证（`POST /api/auth/reauth`），生成当前 `(owner_id, drive_account_id, native_drive_subdir)` 作用域独立的 32 字节主密钥；
  2. 一次性下载 `CGS-VAULT-KEY-1` 格式的 `.key` 备份文件并离线妥善保管（**严禁上传至受保护的 Google Drive**），随后在向导中重新上传该 `.key` 文件完成服务端完整核对；未完成备份确认前无法激活密钥或开启写入；
  3. 仅在无活跃会话、无进行中迁移与待续传任务时切换主开关、轮换密钥或调整输入策略：
     - `input_sync_policy=encrypted`（默认）：Colab 本地按原明文预算（启动 512 MiB / 后台 2 GiB）解密恢复与加密回传 `input/`；
     - `input_sync_policy=ephemeral`：完全跳过远端 `input/` 的列举、恢复、回填与上传，并在停机排空与 VM 复用前验证本地输入清空；
  4. 密钥环持久化于 VPS `${DATA_DIR}/vault/<scope_digest>/drive-vault.json`（目录 `0700`、文件 `0600`、独立于 `ENCRYPTION_KEY`、多容器部署共享同一 `studio-data` 卷，损坏或缺失时 fail-closed 绝不自动重建覆盖）。
- **Colab 运行时保密取钥与兼容性**：
  - 启动加密会话时，VPS 仅筛选本次最小必要密钥集合（活动密钥 + 恢复工作流/配置/输入所需历史版本，不下发仅历史作品使用的旧密钥），通过受控 **Jupyter WSS `stdin`（`password=True`）** 通道一次性交付给可信 Colab 启动脚本，并经匿名管道 FD（`close_fds=True`、`PR_SET_DUMPABLE=0`、`RLIMIT_CORE=0`）隔离传递给 `hydrate` / `sync` / `watchdog`，严禁写入 `native_secrets`、启动代码、环境变量、`sync-queue.db`、日志或让 ComfyUI 子进程继承；
  - **Native SSH** 与 **Cloudflare Tunnel** 双画布模式均完整支持；但 **仅支持 `execute_code` 的后端** 以及 **外部接管实例（`external_adopted`）** 在加密模式下会 fail-closed 阻止启动。
- **存量加密、换钥、回滚与治理联动**：
  - 在设置页存量区可先执行直连 Drive 的 **预检（`preview`）**，核对 6 类文件统计、配额/本地盘余量、冲突与历史 `input/` 处理选项（保留 / 加密迁移 / 独立授权移入回收站）后，由 `worker` 以并发 1 流式执行 `encrypt` / `rekey` / `decrypt`（支持暂停/恢复/重试/取消）；
  - 迁移原子保留收藏、归因、图床映射、工作流封面与旧 ID 重定向链，且被替换原件**仅移入 Google Drive 回收站（永不永久删除，绝不自动清空回收站）**；
  - 加密作品支持画廊缩略图、高清预览、206/416 视频 HTTP Range、PNG 工作流提取、去元数据批量 ZIP；**禁止**自动 offload 至图床，手动上传图床强制明文外发二次确认；当任一工作流出现缺钥/损坏/冲突时，模型存储治理会自动标记引用分析不完整并阻断按“未引用”自动清理；
  - 脱离 Studio 服务独立恢复或 VPS 整机灾难恢复详见 **[离线恢复与容灾指南（`scripts/cgs_decrypt.py`）](DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md)**，完整协议与实测数据见 [设计规范](specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md) 与 [实施验收记录](specs/DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md)。

---

## 8. 常用原生环境变量一览

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NATIVE_COMFY_CONNECTION_MODE` | 自动推断（新部署 `native_ssh`） | `native_ssh` 或 `cloudflare_tunnel` |
| `STUDIO_INTERNAL_RELAY_PORT` | `18789` | Native SSH 多容器内部中继端口（仅内网，`0` 禁用） |
| `STUDIO_INTERNAL_RELAY_URL` | 自动推断 | 可选覆盖内部中继源地址（如 `http://api:18789`） |
| `NATIVE_COMFY_URL` | 空 | 可选独立公网 HTTPS 域名（用于打开官方节点编辑器） |
| `NATIVE_COMFY_BACKEND_URL` | 空 | Cloudflare Tunnel 模式下的内部后端域名 |
| `NATIVE_COMFY_COMMIT` | 推荐值 | 官方 ComfyUI 40 位提交 SHA（需支持 `--enable-manager`） |
| `NATIVE_COMFY_IDLE_MINUTES` | `120` | 默认空闲回收分钟数（正整数） |
| `NATIVE_COMFY_MAX_RUNTIME_MINUTES` | `720` | 默认会话硬时限分钟数（正整数） |
| `NATIVE_COMFY_DOWNLOAD_MODE` | `range6` | Colab 本地 SSD 下载模式：`range6`（6 路分段）或 `single` |
| `NATIVE_COMFY_DOWNLOAD_CONCURRENCY` | `6` | `range6` 单文件并发连接数（`1..8`） |
| `NATIVE_COMFY_DOWNLOAD_SEGMENT_MB` | `32` | `range6` 分段大小 MiB（`4..128`） |
| `NATIVE_COMFY_DOWNLOAD_MIN_PARALLEL_MB` | `32` | 启用并发分段下载的最小文件体积 MiB（`1..1024`） |
| `NATIVE_COMFY_LOCAL_AUTO_CLEANUP` | `true` | 本地模式下载前自动 LRU 清理旧权重腾出 SSD 空间 |
| `NATIVE_COMFY_LOCAL_MIN_FREE_GB` | `20` | 本地模式自动清理与 `input/` 后台补齐保留的最小剩余空间（GB） |
| `NATIVE_DRIVE_SUBDIR` | `native-comfy` | Drive 原生工作区子目录名（独立 Canary 验收可设为 `native-comfy-canary`，`models/` 保持只读） |
| `NATIVE_INPUT_HYDRATE_BOOT_MB` / `NATIVE_INPUT_HYDRATE_MAX_MB` | `512` / `2048` | 开机优先恢复 `input/` 的字节预算与后台补齐总容量硬上限（MiB） |
| `NATIVE_COMFY_CACHE_GB` / `NATIVE_COMFY_CACHE_MAX_AGE_MINUTES` | `20` / `60` | 兼容保留字段（`drive_mount` 模式已下线并自动归一化为 `local`） |
| `NATIVE_COMFY_MAX_UPLOAD_MB` | `2048` | 透传给 ComfyUI `--max-upload-size` |
| `NATIVE_EXTERNAL_ADOPTION_ENABLED` | `0` | 原生 ComfyUI 手动接管外部浏览器开卡 Colab 运行时开关（`0` 关闭、`1` 启用；关闭后仅禁用新增发现与提交，已接管实例的查询/同步/停机仍可用；开启 Drive 客户端加密时外部接管实例被 fail-closed 阻断） |
| `DRIVE_VAULT_DIR` | `${DATA_DIR}/vault` | Drive 客户端加密主密钥环存储根目录（目录 `0700`、文件 `0600`，多容器部署须指向共享持久卷，独立于 `ENCRYPTION_KEY`） |
| `DRIVE_ENCRYPTION_REAUTH_MAX_AGE_SECONDS` | `300` | Drive 客户端加密高敏操作（生成/导入/确认密钥与明文回滚）要求的近期重认证有效期（秒，范围 `30..3600`） |
| `NATIVE_FAST_SCAN` / `NATIVE_PARALLEL_RESTORE` / `NATIVE_USE_UV` / `NATIVE_FAST_CONTROL_PLANE` / `NATIVE_ENV_CACHE` / `NATIVE_BATCH_PLUGIN_PIP` / `NATIVE_PARALLEL_BOOTSTRAP` | `1` | 原生冷启动加速开关组，任意单项置 `0` 可独立回退 |
