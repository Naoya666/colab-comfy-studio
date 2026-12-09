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

在「原生 ComfyUI」启动页与「API 设置」自动开机配置中均可选择模型存储模式，**默认均为本地模式**：

| 模式 | 运行方式与特点 |
| --- | --- |
| **本地模式（`local`，默认）** | 权重下载并校验至 **Colab 实例本地 SSD**（`/content/ai-studio/native/ComfyUI/models`，**不占用 VPS 磁盘**）。默认启用 **6 路并发 HTTP Range 206 分段下载（`range6`）**，下载完成后原子发布并自动刷新 ComfyUI 文件列表；支持自动 LRU 空间清理（`NATIVE_COMFY_LOCAL_AUTO_CLEANUP=true`，`NATIVE_COMFY_LOCAL_MIN_FREE_GB=20`）。工作流、设置、输入输出与自定义节点持久化仍使用 Drive。 |
| **Drive 挂载模式（`drive_mount`）** | 模型通过 rclone FUSE 按需缓存读取（缓存上限 `NATIVE_COMFY_CACHE_GB`，默认 20 GB；保留时长 `NATIVE_COMFY_CACHE_MAX_AGE_MINUTES`，默认 60 分钟），模型库就绪文件通过 `models/native-index/` 快捷方式直接可见。 |

### 下载源优先级与模型预热

- 在 **「设置 → 算力与调度」** 可随时热切换 **云盘优先（`drive_first`）** 或 **外链优先（`external_first`）**，运行中的原生会话会实时热同步该策略；
- 本地模式下，启动实例后可在「原生 ComfyUI」页或「创作」页触发 **模型预热**（`POST /api/gpu/native/model-preparation`）：
  - 支持传入 `workflow_ref`（直接读取 Drive 工作流）或内联工作流 JSON 及显式 `dependencies`；
  - 同实例并发请求自动去重合并下载，预热期间暂停空闲回收计时；
  - 内置 11 套预设工作流自带完整公开 HF 源元数据，也可结合统一模型库（[MODEL_LIBRARY.md](MODEL_LIBRARY.md)）预先免 GPU 入库至 Drive；
- 新模型入库后，可点击 **「重启原生 ComfyUI」**（`POST /api/gpu/native/restart`），在**不释放当前 GPU 实例**的前提下刷新模型索引并重载 ComfyUI 进程。

---

## 3. Drive 目录布局、离线工作区与插件持久化

所有原生用户数据保存在绑定 Google Drive 账号的 `AI-Studio/<owner>/` 目录下（仅使用最小 `drive.file` 权限）：

```text
AI-Studio/<owner>/
  models/
    by-sha256/<前两位>/<SHA-256>    # 统一模型库内容寻址权重
    native-index/<类别>/            # 模型库 ready 文件的 Drive 快捷方式
    library-uploads/                # 浏览器分块直传原文件
  native-comfy/
    user/                           # 原生工作流（default/workflows/）、前端与 Manager 配置
    warmup/                         # 可选自定义预热工作流目录
    input/                          # 参考图与上传素材
    output/                         # 原生图片/视频产出（统一在「作品」页增量同步管理）
    plugins/                        # 自定义节点不可变归档对象、head/pending 清单与最近 20 版历史
    env-cache/                      # 增量 Python site-packages 环境缓存（加速冷启动）
```

- **内置 ComfyUI-Manager**：Colab 初始化阶段在同 Python 环境下安装 `manager_requirements.txt` 并以 `--enable-manager` 启动；通过启动日志与 `/v2/manager/queue/status` 双重校验后才宣告就绪。
- **自定义节点持久化**：第三方插件在 Colab 本地 SSD 执行，后台稳定 30 秒后自动归档校验写入 `native-comfy/plugins/`，新实例按归档高速恢复并锁定 `torch/triton/nvidia-*` 约束；支持按 64 位 `generation` 精确回滚。详见 [CUSTOM_NODES_PERSISTENCE.md](CUSTOM_NODES_PERSISTENCE.md)。
- **离线工作区管理（免开 GPU）**：原生实例停止时，可在网页直接管理 Drive 工作流分类/收藏/归档、分析跨工作流插件依赖图、离线停用重型插件跳过冷启动加载、回滚插件快照、查看启动插件 `import` 耗时遥测，并清理异常 `env-cache` 与孤立归档。详见 [NATIVE_COMFYUI_WORKSPACE_MANAGER.md](specs/NATIVE_COMFYUI_WORKSPACE_MANAGER.md)。
- **冷启动加速开关（`NATIVE_*`）**：内置并行系统/插件恢复、二进制跳过快速扫描、`uv` 依赖合并与批量安装、`.dist-info` 精确增量 `env-cache` 等多阶段优化（默认全开，可在 `.env` 按项置 `0` 回退）。详见 [启动优化 V1](specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION.md) · [启动优化 V2](specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION_V2.md)。

---

## 4. 快捷创作、工作流管理与产出归因

- **资产 → 工作流（可视化管理）**：支持在线/离线导入 ComfyUI 工作流 JSON、带元数据 PNG 图片、URL 抓取与一键导入 11 套内置预设；支持架构分类、分页封面选择（来自原生作品库）、节点图预览、模型依赖检查、API 绑定与 SillyTavern 模板导出；VPS SQLite 持久化工作流索引与按 `modifiedTime` 增量解析缓存，配合前端 SWR 实现切页秒开。
- **创作（快捷表单直连原生）**：从 Drive 原生工作流自动解析可调表单（正负提示词、分辨率/比例、多阶段采样器、Shift/CLIP Skip、参考图 `LoadImage`、LoRA 强度、一键生图前高清放大开关、JSON 提示词检测与自定义钉选节点输入），直连在线原生 ComfyUI 提交出图，结果直接落盘 Drive `native-comfy/output`，不额外占用 VPS 空间。
- **产出归因与原生作品库**：通过快捷创作提交、代理工作流指纹匹配及后台流式 PNG 元数据回填，自动记录每张作品的来源工作流与入口（`quick-create` / `canvas` / `relay`），支持自动设置工作流默认封面、多选来源筛选与增量 Drive 同步。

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
- **显存与节点缓存管理**：
  - 原生页面实时显示 VRAM / RAM / VFS / 磁盘余量，点击 **「释放显存与节点缓存」**（`POST /api/gpu/native/free-memory`）执行 ComfyUI `/free` 卸载驻留模型，不重启进程、不删磁盘权重；
  - 开启 `auto_free_on_workflow_switch` 后，外部 API 切换不同工作流或模型且队列空闲时自动先执行 `/free`，防止跨架构切换 OOM。

---

## 6. 会话生命周期、保活与自动恢复

- **灵活超时控制**：启动时可自定义任意正整数分钟的「空闲回收时间」（默认 `NATIVE_COMFY_IDLE_MINUTES=120`）与「会话上限时间」（默认 `NATIVE_COMFY_MAX_RUNTIME_MINUTES=720`）。回收判定综合检查 `/queue`、ComfyUI-Manager 安装队列、模型预热活动、rclone 写入队列与持久目录写句柄，不会粗暴中断未完成的视频推理或 Drive 同步。
- **CU 熔断联动**：触及今日总上限（温和熔断）时会话进入排空模式等待既有队列与同步完成后平滑释放；触及账号余额底线（强制熔断）时立即停止并释放止损。
- **L0–L3 保活与恢复**：
  - **L0（默认开启）**：看门狗周期发送轻量 Colab TFE `keep-alive` 与内核保活，零额外算力成本；
  - **L1 / L2（默认开启）**：Colab 同机守护进程自动恢复异常退出的隧道、rclone 挂载或 ComfyUI 进程；
  - **L3（按需开启 `GPU_AUTO_RECOVERY_ENABLED=1`）**：当长驻原生实例被 Colab 意外回收时，在严格遵守原账号、原规格与 CU 熔断边界的前提下自动跨机重建继任实例并回拉所需模型。详见 [GPU_AUTO_RECOVERY.md](specs/GPU_AUTO_RECOVERY.md)。

---

## 7. 常用原生环境变量一览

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
| `NATIVE_COMFY_LOCAL_MIN_FREE_GB` | `20` | 本地模式自动清理保留的最小剩余空间（GB） |
| `NATIVE_COMFY_CACHE_GB` / `NATIVE_COMFY_CACHE_MAX_AGE_MINUTES` | `20` / `60` | Drive 挂载模式下的 rclone VFS 缓存上限与过期时长 |
| `NATIVE_COMFY_MAX_UPLOAD_MB` | `2048` | 透传给 ComfyUI `--max-upload-size` |
| `NATIVE_FAST_SCAN` / `NATIVE_PARALLEL_RESTORE` / `NATIVE_USE_UV` / `NATIVE_FAST_CONTROL_PLANE` / `NATIVE_ENV_CACHE` / `NATIVE_BATCH_PLUGIN_PIP` / `NATIVE_PARALLEL_BOOTSTRAP` | `1` | 原生冷启动加速开关组，任意单项置 `0` 可独立回退 |
