# Colab GPU Studio

Colab GPU Studio 是一个自托管的 ComfyUI 与 Google Colab 算力创作工作台。Web 控制面、任务队列、作品库、模型传输与实例回收服务运行在你自己的本机或 VPS 上，真实图像/视频推理与原生节点编辑由 Google Colab GPU 按需执行。

新部署默认关闭真实 GPU（`GPU_REAL_ENABLED=0`），启动后可用内置 `demo-mock` 体验完整的创作、排队与作品管理流程。接入 Google 账号后，可按需申请 Colab GPU，并结合权威 CU 账本、两道熔断保护与三域实例隔离稳定控费。

[核心特性](#核心特性) · [系统架构](#系统架构) · [快速开始](#快速开始) · [接入真实 Colab GPU](#接入真实-colab-gpu) · [原生 ComfyUI 与模型库](#原生-comfyui-与模型库) · [API 接入](#api-接入) · [运维与配置](#运维与配置) · [开发与验证](#开发与验证) · [文档索引](#文档索引)

| 手机创作页 | 桌面创作页 |
| --- | --- |
| <img src="docs/screenshots/mobile-create.png" width="240" alt="手机上的创作页面"> | <img src="docs/screenshots/desktop-create.jpg" width="640" alt="桌面上的创作页面"> |

> 当前版本真实界面截图（浅色主题），支持桌面 / 移动端响应式布局与深色、浅色、跟随系统主题切换。上游原项目只读演示见 [演示说明](docs/DEMO.md)。

---

## 核心特性

### 创作工作台、提示词反推与原生作品库

- **多端响应式、PWA 与分类设置中心**：同时适配桌面宽屏与手机触控操作，支持安装为独立 PWA 应用，提供深色 / 浅色 / 跟随系统三档主题；「设置」页按「账号与授权 / 算力与调度 / 通知与图床 / 存储与维护 / 外观与会话」分类组织，顶栏常驻**多实例实时 GPU 状态浮窗**。
- **提示词库、胶囊编辑与预设体系**：内置**提示词库、PoseWear 词库、Danbooru 全量中英词典、Wildcards 动态展开与自动补全**、**双语标签胶囊编辑器**（支持权重调节、单标签静音/删除与一键整理）、**按工作流维度固定提示词**、**LoRA 触发词快捷芯片**，以及带封面预览、收藏与改动检测的**增强预设选择器**。
- **自部署 Colab 图片提示词反推**：零商业视觉 API、宿主机零模型负担，全部推理运行于 Colab 侧，支持 **WD14 v3**（CPU/GPU 通用）、**JoyCaption Beta One** 与 **Qwen-VL**（`Qwen2.5-VL-7B` / `Qwen3-VL-8B`），提供自然语言 Caption 与 Danbooru 标签**双模式联动反推**、实时阶段耗时与 WD14 置信度零算力二次微调；原图用完即物理销毁，仅留存去元数据的私密低清缩略图。[反推设计](docs/specs/IMAGE_PROMPT_REVERSE.md) · [体验增强](docs/specs/IMAGE_REVERSE_UX_ENHANCEMENT.md)
- **原生工作流可视化管理与本地持久化缓存**：在「资产 → 工作流」直接管理 Google Drive 原生工作流，支持在线/离线 JSON、PNG、URL 导入、封面与分类管理、节点图预览与模型依赖一键移交；后端在 VPS SQLite 持久化保存工作流索引摘要与按文件修改时间增量解析缓存，配合前端 SWR 机制实现切页秒开。
- **原生作品库（Drive）、CloudFlare-ImgBed 图床与存储治理**：在「作品」页直接管理 Google Drive 原生 ComfyUI 产出（`native-comfy/output`，不额外占用 VPS 空间），支持**收藏、设为工作流封面、反推提示词、提取 PNG 工作流、批量 ZIP 下载、去元数据隐私下载**与全屏缩放/平移浏览；原生集成 **CloudFlare-ImgBed 图床**（支持 R2 / S3 / Telegram / WebDAV / Discord / Hugging Face 等通道），配合**本地存储治理**面板按需释放宿主机磁盘与维护 SQLite。

> **⚠️ 从 v1（v0.4.x 及以前）升级提示**：v2 已移除旧版托管创作模式及「Studio 作品」页签。升级前请先在旧版「作品 → Studio 作品」导出/迁移需要保留的历史图片与视频，并参考 [v1 → v2 升级与数据迁移指南](docs/MIGRATION_V2.md) 执行数据库迁移。

### GPU 实例调度、容灾与多账号治理

- **三域硬隔离与显式域转移**：严格划分 `native`（原生 ComfyUI）、`creation`（创作池：前端创作页 + 创作 API）与 `ephemeral`（一次性域：冒烟测试 + CPU 缓存准备），三域互不自动复用、互不阻塞；底层采用三域独立 `venv --system-site-packages` 隔离，支持在「算力 → 实例中心」**人工显式「转移域」**——保留底层 Colab GPU 运行时，彻底清理旧域环境并校验纯净度后原位切换至目标域，避免算力紧张期释放重抢。[三域隔离规范](docs/specs/GPU_INSTANCE_ISOLATION_AND_REUSE.md) · [显式域转移设计](docs/specs/GPU_INSTANCE_DOMAIN_TRANSFER.md)
- **创作池双向互通与启动深度优化**：网页创作与创作 API 共享常驻 ComfyUI 进程与 4 级优先级复用（已预热命中 → 规格精确匹配 → 更高规格最低档 → 空闲最近活跃），支持同机切换工作流或用户 LoRA 时原地保留环境快速重启；内置 `uv` 合并安装、并行引导、单遍双哈希 Drive 下载、本地 Stamp 哈希缓存、纯 Drive 模型自动跳过 CPU Prep 与单连接 4 MiB 流式回传等全链路提速。[创作启动优化](docs/specs/CREATION_STARTUP_OPTIMIZATION.md)
- **多账号选号策略与自动排队抢卡**：跨 GPU 申请与模型传输入口支持**智能调度 / 轮询 / 余额最多 / 空闲优先**四种选号策略；内置可配置 GPU 档位顺序表（`T4` → `T4 HighMem` → `L4` → `A100` → `G4` → `H100`，支持自动探测上游新卡与风险操作强制二次确认），并支持**自动排队重试分配**（自定义候选 GPU 池与多账号轮询，覆盖创作、原生、反推与冒烟测试）。
- **OAuth 凭据健康治理与故障摘流**：精细区分配置错误（`client_misconfigured`）与令牌失效/吊销（`reauth_required`），按 `colab` 与 `drive` 用途独立维护健康态；自动摘流失效账号并放行健康备号接管，避免单个账号吊销阻塞全局调度，同时支持账号安全归档折叠与一键换号迁移（硬保护模型库已绑定的 Drive 账号）。[凭据健康治理与换号](docs/specs/CREDENTIAL_LIFECYCLE_AND_ACCOUNT_FAILOVER.md)
- **四层主动保活与自动恢复（L0–L3）**：默认开启零新卡成本的 **L0 活跃态轻量 TFE 保活**与 **L1/L2 同机链路/挂载/ComfyUI 进程自愈**；支持通过 `GPU_AUTO_RECOVERY_ENABLED=1` 按需开启 **L3 跨机自动重建**——当长驻 `native` 或 `creation(smart/retain)` 实例被 Colab 意外回收时，在严格守原账号、原规格与 CU 熔断边界内自动拉起继任实例并回拉本地模型或重跑中断任务。[保活与自动恢复设计](docs/specs/GPU_AUTO_RECOVERY.md)

### 原生 ComfyUI、离线工作区与启动加速

- **透明代理官方编辑器**：通过独立 HTTPS 域名代理 Colab 上的官方 ComfyUI（含内置 `--enable-manager` 与完整 HTTP/WebSocket），使用 Studio 鉴权，数据通道支持 Native SSH 与 Cloudflare Tunnel。可在「连接配置」切换模式并执行免开机预检。
- **离线工作区管理（免开 GPU）**：原生实例停止时即可在网页管理 Drive 上的原生工作流（架构分类、收藏、预热隐藏与管理弹窗）、自定义插件（跨工作流依赖图分析、联动清理、离线停用跳过冷启动加载、最近 20 版历史回滚）、启动插件 `import` 耗时遥测与 `env-cache` / 孤立归档空间回收。[离线工作区管理设计](docs/specs/NATIVE_COMFYUI_WORKSPACE_MANAGER.md)
- **双模型存储、显存治理与实时观测**：默认采用 **本地模式（按需完整下载校验至 Colab 实例本地 SSD + 工作流模型预热）**，也支持切换为 **Drive 挂载模式（rclone VFS 按需缓存）**，支持同实例同步模型库索引并重启 ComfyUI；会话面板实时展示热力阶段时间轴与显存/内存条，提供**手动一键清理显存/缓存**及原生 API 切换工作流时自动释放显存。
- **节点持久化与冷启动加速**：自定义节点以校验归档持久化至 Google Drive 并在新实例自动恢复依赖；内置并行系统/插件恢复、`uv` 合并与插件依赖快速路径、`.dist-info` 精确增量 `env-cache`、异步启动扫描、IPv4 优先隧道轮询与小产物内联回传等多阶段优化（均配独立环境变量开关）。

### 统一模型库（免 GPU 准备与云端加速）

- **本地与 Colab CPU 双路入库**：独立的 CPU-only `model-worker` 支持从 Hugging Face（Model / Dataset / Space）、Civitai（含 `civitai.red`）或 HTTPS 直链流式下载权重、校验哈希并断点续传至 Google Drive；亦可在网页按需开启**可选 Colab CPU 云端下载与校验**，利用云端带宽直接校验写入 Drive，全过程不申请 GPU。
- **热配置下载源优先级与扩展生态**：支持在「设置 → 算力与调度」中热切换模型下载优先级——**云盘优先（`drive_first`）** 或 **外链优先（`external_first`）**，统一作用于原生、创作与反推场景（运行中原生会话支持实时热同步）；前端提供紧凑资产表、详情抽屉、重复检查、队列历史与批量清理，额外支持 **Impact-Subpack Ultralytics（`bbox`/`segm`）** 与 **SeedVR2** 专用模型及全量 `drive.file` 空间占用明细。

### 权威 CU 账本、实时告警与两道熔断

- **动态 GPU 费率、双轴趋势与多维度下钻分析**：按工作台本地时区（默认 `Asia/Shanghai`）以 Google 账号实时余额变动为权威基准，基于历史结算账单自动计算**动态 GPU 小时费率**并联动各算力选择器，统计今日扣费与历史累计，提供**每日 CU 消耗 + 生图数量双轴平滑面积图**、**按账号 / GPU 维度多序列对比/堆叠拆解与下钻**，支持零 CU 记录筛选及单轮任务与空闲待机精确拆解。
- **实时遥测与 Telegram Bot 分级推送**：算力页集中展示运行中实例的 GPU / VRAM / 系统内存 / VFS 缓存 / 磁盘余量与多账号余额；内置 **Telegram Bot 推送通知**，按 **P0（高危止损与凭据失效）/ P1（长耗时运维、抢卡、自动恢复、域转移与模型传输）/ P2（任务产出与每日 CU 简报）** 三级控制事件订阅并记录投递历史。
- **极简两道真熔断**：直接在网页配置并持久化，取代旧版分散的静态预算门禁：
  - **今日总上限（温和熔断）**：当日实扣达到上限后拒绝新任务；正在执行的创作任务改为完成后即释放，原生会话进入排空模式等待队列与同步完成后释放。
  - **余额底线（强制熔断）**：账号有效余额降至底线及以下时，立即阻止该账号新开并强制释放其在线实例止损（网络采样失败防误杀）。

---

## 系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-light.png">
  <img alt="Colab GPU Studio 系统架构图" src="docs/images/architecture-light.png">
</picture>

Docker Compose 默认由 4 个职责分离的容器协作（共享 `studio-data` 数据卷与同一份 `.env`）：

| 服务 | 职责 |
| --- | --- |
| `api` | 提供 React 前端静态资源、Studio / 创作 / 原生 ComfyUI HTTP & WebSocket 网关与管理接口 |
| `worker` | 消费创作、批次、冒烟、原生启动等调度任务，管理 Colab 运行时与生命周期 |
| `model-worker` | 独立执行模型权重下载、哈希校验、断点续传与 Google Drive 入库（不占 GPU） |
| `watchdog` | 定期巡检租约保活、空闲超时、硬时限排空、CU 余额采样与熔断回收 |

---

## 快速开始

### 方式一：拉取 GHCR 云端镜像部署（推荐，免本机编译）

需要 Git、Docker、Docker Compose 和 `uv`。云端预构建镜像发布于 GitHub Container Registry，原生支持 **`linux/amd64`** 与 **`linux/arm64`** 双架构（Docker 自动匹配 x86_64 VPS、ARM 服务器、树莓派与 Apple Silicon 宿主机），无需在本机或低配 VPS 编译前端与 Python 依赖：

```bash
git clone https://github.com/Naoya666/colab-comfy-studio.git
cd colab-comfy-studio
uv run python scripts/init_env.py --site-url http://127.0.0.1:8788
cp docker-compose.example.yml docker-compose.yml
docker compose pull
docker compose up -d --no-build
```

- **镜像地址与标签**：`docker-compose.example.yml` 未指定 `STUDIO_IMAGE` 时默认拉取发布版本 `ghcr.io/naoya666/colab-comfy-studio:v0.4.4`，避免正式安装跟随 `:latest` 开发分支滚动。如需锁定到具体提交或不可变摘要，可在 `.env` 中显式指定 `STUDIO_IMAGE` 为 `:sha-<7位提交SHA>` 或 `@sha256:...`（单架构镜像可指定 `:sha-<7位提交SHA>-amd64` / `-arm64`；如需跟随 `main` 开发分支可设为 `:latest`）。
- **GHCR 权限提示**：若拉取时提示 `unauthorized` / `denied`，说明该镜像包在 GitHub Packages 中为私有状态——仓库管理员可在 GitHub `Packages → colab-comfy-studio → Package settings` 将可见性设为 **Public** 以支持免登录拉取，或使用含 `read:packages` 权限的 PAT 登录：`echo <GITHUB_PAT> | docker login ghcr.io -u <GitHub用户名> --password-stdin`。

启动后访问 `http://127.0.0.1:8788`，使用 `.env` 中的 `STUDIO_PASSWORD` 登录：

1. 在「创作」页选择 `demo-mock` 提交第一条离线任务；
2. 到「任务」与「作品」页查看执行阶段和生成结果。

> **部署到 VPS 时的关键提示**：
> - 将 `--site-url` 改为实际访问的 HTTPS 地址（例如 `https://studio.example.com`），通过 Nginx / Caddy 反向代理转发默认监听的 `127.0.0.1:8788`。
> - 数据库与本地产物保存在 `studio-data` 数据卷；迁移或升级前请同时备份数据卷与 `.env`（其中的 `ENCRYPTION_KEY` 用于解密已保存的 OAuth 令牌与原生隧道凭据，切勿丢失或提交到 Git）。

**可选的 Authentik 单点登录**。在 Authentik 创建 Confidential OAuth2/OIDC Provider，选用发布到 JWKS 的非对称签名密钥（例如 RS256），将 `${SITE_URL}/api/auth/oidc/callback` 注册为严格匹配的授权回调。将 Discovery 中的 `issuer`（含末尾斜杠）、客户端 ID 和密钥填入 [`.env.example`](.env.example) 对应的 OIDC 设置。生产站点和 IdP 均使用 HTTPS。

- 推荐用专门的管理员组设置 `OIDC_ALLOWED_GROUPS`，并为 Provider 分配 `profile` scope，或用 `OIDC_ALLOWED_SUBS` 绑定固定身份。通过任一白名单的人都会获得 Studio 管理员权限。Authentik 2025.10 起默认邮箱声明未经验证，使用邮箱白名单时需要映射真实的邮箱验证结果。
- 在 Provider 将退出方式设为 Back-channel，退出地址填 `${SITE_URL}/api/auth/oidc/backchannel-logout`。Studio 退出会立即撤销本站会话。Authentik 禁用账号或结束其会话时，通过后端通知撤销关联的 Studio 会话。单纯变更 IdP 组成员时，可结束该账号的 IdP 会话以立即撤销权限，否则 Studio 会在 `OIDC_SESSION_MAX_AGE_SECONDS` 到期时重新验证，默认 15 分钟。
- 先保留密码登录并验证 SSO，再按需打开 `OIDC_DISABLE_PASSWORD_LOGIN`。可设置 `OIDC_AUTO_REDIRECT=0` 以显示手动登录入口。

### 方式二：从源码本地构建 Docker 镜像

适用于需要自行修改代码、定制镜像或在无法访问 GHCR 的环境中构建的场景（完成上述 `.env` 与 `docker-compose.yml` 初始化后执行）：

```bash
docker compose up -d --build
# 或直接运行构建与健康检查脚本
./scripts/deploy.sh
```

### 方式三：本机一体化启动 / Android Termux

如果希望在单机直接运行（不含独立 `model-worker` 容器，自动拉起 `api`、`worker` 与 `watchdog` 并在首次运行时自动生成 `.env`）：

```bash
uv sync
npm --prefix web ci
npm --prefix web run build
PYTHONPATH=api uv run python -m app.launcher --host 127.0.0.1 --port 8788
```

Android Termux 环境可直接在仓库根目录执行一键安装与启动脚本：

```bash
bash scripts/termux_setup.sh
```

### 方式四：离线 Mock 演示（零云端依赖）

需要 Python 3.11+、`uv`、Node.js 与 npm。使用临时数据库和本地文件，不发起任何外网或 Google 调用：

```bash
uv sync
npm --prefix web ci
npm --prefix web run build
uv run python scripts/offline_server.py --port 18788
```

打开 `http://127.0.0.1:18788`，使用演示密码 `mock-local-only` 登录。

---

## 接入真实 Colab GPU

系统将 **Google Colab 算力** 与 **Google Drive 存储** 解耦管理，同时支持「纯自用账号」与「第三方交付 CU（Colab CLI）+ 自有 Drive」两种常见场景：

1. **连接 Google Colab 算力（推荐网页内置 Colab CLI 授权）**：
   - 登录 Studio 后进入 **「设置 → 账号与授权」**，新增账号并点击 **「Colab CLI 授权（推荐）」**；
   - **纯自用**：点击「新窗口打开」登录自己的 Google 账号，将页面返回的 `4/0A...` 授权码粘贴回网页即可；
   - **异地 / 第三方交付 CU**：点击「复制授权链接」发给交付方，收到对方返回的授权码后粘贴回网页即可完成授权（会话持久化 30 分钟，刷新不丢失）。
   - 该向导**无需**在宿主机手动安装 `google-colab-cli`、配置 keyring 或设置 `OAUTHLIB_RELAX_TOKEN_SCOPE`，仅请求 Colab 最小必要权限（不访问对方 Drive / GCP），提交后自动加密入库并探测余额与可用 GPU；如已有现成 CLI 凭据 JSON 也可在向导底部折叠区直接导入。
   - **备用方式**：如需使用自建 GCP Web OAuth 应用授权 Colab，可点击账号卡片上的 **「Web OAuth 授权（实验性）」**（需在 GCP 开通 Colaboratory API；当前长驻保活与实时 CU 速率在 Colab CLI 通道上实测覆盖更充分）。
2. **配置 Google Drive 授权（模型库、缓存与原生 ComfyUI 必需）**：
   - 在 Google Cloud 创建一个 **Web 应用** OAuth 客户端（只需启用 **Google Drive API**，仅申请 `drive.file` 权限，不扫描网盘中其他文件），进入「设置 → 账号与授权 → Google Web OAuth 应用配置」导入 JSON 并为一个主账号完成 **Drive 授权**；
   - 若算力号与 Drive 主账号分开（如购买的第三方 CU 算力号），在算力号卡片的 **「Drive 存储来源」** 选择复用主账号的 Drive 即可，后续更换算力号不会丢失模型库与自定义节点缓存；当某个算力号凭据失效时，可直接在卡片执行一键换号迁移或归档折叠。详见 [Google Colab 与 Drive 授权配置](docs/OAUTH_SETUP.md) · [凭据健康治理与换号](docs/specs/CREDENTIAL_LIFECYCLE_AND_ACCOUNT_FAILOVER.md)。
3. **启用真实 GPU**：编辑 `.env`，将 `GPU_REAL_ENABLED` 设为 `1`（需要 Drive 模型缓存与持久化时同步设 `GPU_STORAGE=drive`，并按需确认 `STUDIO_TIMEZONE=Asia/Shanghai`），再执行 `docker compose up -d` 使配置生效。完整变量说明见 [`.env.example`](.env.example)。
4. **配置 CU 熔断保护与调度策略**：进入「算力」页设置**今日总上限（温和熔断）**与**余额底线（强制熔断）**，点击「检查可用 GPU」确认账号可分配的规格（如 T4 / L4 / A100）；如需调整 GPU 选卡顺序、配置自动排队抢卡或切换模型下载源优先级，可在「设置 → 算力与调度」中编辑；如需接收止损告警与每日 CU 简报，可在「设置 → 通知与图床」配置 Telegram Bot。详见 [CU 统计与熔断说明](docs/cu-accounting-and-fuse-redesign.md)。
5. **启用工作流草稿**：进入「资产 → 工作流」，点击内置模板右侧的**一键启用**，按五步向导完成校验、模型许可确认、依赖锁定、真实 GPU 冒烟测试与发布；也可自行导入 ComfyUI 工作流或从 PNG 图片提取。详见 [内置工作流说明](docs/BUILTIN_WORKFLOWS.md) · [工作流审核流程](docs/WORKFLOW_REVIEW.md) · [PNG 导入与 GPU 选择](docs/runtime-gpu-and-png-import.md)。

> GPU 实际可用规格受 Google Colab 当时容量影响，参考费率仅作界面提示，实际扣费以 Google Colab 账号余额流水与官方账单为准。解绑或删除 Colab CLI 账号时，默认**仅从本站移除本地凭据**而不向 Google 远端吊销令牌，避免影响其他复用端。

---

## 原生 ComfyUI 与模型库

- **连接配置**：全新部署默认使用 Native SSH，需要 Colab CLI 隧道授权、Google Drive 和确认大于 0 的 CU 余额。已有 Cloudflare 配置的部署沿用原连接方式。填写独立 HTTPS 域名可打开官方节点编辑器，留空时可使用原生 API。 [部署与验收说明](docs/NATIVE_COMFYUI.md) · [Nginx 反代示例](docs/deploy/native-comfy.nginx.conf.example)
- **会话策略、显存治理与保活**：支持自定义任意正整数分钟的「空闲回收时间」（默认 120 分钟）与「会话上限时间」（默认 720 分钟），看门狗按周期维持 L0 保活与 L1/L2 同机进程自愈（按需可开 L3 跨机自动重建）；面板支持实时显存/内存观测与**手动清理显存/缓存**，原生 API 支持切换工作流自动释放显存。
- **离线工作区管理**：原生实例未运行时，可在「工作流、插件与构建缓存管理」页面免开 GPU 直接对 Drive 中的工作流进行分类、收藏、归档与联动插件清理，离线停用重型插件或回滚历史快照，并清理异常 `env-cache` 与孤立归档。[离线工作区管理](docs/specs/NATIVE_COMFYUI_WORKSPACE_MANAGER.md)
- **统一模型库、双路入库与下载优先级**：
  - 既可通过独立 `model-worker` 在宿主机下载校验权重至 Drive，也可按需启用 **Colab CPU 云端下载与校验**直写 Drive（全程免 GPU）；
  - 原生会话与 API 自动开机默认采用 **本地模式**，配合「检查并下载此工作流所需模型」按需预热直读 **Colab 实例本地 SSD**，也可切换 **Drive 挂载模式（rclone VFS 缓存）**；可在「设置 → 算力与调度」随时热切换**云盘优先 / 外链优先**下载源。
  - 新模型入库后，可在原生页点击「重启原生 ComfyUI」，在不释放当前 GPU 实例的前提下刷新模型索引并重载进程。[模型库配置](docs/model-library-phase3.md) · [下载恢复与原生重启](docs/specs/NATIVE_COMFYUI_RESTART.md)
- **自定义节点与启动加速**：自定义节点经校验归档保存至 Google Drive 并自动恢复依赖；原生与创作模式冷启动优化（`NATIVE_*` 与 `CREATION_*` 开关组）默认开启，可按需通过环境变量独立回退。[自定义节点持久化](docs/CUSTOM_NODES_PERSISTENCE.md) · [启动优化 V1](docs/specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION.md) · [启动优化 V2](docs/specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION_V2.md) · [创作启动优化](docs/specs/CREATION_STARTUP_OPTIMIZATION.md)

---

## API 接入

所有对外 ComfyUI 兼容接口（创作 API / 原生 ComfyUI API）均支持**三档鉴权并存**（强鉴权 Bearer Key / 弱鉴权 URL 路径短码 / 免鉴权本机或受信内网），并可自由选择**同端口子路径**、**独立 HTTPS 域名**或**独立监听端口（1024–65535）**接入，SillyTavern、柏宝绘等不支持自定义请求头的客户端可直接填入路径短码 URL 免中继出图。

| 接口 | 核心能力 | 鉴权与路由方式 | 文档与示例 |
| --- | --- | --- | --- |
| **Studio API** | 上传参考素材、提交单任务/批次、查询进度与 CU 用量、下载产物 | `Authorization: Bearer <STUDIO_API_TOKEN>` | [API 调用文档](docs/API调用文档.md) · [Python 示例](docs/examples/studio_api_example.py) |
| **创作 API** | 面向已审核发布工作流的 ComfyUI 兼容接口；支持版本授权、预热复用、与网页创作池双向互通、严禁自动多开 | 强 Key / 短码 `<SITE_URL>/comfy/c/<短码>` / 本机免密；支持子路径、独立域名或独立端口 | [创作 API 文档](docs/CREATION_API.md) · [Nginx 中继示例](docs/deploy/sillytavern-creation.nginx.conf.example) |
| **原生 ComfyUI API** | 直连原生 ComfyUI 推理接口；弱/免鉴权放开 `/prompt`、`/history`、`/view`、`/upload/image`、`/ws` 等完整推理链路并硬性隔离节点管理接口 | 强 Key / 短码 `<SITE_URL>/comfy/n/<短码>` / 本机免密；支持子路径、独立域名或独立端口 | [专用 API 接入](docs/NATIVE_COMFYUI.md#专用-api-接入) · [SillyTavern 配置](docs/NATIVE_COMFYUI.md#sillytavern) · [Nginx 中继示例](docs/deploy/sillytavern-comfy.nginx.conf.example) |
| **Agent CLI & Skills (`ccs`)** | 面向 T3 Code / Codex CLI / AGY CLI 的无 SSH 接入：模型盘点去重与入库、原生与创作双酒馆 API 制作校验、创作草稿脚手架与日常生图 | `STUDIO_BASE_URL` + `STUDIO_API_TOKEN`（支持本地 `ccs config set`） | [Agent CLI 指南](docs/AGENT_CLI.md) · [工作流上新 Skill](.agents/skills/studio-workflow-onboarding/SKILL.md) · [生图 Skill](.agents/skills/studio-generate/SKILL.md) |

---

## 运维与配置

### 常用环境变量

完整配置项与注释见 [`.env.example`](.env.example)，以下列出日常部署最常调整的项：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `STUDIO_IMAGE` | `ghcr.io/naoya666/colab-comfy-studio:v0.4.4` | Docker Compose 使用的镜像地址与标签，默认固定到 `v0.4.4`，也可按需覆盖为特定提交或摘要 |
| `SITE_URL` | `http://localhost:8788` | 工作台外部访问地址，需与 Google OAuth / OIDC 回调域一致 |
| `STUDIO_PASSWORD` | `init_env.py` 自动生成 | Web 工作台登录密码 |
| `STUDIO_SESSION_TTL_SECONDS` | `43200` | 浏览器登录会话有效期（秒，范围 `300..2592000`，默认 12 小时） |
| `ENCRYPTION_KEY` | `init_env.py` 自动生成 | 数据库敏感凭据（OAuth 令牌、隧道密钥等）加密主密钥 |
| `OIDC_ENABLED` / `OIDC_ISSUER_URL` | `0` / 空 | 可选 OIDC 单点登录开关与 Discovery Issuer（配合 `OIDC_SESSION_MAX_AGE_SECONDS` 等控制重验证与白名单） |
| `GPU_REAL_ENABLED` | `0` | 真实 Colab GPU 总开关，设为 `1` 后允许申请真实算力 |
| `GPU_STORAGE` | `local` | 设为 `drive` 以启用 Google Drive 模型缓存与持久化 |
| `STUDIO_TIMEZONE` | `Asia/Shanghai` | 本地自然日切日时区，用于今日 CU 统计与每日熔断重置 |
| `GPU_ACTIVE_KEEPALIVE` / `GPU_IN_VM_SELF_HEAL` | `1` / `1` | L0 活跃态 TFE 保活与 L1/L2 同机链路/挂载/ComfyUI 进程自愈开关 |
| `GPU_AUTO_RECOVERY_ENABLED` | `0` | L3 跨机自动重建总开关（默认关闭，设为 `1` 后允许在 Colab 意外回收长驻实例时自动恢复） |
| `NATIVE_COMFY_CONNECTION_MODE` | 自动推断 | `native_ssh` 或 `cloudflare_tunnel` |
| `NATIVE_COMFY_URL` / `NATIVE_COMFY_BACKEND_URL` | 空 | 原生 ComfyUI 公网域名与 Cloudflare Tunnel 内部地址（也可直接在网页向导配置） |
| `NATIVE_COMFY_IDLE_MINUTES` / `NATIVE_COMFY_MAX_RUNTIME_MINUTES` | `120` / `720` | 原生会话默认空闲回收与会话上限时间（正整数分钟） |
| `NATIVE_*` / `CREATION_*` 优化开关组 | 默认启用 | 原生与创作模式启动加速开关组（如 `NATIVE_ENV_CACHE`、`CREATION_USE_UV`、`CREATION_SKIP_DRIVE_PREP` 等），可逐项置 `0` 回退 |

### 备份与版本升级

- **数据备份**：
  - **Docker Compose（默认命名卷 `studio-data:/data`）**：数据库位于容器内 `/data/studio.db`，请在 `api` 容器内执行备份并拷贝归档到宿主机（归档包含一致性 SQLite 快照及 `assets`、`asset-thumbs-pinned`、`gpu`、`gpu-results`、`metadata`，不会打包 `.env`，请单独安全保管 `.env` 与 `ENCRYPTION_KEY`）：

```bash
mkdir -p backups
BACKUP_PATH=$(docker compose exec -T api python scripts/backup.py --output /tmp | python3 -c "import json,sys; print(json.load(sys.stdin)['path'])")
docker compose cp "api:${BACKUP_PATH}" ./backups/
docker compose exec -T api rm -f "${BACKUP_PATH}"
```

  - **本机直接运行（非 Docker，使用 `./data/studio.db`）**：运行 `PYTHONPATH=api uv run python scripts/backup.py` 生成归档到 `./backups/`。恢复前先停止服务，再运行 `PYTHONPATH=api uv run python scripts/restore.py --archive ./backups/gpu-studio-YYYYMMDDTHHMMSSZ.tgz`，将文件名替换为实际归档名。
  - **数据恢复（Docker Compose）**：确认 `.env` 中的 `ENCRYPTION_KEY` 与备份时一致，并将下方 `archive` 设为实际归档路径。宿主机读取归档，通过标准输入传给容器。脚本在切换前校验完整归档与 SQLite。如果切换失败，脚本尝试回滚，回滚未完成时会保留暂存目录并打印路径。此时保持服务停止，先检查暂存目录中的 `previous`。

```bash
archive=./backups/gpu-studio-YYYYMMDDTHHMMSSZ.tgz
docker compose down &&
docker compose run --rm -T --no-deps api python scripts/restore.py --archive - < "$archive" &&
docker compose up -d --no-build --wait &&
docker compose exec api alembic upgrade head
```

  - **PostgreSQL**：请使用 `pg_dump -Fc`。
- **云端镜像升级（推荐）**：从 `v0.4.3` 或更早版本升级时，先在 `.env` 中将 `STUDIO_IMAGE` 设置为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.4`。之前复制的 `docker-compose.yml` 可能仍默认使用旧镜像。然后拉取目标版本并启动服务，涉及表结构更新时执行数据库迁移。详见 [v0.4.4 更新说明](docs/RELEASE_NOTES_0.4.4.md)。

```bash
docker compose pull
docker compose up -d --no-build
docker compose exec api alembic upgrade head
```

- **源码构建升级**：若采用本地构建方式，拉取代码后重建并执行迁移：

```bash
git pull
docker compose up -d --build
docker compose exec api alembic upgrade head
```

---

## 开发与验证

后端采用 **Python 3.11+ / FastAPI / SQLAlchemy 2 / Alembic**（`uv` 管理依赖），前端采用 **React 19 / TypeScript / Vite 6**（`npm` 管理依赖）。

每次推送（及手动触发 `workflow_dispatch`）都会运行 GitHub Actions。前后端测试均通过后，CI 在 `ubuntu-latest`（`amd64`）与 `ubuntu-24.04-arm`（`arm64`）上原生并行构建根目录的 `Dockerfile`：

- **推送双架构镜像到 GHCR**：两路架构各自推送 `:sha-<7位提交SHA>-amd64` / `:sha-<7位提交SHA>-arm64`，随后通过 `docker buildx imagetools create` 合并发布为多架构清单 `ghcr.io/naoya666/colab-comfy-studio:sha-<7位提交SHA>`（默认分支同步更新 `:latest` 与 `:main`，Tag 推送同步发布对应版本标签）。
- **双架构离线 Artifact 归档**：同时分别导出 `colab-gpu-studio-amd64.tar.gz` 与 `colab-gpu-studio-arm64.tar.gz` 到该次运行的 **Artifacts**（保留 14 天）。离线或受限网络环境可下载对应架构的产物 ZIP 并解压，执行 `docker load -i colab-gpu-studio-<arch>.tar.gz`，再以 `STUDIO_IMAGE=colab-gpu-studio:<完整提交SHA>-<arch> docker compose up -d --no-build` 启动。

在仓库根目录执行完整离线自动化验证与构建：

```bash
uv sync --extra test
npm --prefix web ci
uv run ruff check api tests
uv run pytest -q
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

如需进行本地端到端浏览器覆盖验证，可运行：

```bash
uv run python scripts/verify_offline.py
```

> 离线自动化测试使用本地隔离数据库与 Mock 传输，不申请真实 GPU、不消耗 CU。真实云端环境验证清单与记录见 [真实 GPU 验证](docs/REAL_GPU_VALIDATION.md) 与 [原生 ComfyUI 自动测试与真实验收](docs/NATIVE_COMFYUI.md#自动测试与真实验收)。

---

## 文档索引

| 分类 | 文档 |
| --- | --- |
| **入门与账号** | [v1 → v2 升级与数据迁移指南](docs/MIGRATION_V2.md) · [Google OAuth 与 Drive 配置](docs/OAUTH_SETUP.md) · [凭据健康治理与换号](docs/specs/CREDENTIAL_LIFECYCLE_AND_ACCOUNT_FAILOVER.md) · [内置工作流说明](docs/BUILTIN_WORKFLOWS.md) · [工作流审核与发布](docs/WORKFLOW_REVIEW.md) · [PNG 导入与 GPU 选择](docs/runtime-gpu-and-png-import.md) |
| **创作与反推** | [图片提示词反推设计](docs/specs/IMAGE_PROMPT_REVERSE.md) · [图片反推体验增强](docs/specs/IMAGE_REVERSE_UX_ENHANCEMENT.md) · [创作模式启动优化](docs/specs/CREATION_STARTUP_OPTIMIZATION.md) |
| **算力、调度与容灾** | [GPU 实例三域隔离与创作池复用](docs/specs/GPU_INSTANCE_ISOLATION_AND_REUSE.md) · [显式跨域名实例转移](docs/specs/GPU_INSTANCE_DOMAIN_TRANSFER.md) · [主动保活与 L0–L3 自动恢复](docs/specs/GPU_AUTO_RECOVERY.md) · [CU 统计与熔断设计](docs/cu-accounting-and-fuse-redesign.md) · [Colab MCP 运行时协议](docs/RUNTIME_PROTOCOL.md) |
| **原生 ComfyUI 与模型库** | [原生 ComfyUI 部署与验收](docs/NATIVE_COMFYUI.md) · [离线工作区管理](docs/specs/NATIVE_COMFYUI_WORKSPACE_MANAGER.md) · [自定义节点持久化](docs/CUSTOM_NODES_PERSISTENCE.md) · [统一模型库说明](docs/model-library-phase3.md) · [原生重启与断点续传](docs/specs/NATIVE_COMFYUI_RESTART.md) · [启动优化 V1](docs/specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION.md) · [启动优化 V2](docs/specs/NATIVE_COMFYUI_STARTUP_OPTIMIZATION_V2.md) |
| **API 接入** | [Studio API 调用文档](docs/API调用文档.md) · [创作 API 文档](docs/CREATION_API.md) · [Python 调用示例](docs/examples/studio_api_example.py) |
| **安全与参考** | [v0.4.4 更新说明](docs/RELEASE_NOTES_0.4.4.md) · [v0.4.3 更新说明](docs/RELEASE_NOTES_0.4.3.md) · [v0.4.2 更新说明](docs/RELEASE_NOTES_0.4.2.md) · [v0.4.1 更新说明](docs/RELEASE_NOTES_0.4.1.md) · [v0.4.0 更新说明](docs/RELEASE_NOTES_0.4.0.md) · [安全说明](SECURITY.md) · [演示说明与截图](docs/DEMO.md) · [真实 GPU 验证清单](docs/REAL_GPU_VALIDATION.md) |

---

## 上游致谢与许可证

- 本项目基于 [TizenryA/colab-gpu-studio](https://github.com/TizenryA/colab-gpu-studio) 持续演进，沿用 [GNU AGPL-3.0](LICENSE) 许可证。
- 原生 ComfyUI 网关代理与隧道机制参考了 [FireTable/comfy-colab-kit](https://github.com/FireTable/comfy-colab-kit)，其 MIT 许可声明保留于 [docs/licenses/comfy-colab-kit.txt](docs/licenses/comfy-colab-kit.txt)。
- ComfyUI、ComfyUI-Manager、第三方自定义节点与各模型权重均受其各自独立许可证约束，本仓库不内置第三方模型权重。
- 上游参考：[上游英文说明](README.en.md) · [上游 0.3.1 更新记录](docs/RELEASE_NOTES_0.3.1.md)
