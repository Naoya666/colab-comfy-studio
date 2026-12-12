# Colab LoRA 炼丹工作台指南

Colab GPU Studio 内置基于锁定版本 **`shootthesound/Fizgig`**（Apache-2.0，`v9.9.5`，40 位 SHA `f5fec2bbfdb226c921944696fe3f3b6a05468a1c`）的 **LoRA 炼丹工作台**，将 **数据集整理与批量打标**、**三层配方轻炼丹（Headless CLI）**、**原生 Fizgig 工作台（Heatmaps / Repair Studio）** 与 **统一模型库 / 快捷创作** 串成完整闭环，所有数据集、检查点与断点状态均直接持久化至你的 Google Drive。

---

## 1. 启用入口与访问配置

### 1.1 网页入口开关与服务端总开关

- **前端默认隐藏**：为保持日常出图界面简洁，导航栏默认不展示「炼丹」入口。前往 **「设置 → 常规」** 开启 **「显示炼丹工作台（进阶功能）」** 即可在顶栏显示 `#/train/datasets`、`#/train/runs`、`#/train/fizgig`，并在模型库 LoRA 卡片/抽屉中解锁「送入 Repair Studio」快捷入口。
- **服务端总开关**：`.env` 中 `LORA_TRAINING_ENABLED=1` 默认开启；设为 `0` 时会在服务端全面关闭 `/api/gpu/train/*` 路由（返回 `403`）。
- **前置条件**：需已完成 **Colab CLI 授权**、**Google Drive 授权** 并设置 `GPU_REAL_ENABLED=1`、`GPU_STORAGE=drive`。

### 1.2 原生 Fizgig WebUI 访问地址（仅走 Native SSH）

**轻炼丹** 与 **数据集批量打标** 无需额外域名即可使用。若需在浏览器打开 **原生 Fizgig WebUI**（使用实时训练热力图 Heatmaps、Repair Studio 逐块修丹、高级参数与任意原生功能），可在 **「炼丹 → 原生 Fizgig → 连接配置」网页向导** 直接配置（写入数据库并即时热生效，内置 Nginx / Caddy 反代模板复制与免开机连通性预检，并可随时一键清除回退到 `.env`），或在 `.env` 中静态配置以下二选一（原生 Fizgig **强制仅通过 Native SSH 转发**，不降级也不依赖 Cloudflare Tunnel）：

| 部署方式 | 推荐配置 | 说明 |
| :--- | :--- | :--- |
| **公网 VPS（推荐）** | 网页向导「独立 HTTPS 域名」或 `LORA_FIZGIG_PUBLIC_URL=https://fizgig.example.com` | 独立 HTTPS 域名反代至 Studio `8788` 端口，网关按 `Host` 自动识别并路由至 Fizgig 代理 |
| **本机直连（无域名）** | 网页向导「独立本地端口」或 `LORA_FIZGIG_LISTEN_PORT=8790`（`1024..65535`） | 进程内热启明文 HTTP 监听（`http://<host>:8790`），不可与 Studio 主端口、中继端口或原生 ComfyUI 独立端口冲突。Docker 部署还需映射端口 |

Docker 镜像会在容器内监听已启用的 Fizgig 端口。在 Compose 的 `api.ports` 列表中追加 `"127.0.0.1:8790:8790"`，即可从宿主机访问。直接在宿主机安装时默认仅监听回环地址，可在向导中勾选允许局域网访问或设置 `LORA_FIZGIG_ALLOW_LAN=1`。

公网 Nginx 反向代理需保留原始 `Host`、关闭缓冲以支持 SSE 日志流（`/api/log`）与大文件传输，并放宽超时：

```nginx
server {
    listen 443 ssl;
    server_name fizgig.example.com;
    ssl_certificate /etc/letsencrypt/live/fizgig.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/fizgig.example.com/privkey.pem;
    client_max_body_size 0;

    location / {
        proxy_pass http://127.0.0.1:8788;
        proxy_set_header Host $http_host;
        proxy_http_version 1.1;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
```

> **安全边界**：浏览器通过 Studio 签发的一次性 `POST /_studio/fizgig-session` 交接令牌（JTI 防重放）建立会话；`fizgig_proxy` 校验用户身份与归属后，在服务端向 `127.0.0.1:8081` 注入 `Cookie: fizgig_session` 并剥离上下游 Cookie，浏览器全程不接触远端密码；且远端启动 `fizgig.py --web` 前会自动清除所有 Drive Access Token，确保 WebUI 进程无权直接访问你的 Drive。

---

## 2. 数据集工作台与批量打标（`#/train/datasets`）

### 2.1 数据集导入、编辑与导出

- **本地多图上传**：支持批量上传常见静图（单图 ≤ 32 MiB、≤ 64 MP），自动执行 EXIF 方向矫正、透明通道（RGBA）检测与自定义底色合成、集内 SHA-256 去重，并自动继承 ComfyUI / A1111 PNG 元数据中的正向提示词；**显式拒绝 GIF 与动图 WebP**。
- **作品库一键导入**：直接从原生作品库按图导入数据集。同 Drive 账号走零流量 `files.copy`；跨 Drive 账号在 `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT=1` 下走 16 MiB 零宿主机落盘流式转发。
- **大 ZIP 分片可恢复导入**：支持最大 `LORA_DATASET_MAX_ZIP_MB`（默认 `2048` MiB）的压缩包分片上传（默认每片 `64` MiB），支持断点续传、自动配对同名 `.txt` 标签文件，以及 Zip Bomb / 路径穿越 / 符号链接安全拦截。
- **在线编辑与批处理**：支持单图标签编辑（乐观锁 `expected_version` 防并发覆盖）与批量前置触发词、移除标签、查找替换。
- **标准 ZIP + `dataset.toml` 导出**：一键导出同目录图片 + 同名 `.txt` + Fizgig/Kohya 校验通过的 `dataset.toml`，便于离线备份或迁移。

### 2.2 多引擎批量打标（`dataset_caption`）

支持免 GPU 通道与 Colab 自部署通道，打标期间通过 `acked_seq` 逐批增量落库并支持人工并发编辑的乐观锁冲突二选一解决：

| 引擎 | 算力要求 | 适用场景与特点 |
| :--- | :--- | :--- |
| **HF Space WD14** / **LLM Vision API** | 免 GPU | 直接复用 Studio 已配置的反推与视觉 LLM 能力，零 CU 消耗 |
| **Colab WD14 v3**（`wd14-swinv2-v3`） | Colab `CPU`（或借用空闲 `native`） | 二次元 / 插画 Danbooru 标签批量提取；`bero` 实测 30 张图约 `150.8s` |
| **Colab Qwen3-VL**（`qwen3-vl-8b-instruct-q4`） | Colab `T4`（或借用空闲 `native`） | 常驻 `llama-server` 生成高质量自然语言描述；`bero` 实测 20 张图约 `412.5s`（稳态 ~5.5s/张） |
| **Anima 双模（`anima-dual`）** | Colab `T4`（或借用空闲 `native`） | 自动合并 WD14 标签与 VLM 自然语言，按 `<trigger>, <wd14_tags>. <vlm_caption>` 规范拼接 |

> **算力隔离**：Colab 批量打标默认使用独立 `CPU`/`T4` 并在确认末批结果完整落库、子进程退出与临时图销毁后自动释放实例；也可选择借用空闲中的 `native` 实例（严禁占用训练池 `POOL_TRAINING`）。

---

## 3. 轻炼丹三层配方与架构能力（`#/train/runs`）

轻炼丹采用 **三层渐进表单**（第 1 层选数据集与配方 → 第 2 层确认底模预设/算力/保留策略/动态 CU 预估 → 第 3 层按需展开超参、量化、`block_swap`、采样与加速预览选项），覆盖 **Anima、Krea-2 RAW、MOSS-Image Base** 三大架构共 **6 套官方配方**。

### 3.1 六套内置配方总览

| 配方 ID | 架构（CLI Family） | 场景 | 默认秩 / LR | 默认 Epoch & 留点 | 最低 GPU | 关键特性 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `anima-character` | Anima (`anima`) | 角色 | `dim=16 / α=16` · `5e-5` | 16 ep · 每 4 ep | `T4` (15G) | 默认开启 `--dop` 防底模遗忘；T4 强制 `int8`，L4 用原生 `bf16` |
| `anima-style` | Anima (`anima`) | 画风 | `dim=32 / α=16` · `8e-5` | 20 ep · 每 5 ep | `T4` (15G) | 较高秩捕捉笔触与构图，可选切换 `lokr` |
| `krea2-character` | Krea-2 RAW (`krea2`) | 角色 | `dim=16 / α=16` · `1e-4` | 16 ep · 每 4 ep | `L4` (24G) | 强制两步预缓存；L4 自动 `int8 + block_swap=8`；默认挂载 Turbo Speed LoRA 8–10 步预览 |
| `krea2-style` | Krea-2 RAW (`krea2`) | 画风 | `dim=32 / α=16` · `1e-4` | 20 ep · 每 4 ep | `L4` (24G) | 同上，较高秩适配光影/写实风格 |
| `moss-character` | MOSS-Image (`moss_image`) | 角色 | `dim=16 / α=16` · `8e-5` | 12 ep · 每 3 ep | `L4` (24G) | 强制分步预缓存 9B TE；启用 `lownoise_pct=11:7:40:8:3` 推荐调度与高频留点 |
| `moss-style` | MOSS-Image (`moss_image`) | 画风 | `dim=24 / α=16` · `1e-4` | 14 ep · 每 3 ep | `L4` (24G) | 强制预缓存 9B TE，收紧默认 Epoch 上限防早熟过拟合 |

### 3.2 官方非蒸馏底模目录与防呆护栏

所有训练底模默认采用 **`external_first` 外链直下模式**（开机由 Colab 实例经 HEAD 探测 6 路并发 HTTP Range 直拉至本地 SSD，**零 Google Drive 配额占用**）；同时可在第 2 层或原生工作台一键 **「绑定外链至模型库」** 或 **「可选缓存至 Drive」**（`POST /api/gpu/train/presets/{arch}/bind-models`）：

| 架构 | 核心底模（必选） | 可选预览组件 | 服务端强拦截（禁止误选） |
| :--- | :--- | :--- | :--- |
| **Anima** | `anima-base-v1.0.safetensors`（4.1 GB）<br>`qwen_3_06b_base.safetensors`（1.2 GB）<br>`qwen_image_vae.safetensors`（0.24 GB） | — | — |
| **Krea-2 RAW** | `krea2_raw_bf16.safetensors`（25.9 GB，非蒸馏）<br>`qwen3vl_4b_fp8_scaled.safetensors`（5.2 GB）<br>`qwen_image_vae.safetensors`（0.25 GB） | `krea2_turbo_lora_rank_64_bf16.safetensors`（0.47 GB，默认启用预览）<br>`krea2_turbo_fp8_scaled.safetensors`（13.1 GB，工作台可选） | 禁止裸训蒸馏底模 `krea2_turbo_fp8*`；<br>拦截不兼容 TE `qwen3vl_4b_int8_convrot.safetensors` |
| **MOSS-Image Base** | `moss_image_base_bf16.safetensors`（10.16 GB，非蒸馏）<br>`qwen3.5_9b_int8_convrot.safetensors`（9.75 GB，带 SHA-256）<br>`flux2-vae_small.safetensors`（0.25 GB，兼容 `flux2-vae.safetensors`） | `8-steps-dmd-lora.safetensors`（1.19 GB，可选加速预览）<br>`moss_image_sft_int8_convrot.safetensors`（5.41 GB，工作台可选） | 禁止裸训 `moss_image_sft_*` 与 `kromoss_*`；<br>拦截不兼容 GPTQ TE `qwen3.5_9b_w4a8_gptq.safetensors` |

> **注意**：
> - `nf4` 量化与 `--blocks_to_swap` 互斥，服务端会在选用 `nf4` 时自动将 `blocks_to_swap` 置为 `0`。
> - 轻炼丹与原生 Fizgig 均支持按槽位（DiT / TE / VAE / 预览组件）从 **统一模型库** 覆盖自定义权重；原生 Fizgig 还支持**不选架构预设、自由挂载最多 12 个模型库文件**（`extra_model_ids`），并在会话活跃期间自动受 Drive 存储治理引用保护。
> - 炼丹与原生 Fizgig 的 GPU 选择器已统一接入高内存规格（HighMem）、**`G4`（96 GiB，原生 `bf16` + `0 block-swap`）** 与实时/参考 CU 小时费率展示。

### 3.3 真实 Colab `T4` / `L4` 实测性能与单 Epoch 步数建议

以下数据全部来自 `bero` 服务器连接真实 Google Colab `T4`（15 GiB）与 `L4`（24 GiB）的端到端实测（`Fizgig v9.9.5`，`uv` 环境冷装耗时 L4 约 `53–69s` / T4 约 `85s`）：

| 架构 × 显卡 | 分辨率 | 服务端 `auto` 解析档位 | 实测训练峰值显存 | 实测采样期显存 / 余量 | 实测步速 | 建议单 Epoch 步数上限（≤240s） |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Anima × T4** | `768×768`（推荐） | 强制 **`int8`**（禁用无硬件模拟 BF16） | `4.2–4.6 GiB` | `~7.0 GiB` | `~8.5 s/step` | **≤ 24 步/epoch** |
| **Anima × T4** | `1024×1024` | 强制 **`int8`** | `7.38 GiB` | `7.03 GiB` | `~18.0 s/step` | **≤ 12 步/epoch** |
| **Anima × L4** | `1024×1024`（推荐） | 原生 **`bf16`**（0 block-swap） | `5.34 GiB` | `6.72 GiB` | `2.05 s/step` | **≤ 100 步/epoch** |
| **Krea-2 RAW × L4** | `1024×1024` | **`int8` + `block_swap=8`** + `--speed_lora` | `14.92–14.94 GiB` | 剩余 **`10.59 GiB`**（8-step Turbo） | `~7.5–12.3 s/step` | **≤ 28 步/epoch** |
| **MOSS-Image Base × L4** | `1024×1024` | **`int8` + `block_swap=8`** + `lownoise_pct=11:7:40:8:3` | 9B TE 预缓存后卸载，主循环低载 | 采样占用 **`4.78 GiB`**（剩余 **`16.96 GiB`**） | `~4.5 s/step` | **≤ 48 步/epoch** |

> **为什么关注单 Epoch 步数上限？**
>
> 早停（`.pause_requested`）、硬时限提前收口与温和 CU 熔断都会等待当前 Epoch 结束并在边界保存完整可续训 `state/`（存盘耗时仅 ~2.4s），随后在 `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS`（默认 `360s`）内完成上传与退出。将单 Epoch 控制在 `240s` 内可确保任何早停/熔断都能从容落盘零白练。数据集较大时，可降低 `num_repeats` 并适当提高 `max_train_epochs`。

### 3.4 挑丹、入库模型库与产物清理

1. **实时观测**：运行详情页展示 8 阶段时间轴、显存/SSD 遥测、纯 SVG Loss 曲线、脱敏尾部日志，以及 **Checkpoint × Prompt 预览矩阵**（512px WebP 缩略图内联回传，支持全屏灯箱对比）。
2. **一键两段式仅复制入库**：挑中满意的 Checkpoint 后点击 **「入库模型库」**，后端通过 `files.copy` 零下载复制到模型库内容寻址目录，并校验 `.safetensors` 魔数头与 SHA-256，入库后可直接点击 **「去创作页试用 ↗」** 在原生 ComfyUI 快捷创作表单挂载出图。
3. **独立清理（`cleanup-artifacts`）**：入库不会自动删除原始训练目录；确认不再需要续训后，可按需手动清理中间检查点、样图或 `state/`。若有活跃任务或续训引用锁（`pinned_state_folder_id`），接口会返回 `409` 阻止误删。

---

## 4. 断点续训、同机热复用与原生 Fizgig 修丹（`#/train/fizgig`）

### 4.1 断点续训（`--resume`）

- 每次训练在达到保存周期或触发优雅早停/Colab 抢占（已存在核验状态时转 `interrupted_resumable`）时，会将包含 `lora.safetensors`、`optimizer.pt`、`rng.pt` 与 `training_state.json` 的代际状态目录同步回 Drive `state/epoch-N/`。
- 在运行详情页点击 **「断点续训」** 即可追加目标 Epoch 继续训练：
  - 系统自动按架构显存门槛过滤可选 GPU（如 Krea-2 / MOSS-Image 自动屏蔽 T4）；
  - 若当前已有同规格的 `retained_idle` 或空闲 `fizgig_native` 实例，支持 **零等待同机热复用续训**（自动挂起前序 WebUI 与 Repair Studio 子进程释放显存，无需重装环境与重下底模）。

### 4.2 同机双形态热切（零重下底模）

顶部常驻的 **「炼丹算力状态条」** 跨三子页展示当前训练槽位状态、实时 CU 增量与快捷操作：

- **轻炼丹 → 原生 Fizgig**：提交轻炼丹时将「完成后策略」设为 **「保留 15/30/60 分钟」**，训练结束后点击 **「热切原生 Fizgig」**，系统在同一台 Colab VM 上直接复用意向底模与 `uv` 环境，约 `45–87s` 即可在浏览器直达原生 Fizgig WebUI，并自动桥接历史运行记录、Training Maps（Heatmaps）与 `prefs.json` 单文件底模路径。
- **原生 Fizgig → 轻炼丹 / 续训**：原生 Fizgig 空闲时发起新的轻炼丹或 `--resume`，Worker 会先终止 `fizgig.py --web` 及 Repair Studio 子进程组、彻底释放 8081 端口与显存，再原地启动 Headless 训练。

### 4.3 原生 Fizgig Repair Studio 与修丹回传闭环

- **双入口直达 Repair Studio**：
  1. 在轻炼丹运行详情页的任意 Checkpoint 卡片点击 **「送入 Repair Studio」**；
  2. 在 **「资产 → 模型库」** 的已就绪 / 仅外链 `loras` 详情抽屉或行菜单点击 **「送入 Repair Studio」**。
- 系统会自动跳转至 `#/train/fizgig`，预挂载目标 LoRA，并自动匹配对应架构的底模预设与显存门槛（Anima / Krea-2 28 blocks / MOSS-Image 42 blocks）。
- 在原生 Fizgig Repair Studio 中微调 Block 权重并保存后，后台 **Output Sync Sidecar** 会自动将新生成的 `.safetensors`（经 Google Drive Resumable Upload 断点续传）增量同步回 Drive；随后即可在原生 Fizgig 控制台右侧的产物列表中一键提升入库。

> **状态同步提示**：原生 Fizgig 模式下 `sync_state_enabled` 默认关闭（仅同步 `.safetensors` 权重与样图，不上传庞大的优化器 `state/`），如需保留原生 WebUI 训练断点可按需开启。

---

## 5. 算力隔离、CU 控费、保活与存储治理

### 5.1 独立训练槽位与开机全局抢卡

- **四池隔离（`POOL_TRAINING`）**：炼丹与原生 Fizgig 独占 `training` 实例池，与日常出图的 `native_comfy` 实例完全隔离，互不抢占。每个用户同一时间保持单活跃训练槽位（含排队抢卡期，取消立即释放）。
- **开机全局抢卡（仅向上升配）**：新建独立 GPU 实例遇上游无卡时自动接入全局 `allocation_retry`，按 GPU 优先级表 **仅向上升配**（如申请 T4 遇缺卡可自动升配 L4/A100，绝不向下突破架构显存门槛）；拿卡后服务端按 `actual_spec` 动态重算 `auto` 精度与 `block_swap`（例如 Anima 从 T4 升配至 L4 时自动从 `int8` 切换为原生 `bf16`）。

### 5.2 增量 CU 记账、两道熔断与保活

- **单次负载增量切段**：每次训练运行或原生 Fizgig 会话启动时记录 `cu_baseline_at_start`，以实时扣费增量 + 未结算时长动态费率插值精确核算本次炼丹消耗，不受同账号并发原生 ComfyUI 干扰。
- **两道真熔断联动**：
  - 触发 **今日总上限（温和熔断）** → 立即下发 `save_and_stop`，优雅存盘后自动释放实例；
  - 触发 **余额底线（强制熔断）** → 以 P0 优先级立即 `force_abort` 强停销毁，兜底止损。
- **实例中心统一续期**：在「实例中心」或顶部状态条可切换「完成后保留」与一键顺延硬上限（`extend_hard_deadline`，同步顺延提前优雅收口窗口）。
- **保活与失联自保**：默认受 L0 TFE 保活覆盖（含 `retained_idle` 保留期），不触发 L3 跨机重建（断连且已有核验 state 时自动标为 `interrupted_resumable`）；远端看门狗内置 20 分钟控制面失联自保，防止极端断网时长期空烧 CU。重要完成/早停/抢占事件自动推送 Telegram P1 `lora_training` 通知。

### 5.3 Google Drive 目录结构与存储治理

所有炼丹数据均存放在已绑定 Drive 主账号的 `AI-Studio/<owner>/` 下（仅需 `drive.file` 权限）：

```text
AI-Studio/<owner>/
  datasets/<dataset_id>/
    images/                         # 标准化后的训练原图
    manifest.json                   # 数据集清单（提交训练时冻结版本）
  training-runs/<run_id>/
    checkpoints/                    # 各 Epoch 与终版 LoRA .safetensors
    samples/                        # 训练期采样图
    state/epoch-<N>/                # 代际断点续训目录（校验完成后原子切换）
    manifest.json                   # 冻结的超参与数据集快照
```

- **Drive 存储治理联动**：在 **「资产 → 存储治理」** 中，`datasets/` 归类为 `train_datasets`、`training-runs/` 归类为 `train_runs`，杂项清理会自动放行保护这两个目录，不会误删。
- **账号与资源引用保护**：存在未清理数据集、训练运行或活跃 Fizgig 会话时，系统会自动保护对应 Drive 存储账号与计算账号不被误归档或切换；活跃/可续训任务引用的底模与数据集图片亦受软删保护。

---

## 6. 环境变量速查

以下配置均可在 `.env` 中按需调整（完整注释见 [`.env.example`](../.env.example)）：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LORA_TRAINING_ENABLED` | `1` | 服务端总开关；设 `0` 关闭全部 `/api/gpu/train/*` 端点 |
| `LORA_FIZGIG_NATIVE_ENABLED` | `1` | 是否允许启动原生 Fizgig WebUI 会话 |
| `LORA_FIZGIG_COMMIT` | `f5fec2bbfdb226c921944696fe3f3b6a05468a1c` | 锁定的 40 位 `shootthesound/Fizgig` 提交 SHA（`v9.9.5`） |
| `LORA_FIZGIG_PUBLIC_URL` | 空 | 原生 Fizgig 独立 HTTPS 域名（如 `https://fizgig.example.com`） |
| `LORA_FIZGIG_LISTEN_PORT` | `0` | 原生 Fizgig 可选独立本地监听端口（`1024..65535`，`0` 关闭） |
| `LORA_FIZGIG_ALLOW_LAN` | 直接安装为 `0`，Docker 镜像为 `1` | 独立端口监听所有 IPv4 网卡。Docker 的宿主机访问范围由端口映射决定 |
| `LORA_FIZGIG_IDLE_RETENTION_MINUTES` | `15` | 原生 Fizgig 无代理活跃后的默认空闲回收分钟数 |
| `LORA_TRAIN_MAX_POST_IDLE_MINUTES` | `60` | 轻炼丹完成后最长可保留等待热切的分钟数 |
| `LORA_TRAIN_MAX_RUNTIME_MINUTES` | `360` | 单次训练运行默认硬时限（分钟） |
| `LORA_TRAIN_GRACEFUL_STOP_LEAD_MINUTES` | `10` | 临近硬时限时提前触发优雅早停的余量（分钟） |
| `LORA_TRAIN_GRACEFUL_UPLOAD_TIMEOUT_SECONDS` | `360` | 触发早停后等待当前 Epoch 存盘与上传的最大秒数 |
| `LORA_FIZGIG_MAX_SYNC_FILE_MB` | `4096` | Output Sync Sidecar 单文件同步体积上限（MiB） |
| `LORA_TRAIN_ENV_CACHE_ENABLED` | `0` | 是否启用训练环境 Drive 缓存（默认关闭，`uv` 冷装仅 ~53–85s） |
| `LORA_DATASET_MAX_IMAGES` | `500` | 单个数据集最多图片张数 |
| `LORA_DATASET_MAX_ZIP_MB` | `2048` | 单次分片 ZIP 导入最大体积（MiB） |
| `LORA_DATASET_UPLOAD_CHUNK_MB` | `64` | 大 ZIP 导入单分片大小（MiB） |
| `LORA_DATASET_MAX_EXPORT_MB` | `4096` | 数据集标准 ZIP 导出最大体积（MiB） |
| `LORA_DATASET_EXPORT_MAX_CONCURRENCY` | `2` | 全局同时执行的数据集导出并发上限 |
| `LORA_DATASET_ALLOW_CROSS_ACCOUNT_IMPORT` | `1` | 是否允许从其他 Drive 账号作品库流式导入数据集 |
| `LORA_CAPTION_BATCH_FLUSH_SIZE` | `5` | 批量打标向控制面回报的批量大小 |
| `LORA_CAPTION_MAX_BORROW_IMAGES` | `80` | 借用空闲原生 ComfyUI 实例执行打标时的最大图片数限制 |

---

## 7. 常见问题排查

- **看不到「炼丹」导航入口？** 默认出于界面简洁在前端隐藏：请前往 **「设置 → 常规」** 开启 **「显示炼丹工作台（进阶功能）」**，并确认 `.env` 中 `LORA_TRAINING_ENABLED=1`。
- **无法在浏览器打开原生 Fizgig WebUI？** 请在「炼丹 → 原生 Fizgig → 连接配置」向导中配置独立 HTTPS 域名或独立本地端口并点击「保存配置并运行预检」（或检查 `.env` 中的 `LORA_FIZGIG_PUBLIC_URL` / `LORA_FIZGIG_LISTEN_PORT`），确认所选 Colab 账号已通过 **Colab CLI 授权**（支持 Native SSH），公网反代已设置 `proxy_buffering off`，Docker 独立端口模式已在 `api.ports` 中映射对应端口。
- **选择 Krea-2 或 MOSS-Image 时提示显存不足或 T4 置灰？** Krea-2 RAW（12B DiT）与 MOSS-Image Base（5B DiT + 9B TE）最低显存门槛为 **24 GiB（`L4` / `A100` / `G4` / `H100`）**；15 GiB 的 `T4` 仅推荐用于 Anima（768px `int8`）与 VLM 批量打标。
- **提示「单 Epoch 预计超过优雅早停窗口」？** 适当降低 `num_repeats`（增加 `max_train_epochs` 保持总步数不变），或升级到 `L4`/`A100`（如 Anima T4 改用 `768×768`），使单 Epoch 耗时控制在 `240s` 以内。
- **训练中途遇到 Colab 回收 / 抢占怎么办？** 只要至少完成过一个 Checkpoint 周期的 `state/` 核验，运行状态会自动变为 **`interrupted_resumable`**，直接在运行详情页点击 **「断点续训」** 即可从已验证的最近 Epoch 无缝续练。
- **更多底层协议与设计细节**：参见 [技术设计定稿](specs/LORA_TRAINING_STUDIO.md)、[分阶段验收记录](specs/LORA_TRAINING_STUDIO_PROGRESS.md) 与 [Colab 运行时执行协议](RUNTIME_PROTOCOL.md)。
