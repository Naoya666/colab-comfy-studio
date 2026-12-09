# 统一模型库指南

Colab GPU Studio 内置独立于 GPU 实例的 **统一模型库（Model Library）**，负责在**不申请 GPU** 的前提下解析来源、校验完整性并将模型权重持久化至 Google Drive，随后在原生 ComfyUI、快捷创作与图片反推等场景中按需复用。

---

## 1. 核心架构与存储布局

模型库支持两条免 GPU 的入库通路，均将最终权重内容寻址写入绑定的长期存储 Drive 账号：

```text
AI-Studio/<owner>/models/
  by-sha256/<SHA前两位>/<完整64位SHA-256>    # 内容寻址物理文件（多记录同 Hash 自动去重）
  native-index/<类别>/<模型名>               # Drive 挂载模式下原生 ComfyUI 可见的 Drive 快捷方式
  library-uploads/<原文件>                   # 浏览器分块直传保留区
```

- **物理文件与业务元数据解耦**：模型显示名、相对子路径（如 `styles/pencil.safetensors`）、类别（`checkpoints` / `loras` / `vae` / `diffusion_models` / `text_encoders` / `controlnet` / `upscale_models` / `ultralytics/bbox` / `ultralytics/segm` / `seedvr2` 等）、架构标签、触发词均记录在 VPS 数据库 `gpu_model_library` 中，与物理存储分离。
- **独立 Drive 绑定与保护**：模型库绑定固定的 Google Drive 存储账号（`GET/PUT /api/gpu/model-library/storage-settings`），与 Colab 算力账号完全解耦；已有索引记录后禁止随意切换或删除绑定中的 Drive 账号，避免模型悬空。

---

## 2. 双路免 GPU 入库方式

### 2.1 本机 / VPS 独立 `model-worker`（默认）

- 由 Docker Compose 中独立的 `model-worker` 进程执行，不占用 Web API 线程也不申请 Colab GPU。
- **零宿主机磁盘流式直传 Drive（v2 默认启用）**：当 `MODEL_LIBRARY_LOCAL_STREAM=1` 时，对安全格式权重（`.safetensors` / `.gguf` / `.onnx`）以 **16 MiB 分块**边从上游下载、边计算 SHA-256、边通过 Google Drive Resumable Upload 直接写入网盘，**零宿主机磁盘占用**，小容量 VPS 也能轻松入库几十 GB 大模型。
- 仅在需要对受控 `.pt` / `.pth` 进行静态安全检查或显式设置 `MODEL_LIBRARY_LOCAL_STREAM=0` 时，才回退到 `MODEL_LIBRARY_SCRATCH` 临时目录落盘。

### 2.2 可选 Colab CPU 云端下载与校验

- 在 **「资产 → 模型库 → 传输设置」** 可开启 **Colab CPU 云端下载**（`PUT /api/gpu/model-library/transfer-settings`）。
- 开启后由无 GPU 的 Colab CPU 运行时直接利用云端高带宽拉取 Hugging Face / Civitai / HTTPS 权重、计算校验和并直写 Drive（全程不消耗 GPU 算力，支持多账号选号与单独停止传输实例）。

### 2.3 浏览器分块直传

- 支持在网页直接选择本地权重文件，通过 `POST /api/gpu/model-library/upload-session` 建立 Google Drive Resumable 会话由浏览器分块直传，绕过 API 普通上传体积限制。

---

## 3. 来源解析、工作流盘点与安全边界

### 3.1 支持的来源

- **Hugging Face**：支持 Model / Dataset / Space 仓库链接、具体文件 URL、以及 `repo_id + revision + filename`；自动将分支解析到 40 位不可变 commit SHA。
- **Civitai**（含 `civitai.red`）：自动解析 `model_id`、`version_id`、`file_id` 与文件哈希/元数据。
- **通用 HTTPS 直链**：支持受保护重定向与精确体积/哈希校验。
- **平台鉴权凭据**：可在「资产 → 模型库 → 来源凭据」分别加密保存 Hugging Face Token 与 Civitai API Key（使用 `.env` 的 `ENCRYPTION_KEY` 加密，永不写入 URL 或返回前端，且仅向首跳源站发送，不泄露给 CDN）。

### 3.2 工作流依赖盘点与去重

- 通过 `POST /api/gpu/model-library/inspect-workflow`（以及 `ccs models inspect` / MCP `models_inspect`）静态解析标准 ComfyUI API JSON 或画布 JSON，自动识别 Checkpoint、Diffusion Model、Text Encoder、CLIP Vision、VAE、LoRA（含 `rgthree Power LoRA`）、ControlNet、Upscale、Ultralytics、SeedVR2 等依赖；
- 支持通过 `POST /api/gpu/model-library/deduplicate` 执行库内精确哈希 / 来源身份 / 疑似同款去重；
- 支持通过环境变量 `MODEL_LIBRARY_DIRECTORIES` 与 `MODEL_DEPENDENCY_RULES` 扩展自定义类别目录与自定义加载器节点规则。

### 3.3 安全护栏

- **SSRF 与重定向防护**：仅允许公网 HTTPS，每一跳重定向均校验解析 IP 拒绝私网、回环、保留、组播与元数据地址，固定连接至已校验 IP 并保留 TLS SNI。
- **格式白名单**：默认仅接受安全权重格式（`.safetensors` / `.gguf` / `.onnx`），禁止不安全 pickle 权重无检查入库，拒绝路径穿越与凭据 URL 持久化。
- **完整性校验**：下载字节全程计算 SHA-256，若来源声明预期哈希则严格比对；上传完成核对远端 Drive 大小与 MD5 校验和后才标记为 `ready`。

---

## 4. 下载源优先级与 Colab 运行时消费

在 **「设置 → 算力与调度」**（`GET/PUT /api/gpu/settings/model-download-priority`）可随时热切换下载优先级（对运行中的原生 ComfyUI 会话实时热同步）：

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `drive_first`（默认，云盘优先） | 优先从 Google Drive 模型库副本拉取（经 Google 骨干网直达 Colab），缺失或失败时回退到模型绑定的外部来源或工作流元数据 | 已将常用大模型入库到 Drive，希望稳定高速、免受外站限流 |
| `external_first`（外链优先） | 优先从已登记的外部来源（HF / Civitai / HTTPS）直接下载至 Colab 本地 SSD，失败时自动回退 Drive 副本 | 希望节省 Drive 空间或直接利用外站直链 + 6 路分段高速下载 |

在原生 ComfyUI **本地模式（默认）**下，Colab 实例默认采用 **6 路并发 HTTP Range 206 分段下载（`NATIVE_COMFY_DOWNLOAD_MODE=range6`）**直写实例本地 SSD，并支持自动 LRU 空间回收（`NATIVE_COMFY_LOCAL_AUTO_CLEANUP=true`，`NATIVE_COMFY_LOCAL_MIN_FREE_GB=20`）。

新模型入库后，若原生 ComfyUI 实例正在运行，可在原生页面点击 **「重启原生 ComfyUI」**（不释放 GPU 实例）同步最新模型索引并重载进程。

---

## 5. 相关环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MODEL_LIBRARY_LOCAL_STREAM` | `1` | `1` 启用 16 MiB 分块流式直传 Drive（安全权重零宿主机磁盘占用）；`0` 回退本地暂存 |
| `MODEL_LIBRARY_SCRATCH` | `/data/model-scratch` | 仅在回退模式或受控 `.pt/.pth` 静态检查时使用的临时目录 |
| `MODEL_LIBRARY_MAX_FILE_BYTES` | `161061273600` (150 GiB) | 单文件入库体积上限 |
| `MODEL_LIBRARY_DIRECTORIES` | `{}` | 可选 JSON 映射，扩展自定义模型目录 |
| `MODEL_DEPENDENCY_RULES` | `{}` | 可选 JSON 映射，扩展自定义加载器节点依赖识别规则 |
| `NATIVE_COMFY_DOWNLOAD_MODE` | `range6` | Colab 本地 SSD 下载模式：`range6`（6 路并发分段）或 `single`（单流） |
| `NATIVE_COMFY_DOWNLOAD_CONCURRENCY` | `6` | `range6` 并发连接数（`1..8`） |
| `NATIVE_COMFY_DOWNLOAD_SEGMENT_MB` | `32` | `range6` 分段大小 MiB（`4..128`） |
| `NATIVE_COMFY_DOWNLOAD_MIN_PARALLEL_MB` | `32` | 触发并发分段下载的最小文件体积 MiB（`1..1024`） |
