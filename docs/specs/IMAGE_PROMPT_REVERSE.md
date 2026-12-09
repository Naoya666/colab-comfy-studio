# 创作页图片反推（自部署 Colab 多引擎）技术设计方案

> **基线版本**：本文档基于提交 `fde3a81` 编写（v2 审计修订稿），最初建立在历史[三域硬隔离模型](../archive/v1-design/GPU_INSTANCE_ISOLATION_AND_REUSE.md)、[显式域转移方案](../archive/v1-design/GPU_INSTANCE_DOMAIN_TRANSFER.md)（两者中的旧版托管 `creation` 池与跨域名转移已在 v2 原生统一架构中移除）与[主动保活和自动恢复机制](GPU_AUTO_RECOVERY.md)之上。本文档中的自部署 Colab 多引擎图片反推与原生实例借用机制在 v2 持续运行，并与后续新增的免 GPU `hf_space` / `llm_api` 反推通道协同工作。

---

## 1. 背景、目标与已确认决策矩阵

### 1.1 背景与目标

在当前创作工作流中，用户希望能够在创作页直接上传或引用参考图，反推出可用于复现画面的提示词（英文自然语言、Danbooru Tags、乃至对齐当前工作流的结构化 JSON 提示词），并无缝回填到主提示词编辑器中。

结合本项目「轻量自托管控制面 + Colab 按需/复用算力」的核心架构，本方案确立以下核心目标：

1. **纯自部署、零商业视觉 API、控制台零模型负担**：不引入外部云端视觉大模型 API，也不在 4c20g 生产宿主机上部署任何模型；全部反推推理运行在 Colab 实例侧。
2. **三模型齐发，兼顾低成本打标与高质量复现**：首批同时支持 **WD14 v3**（CPU/GPU 通用，Colab CPU 仅 `0.07 CU/h`）、**JoyCaption Beta One**（生图专精、无审查，T4 起）与 **Qwen-VL**（`Qwen2.5-VL-7B-Captioner-Relaxed` / `Qwen3-VL-8B-Instruct` 双子选项，T4 起）。
3. **灵活算力调度与显式二次确认**：反推页支持选择全部可用规格（WD14 可选 CPU + 全部 GPU；VLM 可选全部满足显存门槛的 GPU），提交时弹出二次确认，列出**新建所选规格**及全部可复用的 **`creation`（创作域）与 `native`（原生域）**空闲实例（支持降级复用展示），由用户显式选择，不做黑盒隐式决策。
4. **严格保护现有模型文件与三域边界**：反推模型仅下载至 Colab 实例本地独立目录（不挂载 Drive、不纳入模型库）；复用实例切换任务时**只清理内存/显存，绝不清理已下载的模型文件**；借用原生域实例时与原生代理写操作共享 `dispatch_lock` 互斥围栏，严格执行在途写入检查、`/queue` 空闲校验、不改域、不缩减保留时长。
5. **原图用完即丢、任务可复查**：支持本地上传、拖拽、剪贴板粘贴、**URL 上传**、选用当前参考图或作品库图片；临时上传与 URL 拉取的图片用完即物理销毁（含控制面与远端独立输入文件，绝不落入 `payload.json` 与素材库）；反推任务进入任务列表，任务详情持久记录反推文本与明确口径的算力账单（不存原图），任务页顶部增加 `全部 / 生成 / 反推` 筛选。

### 1.2 已确认产品与架构决策矩阵

| 维度 | 已确认决策 |
| :--- | :--- |
| **部署位置** | 全部推理运行在 Colab 实例；控制台宿主机（4c20g）仅做轻量图片预处理与控制面调度，不加载任何模型。 |
| **首批固定模型** | 1. **WD14 v3**（`wd-swinv2-tagger-v3` / `wd-eva02-large-tagger-v3`）<br>2. **JoyCaption Beta One**（GGUF `Q4_K_M`）<br>3. **Qwen-VL**（子选项：`Qwen2.5-VL-7B-Captioner-Relaxed` / `Qwen3-VL-8B-Instruct`） |
| **模型下载与缓存** | 方式 A：固定白名单，**不纳入「模型库」管理**；直接下载至 Colab 实例本地独立目录（**绝不挂载 Drive**）；若账号已授权 Drive，首次下载后后台通过 Drive API 缓存一份供后续新机拉取加速。 |
| **复用时磁盘与内存策略** | 跨任务复用时**只清理内存/显存，绝不清理已下载的模型文件**（生图 ↔ 反推、原生 ↔ 反推均互不删除对方模型文件）；仅显式域转移或销毁实例时清理目录。 |
| **可复用域范围** | 仅允许复用 **`creation`（创作域）** 与 **`native`（原生域）** 的空闲实例；绝不触碰 `ephemeral`（冒烟/Prep）域。 |
| **新建实例归属与生命周期** | 反推页新建的实例（CPU 或 GPU）归入 **`creation` 创作域**，可被创作域后续任务复用；反推页可配置**空闲保留时间（默认 15 分钟，无上限）**与**单个任务最长运行时长**（对齐创作域）。 |
| **创作域寿命缩短确认** | 反推保留设置仅作用于新建实例与复用的 `creation` 实例；若复用 `creation` 实例会缩短原存活时长，在二次确认弹窗给出警示并要求用户确认。 |
| **原生域借用保护** | 1. 与 `native.begin_write` 共享 `dispatch_lock` 互斥围栏，先确认无在途写入并立围栏阻塞新写，再校验上游 `/queue` 严格 `idle`（否则原子回滚）；<br>2. 不修改实例 `native` 域归属；<br>3. 不修改/不缩短原生域原定保留时长；<br>4. 仅在远端反推进程确认退出后才解除借用占用。 |
| **算力规格与降级复用展示** | WD14 可选 `CPU + 全部 GPU`；JoyCaption/Qwen-VL 可选 `全部满足 ≥15GB 显存门槛的 GPU`。二次确认弹窗必含「新建所选规格」，并列出所有满足模型最低算力门槛的空闲 `creation`/`native` 实例供用户显式点选（支持降级复用展示，如选 A100 时若 L4/T4 空闲也一并展示）；复用时以目标实例真实规格执行与计费。 |
| **入口与图片来源** | 创作页「提示词」卡片右上角按钮打开弹窗；支持 **本地上传 / 拖拽 / 剪贴板粘贴 / URL 上传 / 当前参考图或作品库挑图**；PNG 内嵌提示词支持免费直读。 |
| **图片归属与隐私** | 临时上传及 URL 拉取的原始/推理图**用完即物理销毁，绝不进入素材库、绝不写入远端 `payload.json`**；任务创建提交成功后仅在独立私有目录 `reverse-thumbs/<owner_hash>/<job_id>.webp` 留存已去元数据的低清 WebP 缩略图（400px，响应头 `Cache-Control: private, no-store`），删除/清理任务历史或执行存储治理清理时同步物理删除。详见 [IMAGE_REVERSE_UX_ENHANCEMENT.md](IMAGE_REVERSE_UX_ENHANCEMENT.md)。 |
| **任务页展示** | 反推任务接入 `jobs` 体系，[JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 顶部新增轻量筛选 **`全部 / 生成 / 反推`**；任务卡片与详情展示低清缩略图、实时阶段进度/耗时与 WD14 结构化分级/角色/标签置信度明细，支持宽弹窗零算力二次微调。 |

---

## 2. 总体架构与核心不变量

### 2.1 系统协作与数据流

```mermaid
flowchart TB
    subgraph FE["前端 (web/src)"]
        Btn["CreatePage 提示词卡片<br/>「图片反推」按钮"] --> Modal["ImageReverseModal 弹窗"]
        Modal -->|"上传 / 拖拽 / 粘贴 / URL / 选图"| StageAPI["POST /api/gpu/reverse/stage"]
        Modal -->|"点击开始反推"| PrevAPI["POST /api/gpu/reverse/preview"]
        PrevAPI --> Confirm["二次确认视图<br/>新建规格 vs 可复用 creation/native 列表<br/>(含降级标注 / 寿命缩短警告)"]
        Confirm -->|"用户显式选定目标"| SubmitAPI["POST /api/gpu/reverse/jobs"]
        Modal -->|"替换 / 追加或合并JSON / 复制 / 调画幅"| PromptBox["CreatePage 主提示词 & 尺寸"]
        JobsUI["JobsPage<br/>全部 / 生成 / 反推 筛选 + 详情复查"]
    end

    subgraph CP["控制面 (api/app — 4c20g 宿主机, 零模型)"]
        StageSvc["ReverseStageService<br/>SSRF 逐跳IP直连 + Pillow 硬像素校验 + 并发解码限流<br/>持久化暂存元数据 (未绑定30m / 排队24h, 非 Asset)"]
        RevAdmit["reverse_routes + admission<br/>先幂等查重 -> 统一算力校验 -> 原子绑定暂存<br/>native 借用走 dispatch_lock 互斥围栏"]
        Sched["Scheduler + InstanceService<br/>独立文本结果分支 + 独立进程组取消协议<br/>终态与崩溃恢复立即物理删除暂存图"]
        DB[("SQLite / Postgres<br/>jobs (job_kind=image_reverse) + reverse_stages<br/>instances / leases / cu_sessions<br/>仅存文本结果, 不存原图")]
    end

    subgraph VM["Colab 实例 VM (runtime_worker.py 受控模式)"]
        InputBin["独立 0600 输入文件 input.bin<br/>绝不写入 payload.json<br/>读入内存后、推理前立刻 unlink"]
        FreeComfy["复用前: 调本机 ComfyUI /free<br/>仅清显存/内存, 不删 ComfyUI 模型"]
        RevDir["独立隔离目录 /content/ai-studio/reverse/"]
        WD14["WD14 独立 venv<br/>onnxruntime (CPU Provider)"]
        Llama["预编译 llama.cpp 二进制<br/>JoyCaption / Qwen-VL (GGUF)"]
        ModDir["独立模型目录<br/>/content/ai-studio/reverse-models/<br/>下载到本地, 绝不挂载 Drive"]
        PollOut["写 status.json reverse_result<br/>进程退出释放 100% 显存, 保留模型文件"]
    end

    StageAPI --> StageSvc
    PrevAPI --> RevAdmit
    SubmitAPI --> RevAdmit
    RevAdmit --> DB
    Sched --> DB
    Sched -->|"独立传输 input.bin + 受控 JSON 快照"| InputBin
    InputBin --> FreeComfy
    FreeComfy --> RevDir
    RevDir --> WD14
    RevDir --> Llama
    WD14 --> ModDir
    Llama --> ModDir
    WD14 --> PollOut
    Llama --> PollOut
    PollOut -->|"build_poll_code 透传 reverse_result"| Sched
    Sched --> JobsUI
```

### 2.2 九条核心不变量

1. **宿主机零推理不变量**：控制台进程不引入 `onnxruntime`、`torch`、`llama-cpp-python` 等重推理依赖，不加载任何模型权重；仅使用现有 `httpx` + `Pillow` 完成受限 URL 拉取与缩放。
2. **原图零留存与低清缩略图治理不变量**（经 [IMAGE_REVERSE_UX_ENHANCEMENT.md](IMAGE_REVERSE_UX_ENHANCEMENT.md) 修订）：通过本地上传、剪贴板粘贴、URL 拉取传入的反推原图不生成 `assets` 行、不进入作品库；控制面临时原图与 `.thumb.webp` 在任务终态、取消或过期时立即物理删除；远端图片**绝不写入 `payload.json`**，仅通过独立 `0600` 文件 `input.bin` 传入且在 worker 读入内存后、启动推理前立即 `unlink`（不依赖 `finally`），并在取消/恢复脚本里兜底清除。仅在任务创建事务成功提交（`created == True`）后，控制面在独立私有目录 `data_dir/reverse-thumbs/<owner_hash>/<job_id>.webp` 原子落盘一份已剥离 EXIF/PNG 元数据的 400px 低清 WebP 缩略图，鉴权读取严格校验 owner 与 `Cache-Control: private, no-store`，清理任务历史或本地存储治理清理 `reverse_thumbs` 时按「先删盘、后写库」同步物理删除。
   - **实时进度与 WD14 结构化输出补充**：`job_history._WORKER_KEYS` 完整纳入 5 个 `reverse_*` 阶段，Worker 通过 `stage_started` / `stage_progress` / `stage_detail` 节流上报下载与双模型子步骤进度；WD14 输出包含 4 项全量 `ratings`、分池保留的 `character`/`general` 候选 `tags` 及实际 `*_candidate_floor` / `candidates_truncated` / `empty_at_threshold` 标记，支持前端零算力二次微调与按需懒加载本地中英词典。
3. **固定白名单与受控执行不变量**：延续 [runtime_worker.py](../../api/app/gpu/runtime_worker.py) 的安全模型——远端仅接受结构化 `image_reverse` JSON 快照，模型权重、`mmproj` 与 `llama.cpp` 构建产物均锁定精确版本与 SHA-256，禁止前端传入任意下载 URL、模型路径、原始 JSON Schema 或 Shell 命令。
4. **本地磁盘隔离与“只清内存不清模型”不变量**：反推模型固定存放在 `/content/ai-studio/reverse-models/`，反推运行时存放在 `/content/ai-studio/reverse/`，与 `creation` ComfyUI 目录和 `native` 工作区完全隔离。生图/原生 ComfyUI 的 LRU 驱逐逻辑绝不扫描或删除 `/content/ai-studio/reverse-models/`；反推下载逻辑绝不删除任何 ComfyUI 模型目录。
5. **全局环境零污染不变量**：反推依赖绝不写入 Colab 系统全局 `site-packages`，不修改 `vm_baseline_digest`；域转移（`domain-transfer`）的彻底拆除脚本同步清理 `/content/ai-studio/reverse/` 与 `/content/ai-studio/reverse-models/`，保持域转移纯净性。
6. **三域边界与原生写互斥不变量**：反推绝不复用 `ephemeral` 域实例；借用 `native` 域实例与 `native.begin_write` 共享 `dispatch_lock` 互斥围栏——有在途写入时拒绝借用，借用期间拒绝原生代理新写入，借用前确认上游 `/queue` 严格 `idle`，借用全程不修改 `instance_pool="native"` 与原生原定保留时长，且仅在远端反推进程确认退出后才解除占用。
7. **显式目标与真实规格不变量**：后端预检仅输出合法候选列表和风险标注，提交必须接收用户显式选择的 `target_mode`（`create_new` 或 `reuse_instance`）；当 `target_mode == "reuse_instance"` 时，服务端强制以目标实例的真实硬件规格执行能力校验、运行与计费，不受请求中新建意向规格干扰。
8. **幂等先于暂存与持久化绑定不变量**：提交接口严格先按 `Idempotency-Key` 查重（命中直接返回原任务），再校验暂存记录；暂存绑定 `bound_job_id` 与任务创建在同一数据库锁/事务中原子完成，防止并发删除或进程重启产生缺图任务或孤儿占用。
9. **任务可见性与非系统化不变量**：反推任务使用 `workflow_key = "tool/image-reverse"`（禁止 `system/` 前缀，避免被 [project-label.ts](../../web/src/lib/project-label.ts#L31-L34) 的 `isSystemJob` 隐藏）、`job_kind = "image_reverse"`，并归属用户当前选中的 `project_id`。

---

## 3. 固定模型白名单与 Colab 侧双引擎运行时

### 3.1 固定模型白名单与产物锁定规范

新建后端模块 `api/app/gpu/reverse_models.py`，作为模型清单的唯一真实来源（Single Source of Truth），不入库 `model_library`：

| `model_key` | 分组 (`family`) | 展示名 | 后端 (`engine`) | 算力要求 (`min_compute` / `min_vram_gb`) | 源仓库 & 锁定文件清单 | 预估磁盘体积 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `wd14-swinv2-v3` | `wd14` | WD14 SwinV2 v3（标准·极速） | `onnx_wd14` | `cpu` / `0` | `SmilingWolf/wd-swinv2-tagger-v3` (`model.onnx` + `selected_tags.csv`) | ~470 MB |
| `wd14-eva02-large-v3` | `wd14` | WD14 EVA02-Large v3（高精度） | `onnx_wd14` | `cpu` / `0` | `SmilingWolf/wd-eva02-large-tagger-v3` (`model.onnx` + `selected_tags.csv`) | ~1.27 GB |
| `joycaption-beta-one-q4` | `joycaption` | JoyCaption Beta One（Q4_K_M） | `llama_cpp_vlm` | `gpu` / `15` | 固定 `JoyCaption Beta One` GGUF `Q4_K_M` + 配套 SigLIP `mmproj-f16.gguf` | ~5.4 GB |
| `qwen25-vl-7b-captioner-relaxed-q4` | `qwen_vl` | Qwen2.5-VL-7B Captioner Relaxed（生图专精·无审查） | `llama_cpp_vlm` | `gpu` / `15` | 固定 `Qwen2.5-VL-7B-Captioner-Relaxed` GGUF `Q4_K_M` + 配套 `mmproj-f16.gguf` | ~5.6 GB |
| `qwen3-vl-8b-instruct-q4` | `qwen_vl` | Qwen3-VL-8B Instruct（细节/OCR/JSON） | `llama_cpp_vlm` | `gpu` / `15` | 固定 `Qwen3-VL-8B-Instruct` GGUF `Q4_K_M` + 配套 `mmproj-f16.gguf` | ~6.0 GB |

#### 产物与运行时兼容性强制锁定（Phase 1 合并门禁）
由于多模态 GGUF（尤其是不同社区量化产出的 `Qwen2.5-VL-7B-Captioner-Relaxed`、`Qwen3-VL-8B` 与 `JoyCaption` 的 `mmproj` 格式）对 `llama.cpp` 的 `mtmd` 构建版本敏感，实施 Phase 1 代码合入前**必须将以下元数据静态锁定在 `reverse_models.py` 中，并经真实 Colab 最小硬件实测通过**：
1. 每个模型文件的精确 `repo_id`、`revision`（40 位 Git Commit SHA）、`filename`、`expected_bytes` 与 `sha256`；
2. 配套的 `llama.cpp` 预编译构建精确 `release_tag`、下载 URL、`expected_bytes`、`sha256` 及每个 VLM 声明的 `required_llama_cpp_tag`（若未来不同 VLM 需不同构建版本，允许按 `runtime_variant` 共存独立子目录，默认优先选择一套同时通过三款 VLM 实测的统一构建版本）；
3. `runtime_worker.py` 下载与加载前强制校验 SHA-256，校验失败立即删除 `.part` 并报错 `reverse_artifact_checksum_mismatch`。

### 3.2 两套轻量化隔离运行时

所有反推运行文件位于 `/content/ai-studio/reverse/`，严格隔离不碰系统全局包与 ComfyUI venv：

1. **WD14 引擎（`onnx_wd14`）**
   - 目录：`/content/ai-studio/reverse/wd14-venv`（独立 `venv`，不继承 ComfyUI venv）。
   - 依赖：`onnxruntime` + `pillow` + `numpy`（锁定兼容版本范围，体积 <150MB，安装 ~5–10 秒）。
   - 推理策略：在 CPU 与 GPU 实例上统一使用 `onnxruntime` 的 `CPUExecutionProvider`——单张耗时仅 0.5–2 秒，彻底规避 `onnxruntime-gpu` 与 Colab CUDA/cuDNN 版本冲突，且复用 GPU 实例时**零显存占用**。
2. **VLM 引擎（`llama_cpp_vlm`：统一驱动 JoyCaption Beta One 与 Qwen-VL）**
   - 目录：`/content/ai-studio/reverse/llama-cpp/{release_tag}/`。
   - 安装方式：下载官方固定 `release_tag`（带 SHA-256 校验）的 Linux x86_64 CUDA 预编译包（含 `llama-mtmd-cli` 及共享库），直接解压至隔离目录，**不执行 `pip install`**。
   - 推理参数基线（针对 T4 16GB / L4 24GB 稳定性优化）：
     - `--n-gpu-layers 99`、`--ctx-size 4096`、`--no-warmup`（按实际实测调优）；
     - 通用模式 `--temp 0.6 --top-p 0.9 --repeat-penalty 1.05`；`workflow_json` 模式 `--temp 0.2`；
     - 输入图片长边已由控制面缩放至 `≤ 1344px`，避免高分辨率 patch token 在 T4 上触发 OOM。
   - 进程生命周期：采用 `llama-mtmd-cli` 单次独立子进程组（`start_new_session=True`）执行——从本地 SSD 加载 5GB GGUF 到显存约 3–6 秒，换来**进程退出即 100% 释放显存、取消时可直接精确终止进程组、与生图/原生零常驻冲突**的确定性行为。

### 3.3 模型本地下载与 Drive 加速缓存协议

1. **绝不挂载 Drive**：模型落地到 Colab 本地 SSD：`/content/ai-studio/reverse-models/{model_key}/{filename}`，下载写 `.part` → 校验字节数与 SHA-256 → 原子 `os.replace`。
2. **三级获取顺序**：
   1. **本地命中**：`/content/ai-studio/reverse-models/{model_key}/` 文件齐全且本地哈希缓存匹配 → 直接复用（`stage = reverse_model_reuse`）。
   2. **Drive API 缓存命中**（若账号已授权 Drive 且快照下发了 `drive_access_token`）：查询 Drive 固定隐藏目录 `ColabGPUStudio/_reverse_cache/{model_key}/`，命中则复用 [runtime_worker.py](../../api/app/gpu/runtime_worker.py) 现有 Drive API 流式下载到本地 SSD（不挂载 FUSE），校验 SHA-256。
   3. **白名单直连下载**：从白名单固定 `repo_id@revision` 下载到本地 SSD；校验通过后若账号已授权 Drive，后台回填至 `ColabGPUStudio/_reverse_cache/{model_key}/`（回填失败仅记 warning，不影响本次反推结果）。
3. **只清内存不清模型与磁盘保护**：
   - 下载前校验 `/content` 剩余空间是否 `>= required_bytes + 3 GiB`；不足时直接失败返回 `reverse_disk_insufficient`，**绝不自动删除已有 ComfyUI 或原生模型文件**。
   - 改造 [runtime_worker.py](../../api/app/gpu/runtime_worker.py) 现有生图 LRU 驱逐逻辑，显式将 `/content/ai-studio/reverse/` 与 `/content/ai-studio/reverse-models/` 加入永久保护白名单，生图过程绝不清理反推模型。

### 3.4 跨任务复用时的显存/内存清理协议

| 任务切换方向 | 执行动作 | 模型文件状态 |
| :--- | :--- | :--- |
| **创作域生图 → 反推（VLM）** | 远端 worker 启动 `llama-mtmd-cli` 前向本机 `127.0.0.1:8188/free` 发送 `{"unload_models": true, "free_memory": true}` 并校验空闲显存满足 `min_vram_gb`（留余量）；执行完毕子进程退出 100% 归还显存。 | 双方模型**全部保留**。 |
| **原生域 ComfyUI → 反推（VLM）** | 1. 此时控制面 `dispatch_lock` 借用围栏已阻塞原生代理新写；<br>2. 远端二次校验 `127.0.0.1:8188/queue` 严格为空；<br>3. 调 `127.0.0.1:8188/free` 释放显存与内存；<br>4. 执行 `llama-mtmd-cli`，结束后进程退出归还全部显存，原生 ComfyUI 进程与代理端口全程存活。 | 双方模型**全部保留**。 |
| **生图 / 原生 → 反推（WD14 CPU Provider）** | WD14 仅走 `onnxruntime` CPU 推理，无需抢占 GPU 显存（仅当本机可用系统 RAM `< 3 GiB` 时才调 `/free` 释放 ComfyUI 内存缓存）。 | 双方模型**全部保留**。 |
| **反推 → 创作域生图 / 原生继续出图** | 反推子进程退出后显存/内存已 100% 释放；生图任务进入前额外确认无残留反推进程，不做任何磁盘模型清理。 | 反推模型**全部保留**。 |
| **显式域转移（`domain-transfer`）** | 域转移拆除脚本同步删除 `/content/ai-studio/reverse/` 与 `/content/ai-studio/reverse-models/`，保证转域纯净度。 | 随域转移一并清空。 |

### 3.5 反推风格模板与结构化 JSON 约束

| `output_style` | 适用模型 | 说明 |
| :--- | :--- | :--- |
| `english_detailed` | JoyCaption / Qwen-VL | 详细英文自然语言（主体、姿态、服装、构图、光线、色调、背景、质感，禁止寒暄开场白）。 |
| `english_concise` | JoyCaption / Qwen-VL | 精炼英文自然语言（2~4 句核心描述）。 |
| `danbooru_tags` | WD14 / JoyCaption / Qwen-VL | 逗号分隔英文 Danbooru 标签；WD14 走置信度阈值过滤（默认通用 `0.35`、角色 `0.85`、默认去下划线空格化、可选是否保留评分标签）；VLM 走 Tag 专用模板。 |
| `chinese_detailed` | Qwen-VL | 详细中文自然语言描述。 |
| `workflow_json` | Qwen-VL（推荐）/ JoyCaption | **仅当绑定工作流主提示词为 JSON 类型时可用**：前端提交 `workflow_id`（及 `workflow_version`），**由服务端从该已发布工作流的权威 manifest 解析 `json_schema` 与 `default` 示例**（绝不信任前端直接传入任意 schema），注入受控 System Prompt 约束模型输出严格 JSON；结果经 `stripMarkdownJsonFence` 与 `parse_json_prompt` 校验，记录 `json_valid` 与 `parsed_json`（解析失败时保留原始文本与警告，方便用户微调）。 |

VLM 模式额外支持可选 `extra_instruction`（纯文本，长度 ≤ 500 字符），作为附加微调要求拼接至 User Prompt（系统指令仍具最高约束优先级）。

---

## 4. 图片来源、URL 安全拉取与“用完即丢”暂存机制

### 4.1 五种图片来源与全来源统一安全限额

所有图片来源在提交反推前统一调用 `POST /api/gpu/reverse/stage` 标准化为临时暂存句柄 `staged_image_id`：
1. **本地上传**（`multipart/form-data`）
2. **拖拽上传**（同上）
3. **剪贴板粘贴**（`Ctrl+V` / `Cmd+V`，同上）
4. **URL 上传**（JSON 传入 `http://` 或 `https://` 链接，控制面安全拉取）
5. **当前参考图 / 作品库挑图**（JSON 传入 `asset_id`，校验归属后直接读取原资产路径，不复制新资产、不在任务结束时删除原资产）

#### 全来源统一资源与解码上限（覆盖本地上传、粘贴、URL 与资产读取）
- **最大原始字节数**：`20 MiB`（`20 * 1024 * 1024` 字节）；文件上传流与 URL 下载流超过上限立即中断返回 `413 REVERSE_IMAGE_TOO_LARGE`。
- **最大图像像素数（硬拒绝，不依赖 Pillow 默认告警）**：
  - 统一设 `MAX_REVERSE_IMAGE_PIXELS = 64_000_000`（64 MP）；
  - 开启 `warnings.simplefilter("error", Image.DecompressionBombWarning)`，**且在 `Image.open()` 解析文件头后、像素解码前显式校验 `img.width * img.height <= 64_000_000` 及单边 `<= 16384`**，超限立即返回 `400 REVERSE_IMAGE_TOO_MANY_PIXELS`（彻底规避 Pillow 默认 1x 仅告警、2x 才抛错的行为）。
- **允许格式**：仅 `PNG / JPEG / WebP / GIF / BMP`（通过魔数与 Pillow 解码双重验证，动图仅取首帧）。
- **PNG 元数据读取上限**：解析 PNG 内嵌提示词（ComfyUI `prompt`/`workflow` 或 A1111 `parameters`）时，限制单文本块解压后 ≤ `512 KiB`、累计文本块解压 ≤ `2 MiB`、最大块数 ≤ `2000`（防恶意 `zTXt`/`iTXt` 压缩炸弹）；超限跳过元数据提取但不影响正常图片缩放。
- **控制面并发解码限流**：宿主机使用进程内 `threading.BoundedSemaphore(4)` 限制并发 Pillow 解码与缩放数，获取超时（5 秒）返回 `429 REVERSE_STAGE_BUSY`，保护 4c20g 生产宿主机内存与 CPU 稳定性。

### 4.2 URL 图片拉取安全规范（纵深 SSRF 防护）

新建模块 `api/app/reverse_url_fetch.py`，严格满足以下出站安全约束：

1. **协议与格式校验**：仅允许 `http` 与 `https`；禁止 `userinfo`（`user:pass@host`）；URL 长度 ≤ `2048`；禁止非标准控制字符。
2. **禁止使用环境代理**：底层 `httpx.Client` / `httpcore` 连接池**强制 `trust_env=False`**，严禁通过环境变量 `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` 绕过地址校验或探测代理内网。
3. **严格的公网 IP 判定（覆盖 `100.64.0.0/10` 等保留段）**：
   - 将解析出的每个 IPv4/IPv6 地址先解包 IPv4-mapped IPv6（`ip.ipv4_mapped or ip`）；
   - 必须同时满足：
     - `ip.is_global is True`；
     - 且 `not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)`；
     - 且**显式拒绝**以下额外保留网段（防止不同 Python 小版本 `is_private`/`is_global` 语义差异）：`100.64.0.0/10`（CGNAT）、`0.0.0.0/8`、`169.254.0.0/16`、`192.0.0.0/24`、`192.0.2.0/24`、`198.18.0.0/15`、`198.51.100.0/24`、`203.0.113.0/24`、`240.0.0.0/4`、`255.255.255.255/32`、`fc00::/7`、`fe80::/10`、`::/128`、`::1/128`、`100::/64`、`2001:db8::/32`。
   - 任一解析结果不合法即整次拒绝并返回 `400 REVERSE_URL_BLOCKED`。
4. **每跳强制固定连接已校验 IP（彻底杜绝 DNS Rebinding）**：
   - 禁用 `follow_redirects=True`，手动循环处理 `301/302/303/307/308`，最多 **5 跳**；
   - **每一跳**重新做 URL 校验与 DNS 解析，验证全部解析 IP 为合法公网 IP 后，**强制只连接已校验的那个具体 IP 地址**（通过自定义 `httpcore.NetworkBackend` / 连接目标覆盖将 TCP 目标锁定为该 IP，同时保留原域名的 `Host` 请求头与 HTTPS 的 TLS `sni_hostname` + 证书域名校验），**绝不允许 HTTP 客户端二次解析域名**；
   - 不转发任何控制面 Cookie 或凭据头。
5. **全流程 30 秒总期限（涵盖 DNS + 重定向 + 连接 + 流式读取）**：
   - 在请求开始时记录 `deadline = time.monotonic() + 30.0`；
   - DNS 解析、每一跳的连接超时 `min(10.0, remaining)`、每次流式分块读取超时 `min(15.0, remaining)` 全部受同一个 `deadline` 约束；任一阶段剩余时间 `<= 0` 立刻中止并返回 `504 REVERSE_URL_TIMEOUT`。
   - 单测可通过注入自定义 `NetworkBackend` / `Transport` 验证逐跳重定向、IP 锁定与超时，生产环境绝不放行内网。

### 4.3 持久化暂存绑定、远端独立传输与“用完即丢”销毁协议

#### 1. 暂存元数据持久化与两档保留上限
- **存储分离**：
  - 图片二进制存放在控制面私有临时目录 `{settings.data_dir}/tmp/reverse_stage/{owner_hash}/{staged_image_id}.jpg`（权限 `0600`，已缩放到长边 `≤ 1344px` JPEG `quality=90`，约 150~400 KB）；**不写入 `assets` 表，不暴露任何图片访问/下载路由**。
  - 暂存元数据持久化入数据库（新增轻量实体集合 `reverse_stages`，复用现有 `Store` JSON 实体表结构），记录：
    `{id, owner_id, source_kind, source_host_or_label, source_asset_id, orig_width, orig_height, file_path, state ("staged" | "bound" | "consumed" | "deleted"), bound_job_id, created_at, expires_at, bound_expires_at}`。
    *(URL 来源仅存脱敏域名 `source_host`，绝不存完整 URL 或 QueryString。)*
- **两档保留上限**：
  - **未绑定任务（`state == "staged"`）**：`expires_at = created_at + 30 分钟`；
  - **已绑定任务（`state == "bound"`）**：`bound_expires_at = bound_at + 24 小时`（防止极端长排队导致临时图片无限期留存；若任务排队超 24 小时仍未启动，由 watchdog 自动置为 `failed`（`reverse_stage_queue_timeout`）并立刻物理删除暂存文件）。
- **原子绑定与幂等重放顺序**：
  - `POST /api/gpu/reverse/jobs` 在数据库锁/事务中严格按以下顺序执行：
    1. **先查 `Idempotency-Key`**（对齐原 v1 `admission.py` 幂等策略）：若已存在同键任务且请求体哈希一致，**直接返回原任务**（即便此时任务已完成且暂存图已删除，也绝不误报 `410`）；若哈希不一致返回 `409 IDEMPOTENCY_CONFLICT`。
    2. 再查询 `reverse_stages` 记录：校验归属、`state == "staged"`、未过 `expires_at`、磁盘文件存在（若为 `asset` 来源则校验原资产可读）。
    3. 在同一事务内更新 `reverse_stages` 为 `state = "bound", bound_job_id = job.id, bound_expires_at = now + 86400` 并创建 `jobs` 记录（若为 `native` 借用则在同一围栏内完成绑定与失败回滚）。
  - `DELETE /api/gpu/reverse/stage/{staged_image_id}` 仅允许删除 `state == "staged"` 且 `bound_job_id is None` 的记录；若已绑定任务则拒绝删除（返回 `409` 或静默忽略），彻底消除“关窗删除与提交并发产生缺图任务”的竞态。

#### 2. 远端独立输入传输与推理前即刻销毁（彻底杜绝 `payload.json` 副本）
现有 [mcp.py](../../api/app/gpu/mcp.py#L187-L206) 的 `build_launch_code` 会将启动快照完整写入 `/content/ai-studio/{execution_id}/payload.json` 且保留在远端磁盘。反推任务**严禁将图片字节写入 `payload.json`**，改用专用受控启动函数 `mcp.py::build_reverse_launch_code(execution_id, payload, image_bytes, ...)`：

1. `payload.json` 仅包含不含图片字节的纯元数据快照（`mode="image_reverse"`, `model_key`, `output_style`, `extra_instruction`, `schema_spec`, `wd14_params`, `input_path="/content/ai-studio/{execution_id}/input.bin"`）。
2. 启动脚本以权限 `0600` 将图片字节单独写入 `/content/ai-studio/{execution_id}/input.bin` 后立即拉起 `runtime_worker.py` 子进程。
3. **`runtime_worker.py` 推理前即刻删盘**：worker 启动后第一步将 `input.bin` 读入内存字节缓冲区并校验非空，**在加载模型与启动推理子进程之前立刻 `os.unlink(input.bin)`**（对于 `llama-mtmd-cli` 等需读文件参数的外部二进制：优先走标准输入/命名管道或 `/dev/shm/rev_{execution_id}.jpg`（纯内存 tmpfs，`0600`），且在 `llama-mtmd-cli` 启动后立即由 `finally` + 取消脚本 + watchdog 清理；在任何情况下绝不将图片写回持久盘 `payload.json` 或日志）。
4. **四重兜底清理（覆盖完成、取消、强杀崩溃、失联重启）**：
   - **控制面**：任务进入任意终态（`completed`/`failed`/`failed_final`/`cancelled`）时立刻 `unlink` 控制面暂存文件并将 `reverse_stages.state` 标为 `"deleted"`；服务 `lifespan` 启动与 watchdog 每 5 分钟清扫过期未绑定文件、超 24 小时排队文件、以及指向终态/不存在任务的孤儿暂存文件。
   - **远端 VM**：
     - 正常路径：worker 读入内存后即刻 `unlink(input.bin)`，推理结束清理 `/dev/shm/rev_{execution_id}.jpg`；
     - 取消路径：`build_reverse_cancel_code(execution_id)` 终止进程组后强制 `unlink` `input.bin` 与 `/dev/shm/rev_{execution_id}.jpg`；
     - 崩溃/强杀恢复路径：下一次任何受控脚本（轮询发现进程已死、下次任务启动、或域转移拆除）均自动清扫 `/content/ai-studio/*/input.bin` 与 `/dev/shm/rev_*.jpg`。

---

## 5. 实例调度、三域兼容、二次确认与原生借用机制

### 5.1 统一算力能力判定（不再复用拒绝 CPU 的 `specs.check_requirements`）

现有 [specs.py](../../api/app/gpu/specs.py#L297-L300) 的 `check_requirements()` 硬编码了非 `VARIANT_GPU` 直接抛错，无法服务 WD14 的 CPU 路径。本方案在 `api/app/gpu/reverse_models.py` 中定义统一的算力资格判定函数 `check_reverse_compute_eligibility(model_spec, runtime_spec)`，由**预检、准入与远端 worker** 三处共用：

1. **已知加速器显存基线表**（保守下界，单位 GB；若 `runtime_spec` 已显式上报 `vram_gb` 则优先信实测值）：
   - `T4`: `15`、`L4`: `22`、`A100`: `40`、`G4`: `24`、`H100`: `80`；未知新型号 GPU 若未上报 `vram_gb` 则在预检标记提示“未实测显存，由远端启动前核验”，若已上报且 `< min_vram_gb` 则直接判不合格。
2. **模型能力门槛规则**：
   - **`wd14`（`min_compute = "cpu"`, `min_vram_gb = 0`）**：允许 **`VARIANT_CPU`（`NONE`）与全部 GPU 规格**；新建默认选中 `CPU`。
   - **`joycaption` / `qwen_vl`（`min_compute = "gpu"`, `min_vram_gb = 15`）**：**拒绝 `VARIANT_CPU`**；仅允许满足 `vram_gb >= 15`（或保守下界 ≥ 15GB）的 GPU 规格；新建默认选中最低满足规格（通常为 `T4`）。
3. **远端硬件二次校验**：Colab 侧 `runtime_worker.py` 在执行 VLM 推理前，通过 `nvidia-smi` 核验当前设备总显存 ≥ `14.5 GiB`（允许 T4 15.0 GiB 实际可用偏差），不足直接报错 `reverse_vram_insufficient`，绝不盲跑导致内核 OOM 崩溃。
4. **复用时的真实规格权威性**：
   - 当 `target_mode == "reuse_instance"` 时，服务端**严格以目标实例的真实持久化规格**作为校验、执行与计费依据；请求体中的 `compute_spec`（新建意向）仅作为可选审计字段（`requested_spec_intent`）用于前端展示对比，**绝不覆盖或污染目标实例规格**。

### 5.2 生命周期对齐与创作域 CPU 实例复用

1. **弹窗生命周期设置（对齐创作域）**：
   - **保留模式**：`save`（用完即释放）/ `smart`（智能保留，默认）/ `retain`（保留机器）。
   - **空闲保留时间（`retain_idle_minutes`）**：默认 **`15` 分钟**，**不设上限**（整数 `>= 1`）。
   - **单个任务最长运行时长（`max_runtime_minutes`）**：默认 **`15` 分钟**（整数 `>= 1`），对齐创作域行为。
   - **作用域**：仅作用于反推页**新建的实例**与**复用的 `creation` 创作域实例**；绝不影响借用的 `native` 实例。
2. **创作域 CPU 实例复用与隔离**：
   - 反推页新建的所有实例（含 WD14 新建的 CPU 实例与 VLM 新建的 GPU 实例）均显式持久化 `instance_pool = POOL_CREATION`。
   - [instances.py](../../api/app/gpu/instances.py#L67-L69) 的 `instance_pool_of()` 已优先尊重显式 `instance_pool`，因此 `creation` CPU 实例可正常进入 `smart`/`retain` 保活并被后续 WD14 反推复用；同时 `prep` 任务继续显式写入 `instance_pool = POOL_EPHEMERAL`。
   - 普通 GPU 生图任务要求 `VARIANT_GPU`，[specs.py::compare_specs](../../api/app/gpu/specs.py#L73-L93) 对 CPU 实例返回 `"unknown"`，天然隔离，**GPU 生图任务绝不会误匹配 `creation` 池内的 CPU 实例**。

### 5.3 二次确认预检协议（显式选择 + 降级复用展示）

点击「开始反推」后，前端调用 `POST /api/gpu/reverse/preview`，后端输出完整可选清单供二次确认弹窗由用户显式点选：

1. **新建实例选项（必有）**：
   - 依据用户所选新建规格（需通过 `check_reverse_compute_eligibility`）展示：规格名、所属域（`创作域`）、预估小时费率（`rates.minute_rate * 60`）、保留策略与空闲保留时长、最长运行时长；若触发 CU 熔断则标记 `selectable: false` 与熔断原因。
2. **可复用空闲实例列表（仅 `creation` 与 `native` 域，绝不含 `ephemeral`）**：
   - 筛选当前用户所有状态为 `ready` / `retained_idle`、非忙碌、非释放中、非转移中、租约已确认的 `creation` 与 `native` 实例；
   - **按模型能力门槛过滤（支持降级复用展示）**：
     - 凡通过 `check_reverse_compute_eligibility(model_spec, instance_actual_spec)` 的空闲实例**全部展示**；
     - 例如用户新建意向选 `A100`、模型为 `JoyCaption`，当前有一台空闲 `L4`（或 `T4`）和一台空闲 `CPU` → 列表展示 `L4`（及 `T4`）并标注 `spec_relation = "downgrade"`（“低于所选 A100，但满足本模型最低显存要求”），同时过滤掉不满足 VLM 门槛的 `CPU`。
     - 若模型为 `WD14` 且用户新建意向选 `CPU`，当前有空闲 `CPU` 与空闲 `L4` → 两者全部展示，分别标注 `match` 与 `upgrade`。
   - **原生域空闲校验**：对每台候选 `native` 实例，检查 `active_writes(lease, now)` 为空且调用 [native.py::busy_state](../../api/app/gpu/native.py#L448) 返回严格 `"idle"`，且无活跃 `reverse_borrow_job_id`；否则标记 `selectable: false` 并说明不可借用原因（如“原生代理存在进行中的写操作”或“原生 ComfyUI 队列忙碌中”）。
   - **创作域寿命缩短评估**：对每台候选 `creation` 实例，调用 [instances.py::evaluate_lifetime_shortening](../../api/app/gpu/instances.py#L131) 计算 `will_shorten_lifetime` 与 `shortening_reasons`；用户勾选此类实例时弹窗高亮警示，提交必须显式传 `confirm_lifetime_shortening = true`。
   - **本地模型命中标注**：检查 `instance.cached_reverse_models` 是否包含当前 `model_key`，命中则标注 `cached_model_hit: true`（“已缓存本模型 · 秒级启动”）。

### 5.4 原生域（`native`）借用强互斥协议（与 `native.begin_write` 共享 `dispatch_lock`）

为彻底消除借用窗口期与原生代理写入之间的竞态，原生域借用与 [native.py::begin_write](../../api/app/gpu/native.py#L1518-L1585) 统一使用 **`repo.store.dispatch_lock()`** 协同互斥：

1. **原生代理写入口改造（[native.py::begin_write](../../api/app/gpu/native.py#L1534)）**：
   - 在 `dispatch_lock()` 内部、紧接 `restart_active(fresh)` 校验之后增加：
     ```python
     if fresh.get("reverse_borrow_job_id") or instance.get("reverse_borrow_job_id"):
         raise APIError(
             "NATIVE_BORROWED_FOR_REVERSE",
             "原生实例正被图片反推临时借用，请等待反推完成后重试",
             409,
         )
     ```
   - 仅阻塞变更写请求（`mutating=True`，含 `/prompt`、`POST /queue`、Manager 安装/重启等）；原生界面的只读 `GET` 查询不受影响，界面不掉线。
2. **借用准入两段式原子围栏（“先查无在途写并立围栏 → 再核上游 `/queue` → 非 idle 原子回滚”）**：
   - **步骤 A（持 `dispatch_lock`）**：
     1. 校验目标 `native` 实例与 lease 仍有效、`native_ready == True`、`not native_draining`、`not restart_active(lease)`、无域转移中、无其他 `reverse_borrow_job_id`；
     2. 校验 `not native.active_writes(lease, now)`（存在任何在途原生写入 → 立即拒绝返回 `409 NATIVE_WRITE_IN_FLIGHT`）；
     3. 原子写入 `lease["reverse_borrow_job_id"] = job_id` 与 `instance["reverse_borrow_job_id"] = job_id`（此时起任何新的原生写入请求都会被 `begin_write` 拦截），**绝不修改** `instance_pool`、`native_comfy`、`retention_mode`、`retain_idle_minutes`、`idle_deadline`、`deadline_epoch`。
   - **步骤 B（释放 `dispatch_lock` 后执行网络 I/O）**：
     - 立即调用 `native.busy_state(repo=repo, owner=owner)` 核查上游 ComfyUI `/queue` 与 `/studio_native/state`（捕获在最后一次写完成与步骤 A 立围栏之间的极端时间差内刚入队的队列任务）。
     - 若返回值不等于 `("idle", _)` → 立即重取 `dispatch_lock` 原子清空 `reverse_borrow_job_id`（仅当仍等于本 `job_id` 时）并拒绝本次任务提交（返回 `409 NATIVE_INSTANCE_BUSY`）。
   - **步骤 C（反推执行期互斥）**：
     - 借用期间，域转移（`domain-transfer`）、原生重启（`native_restart`）与空闲自动回收 watchdog 检测到 `reverse_borrow_job_id` 非空即视为忙碌，禁止打断或回收，并照常维持原生心跳。
     - 远端 `runtime_worker.py` 调用 `/free` 前仍做一次本地 `127.0.0.1:8188/queue` 兜底检查，若意外非空直接放弃并返回 `native_queue_became_busy`。
3. **借用解除条件（严格等待进程确认退出）**：
   - **正常完成**：轮询收到 `state == "completed"`（子进程已退出并写完 `status.json`）后，在 `dispatch_lock` 下清空 `reverse_borrow_job_id`。
   - **失败/取消/超时**：必须等待专用取消脚本 `cancel_reverse_execution` 返回 `process_exited == True`（确认远端反推进程组已彻底终止）或确认远端租约已不存在/失联进入异常恢复后，才在 `dispatch_lock` 下解除 `reverse_borrow_job_id`，**绝不提前放行原生写入导致显存并发冲突**。
   - **崩溃恢复兜底**：若 `reverse_borrow_job_id` 指向的任务已不存在或已进入终态且远端确认无活跃反推进程，watchdog 自动清理孤儿标记。

### 5.5 原生借用的 CU 账单口径

核对 [ccu.py](../../api/app/gpu/ccu.py#L455-L458)，现有账本仅对 `session_kind in {"smart_reuse", "multi_domain"}` 按 `execution_seconds` 比例分摊 CU，不会对 `session_kind == "native"` 自动拆分扣费。本方案明确统一账单口径：

| 执行方式 | `cu_accounting_mode` | 实际扣费归属 | 任务详情展示口径 |
| :--- | :--- | :--- | :--- |
| **新建或复用 `creation` 实例** | `"session_proportional"` | 纳入对应 `creation` CU 会话，沿用 `ccu.py` 现有账本精确分摊/归因。 | 标准展示实扣 CU / 会话账单（与生图任务一致）。 |
| **借用 `native` 实例** | `"native_session_reference"` | **保持原原生会话完整扣费不变**（不改动 `session_kind="native"`，不重复记账、不拆分原生总账）。 | 持久化 `borrowed_native_session_id` 与 `estimated_reference_cu = round((execution_seconds / 60) * minute_rate, 4)`；UI 明确标注：**「计入原生会话总账（非独立扣费）· 本次区间参考估算约 X.XXX CU」**，并提供跳转查看原生会话明细入口。 |

---

## 6. 远端执行、结果回传与取消协议（MCP & Scheduler）

### 6.1 独立文本结果回传（穿透 MCP 与 Scheduler）

针对 [mcp.py](../../api/app/gpu/mcp.py#L311) 的字段过滤与 [scheduler.py](../../api/app/gpu/scheduler.py#L1628-L1644) 的空产物拦截，建立专用反推结果协议：

1. **Worker 落盘**：`runtime_worker.py` 在 `image_reverse` 模式下完成后，将结构化结果写入 `/content/ai-studio/{execution_id}/status.json`：
   ```json
   {
     "state": "completed",
     "stage": "reverse_infer",
     "reverse_result": {
       "prompt_text": "A cinematic portrait of...",
       "format": "text",
       "parsed_json": null,
       "json_valid": null,
       "tags": null,
       "model_key": "joycaption-beta-one-q4",
       "output_style": "english_detailed",
       "inference_seconds": 4.8,
       "engine": "llama_cpp_vlm"
     },
     "cached_reverse_models": ["wd14-swinv2-v3", "joycaption-beta-one-q4"],
     "timings": { "...": 1.2 }
   }
   ```
2. **MCP 轮询白名单扩展（[mcp.py::build_poll_code](../../api/app/gpu/mcp.py#L311)）**：
   - 在 `_status` 提取白名单中显式加入 `"reverse_result"` 与 `"cached_reverse_models"`；
   - 施加严格安全边界：`len(json.dumps(reverse_result)) <= 262144`（256 KiB），`cached_reverse_models` 仅允许字符串列表（≤ 64 项、单项长度 ≤ 128），超限截断或报错 `reverse_result_oversized`。
3. **Scheduler 独立完成分支（[scheduler.py](../../api/app/gpu/scheduler.py#L1626)）**：
   - 当 `job.get("job_kind") == "image_reverse"` 且轮询 `state == "completed"` 时：
     - **跳过媒体 `artifacts` / `outputs` 与 `gpu_empty_outputs` 校验**；
     - 校验 `reverse_result` 为合法 dict 且 `prompt_text` 为非空字符串；
     - 将 `reverse_result` 持久化写入 `job`、将 `cached_reverse_models` 同步更新到对应 `instance`、立即物理删除控制面暂存文件、若为原生借用则在 `dispatch_lock` 下清空 `reverse_borrow_job_id`、直接将任务置为 `completed`（无需经过媒体 `uploading` 阶段）。

### 6.2 独立进程组取消与超时协议（不调 ComfyUI `/interrupt`，不误杀长驻卡）

针对 [scheduler.py](../../api/app/gpu/scheduler.py#L2141-L2169) 创作域取消路径会调用 ComfyUI `/interrupt` 并可能置 `force_stop=True` 销毁机器的问题，为反推任务定义专用取消协议：

1. **受控取消脚本 `mcp.py::build_reverse_cancel_code(execution_id)`**：
   - 读取 `/content/ai-studio/{execution_id}/marker.json` 中的 `pid`（`start_new_session=True` 拉起的独立进程组组长 PID）；
   - 先删除 `/content/ai-studio/{execution_id}/input.bin` 与 `/dev/shm/rev_{execution_id}.jpg`（立即清理原图）；
   - 若进程组仍存活：向进程组 `-pgid` 发送 `SIGTERM` → 轮询等待最多 5 秒 → 若仍存活发送 `SIGKILL` → 再等待最多 2 秒核验 `/proc/{pid}` 不存在；
   - 返回结构化结果：`{"execution_id": ..., "process_exited": true/false, "input_cleaned": true}`。
2. **Scheduler 取消与超时路由**：
   - 当 `job.get("job_kind") == "image_reverse"` 触发用户取消或超过 `max_runtime_minutes` 时：
     - **绝不调用 `interrupt_creation_service`（不碰 ComfyUI `/interrupt`）**；
     - 若尚未远端启动（无 `execution_id`）：直接删控制面暂存图、释放占用并置终态 `cancelled` / `failed`；
     - 若已远端启动：调用 `executor.cancel_reverse_execution(handle, execution_id)`；
       - **确认 `process_exited == True`**：立即释放实例回到空闲（`creation` 按保留策略继续存活，`native` 解除 `reverse_borrow_job_id` 归还原生域），**绝不置 `force_stop` 杀掉长驻卡**；
       - **远端失联或无法确认退出**：
         - 若为 `creation` 实例：为防止僵尸 VLM 进程占用显存导致后续生图 OOM，按安全策略标记 `force_stop = True` 回收或隔离该卡；
         - 若为 `native` 借用实例：绝不擅自销毁原生 VM；持续重试取消探针直至确认退出或原生租约状态转为 `missing` / `deleted` 后才释放 `reverse_borrow_job_id`，并向用户告警提示可在原生页执行「重启 ComfyUI」恢复。

---

## 7. API 契约与数据持久化设计

### 7.1 数据模型（零破坏性迁移）

复用现有 `jobs`、`instances`、`leases` 实体表，并新增轻量 `reverse_stages` 实体记录：

- **`jobs` 记录核心字段**：
  - `job_kind`: `"image_reverse"`
  - `workflow_key`: `"tool/image-reverse"`（非 `system/` 前缀）
  - `workflow_version`: `"1.0.0"`
  - `model_id`: 所选 `model_key`
  - `project_id`: 当前创作页项目 ID
  - `cu_accounting_mode`: `"session_proportional"` 或 `"native_session_reference"`
  - `borrowed_native_session_id`: `str | None`
  - `estimated_reference_cu`: `float | None`（仅原生借用时记录）
  - `reverse_request`（仅存非敏感文本参数，**绝不存原图字节或 URL QueryString**）：
    ```json
    {
      "model_key": "qwen3-vl-8b-instruct-q4",
      "output_style": "workflow_json",
      "workflow_binding": {
        "workflow_id": "wf_123",
        "workflow_key": "krea2-moss-dual-t2i",
        "workflow_version": "1.1.1"
      },
      "extra_instruction": "重点描述服装材质和逆光氛围",
      "wd14_general_threshold": 0.35,
      "wd14_character_threshold": 0.85,
      "source_summary": {
        "source_kind": "url",
        "source_host": "cdn.example.com",
        "orig_width": 1024,
        "orig_height": 1536,
        "retained": false
      },
      "target_mode": "reuse_instance",
      "target_instance_id": "inst_l4_01",
      "effective_spec": { "variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD" },
      "requested_spec_intent": { "variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD" },
      "borrowed_native": false
    }
    ```
  - `reverse_result`：持久化反推文本、`format`、`parsed_json`、`json_valid`、`tags`、`inference_seconds`、`engine`。
- **`instances` / `leases` 新增字段**：
  - `reverse_borrow_job_id: str | None`（原生域借用互斥围栏）
  - `cached_reverse_models: list[str]`（实例本地缓存的反推 `model_key` 列表）

### 7.2 REST API 端点（路由模块：`api/app/reverse_routes.py`）

挂载于 `/api/gpu/reverse/*`，均要求登录态与同源 CSRF 校验。

1. **`GET /api/gpu/reverse/catalog`**：返回固定白名单模型目录（含 `min_compute`、`min_vram_gb`、支持风格）、默认参数与当前可用规格目录（CPU + 已发现 GPU 规格）。
2. **`POST /api/gpu/reverse/stage`**：统一接入 `multipart/form-data`（本地上传/拖拽/粘贴）或 JSON（`source_kind: "url"` / `"asset"`），执行 SSRF 校验、全来源 20MB / 64MP 硬校验、并发解码限流、PNG 内嵌提示词提取与 1344px 缩放，持久化 `reverse_stages` 记录并返回 `staged_image_id`、原图宽高、`expires_at` 与 `embedded_prompt`。
3. **`DELETE /api/gpu/reverse/stage/{staged_image_id}`**：仅当 `state == "staged"`（未绑定任务）时物理删除暂存文件并标记已删。
4. **`POST /api/gpu/reverse/preview`**：二次确认预检接口，返回：
   - `create_new`（新建所选规格的资格、费率、保留策略、熔断状态）；
   - `reusable_instances`（所有来自 `creation` / `native` 且通过 `check_reverse_compute_eligibility` 的空闲实例，含 `spec_relation` = `match`/`upgrade`/`downgrade`、寿命缩短评估、原生 `active_writes` + `/queue` 探针结果、`cached_model_hit`）。
5. **`POST /api/gpu/reverse/jobs`**（要求 `Idempotency-Key`）：
   - **严格先做幂等键查重**，再校验 `staged_image_id`；
   - **`target_mode == "create_new"`**：必须提供合法 `compute_spec` 且 `target_instance_id` 为空；
   - **`target_mode == "reuse_instance"`**：必须提供 `target_instance_id`，服务端**以目标实例真实规格执行能力校验、运行与计费**，请求中的 `requested_spec_intent` 仅用于审计记录；
   - **`output_style == "workflow_json"`**：必须提供 `workflow_id`（服务端校验已发布且主提示词为 JSON 参数，并从权威 manifest 解析 `json_schema` 与 `default`）；
   - 返回标准 `public_job(job)`。

### 7.3 阶段标记（`_STAGE_TEXT`）与离线模拟（`mock`）

在 [scheduler.py](../../api/app/gpu/scheduler.py#L53-L75) 新增阶段文案：
- `reverse_prepare_runtime`: `"准备反推运行环境"`
- `reverse_download_model`: `"正在下载/校验反推模型"`
- `reverse_model_reuse`: `"本机已缓存反推模型，直接复用"`
- `reverse_free_memory`: `"正在释放 ComfyUI 显存/内存（保留模型文件）"`
- `reverse_infer`: `"正在执行图片反推"`

`provider == "mock"` / `STUDIO_OFFLINE_TEST=1` 下全链路可离线运行，按 `output_style`（含 `workflow_json`）返回确定性模拟文本结果，且同样演练暂存清理、原生借用互斥、寿命缩短校验与降级复用预检。

---

## 8. 前端交互与组件设计（桌面 & 移动端 390px 友好）

### 8.1 创作页入口与 `ImageReverseModal` 弹窗

在创作页（v2 为 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx)，原 v1 `CreatePage.tsx` 已退役）「提示词」卡片 `aside` 区域新增 **`图片反推`** 按钮，打开 `web/src/components/ImageReverseModal.tsx`（桌面居中模态框、移动端全屏抽屉，复用 `useBodyScrollLock`）：

1. **图片来源区**：
   - 上传 / 拖拽 / 剪贴板粘贴（`Ctrl+V` / `Cmd+V`）；
   - **URL 上传输入行**：支持粘贴 `http(s)://` 图片链接点击加载（展示加载态与明确中文错误，如 SSRF 拦截、超时、非图片、超 20MB）；
   - 快捷按钮「使用当前参考图」与「从作品库选图」；
   - 预览缩略图 + 原始宽高 + 隐私提示「临时上传/URL 图片用完即销毁，不会写入素材库」；若 `embedded_prompt.detected === true`，顶部展示免费一键直读横幅。
2. **模型与风格区**：
   - 模型分组：`WD14 v3`（子选项 SwinV2 / EVA02 + 折叠阈值参数）、`JoyCaption Beta One`、`Qwen-VL`（子选项 `Qwen2.5-VL-7B Captioner Relaxed` / `Qwen3-VL-8B Instruct`）；
   - 输出风格随模型与当前工作流 `promptIsJson` 动态变化；VLM 模式提供可选「附加指令」输入。
3. **算力与保留设置区（默认摘要紧凑，可展开）**：
   - 新建目标规格：WD14 展示 `CPU + 全部 GPU`；VLM 展示 `全部满足 ≥15GB 显存的 GPU`；
   - 保留模式、**空闲保留时间（默认 15 分钟，无上限）**、**单个任务最长运行时长（分钟）**、账号选择；
   - 明确提示：保留设置仅影响反推新建与复用的创作域实例，不改变原生域原定保留时长。
4. **二次确认子视图（点击「开始反推」后展示）**：
   - 单选目标卡片列表：必含「新建所选规格」+ 所有可复用 `creation` / `native` 空闲实例（标明具体型号、所属域、`同规格 / 降级复用 / 高于所选`、剩余保留时间、模型缓存命中）；
   - 选中会缩短寿命的 `creation` 实例时，实时高亮寿命缩短警示并要求勾选/确认；
   - 不可借用的忙碌 `native` 实例以禁用态标注原因；选中空闲 `native` 实例时明确提示「临时借用期间原生界面将暂禁提交新写操作，反推结束自动恢复；不改域、不改保留时长、不删模型」。
5. **进度与结果回填区**：
   - 复用 [StageTimelineBar.tsx](../../web/src/components/StageTimelineBar.tsx) 展示阶段进度，提供「取消反推」按钮（关闭弹窗不中断后台任务）。
   - 结果回填规则：
     - **纯文本模式（自然语言 / Danbooru Tags）**：提供 **「替换主提示词」 / 「追加到末尾」 / 「复制」**；
     - **结构化 JSON 模式（`output_style == "workflow_json"`）**：
       - 先比对任务绑定的 `workflow_binding.workflow_id` 与当前创作页选中的 `workflowId`，若用户已切换工作流则给出醒目提示「当前已切换工作流，JSON 结构可能不匹配」；
       - 提供 **「替换主提示词」 / 「合并到当前 JSON」**（调用 [json-prompt.ts](../../web/src/lib/json-prompt.ts#L238) 既有的 `mergeJsonPrompt` 执行结构化深度合并，绝不按文本逗号/换行拼接）** / 「复制」**；若 `json_valid === false` 则提示用户先在弹窗文本框修正 JSON 再回填。
     - 顺手提供 **「按此图比例调整画幅」**（当工作流有 `width`/`height` 时按原图比例匹配最接近预设或计算合规尺寸）；全程不动 [FixedPromptPanel.tsx](../../web/src/components/FixedPromptPanel.tsx) 固定提示词与触发词。

### 8.2 任务页筛选与任务详情复查

1. **[JobsPage.tsx](../../web/src/pages/JobsPage.tsx)**：顶部工具栏新增轻量任务类型筛选 **`全部 / 生成 / 反推`**（默认 `全部`，与状态/项目筛选正交）；反推任务带独立图标与 `图片反推` 徽章，展示模型名、风格、算力来源与结果摘要。
2. **[JobDetailInspector.tsx](../../web/src/components/JobDetailInspector.tsx)**：
   - 展示反推模型、输出风格、附加指令、工作流绑定（若有）、图片来源摘要（**不展示也不保存原图**）、完整可复制的反推文本与「填入创作页提示词」按钮（JSON 模式下同样检查工作流版本一致性）；
   - 清晰展示 CU 账单口径（`session_proportional` 实扣账单 vs `native_session_reference` 原生会话参考估算 + 跳转原生会话链接）；
   - 隐藏/禁用「重试原任务」（因临时原图已销毁）。

---

## 9. 故障矩阵与边界处理

| 场景 / 故障 | 系统处理方式 |
| :--- | :--- |
| **URL 指向内网/CGNAT `100.64.0.0/10`/回环/302 跳内网/DNS Rebinding** | `reverse_url_fetch.py` 禁环境代理、用 `is_global` + 显式黑名单校验，每跳直连已校验 IP 并保留原 Host/SNI，违规直接返回 `400 REVERSE_URL_BLOCKED`。 |
| **任一来源图片 >20MB / >64MP / PNG 元数据炸弹 / 并发解码满载** | 流式读取拦截 `413`；头解析硬校验拦截 `400 REVERSE_IMAGE_TOO_MANY_PIXELS`；PNG 元数据超 2MiB 安全跳过；并发超 4 返回 `429`。 |
| **暂存过期 / 排队超 24h / 网络超时幂等重放** | 幂等查重先于暂存校验，重放安全返回原任务；未绑定超 30m 拒绝 `410`；已绑定排队超 24h 自动终止并删图。 |
| **原生借用期间用户在原生 UI 提交生图或重启** | `native.begin_write` 与借用共享 `dispatch_lock`，借用中直接返回 `409 NATIVE_BORROWED_FOR_REVERSE`；域转移与原生重启同样被互斥拦截，直到远端反推进程确认退出后解除。 |
| **准入瞬间或远端执行前原生已有在途写/队列任务** | `active_writes` 非空拒绝 `409 NATIVE_WRITE_IN_FLIGHT`；立围栏后复查 `/queue` 非 `idle` 立即原子回滚并返 `409 NATIVE_INSTANCE_BUSY`；远端执行前再兜底查本地 `/queue`。 |
| **Colab 磁盘不足以下载反推模型** | 远端前置检查 `< model_bytes + 3 GiB` 直接返回 `reverse_disk_insufficient`，绝不删除已有生图/原生模型文件。 |
| **反推运行超时或用户中途取消** | 走专用 `cancel_reverse_execution` 按 `execution_id` 终止反推进程组并清理 `input.bin` / `/dev/shm`，确认进程退出后释放实例/借用锁，绝不调 ComfyUI `/interrupt` 或误杀长驻卡。 |
| **反推进程被强杀或 VM 失联崩溃** | `input.bin` 已在读入内存后、推理前删除且绝不写入 `payload.json`；重启/恢复探针兜底清扫残余临时文件与孤儿 `reverse_borrow_job_id`。 |

---

## 10. 分阶段实施路线与测试验收清单

### 10.1 分阶段实施顺序

1. **阶段 1：固定白名单产物锁定、URL 安全拉取与持久化暂存**
   - `api/app/gpu/reverse_models.py`（锁定全部模型、`mmproj` 与 `llama.cpp` release tag 的确切版本/SHA-256 + 统一 `check_reverse_compute_eligibility` + Prompt 模板）；
   - `api/app/reverse_url_fetch.py`（`trust_env=False`、IP 锁定直连、逐跳校验、`is_global` + 保留网段黑名单、30s 总期限）；
   - `api/app/reverse_stage.py`（全来源 20MB / 64MP 硬校验、PNG 元数据限额、并发解码信号量、`reverse_stages` 持久化与两档 TTL 清理）。
2. **阶段 2：三域调度扩展、原生强互斥围栏、MCP 独立协议与双引擎 Worker**
   - `api/app/gpu/native.py`（`begin_write` 拦截 `reverse_borrow_job_id`，借用两段式围栏共享 `dispatch_lock`）；
   - `api/app/gpu/instances.py` / `api/app/admission.py`（`creation` CPU 复用、先幂等后暂存、复用真实规格权威性、寿命缩短评估、原生账单口径字段）；
   - `api/app/gpu/mcp.py`（`build_reverse_launch_code` 独立 `input.bin`、`build_poll_code` 透传 `reverse_result` 与 `cached_reverse_models`、`build_reverse_cancel_code` 按进程组终止并验证退出）；
   - `api/app/gpu/runtime_worker.py` / `api/app/gpu/scheduler.py`（独立完成与取消分支、`/content/ai-studio/reverse/` 隔离运行、`/free` 只清显存不清模型、读入内存即删 `input.bin`、域转移拆除同步清理、mock 离线模式）。
3. **阶段 3：反推 REST API 与任务呈现**
   - `api/app/reverse_routes.py` 注册至 `api/app/main.py`；更新 `api/app/presenters.py`。
4. **阶段 4：前端弹窗、创作页联动与任务页筛选**
   - `web/src/lib/gpu-api.ts`、`web/src/components/ImageReverseModal.tsx`（含 URL 加载、二次确认多选与降级标注、JSON 结构化合并与工作流版本检查）；
   - 更新创作页（v2 为 [NativeCreatePage.tsx](../../web/src/pages/NativeCreatePage.tsx)）、[JobsPage.tsx](../../web/src/pages/JobsPage.tsx)（`全部 / 生成 / 反推`）与 [JobDetailInspector.tsx](../../web/src/components/JobDetailInspector.tsx)。
5. **阶段 5：自动化测试 + 真实 Colab 最小硬件基线实测验收**。

### 10.2 自动化测试清单

- **SSRF & 解码安全单测**：拦截 `127.0.0.1`、`10.x`、`100.64.0.1`、`169.254.169.254`、`[::1]`、`::ffff:127.0.0.1`、302 跳转内网、环境代理绕过（验证 `trust_env=False`）、跨多跳 30s 总期限超时、本地/URL 超 20MB、超 64MP（不触发仅告警放行）、恶意 PNG 巨型 `zTXt` 块、并发解码限流。
- **暂存、幂等与原图零留存单测**：
  - 本地上传与 URL 拉取不写 `assets` 表；
  - 同 `Idempotency-Key` 在任务完成后且暂存图已删除时重放仍返回原任务；
  - 并发提交与 `DELETE /stage` 不产生缺图任务；
  - `build_reverse_launch_code` 生成的 `payload.json` 不含图片字节，`input.bin` 在推理前即被 `unlink`，强杀/取消后无残余输入文件。
- **域隔离、原生互斥与算力规则单测**：
  - `ephemeral` 实例绝不出现在预检，强行指定返回 `409`；
  - `creation` CPU 实例可被 WD14 复用，绝不被 GPU 生图任务误选；
  - VLM 拒绝 CPU 与显存 `<15GB` 的 GPU；选 A100 时空闲 L4/T4 以 `downgrade` 展示，确认复用后按目标实例真实规格执行与计费；
  - 复用 `creation` 缩短寿命未确认被拒、确认后放行；
  - 原生借用：有在途 `active_writes` 被拒；借用期间 `native.begin_write` 返回 `409 NATIVE_BORROWED_FOR_REVERSE`；立围栏后 `/queue` 非 `idle` 原子回滚；借用不改 `instance_pool` 与原生保留时长；仅在 `cancel_reverse_execution` 确认退出或任务完成后才释放 `reverse_borrow_job_id`；
  - 取消反推任务绝不调用 `interrupt_creation_service`，不因取消误设 `force_stop` 销毁长驻卡。
- **磁盘保护与 JSON 回填单测**：
  - 生图 LRU 驱逐跳过 `/content/ai-studio/reverse*`，反推空间不足不删 ComfyUI 模型；
  - `workflow_json` 由服务端按 `workflow_id` 解析 schema，前端合并 JSON 调用 `mergeJsonPrompt` 保持合法结构，切换工作流后给出提示。
- **前端与离线端到端测试**：桌面端与 390px 移动端完整跑通上传/粘贴/URL/挑图 → 选三模型 → 二次确认新建或降级复用 → 取消与完成 → 替换/追加/合并 JSON/调画幅 → 任务页 `全部 / 生成 / 反推` 筛选与详情复查（含原生借用估算口径展示）。

### 10.3 真实 Colab 最小硬件验收矩阵（发版前必跑）

离线模拟无法验证真实量化权重、`mmproj` 与 `llama.cpp` 构建版本之间的二进制兼容性与显存峰值，实施完毕、合并发版前必须在真实 Colab 运行时完成以下 5 项实测并留存验证记录：

| 验收项 | 最小目标硬件 | 验证内容（全部必须通过） |
| :--- | :--- | :--- |
| **1. WD14 SwinV2 & EVA02** | **Colab CPU** (`VARIANT_CPU`) | 冷启动装 venv 与拉权重（校验 SHA-256）、单张推理耗时与 Danbooru 标签输出质量、峰值内存、连续复用第二张图秒级出结果、中途取消后进程退出确认。 |
| **2. JoyCaption Beta One (`Q4_K_M`)** | **Colab T4 (16GB)** | 锁定 `llama.cpp` 构建解压 + 权重/`mmproj` SHA-256 校验、英文详细/简洁/Danbooru 输出质量、峰值显存（无 OOM）、`input.bin` 推理前已删除验证、运行中取消进程组确认退出。 |
| **3. Qwen2.5-VL-7B Captioner Relaxed (`Q4_K_M`)** | **Colab T4 (16GB)** | 与锁定 `llama.cpp` 版本兼容性、英文自然语言与去审查输出验证、峰值显存（无 OOM）、取消确认。 |
| **4. Qwen3-VL-8B Instruct (`Q4_K_M`)** | **Colab T4 (16GB)** | 与锁定 `llama.cpp` 版本兼容性、OCR 细节复现与 `workflow_json` 严格 JSON 输出合法性、峰值显存（无 OOM）。 |
| **5. 跨任务复用共存验证** | **Colab T4 / L4** | `创作生图 → 反推（复用） → 创作生图` 与 `原生 ComfyUI → 借用反推 → 原生继续出图` 全闭环：验证 `/free` 显存释放、双方模型文件均未重复下载、借用期原生写被 `409` 拦截且结束后原生无缝恢复、最终显式域转移清理干净。 |
