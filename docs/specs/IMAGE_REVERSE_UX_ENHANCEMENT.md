# 图片反推体验与可视化增强技术设计方案

> **关联文档**：本方案建立在 [IMAGE_PROMPT_REVERSE.md](IMAGE_PROMPT_REVERSE.md) 已落地的自部署 Colab 多引擎反推架构之上，聚焦前端交互重构、实时进度统计、WD14 结构化结果可视化与后端缩略图留存治理四大迭代项。
>
> **修订记录**：v2 根据审计意见补齐了缩略图 `no-store` 缓存策略、事务外落盘与删盘优先恢复规则、WD14 分池候选保留与截断提示、全阶段 `stage_started` 校验与缺秒终态展示、结果编辑优先级与零标签边界、存储治理完整入口及中文词典可复现交付规范。

---

## 1. 背景、目标与已确认决策矩阵

图片反推主流程（多来源选图、WD14 / JoyCaption / Qwen-VL 单双模型推理、创作域/原生域算力复用）已经跑通，但在实际使用中存在四类体验短板：

1. **图片来源选择区冗散**：本地上传、URL 输入、参考图与作品库选图分三层常驻，视觉与「资产 › 工作流」的统一拖拽组件割裂，且缺少拖拽高亮态。
2. **进度条未实时统计耗时与进度**：运行期间无法看到排队、分配算力及各反推阶段的实时走表；甚至任务完成后仍显示「总耗时 0 秒」「执行图片反推 · 进行中」。
3. **反推结果信息密度低、缺乏可视化与二次微调能力**：目前仅展示纯文本 `<textarea>`，WD14 模型本已产出的分级评估、角色置信度与普通标签概率未被利用，调整阈值或剔除杂词需要重新消耗算力。
4. **历史任务回看缺图**：任务列表和任务详情页只显示静态图标与分辨率文字，回看历史记录时无法直观辨认对应的是哪张图。

### 1.1 已确认产品决策矩阵

| 维度 | 已确认方案 |
| :--- | :--- |
| **上传图片组件** | 对齐并复用资产页 [WorkflowSourceDropzone.tsx](../../web/src/components/WorkflowSourceDropzone.tsx) 的 `.depDropzone` / `.depSubPanel` 视觉与折叠交互范式；选图后收起为紧凑预览态。 |
| **实时进度与耗时** | 修复后端 `_WORKER_KEYS` 过滤缺口、`stage_started` 全阶段校验与终态显示缺陷，纳入完整生命周期阶段（排队→分配→环境→模型→显存清理→推理），接入 `1s` 本地计时时钟，并补充模型下载字节进度与双模型子步骤状态。 |
| **结果可视化布局** | 结果态在桌面端自动扩展为**宽弹窗左右分栏**（左缩略图与参数调节，右提示词与置信度可视化），移动端自适应上下排布；任务详情页复用核心结果可视化组件。 |
| **标签中文对照** | 通过可复现脚本基于宽松开源许可词源生成前端本地高频 Danbooru 标签中英对照词典，独立分包**按需懒加载**，零后端开销、零外部 API、离线可用。 |
| **零算力二次微调** | WD14 Worker 默认文本基于完整分数生成，候选集按角色/通用分池保留并优先保留全部初始命中项，补充低至 `0.15` 的候选与完整 4 项分级概率；结果页支持 **0 算力实时调阈值、单条标签点击勾选/剔除、本地持久化自动过滤黑名单**。 |
| **缩略图持久化与清理** | **原图仍用完即物理销毁、绝不进入作品库 `assets`**；后端仅在独立私有目录持久保存低清 WebP 缩略图（单张约 12–25 KB），响应头使用 `Cache-Control: private, no-store`；**删除/清理任务历史记录时先删盘后写库同步物理删除**，并完整接入「本地存储治理」预览与清理动作。 |

### 1.2 核心不变量（延续与修订）

1. **宿主机零推理不变量不变**：控制台宿主机不加载任何推理模型，标签中文翻译完全在前端静态懒加载完成。
2. **原图零留存、仅留低清缩略图（对 [IMAGE_PROMPT_REVERSE.md](IMAGE_PROMPT_REVERSE.md) 不变量 #2 的显式修订）**：
   - 临时上传与 URL 拉取的原始/1344px 推理图仍在任务终态、取消或过期时立即物理删除；远端 `input.bin` 仍在推理前即刻 `unlink`。
   - 控制面仅在任务创建事务成功提交（`created == True`）之后，在独立目录 `data_dir/reverse-thumbs/<owner_hash>/<job_id>.webp` 留存已剥离 EXIF/PNG 元数据的低清缩略图；绝不写入 `assets` 表，绝不出现在作品库或参考图列表中。
3. **向后兼容不变量**：旧反推历史任务（无缩略图、无 `ratings`、无 `category`、无实测阶段耗时）在任务列表、详情页与回填弹窗中必须平滑降级，不得报错、编造耗时或白屏。
4. **Owner 隔离与体积护栏不变**：缩略图读取严格校验 `own(repo, "jobs", job_id, user)` 与路径边界，禁止浏览器长期缓存已删图片；单次 `reverse_result` 序列化体积仍受 `262144` 字节硬上限保护。

---

## 2. 模块一：图片来源上传组件重构

### 2.1 现有问题

[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx#L325-L365) 当前结构：
- 顶部虚线框 `.reverseSource` 仅放一个按钮和一行说明，未响应 `onDragEnter/Leave` 高亮；
- 中部常驻 URL 表单 `.reverseUrl`；
- 下方再放「使用当前参考图」「从作品库选图」。

### 2.2 目标组件设计：`ImageSourceDropzone`

新建轻量组件 `web/src/components/ImageSourceDropzone.tsx`，直接复用 [gpu.module.css](../../web/src/gpu.module.css#L2595-L2650) 中资产页已验证的 `.depDropzone`、`.dropActive`、`.depSubPanel` 样式体系，避免把工作流专属逻辑（`.json` 解析、粘贴 JSON）硬塞进 `WorkflowSourceDropzone`：

```
┌──────────────────────────────────────────────────────────┐
│  [空态 · 居中 .depDropzone，支持拖拽高亮 .dropActive]      │
│                         [ImageUp]                        │
│              拖入、粘贴或选择需要反推的图片                 │
│     支持 PNG / JPG / WebP / GIF / BMP · 最大 20 MiB       │
│                                                          │
│   [选择本地图片]  [从 URL 导入]  [从作品库选图]  [当前参考图] │
└──────────────────────────────────────────────────────────┘
   ▼ 点击「从 URL 导入」或「从作品库选图」时互斥展开 .depSubPanel
┌──────────────────────────────────────────────────────────┐
│  [ https:// 图片直链地址                     ] [加载 URL] │
│  由服务端安全拉取并剥离元数据，原图用完即销毁。              │
└──────────────────────────────────────────────────────────┘
```

**已选图态（紧凑预览条）**：
- 成功 `stage` 图片后，折叠大拖拽区，切换为紧凑预览卡片：
  - 左侧：`80×80` 圆角缩略图；
  - 中部：来源标签（本地上传 / URL 域名 / 作品库）、原图分辨率（如 `1024 × 1536`）、若检测到 PNG 内嵌提示词则显示高亮提示与「免费直读」按钮；
  - 右侧：「更换图片」按钮（点开重新展开拖拽/URL/作品库面板，或直接再次拖入文件 / `Ctrl+V` 覆盖替换）。
- 更换图片或关闭未提交弹窗时，维持既有逻辑自动调用 `DELETE /api/gpu/reverse/stage/{id}` 回收旧暂存文件。

---

## 3. 模块二：全生命周期实时进度与耗时统计

### 3.1 根因复盘

对照当前代码与截图症状，共存在 5 处缺陷：

| # | 位置 | 现状问题 | 后果 |
| :--- | :--- | :--- | :--- |
| 1 | [job_history.py:21-42](../../api/app/job_history.py#L21-L42) | `_WORKER_KEYS` 未包含 5 个 `reverse_*` 阶段 | `GET /api/gpu/jobs/{id}` 将 worker 上报的耗时全部过滤丢弃 |
| 2 | [scheduler_reverse.py:175-182](../../api/app/gpu/scheduler_reverse.py#L175-L182) | 未按常规调度器规则校验并同步 worker 的 `stage_started`，也未透传阶段内子进度 | 后续阶段从首次轮询才开始计时，且长下载阶段无进度反馈 |
| 3 | [ImageReverseModal.tsx:302-307](../../web/src/components/ImageReverseModal.tsx#L302-L307) | 仅静态读取 `job.timings`，未纳入 `queue`/`allocate`，且无 `1s` 本地时钟 | 排队/建机期间无进度条，运行期间秒数静止不动 |
| 4 | [StageTimelineBar.tsx:48,77,91](../../web/src/components/StageTimelineBar.tsx#L48-L91) | tooltip、图例提示、明细列表三处独立写了 `seconds !== null ? ... : '进行中'` | 即使任务已终态，只要缺秒数三处都会误显「进行中」 |
| 5 | [stage-timeline.ts:249](../../web/src/lib/stage-timeline.ts#L249) | 所有阶段 `seconds === null` 时 `totalSeconds` 仍被累加为 `0` | 缺失计时的终态历史任务错误显示「总耗时 0秒」 |

### 3.2 后端改动设计

#### 3.2.1 补齐阶段耗时白名单与 `stage_started` 校验回退
- **[job_history.py](../../api/app/job_history.py)**：在 `_WORKER_KEYS` 中新增 5 个反推阶段：
  - `reverse_prepare_runtime`
  - `reverse_download_model`
  - `reverse_model_reuse`
  - `reverse_free_memory`
  - `reverse_infer`
- **[scheduler_reverse.py](../../api/app/gpu/scheduler_reverse.py)**：
  - `_reverse_start`（第 154 行）启动时写入初始 `stage_started=self.clock()`；
  - `_reverse_poll`（第 175-182 行）在**每次阶段切换以及 `job.get("stage_started") is None` 时**，复用与 [scheduler.py:1645-1656](../../api/app/gpu/scheduler.py#L1645-L1656) 完全一致的 Worker 时间校验与回退规则：
    ```python
    raw_stage_started = result.get("stage_started")
    valid_stage_started = (
        float(raw_stage_started)
        if isinstance(raw_stage_started, (int, float))
        and not isinstance(raw_stage_started, bool)
        and raw_stage_started > 0
        and abs(now_epoch - float(raw_stage_started)) <= 3600
        else None
    )
    resolved_stage_started = (
        min(valid_stage_started, now_epoch) if valid_stage_started is not None else now_epoch
    )
    ```
  - 每次轮询若 `result.get("timings")` 有效且变化，即时写入 `worker_timings`；终态时清空 `stage_progress` / `stage_detail`。

#### 3.2.2 阶段内子进度上报（[reverse_worker.py](../../api/app/gpu/reverse_worker.py) & [mcp.py](../../api/app/gpu/mcp.py)）
- **`_download()` 下载进度节流上报**：
  - 接收可选回调 `on_progress(received_bytes, total_bytes, filename)`，每 `1.5s` 节流写入 `status.json`：
    - `stage_progress`: `0..100`（浮点数，保留 1 位小数，按本次全部 `missing` 文件总字节数聚合计算）；
    - `stage_detail`: 简短中文说明（如 `正在下载 Qwen3VL-8B-Instruct-Q4_K_M.gguf（1.82 / 4.68 GB）`，若命中 Drive 缓存则为 `正在从 Drive 缓存拉取模型…`）。
- **推理子步骤上报**：
  - 单模型：`stage_detail = f"正在使用 {model['label']} 推理…"`；
  - 双模型：`stage_detail = f"第 1/2 步：正在生成自然语言描述（{model['label']}）…"` → `stage_detail = f"第 2/2 步：正在提取 Danbooru 标签（{tag_model['label']}）…"`，并同步 `stage_progress = 15` / `65`。
- **切阶段自动清空子进度**：`_Stages.start()` 切到下一阶段时重置 `stage_progress=None, stage_detail=None`，避免上一阶段的进度残留在下一阶段。
- **透传与白名单约束**：
  - [mcp.py:326](../../api/app/gpu/mcp.py#L326) `build_reverse_poll_code` 放行 `stage_progress`（校验非 bool 数值且 `0 <= v <= 100`）与 `stage_detail`（校验 `str` 且截断 `<= 200` 字符）。
  - [presenters.py:28](../../api/app/presenters.py#L28) `public_job()` 放行 `stage_progress`、`stage_detail`（不暴露任何远端路径或敏感字段）。
- **Mock 模式补齐耗时**：[compute.py:297](../../api/app/gpu/compute.py#L297) 在模拟反推运行中返回 `stage_started`，完成时返回合理 `timings`（如 `{"reverse_prepare_runtime": 0.1, "reverse_model_reuse": 0.1, "reverse_infer": 0.2}`），确保离线联调与测试可完整验证时间轴。

### 3.3 前端改动设计

1. **新增反推阶段构建器与实测标记**（[stage-timeline.ts](../../web/src/lib/stage-timeline.ts)）：
   - 新增 `buildReverseJobStages({ state, stage, timings, timingDetails, elapsedDeltaSeconds, fallbackActiveSeconds })`：
     - 完整合并调度阶段与 Worker 阶段：`queue` → `allocate` → `reverse_prepare_runtime` → `reverse_download_model` / `reverse_model_reuse` → `reverse_free_memory` → `reverse_infer`（异常/失败时保留 `cleanup`，正常完成时过滤 `< 1.5s` 的微末 `cleanup` 噪声，体验与原生启动一致）。
     - 复用 `liveSeconds()`，实现轮询间隔内每秒平滑递增。
   - 增强 `computeTimelineSegments(items)` 返回值：新增 `hasMeasuredDuration: boolean`（仅当至少一个阶段满足 `item.seconds !== null && Number.isFinite(item.seconds)` 时为 `true`）。
2. **统一三处文案并修复缺秒终态展示**（[StageTimelineBar.tsx](../../web/src/components/StageTimelineBar.tsx)）：
   - 抽出唯一文案函数 `formatStageDuration(seg)`，统一用于 **tooltip（第 48 行）、图例提示（第 77 行）、阶段明细列表（第 91 行）**：
     - `seg.seconds !== null` → `formatDuration(seg.seconds)`（`<1秒` 严格仅用于确有实测数值且 `0 <= s < 1` 的阶段）；
     - `seg.seconds === null && seg.status === 'in_progress'` → `'进行中'`；
     - `seg.seconds === null && seg.status === 'failed'` → `'失败'`；
     - `seg.seconds === null && seg.status === 'completed'` → `'未记录'`（绝不误显「进行中」，也绝不编造 `<1秒`）。
   - 标题右侧总耗时展示规则：
     - `hasInProgress` → `已耗时 {hasMeasuredDuration ? formatDuration(totalSeconds) : '统计中'}`；
     - 终态且 `hasMeasuredDuration` → `总耗时 {formatDuration(totalSeconds)}`；
     - 终态且 `!hasMeasuredDuration`（如升级前的旧历史任务）：若调用方传入明确标注的墙钟回退 `fallbackTotalSeconds`（如 `execution_seconds`），则显示 `约 {formatDuration(fallbackTotalSeconds)}`；否则直接显示 **`暂无计时`**，绝不显示误导性的「总耗时 0秒」。
   - 新增可选 props：`activeDetail?: string | null` 与 `activeProgress?: number | null`，在进行中时于阶段条下方展示实时子步骤文案与确定性细进度条。
3. **接入 1 秒本地时钟**（[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx)）：
   - 记录每次 `getGpuJob` 响应的 `fetchedAtMs`，当任务处于 `active` 状态时启动 `1000ms` 定时器更新 `clockMs`，计算 `elapsedDeltaSeconds`，实时驱动 `StageTimelineBar` 总耗时和当前阶段耗时读秒。
   - 任务卡片 [JobsPage.tsx:259](../../web/src/pages/JobsPage.tsx#L259) 在进行中也优先展示 `job.stage_detail || jobStageLabel(job.stage)` 与 `job.stage_progress`。

---

## 4. 模块三：结果可视化增强、零算力二次调参 & 本地中文词典

### 4.1 WD14 后端结构化输出协议

#### 4.1.1 Worker 侧改造（[reverse_worker.py:266-305](../../api/app/gpu/reverse_worker.py#L266-L305)）

在 `_tag_image()` 中保留完整的原始概率分类信息，同时确保默认文本不漏词、角色标签不被挤占、序列化体积受控：

- **常量定义**（放于 [reverse_models.py](../../api/app/gpu/reverse_models.py)，Worker 与控制面共用）：
  - `WD14_CANDIDATE_FLOOR = 0.15`（默认低底线候选阈值）
  - `WD14_MAX_CHARACTER_CANDIDATES = 50`（角色独立配额，避免被大量通用标签挤掉）
  - `WD14_MAX_GENERAL_CANDIDATES = 200`（通用未命中候选配额）
  - `WD14_MAX_TOTAL_CANDIDATES = 300`（两类合并总硬上限，约 18–24 KB，远低于 256 KB 协议上限）
- **输出结构**：
  ```json
  {
    "ratings": [
      { "raw_tag": "explicit", "tag": "explicit", "score": 0.9812 },
      { "raw_tag": "general", "tag": "general", "score": 0.1904 },
      { "raw_tag": "sensitive", "tag": "sensitive", "score": 0.0112 },
      { "raw_tag": "questionable", "tag": "questionable", "score": 0.0021 }
    ],
    "tags": [
      { "raw_tag": "seia_(blue_archive)", "tag": "seia (blue archive)", "category": "character", "score": 0.9912 },
      { "raw_tag": "1girl", "tag": "1girl", "category": "general", "score": 0.9881 },
      { "raw_tag": "yellow_halo", "tag": "yellow halo", "category": "general", "score": 0.9765 }
    ],
    "candidate_floor": 0.15,
    "general_candidate_floor": 0.15,
    "character_candidate_floor": 0.15,
    "candidates_truncated": false,
    "empty_at_threshold": false
  }
  ```
- **核心生成与分池截断规则**：
  1. **默认文本基于完整分数生成**：持久化的默认 `tags_text`（及单模型 `prompt_text`）直接从全部预测分数按用户提交的 `general` / `character` / `keep_rating` / `replace_underscores` 计算拼接，**不依赖截断后的候选集**。
  2. **评级全量回传**：`ratings` 始终包含 `selected_tags.csv` 中 `category == "9"` 的全部 4 项分级概率（按 `score` 降序），**不受 `keep_rating` 影响**。
  3. **分池保留 + 初始命中优先**：
     - 分别收集 `character`（`category == "4"`）与 `general`（`category == "0"`）两池，每池下限为 `min(WD14_CANDIDATE_FLOOR, 对应提交阈值)`；
     - **先优先保留两池中全部已命中提交阈值的标签**（若单个池初始命中已超配额，如提交阈值为 `0`，则按分数降序保留至总硬上限 `WD14_MAX_TOTAL_CANDIDATES`，且至少为角色池保底留出 `min(len(char_matched), WD14_MAX_CHARACTER_CANDIDATES)` 个槽位，防止角色被挤空）；
     - 剩余槽位按分池配额（角色 ≤ 50、通用 ≤ 200，合计 ≤ 300）按分数降序填充低至底线的未命中候选；
     - **如实上报实际下限与截断状态**：若某池未触发截断，对应 `*_candidate_floor` 为收集底线（通常 `0.15`）；若触发截断，则 `candidates_truncated = True`，且该池 `*_candidate_floor` 上报为**保留集最后一条的分数**（精准标示可无损调节的最低阈值）。
  4. **零标签命中边界（后端）**：
     - **单模型 WD14**：仅当连低底线候选也为空（`len(tags) == 0` 且无 rating 命中）时才抛出 `reverse_empty_result`；若仅因用户提交阈值偏高导致 0 命中但候选集非空，允许任务正常完成，返回 `tags_text = ""`、`prompt_text = ""`、`empty_at_threshold = True`，由前端引导用户直接零算力调低阈值。
     - **双模型组合（VLM + WD14）**：即使 WD14 在提交阈值下 0 命中（甚至候选为空），**保留已耗费 GPU 生成的自然语言 `caption_text`**，令 `tags_text = ""`、`prompt_text = caption_text`、`empty_at_threshold = True`，避免因标签分支无命中而浪费整次 VLM GPU 推理。

#### 4.1.2 控制面清洗与校验（[scheduler_reverse.py:36-78](../../api/app/gpu/scheduler_reverse.py#L36-L78)）

在 `clean_result()` 中同步放宽上述零标签合法分支并严格清洗新字段：
- 当 `style == "danbooru_tags"`（单模型）且 `empty_at_threshold is True` 且 `len(cleaned_tags) > 0` 时，允许 `prompt_text == ""`；
- 当双模型模式且 `tag_engine == "onnx_wd14"` 时，强制要求 `caption_text` 非空，但允许 `tags_text == ""`（此时 `prompt_text = caption_text`）；
- `ratings`：最多 8 项 dict，校验 `raw_tag` / `tag`（长度 ≤ 128）、`score` 钳位至 `[0.0, 1.0]`；
- `tags`：最多 `WD14_MAX_TOTAL_CANDIDATES`（300）项，校验 `category in {"general", "character", "rating"}`（缺省兼容旧格式视作 `"general"`）、`raw_tag`（缺省取 `tag`）、`score` 在 `[0.0, 1.0]`；
- `candidate_floor`、`general_candidate_floor`、`character_candidate_floor`：有限浮点数 `[0.0, 1.0]` 或 `None`；`candidates_truncated` / `empty_at_threshold`：布尔值。

### 4.2 前端本地高频 Danbooru 中英对照词典（可复现交付规范）

#### 4.2.1 数据来源、许可与可复现构建要求
- **标签基准全集**：以 [reverse_models.py:44](../../api/app/gpu/reverse_models.py#L44) 已锁定 SHA-256（`298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217`）的 WD14 `selected_tags.csv`（共 10,861 条标签）作为唯一词表交集基准。
- **翻译源与再分发许可门禁**：
  - 仅允许选用带有明确宽松开源许可证（MIT / CC0 / Apache-2.0）的社区公开 Danbooru 中文翻译数据集（实施 Phase 2 时先检视并记录上游仓库 `LICENSE` 文件与固定 `commit SHA` 及原始文件 `sha256`，严禁使用来源不明或无再分发许可的抓取数据）；
  - 在 `web/src/data/README.md` 中固化记录：上游仓库地址、锁定 `commit SHA`、许可证类型、构建命令与统计摘要。
- **可复现构建脚本**：新增 `scripts/build_danbooru_tag_dict.py`：
  - 输入：锁定的 `selected_tags.csv` + 锁定版本的开源中文翻译 CSV/JSON；
  - 处理逻辑：仅保留 `selected_tags.csv` 中存在的 `category in {0, 4}` 标签，规范化 key（小写、空格转下划线、去转义括号），清洗空值/异常控制字符/冗余解释，按 key 字典序确定性输出 `web/src/data/danbooru-tags-zh.json`；
  - 覆盖率与体积验收口径（脚本每次运行输出并校验）：
    - 分母：`selected_tags.csv` 中 `category in {0, 4}` 的全部标签数；
    - 指标 1：**高频通用标签 Top 2000**（按 `selected_tags.csv` 的 `count` 降序）覆盖率 **≥ 90%**；
    - 指标 2：全集覆盖率与角色标签（`category == 4`）覆盖率明确打印记录；
    - 指标 3：产物 JSON 经 Vite build 压缩后 **gzip 体积 ≤ 180 KB**。

#### 4.2.2 懒加载封装（`web/src/lib/danbooru-tag-dict.ts`）
```ts
let dictPromise: Promise<Record<string, string>> | null = null;

export function loadDanbooruTagDict(): Promise<Record<string, string>> {
  if (!dictPromise) {
    dictPromise = import('../data/danbooru-tags-zh.json')
      .then((mod) => mod.default as Record<string, string>)
      .catch(() => ({}));
  }
  return dictPromise;
}

export function normalizeDanbooruKey(tag: string): string {
  return tag.trim().toLowerCase().replace(/\\([()])/g, '$1').replace(/\s+/g, '_');
}
```
- Vite 自动将该 JSON 拆为独立异步 chunk，**完全不进入主包首屏**；
- 词典加载前直接展示英文原词，加载完成后平滑补充中文释义，无闪烁、无阻塞；
- 分级评估 4 项内置固定中文说明：`general`（全年龄）、`sensitive`（轻微擦边）、`questionable`（高擦边）、`explicit`（R18 露骨）。

### 4.3 零算力实时二次微调、冲突优先级与自动过滤词

新增纯函数引擎 `web/src/lib/reverse-tag-filter.ts`，把阈值筛选、黑名单过滤、手工覆盖、下划线格式化全部抽离为可单测的纯逻辑：

#### 4.3.1 筛选与编辑优先级规范（消除歧义）

| 场景 | 明确规则 |
| :--- | :--- |
| **规则冲突优先级** | **`手工点击勾选/取消 (manualOverrides)` > `黑名单自动过滤 (blockedTags)` > `阈值 (general / character)`**。用户点击一条被默认黑名单拦掉的标签即可手动加回；点击高分标签即可手动剔除。 |
| **实时新任务首次展示** | 弹窗内刚跑完的新任务：按提交参数 + 当前生效的本地黑名单即时筛选生成展示文本，并在黑名单区旁显示「已自动过滤 N 个标签」徽章；若与原始未过滤结果不同，可一键关闭过滤查看原始词串。 |
| **历史任务回看初始化（`initialJob`）** | 从任务页点「填入创作页提示词」打开历史任务时：**以任务 `reverse_request` 中保存的原始阈值/开关初始化控件，默认展示历史持久化的 `prompt_text` / `tags_text`，不因当前本地黑名单静默改写历史结果**；若当前本地黑名单与历史结果存在差异，提供显式「应用当前过滤规则」按钮由用户主动触发。 |
| **手工编辑保护** | 用户在顶部 `<textarea>` 手动输入修改后置 `textDirty = true`。此后调节阈值/勾选/黑名单不会静默覆盖用户手改内容，而是在文本框右上角显示「筛选条件已变化，点击用新筛选结果更新文本框」提示条；点击更新或重置后恢复实时联动。 |
| **双模型「合并填入」来源** | 合并提示词始终由**当前可编辑的 `captionResult` 与 `tagsResult`**（无论源自实时筛选还是用户手改）经 `joinPromptParts` 实时合成，确保手改标签不会在合并时丢失。 |
| **候选截断提示** | 通用/角色滑块下限分别取自 `general_candidate_floor` / `character_candidate_floor`（旧任务无此字段时标记为「历史任务仅含当时已命中标签」）。若 `candidates_truncated === true`，在结果区顶部显式提示「原提交阈值较低，实时调节仅覆盖置信度最高的前 N 条候选标签（通用 ≥ X / 角色 ≥ Y）；若未调整滑块，上方文本框保持完整原始结果」，避免首次拖动滑块时原命中项静默丢失。 |
| **零标签筛选态** | 允许前端筛选至 0 条标签：文本框为空、对应回填/复制按钮自动禁用，并展示温和提示「当前阈值或过滤规则下无匹配标签，请调低阈值或放宽过滤词」；双模型模式下自然语言块仍可独立回填与复制。 |

#### 4.3.2 自动过滤标签（黑名单）配置
- 存储位置：`localStorage` 键 `studio.reverse.blocked_tags.v1`；
- 默认推荐词（支持一键「恢复默认」与「暂停本次过滤」开关）：
  `mosaic censoring, bar censor, censored, light censor, heart censor, novel censor, watermark, signature, artist name, text, speech bubble`
- 匹配时统一调用 `normalizeDanbooruKey`（小写 + 下划线/空格等价）；
- 在提交前 WD14 折叠参数区与结果页左侧调节区共享同一份本地配置。

### 4.4 结果态可视化布局（对标图 3，契合本项目极简主题）

#### 4.4.1 宽弹窗左右分栏（[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx)）

当弹窗进入结果展示态（`hasResult && !active`）时，给 `<dialog>` 附加 `.reverseDialogWide`（桌面端 `width: min(1040px, 94vw); max-height: 90vh;`）：

```
┌───────────────────────────── 图片反推 ─────────────────────────────── [X] ┐
│ 状态：已完成 · WD14 EVA02-Large v3 · 总耗时 4.2 秒                        │
│ [可折叠阶段耗时时间轴 StageTimelineBar（默认在结果态折叠，点击可展开）]      │
├───────────────────────────┬───────────────────────────────────────────────┤
│ 【左栏 290px】             │ 【右栏 1fr · 独立滚动】                        │
│ ┌───────────────────────┐ │ ┌─ 反推提示词（可直接回填或编辑）─────────────┐ │
│ │                       │ │ │ [ 可编辑 textarea ]                       │ │
│ │     原图缩略图预览      │ │ │ [替换主提示词] [追加到末尾] [复制] [调画幅] │ │
│ │    (1024 × 1536)      │ │ └───────────────────────────────────────────┘ │
│ └───────────────────────┘ │                                               │
│                           │ ┌─ 分级评估（全年龄 / 擦边 / R18）────────────┐ │
│ 模型：WD14 EVA02-Large v3 │ │ explicit · R18 露骨     █████████████  98% │ │
│ 风格：Danbooru 标签        │ │ general · 全年龄        ███            19% │ │
│ 推理耗时：0.8s             │ │ sensitive · 轻微擦边    ▏               1% │ │
│                           │ │ questionable · 高擦边                    0% │ │
│ ── 实时微调（0 算力）──     │ └───────────────────────────────────────────┘ │
│ 通用阈值 [====o--] 0.35   │                                               │
│ 角色阈值 [======o] 0.85   │ ┌─ 识别角色（置信度）─────────────────────────┐ │
│ [ ] 保留评分标签           │ │ ☑ seia (blue archive) · 百合园圣亚 ████ 99%│ │
│ [x] 下划线换空格           │ └───────────────────────────────────────────┘ │
│ [x] 显示中文释义           │                                               │
│                           │ ┌─ 普通标签明细（已选 28 / 候选 64）[搜索] ───┐ │
│ 自动过滤标签   [恢复默认]   │ │ ☑ 1girl · 单人女性          █████████ 99% │ │
│ ┌───────────────────────┐ │ │ ☑ yellow halo · 黄色光环    █████████ 98% │ │
│ │ watermark, signature… │ │ │ ☑ blonde hair · 金发        ████████  97% │ │
│ └───────────────────────┘ │ │ ☐ watermark · 水印 (已过滤)  ██████    72% │ │
│                           │ └───────────────────────────────────────────┘ │
└───────────────────────────┴───────────────────────────────────────────────┘
```

- **双模型组合兼容**：右栏顶部按既有方式分组展示「自然语言」和「Danbooru 标签」+ 合并操作；当 `tags` 来自 WD14 时，下方照常展示分级评估、识别角色与普通标签明细，实时微调同步更新「Danbooru 标签」框与「合并填入」文本。
- **纯 VLM / JSON 兼容**：
  - VLM 输出纯自然语言：右栏以宽幅阅读/编辑区为主，左栏仍展示原图缩略图与参数摘要；
  - VLM 输出 `danbooru_tags`（无分数）：展示可点击增删的 Tag Chips 胶囊区 + 文本框；
  - `workflow_json`：使用 [JsonCodeBlock.tsx](../../web/src/components/JsonCodeBlock.tsx) 辅助格式化预览与校验。
- **移动端适配（`< 768px`）**：自动回退为单栏上下排布，左侧缩略图变为顶部紧凑条，阈值调节区默认折叠在 `<details>` 中。

#### 4.4.2 任务详情页复用（[JobDetailInspector.tsx](../../web/src/components/JobDetailInspector.tsx)）

抽出共享展示组件 `web/src/components/ReverseTagBreakdown.tsx`（含分级评估、角色置信度、普通标签明细）：
- 在 `ImageReverseModal` 中以**交互模式**渲染（支持点击勾选与实时联动）；
- 在 `JobDetailInspector` 侧栏中以**紧凑只读模式**渲染（默认展示分级评估 + 识别角色 + Top 12 普通标签，支持展开全部），用户点击「填入创作页提示词」即可拉起完整宽弹窗做精细调节。

---

## 5. 模块四：后端持久化反推缩略图与同步清理

### 5.1 存储布局与格式规范

参照 [storage.py:149-192](../../api/app/storage.py#L149-L192) 的 `asset-thumbs-pinned` 实现，在 [reverse_stage.py](../../api/app/reverse_stage.py)（或独立 `api/app/reverse_thumbs.py`）中新增持久缩略图管理：

| 属性 | 设计值 | 说明 |
| :--- | :--- | :--- |
| **根目录** | `settings.data_dir.resolve() / "reverse-thumbs"` | 与 `assets/` 和 `tmp/reverse_stage/` 完全隔离 |
| **文件路径** | `<root>/<sha256(owner_id)>/<uuid(job_id)>.webp` | 按 owner 隔离，UUID 严格校验，防路径穿越 |
| **目录 / 文件权限** | `0o700` / `0o600` | 仅服务进程属主可读 |
| **图像规格** | 最长边 `400px`，`RGB` WebP `quality=80` | 由 `prepare_image()` 在剥离 EXIF/PNG 元数据并铺白透明层后生成，单张约 12–25 KB |
| **写入方式** | `<job_id>.<rand>.tmp` + `os.replace()` 原子替换 | 避免并发或崩溃产生半截坏图 |

### 5.2 生成、事务外落盘与无缓存读取流程

1. **暂存阶段（`prepare_image` / `stage_image`）**：
   - [reverse_stage.py:161-164](../../api/app/reverse_stage.py#L161-L164) 调整为生成最长边 `400px` 的 WebP 缩略图，同时原子落一份临时缩略图 `<stage_id>.thumb.webp` 伴随暂存主图 `<stage_id>.jpg`（删除 stage 时同步清理两份文件），接口返回 `data:image/webp;base64,...` 供前端即时预览。
2. **绑定提交阶段（彻底移出数据库事务，免疫重试与幂等回退）**：
   - 鉴于 [repository.py:748-805](../../api/app/gpu/repository.py#L748-L805) 中 `create_job` 内部存在最多 8 次 `IntegrityError` 重试及并发幂等直接返回已有任务（`created=False`）的路径，**禁止在 `before_insert` 事务回调内执行任何最终缩略图写盘操作**：
     1. `before_insert`（`bind_stage`）仅执行纯数据库事务：校验并锁定 `stage` → 将 `stage.state` 置为 `"bound"`（此时 `.thumb.webp` 受 `bound` 状态保护不会被 `sweep_stages` 清理）→ 写入 `source_summary`（初始 `retained: False, has_thumbnail: False`）；
     2. 仅当 `repo.create_job(...)` 返回 `created == True` 后，在 [reverse_routes.py:496-510](../../api/app/reverse_routes.py#L496-L510) 中立即调用 `persist_job_thumbnail(owner, job["id"], stage_id)`：
        - 优先读取 `<stage_id>.thumb.webp`（若为旧版本 stage 缺失 `.thumb.webp`，则从 `<stage_id>.jpg` 实时生成 WebP）；
        - 通过临时文件 `<job_id>.<uuid>.tmp` + `os.replace()` 原子落盘至 `reverse-thumbs/<owner_hash>/<job_id>.webp`（`finally` 保证清理临时文件）；
        - 落盘成功后调用 `repo.update("jobs", job["id"], ...)` 将 `reverse_request.source_summary.has_thumbnail` 更新为 `True`，并同步刷新返回的 `job` 对象；
        - 若缩略图落盘或二次更新偶发发生 IO/DB 异常：删除刚写入的孤儿文件（如已落盘但未更新标记）并记录 warning 日志，保持 `has_thumbnail = False`，**不阻塞已成功提交的反推主任务**。
     3. 当 `created == False`（幂等命中已有任务）时，直接返回原任务，完全不触碰磁盘。
   - **所有图片来源（`upload` / `url` / `asset`）统一生成独立反推缩略图**：即使来源于作品库且原作品日后被删除，反推历史详情仍正常展示缩略图。
   - 原图（`<stage_id>.jpg`、`<stage_id>.thumb.webp` 与远端 `input.bin`）在任务终态/取消时仍由既有 `_reverse_delete_input` 立刻销毁，绝不触碰 `reverse-thumbs/<owner_hash>/<job_id>.webp`。
3. **鉴权读取接口（[reverse_routes.py](../../api/app/reverse_routes.py)）**：
   - 新增 `GET /api/gpu/reverse/jobs/{job_id}/thumbnail`：
     - 依赖 `current_user` 鉴权，通过 `own(repo, "jobs", job_id, user)` 验证归属；
     - 验证 `job.get("job_kind") == "image_reverse"` 且 `job.get("history_cleared_at") is None`；
     - 检查文件存在后返回 `Response(content, media_type="image/webp")`，严格附带无强缓存响应头：
       - `Cache-Control: private, no-store`
       - `Pragma: no-cache`
       - `X-Content-Type-Options: nosniff`
     - 若文件不存在（历史旧任务、已被清理或已删除历史）返回 `404`（同样带 `Cache-Control: private, no-store`）。

### 5.3 删除任务记录时同步删除缩略图 & 失败恢复 & 存储治理闭环

1. **任务历史清理：严格「先删盘、后写库」**（[main.py:976-1020](../../api/app/main.py#L976-L1020) `POST /api/gpu/jobs/history/clear`）：
   - 对每一条命中清理条件且 `row.get("job_kind") == "image_reverse"` 的记录，执行确定性顺序：
     1. 先调用 `delete_job_thumbnail(user["id"], row["id"])` 物理删除 `reverse-thumbs/<owner_hash>/<job_id>.webp`（文件已不存在 `FileNotFoundError` 视为幂等成功）；
     2. 仅当删盘成功，才调用 `repo.update` 写入 `history_cleared_at = now` 并同步将 `reverse_request.source_summary.has_thumbnail` 置为 `False`；
   - **部分失败处理**：
     - 若删盘发生 `OSError`（例如磁盘只读/权限异常）：**绝不写入 `history_cleared_at`**，保留该任务以允许后续重试。若为单任务清理（`len(target_ids) == 1`）直接抛出 `APIError("REVERSE_THUMB_DELETE_FAILED", ..., 500)`；若为批量清理则跳过该条并在响应中返回 `failed_ids` / `failed_count` 与 `cleared` 计数（仅报告实际完成删盘+写库的任务数）；
     - 若删盘成功但写库异常：任务保持可见，再次请求缩略图接口立即返回 `404`（前端降级 `<ScanText />`），用户重试清理时删盘幂等通过并顺利完成写库。
2. **后台孤儿与临时文件全覆盖巡检**（[reverse_stage.py:266](../../api/app/reverse_stage.py#L266) `sweep_stages()`）：
   - 暂存目录巡检从仅扫 `*/*.jpg` 扩展为扫描 `tmp/reverse_stage/*/` 下的 **`*.jpg`、`*.thumb.webp`、`*.tmp`**（超过宽限期且无对应 `ReverseStageRow` 记录的孤儿文件全部物理 `unlink`）；
   - 缩略图目录巡检扫描 `reverse-thumbs/*/` 下的 **`*.webp`、`*.tmp`**：
     - `*.tmp` 超过 10 分钟宽限期直接删除；
     - `<job_id>.webp` 超过 10 分钟宽限期，且在 `jobs` 表中无对应记录、或对应记录 `history_cleared_at is not None` 时执行物理 `unlink`。
3. **完整接入本地存储治理**（[local_storage.py](../../api/app/local_storage.py) + [gpu-api.ts:1442](../../web/src/lib/gpu-api.ts#L1442) + [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx)）：
   - **后端白名单与动作闭环**：
     - `_CLEANUP_ACTIONS`（[local_storage.py:48](../../api/app/local_storage.py#L48)）新增 `"reverse_thumbs"`；
     - `scan_local_storage()` 扫描当前用户的 `reverse-thumbs/<owner_hash>/*.webp`，计入 `studio_total_bytes` 与 `safe_reclaimable_bytes`，并在 `categories` 返回独立可清理分类 `reverse_thumbs`（「图片反推历史缩略图」）；
     - `preview_local_storage_cleanup(action="reverse_thumbs")` 返回可释放文件数、字节数与说明（「仅清理反推历史缩略图，保留反推提示词文本」）；
     - `execute_local_storage_cleanup(action="reverse_thumbs")` 遵循**先删盘、后更新对应任务的 `has_thumbnail = False`**，遇到单文件删盘失败跳过写库并计入 `failed_count`，返回真实释放统计，绝不影响任务记录与提示词文本。
   - **前端治理面板闭环**：
     - [gpu-api.ts:1442](../../web/src/lib/gpu-api.ts#L1442) `LocalStorageCleanupAction` 联合类型新增 `'reverse_thumbs'`；
     - [LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx) 新增对应的清理预览触发入口、确认摘要及清理后刷新回调（同步触发任务数据刷新以即时移除已显示的旧缩略图）。

### 5.4 前端缩略图展示与删后即时刷新

- **任务列表卡片**（[JobsPage.tsx:232](../../web/src/pages/JobsPage.tsx#L232)）：
  - 若 `reverse && job.reverse_request?.source_summary?.has_thumbnail`，在 `.jobThumb` 渲染 `<img src="/api/gpu/reverse/jobs/${job.id}/thumbnail" alt="" loading="lazy" />`，绑定 `onError` 自动降级为 `<ScanText />`。
- **任务详情面板**（[JobDetailInspector.tsx:238](../../web/src/components/JobDetailInspector.tsx#L238)）：
  - 在反推详情顶部增加缩略图预览卡片（带来源与原图尺寸），点击可轻量放大查看缩略图；当 `has_thumbnail` 变为 `false` 或加载 404 时立即隐藏图片回退纯元信息展示。
- **反推弹窗回看态**（[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx)）：
  - 优先展示本次 `stage.thumbnail`；若为历史任务回看（`initialJob`），仅当 `has_thumbnail` 为真时请求 `/api/gpu/reverse/jobs/${job.id}/thumbnail`。
- **删后即时刷新**：执行任务历史清理或存储治理清理 `reverse_thumbs` 成功后，前端立刻刷新任务列表与当前选中详情（若正查看已删任务的详情则同步关闭/清空预览），配合服务端 `Cache-Control: private, no-store` 确保浏览器绝不回放已删图片。
- **隐私提示文案更新**：
  - 将原「临时上传和 URL 图片用完即销毁，任务只保留结果和来源摘要」更新为：「原图用完即销毁且不进入作品库，任务仅保留反推结果与低清缩略图（清理任务记录时同步删除）」。

---

## 6. 分阶段实施计划与文件变更清单

### Phase 1：后端实时耗时、WD14 结构化输出与缩略图存储治理

| 文件 | 变更内容 |
| :--- | :--- |
| [api/app/job_history.py](../../api/app/job_history.py) | `_WORKER_KEYS` 补齐 5 个 `reverse_*` 阶段 |
| [api/app/gpu/reverse_models.py](../../api/app/gpu/reverse_models.py) | 定义 `WD14_CANDIDATE_FLOOR`、`WD14_MAX_CHARACTER_CANDIDATES`、`WD14_MAX_GENERAL_CANDIDATES`、`WD14_MAX_TOTAL_CANDIDATES` |
| [api/app/gpu/reverse_worker.py](../../api/app/gpu/reverse_worker.py) | `_download` 节流上报 `stage_progress` / `stage_detail`；双模型推理上报子步骤；`_tag_image` 基于完整分数生成默认文本、返回 4 项 `ratings` + 分池保留的候选 `tags` 与实际 floor/截断标记；放宽双模型/高阈值零标签报错 |
| [api/app/gpu/mcp.py](../../api/app/gpu/mcp.py) | `build_reverse_poll_code` 白名单放行 `stage_progress` / `stage_detail` |
| [api/app/gpu/scheduler_reverse.py](../../api/app/gpu/scheduler_reverse.py) | `_reverse_start` 写初始 `stage_started`；`_reverse_poll` 按 `scheduler.py` 规则校验并更新每次切换的 `stage_started` 与 `stage_progress`/`stage_detail`；`clean_result` 清洗 `ratings` / `tags` / 截断字段并支持零标签合法分支 |
| [api/app/gpu/compute.py](../../api/app/gpu/compute.py) | Mock 反推执行器补充 `stage_started`、`timings`、`ratings`、带 `category` 的分池 `tags` 与 `candidate_floor` |
| [api/app/presenters.py](../../api/app/presenters.py) | `public_job` 放行 `stage_progress` / `stage_detail` |
| [api/app/reverse_stage.py](../../api/app/reverse_stage.py) | WebP 400px 缩略图与 `.thumb.webp` 暂存、事务外 `persist_job_thumbnail`、幂等 `delete_job_thumbnail`、覆盖 `*.jpg`/`*.thumb.webp`/`*.webp`/`*.tmp` 的全量 `sweep_stages` |
| [api/app/reverse_routes.py](../../api/app/reverse_routes.py) | `submit()` 在 `create_job` 返回 `created=True` 后原子落盘缩略图；新增 `GET /api/gpu/reverse/jobs/{job_id}/thumbnail`（`Cache-Control: private, no-store`） |
| [api/app/main.py](../../api/app/main.py) | `POST /api/gpu/jobs/history/clear` 按「先删盘、后写库」同步删除反推缩略图并处理部分失败 |
| [api/app/local_storage.py](../../api/app/local_storage.py) | `_CLEANUP_ACTIONS` 新增 `reverse_thumbs`，补齐扫描、预览与执行清理逻辑 |

### Phase 2：前端基础组件、进度时钟与本地中文词典

| 文件 | 变更内容 |
| :--- | :--- |
| `scripts/build_danbooru_tag_dict.py`（新增） | 可复现词典构建脚本（输入固定开源许可词源 + 锁定 `selected_tags.csv`，输出 JSON 与覆盖率/体积报告） |
| `web/src/data/danbooru-tags-zh.json` & `web/src/data/README.md`（新增） | 高频 Danbooru 标签中英对照静态词典及上游版本/许可/复现说明 |
| `web/src/lib/danbooru-tag-dict.ts`（新增） | 动态懒加载词典与标签键规范化工具 |
| `web/src/lib/reverse-tag-filter.ts`（新增） | 零算力实时阈值筛选、黑名单解析/持久化、手工勾选优先覆盖与截断提示纯逻辑 |
| `web/src/components/ImageSourceDropzone.tsx`（新增） | 对齐资产页风格的统一拖拽/URL/作品库/参考图上传组件（含已选图预览态） |
| [web/src/lib/stage-timeline.ts](../../web/src/lib/stage-timeline.ts) | 新增 `buildReverseJobStages()`；`computeTimelineSegments` 返回 `hasMeasuredDuration` |
| [web/src/components/StageTimelineBar.tsx](../../web/src/components/StageTimelineBar.tsx) | 抽出 `formatStageDuration()` 统一 tooltip/图例/列表三处文案；修复缺秒终态显示「暂无计时」/「未记录」；支持 `activeDetail` / `activeProgress` |
| [web/src/lib/gpu-api.ts](../../web/src/lib/gpu-api.ts) | 补全 `ReverseTagItem`、`ReverseRatingItem`、`ReverseResult`、`has_thumbnail`、`stage_progress`/`stage_detail`、`LocalStorageCleanupAction` 新增 `'reverse_thumbs'` |

### Phase 3：结果可视化、宽弹窗布局、任务页与存储治理联动

| 文件 | 变更内容 |
| :--- | :--- |
| `web/src/components/ReverseTagBreakdown.tsx`（新增） | 分级评估条、识别角色条、普通标签明细条（支持中文对照、搜索、点击勾选、只读/交互双模式与零命中/截断提示） |
| [web/src/components/ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx) | 接入 `ImageSourceDropzone`、`1s` 实时计时与 `buildReverseJobStages`、结果态宽弹窗左右分栏、实时阈值/黑名单调节、历史回看防静默改写与手改保护 |
| [web/src/components/JobDetailInspector.tsx](../../web/src/components/JobDetailInspector.tsx) | 展示反推缩略图与紧凑版 `ReverseTagBreakdown` |
| [web/src/pages/JobsPage.tsx](../../web/src/pages/JobsPage.tsx) | 反推任务卡片缩略图展示（带加载失败回退图标）、细粒度阶段说明及清理历史后即时刷新 |
| [web/src/components/LocalStorageGovernance.tsx](../../web/src/components/LocalStorageGovernance.tsx) | 补齐 `reverse_thumbs` 预览、执行按钮与清理后刷新 |
| [web/src/gpu.module.css](../../web/src/gpu.module.css) | 宽弹窗双栏样式、分级/置信度进度条样式、缩略图卡片样式与移动端响应式规则 |

### Phase 4：文档同步与全面验证

- 同步修订 [IMAGE_PROMPT_REVERSE.md](IMAGE_PROMPT_REVERSE.md) 中关于缩略图留存、WD14 结构化输出与实时进度的规格说明。

---

## 7. 验证与验收标准

### 7.1 后端自动化测试
- `pytest tests/gpu/test_image_reverse.py tests/test_job_history_timing.py tests/test_local_storage.py`（或对应存储测试文件）：
  1. **实时耗时与阶段切换**：`GET /api/gpu/jobs/{id}` 对反推任务返回完整 `timing_details` 与 `timings`（含 `queue` / `allocate` / `reverse_*`）；校验每次阶段切换时 `stage_started` 的合法值采纳与非法/偏差超 1h 回退规则；
  2. **WD14 结构化输出与截断边界**：
     - 正常阈值返回 4 项 `ratings`、带 `category` 的分池 `tags` 与 `candidate_floor`；
     - 提交阈值 `0` 触发截断时，默认文本仍由完整分数生成、角色池不被通用标签挤空、`candidates_truncated=True` 且实际 `*_candidate_floor` 准确反映保留边界；
     - 高阈值 0 命中时，单模型保留低底线候选并标记 `empty_at_threshold=True`，双模型保留自然语言描述不整单失败；
  3. **缩略图生命周期与异常恢复**：
     - `create_job` 并发重试 / 幂等命中（`created=False`）不产生孤儿缩略图；
     - 本人 `GET /api/gpu/reverse/jobs/{id}/thumbnail` 返回 `200 image/webp` 且带 `Cache-Control: private, no-store`，他人返回 `404`；
     - 原图在终态仍立即销毁；
     - `POST /api/gpu/jobs/history/clear` 正常时先删盘后写库、同一 URL 再访问返回 `404`；模拟删盘 `OSError` 时**不标记** `history_cleared_at`，恢复后重试可成功清理；
     - `sweep_stages` 可清理暂存孤儿 `*.jpg` / `*.thumb.webp` / `*.tmp` 及缩略图孤儿 `*.webp` / `*.tmp`；
  4. **本地存储治理**：`scan` / `preview` / `execute(action="reverse_thumbs")` 生效，清理后缩略图接口返回 `404` 且原任务详情与提示词文本依然完整可读。

### 7.2 前端构建与单元测试
- `npm --prefix web run typecheck` 与 `npm --prefix web run build` 通过；
- 确认 `danbooru-tags-zh` 拆为独立懒加载 chunk（不增大主包），且词典构建脚本输出覆盖率（高频通用 Top 2000 ≥ 90%）与 gzip 体积（≤ 180 KB）达标；
- 前端单测覆盖：
  1. `buildReverseJobStages` 与 `StageTimelineBar`：正常计时、运行中读秒、旧任务全空计时显示「暂无计时」/「未记录」（绝不显示 `0秒`/`进行中`/`<1秒`），以及三处文案一致；
  2. `reverse-tag-filter`：手工勾选 > 黑名单 > 阈值优先级、历史回看防静默改写、手改保护、双模型合并来源、截断范围限制与零标签态；
  3. `normalizeDanbooruKey`。

### 7.3 浏览器端到端与视觉验收要点
1. **上传区**：拖拽文件进入有高亮框，URL/作品库面板按需展开不拥挤，选图后收起为紧凑预览条。
2. **进度条**：运行中每秒平滑递增总耗时与当前阶段耗时，下载大模型显示字节进度，完成后所有阶段均为已定格秒数；历史旧无计时任务显示「暂无计时」。
3. **结果可视化**：桌面端自动展开为宽弹窗左右分栏；左侧可见缩略图与阈值/黑名单控件，右侧清晰呈现分级评估、识别角色、普通标签明细及中英对照；拖动阈值、编辑黑名单或点选单条标签可零等待联动更新提示词。
4. **缩略图无缓存删除闭环**：在浏览器中先打开任务列表与详情加载缩略图 → 清理该任务历史（或在存储治理中清空反推缩略图）→ 列表/详情立刻移除旧图，直接用同一缩略图 URL 重新打开返回 `404`，浏览器绝不复用缓存回放旧图。
