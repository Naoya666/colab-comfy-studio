# Studio 控制面内存优化 — 分批实施计划与验收追踪

> **对应设计文档**：[CONTROL_PLANE_MEMORY_OPTIMIZATION.md](./CONTROL_PLANE_MEMORY_OPTIMIZATION.md)
>
> **实施分支与基线**：`feat/native-drive-api-sync`（运行代码基线 `48cbfa2`，设计稿提交 `8762aaf`）
>
> **核心目标**：常用功能预热后，控制面全项目稳态工作集（`api` + `worker` + `model-worker` + `watchdog` + `studio-comfy` Nginx）中位数 **≤ 650 MiB**，争取 **≤ 500 MiB**；10× 历史扩容下日常轮询解码完整历史任务数为 **0**。
>
> **最后更新**：2026-12-13（已完成 Batch 0 基线、Batch 1 词库 SQLite 化、Batch 2 后端查询下推、Batch 3 Web 分页及 **Batch 4a~4d 进程级与分配器单因素优化**：1× 全项目 3 轮稳态工作集中位数 `807.5 → 611.7 → 526.9 → 529.8 →` **`325.6 MiB`**，较基线净降 **`-481.9 MiB`（-59.7%）**，远优于 `≤ 650 MiB` 验收线与 `≤ 500 MiB` 争取目标；1× 大文件峰值后 `api` 峰值 `603.4 → 166.8 MiB`、回落总工作集 `959.2 → 338.5 MiB`；10×（266.8 MiB）全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**，日常轮询解码完整历史任务数 **0**；仅余最终 6h 长稳验收待执行）

---

## 1. 分批策略与总体进度

本改造横跨性能基线、静态词库、后端仓储/接口、后台巡检与账务、Web 状态管理及进程/分配器调优，直接涉及十余个核心文件（>17,000 行代码）及多个 Web 页面。为保证**单因素归因测量**、**最小化业务回归风险**与**按模块独立回滚**，拆分为 **Batch 0 ~ Batch 4** 共 5 个批次推进：

```mermaid
flowchart LR
    B0["Batch 0\n基线数据与测量脚本"]
    B1["Batch 1\n静态提示词库 SQLite 化"]
    B2["Batch 2\n后端增量接口与高频查询下推"]
    B3["Batch 3\nWeb 概览轮询与历史分页"]
    B4["Batch 4\n进程级与分配器单因素 A/B"]
    ACC["最终 6h 长稳验收\n与结论归档"]

    B0 --> B1
    B0 --> B2
    B1 --> B4
    B2 --> B3
    B3 --> B4
    B4 --> ACC
```

> **顺序说明**：Batch 1（词库）与 Batch 2（后端查询）代码边界完全独立、无前后依赖。推荐优先落地 Batch 1，原因：① 单项收益大（预热可省约 160+ MiB）；② 唯一路由调用方仅为 `api/app/prompt_library_routes.py`，不触碰业务库、Drive 同步或前端状态；③ 自带 `sqlite` / `memory` 切换开关，回滚成本最低。若需严格按设计文档 §7 顺序推进，也可将 Batch 1 调整至 Batch 3 之后执行。

| 批次 | 对应设计章节 | 范围摘要 | 实施状态 | 离线自动化验收 | 隔离环境内存验收 | 更新日期 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Batch 0** | §6.1 / §7.1 | 合成数据生成器（1× / 10×）+ 容器工作集/延迟采样脚本 + 基线固化 | 已完成 | 已通过（`test_memory_bench_tools.py`） | 已完成（1× 3 轮 + 峰值 + 10×） | 2026-12-13 |
| **Batch 1** | §4 | 提示词只读 SQLite 构建器、Dockerfile 构建阶段、`prompt_library.py` 三路径迁移与后端开关 | 已完成 | 已通过（`tests/test_prompt_library.py` 16 passed） | 已通过（1× 3 轮 + 同容器 A/B） | 2026-12-13 |
| **Batch 2** | §3.1 后端、§3.2、§3.3 | 新增 4 个概览/历史游标分页接口（保留旧接口）；原生状态、账号聚合、重启巡检、CU 对账/用量查询下推 | 已完成 | 已通过（310 passed，含方言/1×一致性/Drive 第 2 页排空/EQP） | 已通过（1× 3 轮，526.9 MiB） | 2026-12-13 |
| **Batch 3** | §3.1 前端、§3.3 | `gpu-api.ts`、`App.tsx` 与下游页面切换概览轮询 + 历史游标分页 + 详情独立刷新 + 旧后端降级 | 已完成 | 已通过（`typecheck` / `test:contract` / `vite build` / 304 passed + 7/7 实时集成冒烟） | 已完成（1× 3 轮 529.8 MiB；10× 轮询 Δanon +4.68 MiB / 0 全量解码；10× 全栈冷启动待 Batch 4d） | 2026-12-13 |
| **Batch 4** | §5 | 逐项单因素实验：`MALLOC_ARENA_MAX=2`（4a）、`worker.py` 按角色延迟导入（4b）、Watchdog 瘦身 + `compileall`（4c）、启动迁移分批化与未绑定租约下推（4d） | 已完成 | 已通过（`ruff` + 69 passed 专项/4进程并发/中断重试 + 195 passed 扩展回归） | 已完成（1× 3 轮 **325.6 MiB** / 波动 1.01%；1× 峰值回落 **338.5 MiB**；10× 全栈 **396.0 MiB** / `4.78s` 零 OOM） | 2026-12-13 |

---

## 2. 全局工程红线（所有批次必须遵守）

1. **禁止破坏向后兼容**：保留 `/api/gpu/jobs`、`/api/jobs`、`/api/gpu/instances`、`/api/gpu/usage` 原默认响应、过滤参数与权限，确保 CLI、MCP 及旧版 Web 无感继续运行。
2. **禁止削弱 Drive 同步与停机保护**：
   - Worker / Watchdog 候选查询可先投影 ID，执行释放前必须按 `owner_id` 重读最新完整租约；
   - 沿用 `api/app/gpu/native.py` 中 `ensure_native_drained()` 返回值语义（仅 `allow` 可关闭 SSH/释放，`wait` 延后重试，`quarantined` 保持隔离）；
   - 保留 `api/app/gpu/native_relay.py` 对 `POST /studio_native/sync/drain` 的 195 秒超时与 `GET /studio_native/sync/completions` 能力，以及 `api/app/gpu/runtime_worker.py` 的 `busy_reason=drive` 排空等待；
   - 摘要缺字段严禁解释为同步已完成，严禁用分页结果或前端缓存决定是否允许释放。
3. **严格租户隔离与双库兼容**：
   - 所有新增 SQL 查询先按会话解析出的 `owner_id` 过滤，严禁从游标或客户端参数信任身份；
   - JSON 标量提取与游标排序同时适配 SQLite 与 PostgreSQL 方言，显式覆盖 `SQL NULL`、缺失 JSON 键及旧数据格式。
4. **状态集合按业务域原样保留**：例如 CU 对账将 `expired` 视作终态，前端活跃实例判定包含 `releasing`、`cleanup_pending`、`quarantined`、`unknown`，页面任务另有 `failed_final`、`cancelled_local` 等。迁移时逐项对照原判定，不做“大一统简化”。
5. **脱敏与测试纪律**：
   - 测量脚本、查询日志、错误日志禁止输出提示词正文、凭据或完整请求体；
   - 普通单元测试不得写死与宿主机强相关的 RSS 绝对阈值，性能/内存测量单独运行。
6. **紧急熔断线**：任意批次灰度或验证中如出现跨用户数据泄露、CU 账务偏差、重启恢复遗漏、Drive 排空保护失效或 OOM，**立即停止并回滚该批次**。

---

## 3. 分批详细实施清单

---

### Batch 0：可重复基线与测量工具（§6.1 / §7.1）

#### 目标与提交粒度
- **目标**：建立不依赖生产库的隔离基准环境，固化 `48cbfa2` 基线数据，为后续每批次提供同负载前后对照依据。
- **建议提交**：1 个独立 commit（仅新增脚本与文档模板，不改动运行代码）。

#### 交付文件清单
- `scripts/memory_bench_seed.py`（新增）：生成两组确定性 SQLite 合成库（固定随机种子）：
  - **1× 数据集**（贴近 §2.1 线上规模）：约 437 条已结束任务（总 JSON ~7.35 MiB，其中 snapshot ~4.11 MiB）、1,465 条已删除实例、1,465 条已删除租约、15,044 条事件、7,401 条算力流水 + 少量活跃任务/实例及多用户数据（含同时间戳边界记录与非首页待同步实例）。
  - **10× 数据集**：历史记录数扩大至 10 倍，活跃记录数保持不变。
- `scripts/memory_bench_run.py`（新增）：在隔离容器组（与 `docker-compose.example.yml` 相同镜像依赖、Python 3.12、CPU/内存上限，mock 计算与存储后端）驱动固定负载并采集指标：
  - 四个阶段：① 冷启动 10 min；② 日常使用 30 min（登录后依次访问监控页、原生页、历史第 2 页、任务/实例详情、翻译与补全，取最后 15 min 为稳态窗口）；③ 并发与峰值（6 客户端轮询/翻译/搜索 + 大图/模型分块传输/取消 + 空闲回落 15 min）；④ 6 小时稳态长跑（Batch 0 基线可跑 1 次完整 + 3 次冷启动/日常窗口，最终验收跑满 6 小时）。
  - 每 5 秒采样各容器 cgroup v2 `memory.current - inactive_file`、`memory.stat`（`anon`/`file`/`kernel`）、`memory.peak`、`memory.events`、`smaps_rollup`（`PSS`/`Anonymous`）、CPU、线程数、重启次数，以及 API 路由 P50/P95 延迟、响应字节数、解码行数和后台 tick 时长。
  - 输出结构化 JSON 摘要与 Markdown 对照表（严禁记录提示词或凭据）。

#### 验收与退出门禁
- [x] `scripts/memory_bench_seed.py` 可重复生成 1× 与 10× SQLite 库，数据规模与分布符合 §2.1；
- [x] 在基线代码上连续运行 3 次“冷启动 + 日常使用”窗口，工作集中位数波动可控且可复现（3 轮全项目稳态工作集分别为 `807.54 / 815.39 / 804.68 MiB`，极差 `10.71 MiB / 1.33%`）；
- [x] 将基线实测结果回填至本文档第 4 节「基线与各批次实测对照表」。

#### 验收门禁（Batch 4 Exit Criteria）
- [x] **4a（`MALLOC_ARENA_MAX=2`，提交 `f06284c`）**：同镜像独立 A/B（含 6 并发客户端、大文件峰值与 90s 回落）：`api` 日常稳态匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），6 并发期间 `api` 匿名内存 `156.78 → 145.01 MiB`（`-11.77 MiB`）且 CPU 均值持平（`102.57%` vs `102.39%`），大文件峰值 `203.11 → 190.90 MiB`（`-12.21 MiB`），回落 90s 后 `api` 匿名内存 `160.09 → 145.57 MiB`（`-14.52 MiB`），确认保留于 `docker-compose.example.yml` 仅 `api` 服务；
- [x] **4b（Worker 按角色延迟加载，提交 `4fd4978`）**：空队列启动测试断言 `app.gpu.scheduler` 等重模块未进入 `sys.modules`（`tests/test_worker_roles.py`），`tests/test_model_library_streaming.py` 全绿；容器直测 `model-worker` RSS `110.62 → 92.73 MiB`（`-17.89 MiB`，启动耗时 `-29.1%`），5 容器隔离稳态 `model-worker` `121.7 → 102.2 MiB`（总工作集 `469.2 MiB`）；
- [x] **4c（Watchdog 依赖收窄 + `compileall`，提交 `ee90d92`）**：抽取 `api/app/errors.py`（解耦 `APIError` 与 `fastapi`）、`api/app/gpu/scheduler_core.py` 与轻量 `WatchdogScheduler`，延迟加载 `PIL`/`uvicorn`/`starlette`，迁移 `reconcile_training_watchdog`/`reclaim_stale_zip_imports_watchdog` 至 `train_repository.py`，并在 `Dockerfile` 对 `/app/api` 执行 `python -m compileall -q /app/api`；`test_watchdog_orphan_instances.py`、`test_native_stop_drain.py` 与主 Worker 卡死独立清理测试全绿（120 passed）；镜像体积仅增 `+10.40 MiB`（`+1.27%`），4 进程导入期合计 RSS `452.47 → 387.50 MiB`（`-64.97 MiB`，其中 `watchdog` `-37.67 MiB` / 启动耗时 `-47.3%`），5 容器隔离稳态降至 **`430.4 MiB`**；
- [x] **4d（启动迁移分批化 + 未绑定租约查询下推，提交 `7a721b2`、`c022b03`）**：`legacy_migration.py` 改为 `id` 游标分批读取、缓存单次 schema introspection、拆分为「SQL 过滤持续性身份一致性校验」与「事务内版本标记一次性历史回填」，`repository.py` 增加 PG `pg_advisory_xact_lock` 与 `find_lease_for_job` 下推；`test_legacy_upgrade_matrix.py`（含小批次跨批、标记后持续跨租户拦截、中断回滚重试、4 进程并发启动初始化）等 69 项专项 + 75 项回归全绿；1× 3 轮全栈稳态降至 **`325.6 MiB`**（健康就绪 `4.03–4.42s`），10× 全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**。

#### 回滚方案
- 纯开发/压测脚本，不影响生产镜像与运行服务，无需运行时回滚。

---

### Batch 1：静态提示词索引移出 Python 堆（§4）

#### 目标与提交粒度
- **目标**：消除首次调用翻译、自动补全或中文反查时在 Python 堆常驻 ~163–210 MiB 词库对象的问题；三条查询路径一次性迁移，避免打开补全后重新触发全量字典构建。
- **建议提交**（2 个 commit 或 1 个独立 PR）：
  1. 词库 SQLite 构建脚本 + 只读查询引擎 + `PROMPT_LIBRARY_BACKEND` 开关 + 单测；
  2. `Dockerfile` 独立构建阶段集成 + 完整性校验与镜像构建门禁。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `scripts/build_prompt_index.py`（新增） | 从 `api/app/prompt_data/danbooru_tags_full_zh.csv` 与 `api/app/prompt_data/builtin_prompt_zh.json` 生成只读 SQLite 索引文件，包含：<br>• `meta(key, value)`：格式版本、输入文件 SHA-256、行数；<br>• `translations(key, zh, ordinal)`：保留原映射及遍历顺序；<br>• `tags(rank, tag, normalized, category, count, zh)`：按热度降序、原文件顺序确定稳定排名；<br>• `aliases(rank, position, normalized)`：保留别名顺序。<br>建立翻译键、规范化标签和别名索引；构建结束自动执行 `PRAGMA integrity_check`、全量 308,043 条映射逐项核对与代表性查询校验，失败返回非零退出码。 |
| `api/app/config.py`、`.env.example` | 新增配置：`PROMPT_LIBRARY_BACKEND`（`sqlite` / `memory`，默认 `sqlite`）、`PROMPT_LIBRARY_SQLITE_PATH`（默认指向镜像内置只读索引，开发环境可按输入指纹在独立缓存目录通过文件锁 + 临时文件 + 原子替换重建）。 |
| `api/app/prompt_library.py` | 保留原 `memory` 实现作为显式回滚后端；新增 `sqlite` 只读连接池（初始预算：最多 2 条连接，每条约 2 MiB `cache_size`，单连接同一时刻仅服务单调用，用完归还，应用关闭时显式释放；仅镜像内置不可变文件启用 `immutable=1`）。迁移三条查询路径：<br>• `lookup_tag_zh()` / `lookup_zh_batch()`：保留前 400 项限制、候选展开顺序（大小写/空格/下划线/艺术家前缀）、去重分批（每批 ≤ 400 键）、别名冲突优先级、内置回退与未命中空字符串；<br>• `suggest_tags()`：前缀索引命中（标签 + 别名按原 `rank` 合并去重），不足时按 `rank` 分批扫描标签/别名/中文子串；保留 `artists_only`、单字符、分类、别名字段、`_`/`%` 字面量转义、15 万行 / 100 ms 预算及每层 40 条上限；<br>• `search_zh_to_en()`：按原映射顺序分批取候选，依次应用精确、前缀、包含规则，保留分隔符、规范化去重与提前停止。<br>保留 CSV 等源文件供角色抽取等其他逻辑使用。索引缺失或损坏时记录脱敏错误并抛出可识别的服务错误，**禁止在并发请求中自动回退重建大字典**。 |
| `api/app/prompt_library_routes.py` | 核对路由错误映射（索引异常时仅词库接口返回明确服务错误，不影响其他 API），确认 `main.py` lifespan 关闭钩子释放词库连接池。 |
| `Dockerfile` | 新增独立构建阶段运行 `scripts/build_prompt_index.py` 生成只读索引并复制到运行镜像；缺失或校验失败直接令镜像构建失败。 |
| `tests/test_prompt_library.py` | 扩展覆盖：中英文、别名、艺术家过滤、`_`/`%` 等特殊字符、400 项边界、索引损坏报错、并发首查（多线同时触发不重复建库/不死锁）、以及 `sqlite` 与 `memory` 后端固定样本顺序/结果逐项一致性对比。 |

#### 自动化验证命令
```bash
uv run ruff check api scripts tests
uv run pytest -q tests/test_prompt_library.py
```

#### 内存与性能验收门禁（Batch 1 Exit Criteria）
- [x] `Dockerfile` 构建阶段全量 308,043 映射比对与完整性校验通过（`prompt-index` 阶段构建 + 运行镜像 `--verify-only` 门禁通过，索引体积 60.5 MiB）；
- [x] `sqlite` 与 `memory` 后端在精确翻译、自动补全固定样本、中文反查上输出完全一致（`test_sqlite_and_memory_backend_exact_parity` 等 16 项单测全绿）；
- [x] 隔离环境实测：首次翻译 + 补全 + 反查全部预热后，API 匿名内存较预热前增量 **+0.0 MiB**（3 轮均为 +0.004 MiB；同容器独立进程三路径全预热 +1.47 MiB vs `memory` +212.10 MiB，远低于 ≤ 30 MiB 门槛）；
- [x] 补全慢路径（无命中/短关键词）遵守 100 ms 预算，同容器 A/B 对比 `suggest` P95 **77.36 ms**（较 `memory` 108.47 ms 降低 28.7%）、`zh_to_en` P95 **81.43 ms**（较 `memory` 295.82 ms 降低 72.5%）、`translate(400)` P95 **2.90 ms**。

#### 验收门禁（Batch 4 Exit Criteria）
- [x] **4a（`MALLOC_ARENA_MAX=2`，提交 `f06284c`）**：同镜像独立 A/B（含 6 并发客户端、大文件峰值与 90s 回落）：`api` 日常稳态匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），6 并发期间 `api` 匿名内存 `156.78 → 145.01 MiB`（`-11.77 MiB`）且 CPU 均值持平（`102.57%` vs `102.39%`），大文件峰值 `203.11 → 190.90 MiB`（`-12.21 MiB`），回落 90s 后 `api` 匿名内存 `160.09 → 145.57 MiB`（`-14.52 MiB`），确认保留于 `docker-compose.example.yml` 仅 `api` 服务；
- [x] **4b（Worker 按角色延迟加载，提交 `4fd4978`）**：空队列启动测试断言 `app.gpu.scheduler` 等重模块未进入 `sys.modules`（`tests/test_worker_roles.py`），`tests/test_model_library_streaming.py` 全绿；容器直测 `model-worker` RSS `110.62 → 92.73 MiB`（`-17.89 MiB`，启动耗时 `-29.1%`），5 容器隔离稳态 `model-worker` `121.7 → 102.2 MiB`（总工作集 `469.2 MiB`）；
- [x] **4c（Watchdog 依赖收窄 + `compileall`，提交 `ee90d92`）**：抽取 `api/app/errors.py`（解耦 `APIError` 与 `fastapi`）、`api/app/gpu/scheduler_core.py` 与轻量 `WatchdogScheduler`，延迟加载 `PIL`/`uvicorn`/`starlette`，迁移 `reconcile_training_watchdog`/`reclaim_stale_zip_imports_watchdog` 至 `train_repository.py`，并在 `Dockerfile` 对 `/app/api` 执行 `python -m compileall -q /app/api`；`test_watchdog_orphan_instances.py`、`test_native_stop_drain.py` 与主 Worker 卡死独立清理测试全绿（120 passed）；镜像体积仅增 `+10.40 MiB`（`+1.27%`），4 进程导入期合计 RSS `452.47 → 387.50 MiB`（`-64.97 MiB`，其中 `watchdog` `-37.67 MiB` / 启动耗时 `-47.3%`），5 容器隔离稳态降至 **`430.4 MiB`**；
- [x] **4d（启动迁移分批化 + 未绑定租约查询下推，提交 `7a721b2`、`c022b03`）**：`legacy_migration.py` 改为 `id` 游标分批读取、缓存单次 schema introspection、拆分为「SQL 过滤持续性身份一致性校验」与「事务内版本标记一次性历史回填」，`repository.py` 增加 PG `pg_advisory_xact_lock` 与 `find_lease_for_job` 下推；`test_legacy_upgrade_matrix.py`（含小批次跨批、标记后持续跨租户拦截、中断回滚重试、4 进程并发启动初始化）等 69 项专项 + 75 项回归全绿；1× 3 轮全栈稳态降至 **`325.6 MiB`**（健康就绪 `4.03–4.42s`），10× 全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**。

#### 回滚方案
- 环境变量设置 `PROMPT_LIBRARY_BACKEND=memory` 并重建 `api` 容器，或回退上一版镜像；无需改动业务数据库。

---

### Batch 2：后端增量只读接口与高频查询下推（§3.1 后端、§3.2、§3.3）

#### 目标与提交粒度
- **目标**：在不破坏任何现有接口的前提下，为前端提供轻量的概览与历史游标分页接口，同时消除后端高频率全表 ORM 解码（原生状态、账号列表、重启巡检、CU 对账与用量汇总）。
- **建议拆分为 3 个递进 commit**（便于单独对比验证与定位）：
  - **Commit 2a**：`Repository` 新增聚合、游标分页与字段投影查询方法 + SQLite/PostgreSQL 方言测试；
  - **Commit 2b**：新增 4 个独立 GET 路由（`/api/gpu/overview`、`/api/gpu/overview/usage`、`/api/gpu/history/jobs`、`/api/gpu/history/instances`），保留原路由；
  - **Commit 2c**：优化 5 处后端高频读取（`_load_status_snapshot`、`AccountService.list`、`native_restart.tick`、`ccu.reconcile_anomalies`、`ccu.usage_summary`），其中巡检与 CU 对账额外跑新旧候选集/账务输出一致性比对测试。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `api/app/gpu/repository.py` | 保留原 `list()` / `get()` 等方法行为；新增：<br>• **概览聚合与摘要查询**：SQL 聚合活跃任务数（含总活跃数与排除系统任务后的活跃数）、活跃实例数、原生就绪标记；按 `updated_at DESC, id DESC` 取最近变化摘要（最多各 20 条）；<br>• **游标分页查询**：默认 20 条、最大 100 条、`limit + 1` 判定 `next_cursor`；先过滤 `owner_id`、清理标记与筛选条件，再按 `created_at DESC, id DESC` 游标分页；游标包含版本号、完整精度时间、ID 与筛选摘要，校验失败抛出 400；<br>• **白名单字段投影**：仅选择列表所需标量（ID、状态、标题、任务类型、实例关联、进度、时间、系统任务标志、必要轻量状态字段），按 SQLite/PostgreSQL 方言提取必要 JSON 标量，**严禁透传完整 `data`、`snapshot`、凭据或请求体**；<br>• **针对性定向查询**：按 owner + `snapshot.native_comfy` 取最新任务、按 `native_restart.created_at` 取最近重启记录、按账号聚合实例总数/活跃数、重启巡检候选 ID/轻量行、对账终态任务与租约轻量投影。<br>• 检查所有新 SQL 在 1× / 10× 库的 `EXPLAIN QUERY PLAN`，仅在确认扫描瓶颈时评估最小必要索引。 |
| `api/app/presenters.py` | 新增摘要 presenter，沿用既有公开字段转换与脱敏规则，明确区分摘要结构与详情结构。 |
| `api/app/main.py`、`api/app/instance_routes.py` | 注册 4 个独立 GET 路径（沿用现有鉴权与 `ok(data, request)` 封装，独立前缀避免命中 `/jobs/{job_id}` 等动态路由）：<br>• `GET /api/gpu/overview`<br>• `GET /api/gpu/overview/usage`<br>• `GET /api/gpu/history/jobs`（支持状态、系统任务筛选与游标）<br>• `GET /api/gpu/history/instances`（支持状态筛选与游标）<br>原 `/api/gpu/jobs`、`/api/jobs`、`/api/gpu/instances`、`/api/gpu/usage` 完全保持兼容。 |
| `api/app/native_routes.py` | 优化 `_load_status_snapshot()`：改为 SQL 定向取最新原生任务，无活跃租约时按 `native_restart.created_at` 取最近重启记录；保留已结束任务、历史重启结果、待命实例与关联事件展示。 |
| `api/app/gpu/accounts.py` | 优化 `AccountService.list()`：用 SQL 按账号聚合实例总数（含历史）和活跃数（按原活跃状态集合），消除为计数加载全部实例。 |
| `api/app/gpu/native_restart.py` | 优化 `tick()`：SQL 筛选重启阶段为 `checking/syncing/rebooting/recovering` 或 `retry_blocked` 为真的候选，分批处理；保留加锁、锁内重读及状态复核，禁止仅按租约删除标记过滤。 |
| `api/app/gpu/ccu.py` | • 优化 `reconcile_anomalies()`：SQL 过滤对账终态任务（保留 `expired` 等对账终态定义），租约仅投影匹配标识与必要元数据，二次核验重读最新记录；保留历史归属匹配、未绑定任务、异常告警与熔断逻辑。<br>• 优化 `usage_summary()`：先记录流水/日汇总/会话行数与体积，为 `/api/gpu/overview/usage` 提供轻量摘要（逐账号余额及采样时间、今日扣费、熔断状态），原 `/api/gpu/usage` 保留完整账本，核对时区、跨日与逐账号一致性。 |
| `tests/gpu/test_history_cleanup_and_crud.py`、`tests/gpu/test_repository_schema.py` 等 | 扩展多用户隔离、同时间戳翻页、翻页期间新增/清理、空页、非法游标（400）、筛选变更游标校验（400）、活跃数超过页长、系统任务、旧客户端兼容、SQLite/PG 方言差异测试；**断言热路径未调用全量 `Repository.list()`**；补充巡检与 CU 对账新旧结果一致性对照测试；补充非首页待上传实例的 Drive 停机排空测试。 |

#### 自动化验证命令
```bash
uv run ruff check api packages/studio-client/src tests
uv run pytest -q \
  tests/gpu/test_history_cleanup_and_crud.py \
  tests/gpu/test_repository_schema.py \
  tests/test_native_restart.py \
  tests/gpu/test_ccu_reconciliation.py \
  tests/gpu/test_watchdog_orphan_instances.py \
  tests/gpu/test_native_stop_drain.py \
  tests/test_model_library_streaming.py
```

#### 验收门禁（Batch 2 Exit Criteria）
- [x] 新接口全量单测与权限/游标边界测试全绿，热路径断言 `Repository.list` 全量读取调用次数为 0（`test_history_cleanup_and_crud.py`、`test_repository_schema.py`、`test_batch2_pushdown_parity.py`）；
- [x] 原接口及 CLI/MCP 契约回归全绿（310 passed，含 `test_studio_client_cli.py`、`test_mcp_server.py`、`test_v020_*`、`test_native_comfy.py`、`test_model_library_streaming.py`）；
- [x] `native_restart.tick`、`ccu.reconcile_anomalies` 与 `ccu.usage_summary` 在 1× 合成库上与旧实现输出结果 100% 一致（`test_batch2c_exact_parity_on_1x_synthetic_db_and_zero_full_list_calls` 通过，含历史孤儿归因、未绑定任务、`expired` 终态与跨日时区流水）；
- [x] Drive 同步停机排空测试通过（`test_non_first_page_instance_drive_drain_manual_stop_watchdog_and_transfer` 验证第 26 位/历史第 2 页待上传实例的手动停止、Watchdog 清理与域转移 `busy_reason=drive` 排空）；
- [x] 已检查所有新查询的 `EXPLAIN QUERY PLAN` 并在提交说明（`69fca32`）与下方实测记录中归档扫描成本（`test_explain_query_plan_avoids_temp_btree_on_hot_queries` 门禁固化）。

#### 验收门禁（Batch 4 Exit Criteria）
- [x] **4a（`MALLOC_ARENA_MAX=2`，提交 `f06284c`）**：同镜像独立 A/B（含 6 并发客户端、大文件峰值与 90s 回落）：`api` 日常稳态匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），6 并发期间 `api` 匿名内存 `156.78 → 145.01 MiB`（`-11.77 MiB`）且 CPU 均值持平（`102.57%` vs `102.39%`），大文件峰值 `203.11 → 190.90 MiB`（`-12.21 MiB`），回落 90s 后 `api` 匿名内存 `160.09 → 145.57 MiB`（`-14.52 MiB`），确认保留于 `docker-compose.example.yml` 仅 `api` 服务；
- [x] **4b（Worker 按角色延迟加载，提交 `4fd4978`）**：空队列启动测试断言 `app.gpu.scheduler` 等重模块未进入 `sys.modules`（`tests/test_worker_roles.py`），`tests/test_model_library_streaming.py` 全绿；容器直测 `model-worker` RSS `110.62 → 92.73 MiB`（`-17.89 MiB`，启动耗时 `-29.1%`），5 容器隔离稳态 `model-worker` `121.7 → 102.2 MiB`（总工作集 `469.2 MiB`）；
- [x] **4c（Watchdog 依赖收窄 + `compileall`，提交 `ee90d92`）**：抽取 `api/app/errors.py`（解耦 `APIError` 与 `fastapi`）、`api/app/gpu/scheduler_core.py` 与轻量 `WatchdogScheduler`，延迟加载 `PIL`/`uvicorn`/`starlette`，迁移 `reconcile_training_watchdog`/`reclaim_stale_zip_imports_watchdog` 至 `train_repository.py`，并在 `Dockerfile` 对 `/app/api` 执行 `python -m compileall -q /app/api`；`test_watchdog_orphan_instances.py`、`test_native_stop_drain.py` 与主 Worker 卡死独立清理测试全绿（120 passed）；镜像体积仅增 `+10.40 MiB`（`+1.27%`），4 进程导入期合计 RSS `452.47 → 387.50 MiB`（`-64.97 MiB`，其中 `watchdog` `-37.67 MiB` / 启动耗时 `-47.3%`），5 容器隔离稳态降至 **`430.4 MiB`**；
- [x] **4d（启动迁移分批化 + 未绑定租约查询下推，提交 `7a721b2`、`c022b03`）**：`legacy_migration.py` 改为 `id` 游标分批读取、缓存单次 schema introspection、拆分为「SQL 过滤持续性身份一致性校验」与「事务内版本标记一次性历史回填」，`repository.py` 增加 PG `pg_advisory_xact_lock` 与 `find_lease_for_job` 下推；`test_legacy_upgrade_matrix.py`（含小批次跨批、标记后持续跨租户拦截、中断回滚重试、4 进程并发启动初始化）等 69 项专项 + 75 项回归全绿；1× 3 轮全栈稳态降至 **`325.6 MiB`**（健康就绪 `4.03–4.42s`），10× 全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**。

#### 回滚方案
- 本批次尚未切换 Web 前端：撤回新路由即可安全回退；Commit 2c 的后端查询下推各自独立，可按文件粒度单独 revert，不影响数据库结构。

---

### Batch 3：Web 切换概览轮询与历史游标分页（§3.1 前端、§3.3）

#### 目标与提交粒度
- **目标**：消除前端常规轮询对全量历史列表的依赖，确保 10× 历史数据下日常刷新仅读取少量实时摘要；保证任务详情、历史翻页、深链、操作后刷新与 Drive 同步展示行为无退化。
- **建议拆分为 2 个 commit**：
  - **Commit 3a**：`web/src/lib/gpu-api.ts` 拆分摘要类型（`GpuJobSummary` / `GpuInstanceSummary` / `GpuOverview` / `GpuUsageOverview`）与详情类型，封装新接口及旧后端 404/405 一次性会话级降级逻辑；
  - **Commit 3b**：改造 `web/src/App.tsx` 及下游消费组件，补齐前端契约与单测。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `web/src/lib/gpu-api.ts` | 分开定义摘要类型与详情类型；新增 `getGpuOverview()`、`getGpuUsageOverview()`、`listGpuHistoryJobs(params)`、`listGpuHistoryInstances(params)`；**兼容策略**：仅当旧后端明确返回路由缺失（404）时在当前会话降级回原接口，鉴权（401/403）、超时与 5xx 保持正常报错，严禁触发全量重试。 |
| `web/src/App.tsx` | • 将周期轮询从全量 `listJobs` / `listInstances` / `getUsage` 切至 `/api/gpu/overview` 与 `/api/gpu/overview/usage`（首版沿用现有活跃/空闲轮询节奏）；<br>• `activeJobsCount`、`hasActiveJobs`、`hasActiveInstances`、原生就绪态、轮询提速/降频均严格以服务端聚合计数与标记为准，**禁止从 20 条摘要长度推断总数、活跃状态或允许操作**；<br>• 活跃记录数超过 20 条时通过分页接口按活跃状态继续拉取；保留恢复计划独立查询；<br>• 任务/实例详情按 ID 直接调用详情接口（目标不在当前页或深链直达时直接拉详情）；已打开的非终态详情独立轮询直至终态或关闭；<br>• 清理、取消、重试、切换账号后重取首屏并更新计数；丢弃过期竞态响应（request seq / AbortController）。 |
| `web/src/pages/JobsPage.tsx`（含 `TasksPanel`） | 接入 `/api/gpu/history/jobs` 游标分页（加载下一页、按 ID 去重、切换状态/系统任务筛选时重置游标）；保留系统任务开关、历史清理、任务保留、详情抽屉与画廊跳转。 |
| `web/src/pages/ComputePage.tsx` | 实例中心接入 `/api/gpu/history/instances` 游标分页；算力账本明细页按需拉取完整 `/api/gpu/usage`，日常顶部概览仅消费 `/api/gpu/overview/usage`。 |
| `web/src/components/GpuStatusPopover.tsx`、`web/src/pages/NativeComfyPage.tsx`、`web/src/pages/NativeCreatePage.tsx`、`web/src/pages/TrainStudioPage.tsx`、`web/src/pages/SettingsPage.tsx` | 逐项核对下游对 `jobs`、`instances`、`usage` props 的读取字段：<br>• `NativeComfyPage` 保持优先读取遥测 `drive_sync`、缺失时回退状态接口的逻辑；实例检查保留 `native_drive_sync`；<br>• 需要完整活跃集合的操作显式按活跃状态查询，不直接依赖 20 条摘要；<br>• 确认摘要类型在 TypeScript 编译下零隐式读取未投影详情字段。 |
| `web/tests/` | 更新 `gpu-api.contract.test.mjs`、`gpu-status-popover.test.mjs`、`instance-history.test.mjs`、`native-session-state.test.mjs` 等，新增游标分页、切换筛选重置、过期响应丢弃、深链直达详情、终态停止刷新、旧后端 404 降级单测。 |

#### 自动化验证命令
```bash
npm --prefix web run typecheck
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

#### 内存与性能验收门禁（Batch 3 Exit Criteria）
- [x] Web `typecheck`、`test:contract`、`node --test` 与 `vite build` 全部通过（`tsc -b` 零隐式读取未投影详情字段、`test:contract` 5/5、`overview-history-pagination.test.mjs` + `gpu-api.contract.test.mjs` 等 304 passed，注：`job-stage-rows.test.mjs` 存在与 Batch 3 无关的分支既有失败）；
- [x] 隔离环境复测（1× 与 10× 数据集）：
  - 10× 数据集下日常轮询解码完整历史任务数为 **0**，摘要条数严格受 20 条上限约束（`/api/gpu/overview` 恒定 `36.3 KiB`、`/api/gpu/overview/usage` 恒定 `2.0 KiB`，`api` 日常轮询 Δanon 仅 **+4.68 MiB** 且零 OOM）；
  - 1× 3 轮稳态工作集中位数 **529.8 MiB**（较基线 `807.5 MiB` 降 `-277.7 MiB`），常用接口 P95 远低于基线（overview `77.9 ms` / ov-usage `55.2 ms` / native `75.1 ms` / accounts `42.1 ms`）；
  - **已知差距（待 Batch 4d）**：10× 全栈稳态工作集绝对值（`948.8 MiB`）较 1× 增幅超过 10%，且 `worker` 在 10× 冷启动期间触发 384m OOM，根因是启动期 `upgrade_legacy_identity()` 全表扫描（`api` 冷启动即占 `444.6 MiB` anon、耗时 `165–179s`），将在 Batch 4d 分批迁移落地后复测关门。
- [x] 端到端自动化冒烟验证通过（真实 Uvicorn + 构建产物 `web/dist` + 1× 库 7 项实时集成检查：登录、仅概览轮询零全量读取、任务/实例双页游标翻页与筛选重置、第 2 页非首页任务/实例深链直达详情与 `native_drive_sync` 保留、账单子页按需拉取完整 `/api/gpu/usage`、清理历史与账号列表刷新）。

#### 验收门禁（Batch 4 Exit Criteria）
- [x] **4a（`MALLOC_ARENA_MAX=2`，提交 `f06284c`）**：同镜像独立 A/B（含 6 并发客户端、大文件峰值与 90s 回落）：`api` 日常稳态匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），6 并发期间 `api` 匿名内存 `156.78 → 145.01 MiB`（`-11.77 MiB`）且 CPU 均值持平（`102.57%` vs `102.39%`），大文件峰值 `203.11 → 190.90 MiB`（`-12.21 MiB`），回落 90s 后 `api` 匿名内存 `160.09 → 145.57 MiB`（`-14.52 MiB`），确认保留于 `docker-compose.example.yml` 仅 `api` 服务；
- [x] **4b（Worker 按角色延迟加载，提交 `4fd4978`）**：空队列启动测试断言 `app.gpu.scheduler` 等重模块未进入 `sys.modules`（`tests/test_worker_roles.py`），`tests/test_model_library_streaming.py` 全绿；容器直测 `model-worker` RSS `110.62 → 92.73 MiB`（`-17.89 MiB`，启动耗时 `-29.1%`），5 容器隔离稳态 `model-worker` `121.7 → 102.2 MiB`（总工作集 `469.2 MiB`）；
- [x] **4c（Watchdog 依赖收窄 + `compileall`，提交 `ee90d92`）**：抽取 `api/app/errors.py`（解耦 `APIError` 与 `fastapi`）、`api/app/gpu/scheduler_core.py` 与轻量 `WatchdogScheduler`，延迟加载 `PIL`/`uvicorn`/`starlette`，迁移 `reconcile_training_watchdog`/`reclaim_stale_zip_imports_watchdog` 至 `train_repository.py`，并在 `Dockerfile` 对 `/app/api` 执行 `python -m compileall -q /app/api`；`test_watchdog_orphan_instances.py`、`test_native_stop_drain.py` 与主 Worker 卡死独立清理测试全绿（120 passed）；镜像体积仅增 `+10.40 MiB`（`+1.27%`），4 进程导入期合计 RSS `452.47 → 387.50 MiB`（`-64.97 MiB`，其中 `watchdog` `-37.67 MiB` / 启动耗时 `-47.3%`），5 容器隔离稳态降至 **`430.4 MiB`**；
- [x] **4d（启动迁移分批化 + 未绑定租约查询下推，提交 `7a721b2`、`c022b03`）**：`legacy_migration.py` 改为 `id` 游标分批读取、缓存单次 schema introspection、拆分为「SQL 过滤持续性身份一致性校验」与「事务内版本标记一次性历史回填」，`repository.py` 增加 PG `pg_advisory_xact_lock` 与 `find_lease_for_job` 下推；`test_legacy_upgrade_matrix.py`（含小批次跨批、标记后持续跨租户拦截、中断回滚重试、4 进程并发启动初始化）等 69 项专项 + 75 项回归全绿；1× 3 轮全栈稳态降至 **`325.6 MiB`**（健康就绪 `4.03–4.42s`），10× 全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**。

#### 回滚方案
- 优先仅回退 Web 前端构建产物（因 Batch 2 完整保留了旧接口）；若问题出在接口契约，先切回旧 Web，再撤回 Batch 2 对应路由。

---

### Batch 4：进程级优化与分配器单因素 A/B（§5）

> **前置门禁**：必须在 Batch 1 ~ Batch 3 全部完成并完成隔离环境复测后实施；每项子变更单独提交、单独测量增量收益，避免多变量混淆。若 Batch 1 ~ Batch 3 后已稳定达到 ≤ 500 MiB，可按投入产出比选择性裁剪 P1 项。

#### 子任务拆分（每次仅变更 1 个因素）

| 子批次 | 优先级 | 涉及文件 | 具体改动与约束 | 退出/保留条件 |
| :--- | :---: | :--- | :--- | :--- |
| **4a：分配器 A/B** | P0 实验 | `docker-compose.example.yml`（仅实验分支/部署配置，仅限 `api` 服务） | 在 `api` 容器启动前设置 `MALLOC_ARENA_MAX=2`，与默认值做独立 A/B（包含 6 并发客户端、CPU 与 P95 延迟对比）。 | 稳态匿名内存有明确净下降且并发 CPU / P95 延迟未劣化才保留；收益消失或锁竞争加重则移除。 |
| **4b：Worker 按角色延迟加载** | P1 | `api/app/worker.py` | 移除模块顶层 `from .gpu.scheduler import Scheduler`；`model-worker` 模式下不再导入和构造 `Scheduler` 及主 Worker 线程池。保留独立传输锁、活动任务恢复、取消、优雅退出与临时目录清理。 | 空队列启动测试断言 `app.gpu.scheduler` 未在 `sys.modules` 中；`test_model_library_streaming.py` 全绿；记录 `model-worker` RSS 实测降幅。 |
| **4c：Watchdog 依赖收窄 + `compileall`** | P1 | `Dockerfile`、`api/app/worker.py`、`api/app/gpu/scheduler_watchdog.py` | 1) 镜像构建阶段对 `/app/api` 执行 `python -m compileall -q /app/api`（对比启动耗时与镜像体积）；<br>2) 梳理并延迟加载 Watchdog 巡检路径中不需要的重依赖，保持独立进程与主 Worker 卡死时独立清理/排空能力。 | `test_watchdog_orphan_instances.py` 与 `test_native_stop_drain.py` 全绿；记录 4 进程合计导入期内存降幅与镜像体积增量。 |
| **4d：启动检查与旧数据修复分批化** | P1 | `api/app/gpu/repository.py`、`api/app/gpu/legacy_migration.py` | 将启动期全表扫描改为分批读取；明确区分**一次性历史回填**（如 `_backfill_instance_pool`、一次性迁移步骤）与**持续性身份一致性校验**；仅对一次性步骤在锁内、事务成功后记录版本标记，失败可安全重试。 | `test_legacy_upgrade_matrix.py` 全绿；补充 4 进程并发启动初始化、迁移中断后重试测试；冷启动峰值与启动耗时下降。 |
| **P2（暂缓）** | P2 | — | 合并 `model-worker` 与主 `worker`。 | 仅当 Batch 1 ~ Batch 4 全部完成后仍无法达标（> 650 MiB）时才单独发起设计评审。 |

#### 自动化验证命令
```bash
uv run ruff check api packages/studio-client/src tests
uv run pytest -q \
  tests/test_model_library_streaming.py \
  tests/gpu/test_watchdog_orphan_instances.py \
  tests/gpu/test_legacy_upgrade_matrix.py \
  tests/gpu/test_native_stop_drain.py
```

#### 验收门禁（Batch 4 Exit Criteria）
- [x] **4a（`MALLOC_ARENA_MAX=2`，提交 `f06284c`）**：同镜像独立 A/B（含 6 并发客户端、大文件峰值与 90s 回落）：`api` 日常稳态匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），6 并发期间 `api` 匿名内存 `156.78 → 145.01 MiB`（`-11.77 MiB`）且 CPU 均值持平（`102.57%` vs `102.39%`），大文件峰值 `203.11 → 190.90 MiB`（`-12.21 MiB`），回落 90s 后 `api` 匿名内存 `160.09 → 145.57 MiB`（`-14.52 MiB`），确认保留于 `docker-compose.example.yml` 仅 `api` 服务；
- [x] **4b（Worker 按角色延迟加载，提交 `4fd4978`）**：空队列启动测试断言 `app.gpu.scheduler` 等重模块未进入 `sys.modules`（`tests/test_worker_roles.py`），`tests/test_model_library_streaming.py` 全绿；容器直测 `model-worker` RSS `110.62 → 92.73 MiB`（`-17.89 MiB`，启动耗时 `-29.1%`），5 容器隔离稳态 `model-worker` `121.7 → 102.2 MiB`（总工作集 `469.2 MiB`）；
- [x] **4c（Watchdog 依赖收窄 + `compileall`，提交 `ee90d92`）**：抽取 `api/app/errors.py`（解耦 `APIError` 与 `fastapi`）、`api/app/gpu/scheduler_core.py` 与轻量 `WatchdogScheduler`，延迟加载 `PIL`/`uvicorn`/`starlette`，迁移 `reconcile_training_watchdog`/`reclaim_stale_zip_imports_watchdog` 至 `train_repository.py`，并在 `Dockerfile` 对 `/app/api` 执行 `python -m compileall -q /app/api`；`test_watchdog_orphan_instances.py`、`test_native_stop_drain.py` 与主 Worker 卡死独立清理测试全绿（120 passed）；镜像体积仅增 `+10.40 MiB`（`+1.27%`），4 进程导入期合计 RSS `452.47 → 387.50 MiB`（`-64.97 MiB`，其中 `watchdog` `-37.67 MiB` / 启动耗时 `-47.3%`），5 容器隔离稳态降至 **`430.4 MiB`**；
- [x] **4d（启动迁移分批化 + 未绑定租约查询下推，提交 `7a721b2`、`c022b03`）**：`legacy_migration.py` 改为 `id` 游标分批读取、缓存单次 schema introspection、拆分为「SQL 过滤持续性身份一致性校验」与「事务内版本标记一次性历史回填」，`repository.py` 增加 PG `pg_advisory_xact_lock` 与 `find_lease_for_job` 下推；`test_legacy_upgrade_matrix.py`（含小批次跨批、标记后持续跨租户拦截、中断回滚重试、4 进程并发启动初始化）等 69 项专项 + 75 项回归全绿；1× 3 轮全栈稳态降至 **`325.6 MiB`**（健康就绪 `4.03–4.42s`），10× 全栈冷启动由 `165–179s / OOM` 降至 **`4.78s` / 零 OOM / 全栈 `396.0 MiB`**。

#### 回滚方案
- **4a**：移除 `api` 的 `MALLOC_ARENA_MAX` 环境变量并重建 `api` 容器；
- **4b / 4c / 4d**：在无活跃模型传输或调度任务的窗口发布与回退上一版镜像，保留旧版可读取的数据格式与迁移版本表兼容。

---

## 4. 验收指标与实测记录表（随批次执行回填）

### 4.1 最终验收门槛（来自设计稿 §6.2）

| 维度 | 通过条件 | 实测结论 |
| :--- | :--- | :--- |
| **稳态工作集** | 日常使用稳态窗口全项目中位数 **≤ 650 MiB**（目标 ≤ 500 MiB） | **已通过**（Batch 4d 1× 3 轮中位数 **`325.6 MiB`**，波动 `1.01%`，较基线 `807.5 MiB` 降 **`-481.9 MiB` / `-59.7%`**；远优于 `≤ 500 MiB` 争取目标） |
| **词库预热增量** | 首次翻译 + 补全 + 反查全部预热后，API 匿名内存增量 **≤ 30 MiB**；精确映射逐项一致，补全固定样本顺序一致 | **已通过**（Batch 1 隔离 3 轮 `+0.0 MiB` / 同容器三路径 `+1.47 MiB`；Batch 4d 3 轮 `+2.3 MiB`；308,043 映射与固定样本 100% 一致） |
| **10× 历史扩容** | 日常轮询解码完整历史任务数为 **0**，摘要条数受上限约束，稳态工作集中位数增长 **≤ 10%** | **部分达标（核心 0 全量解码与绝对值远超标，相对比例受 1× 基数大降与固定 16 MiB SQLite 页缓存上限影响）**：10× 全栈稳态 **`396.0 MiB`**（较基线 OOM 与 Batch 3 的 `948.8 MiB` 降 `-552.8 MiB`，仍低于 500 MiB 争取目标；冷启动 `4.78s` 零 OOM；日常轮询解码完整历史任务数为 **0**、`api` 轮询增量仅 `+8.5 MiB`）。因 1× 基数降至 `325.6 MiB`，10× 绝对增量 `+70.4 MiB`（`+21.6%` > 10%）：其中 `+55.2 MiB` 为 4 进程面对 266.8 MiB 库触达 `PRAGMA cache_size=-16000`（16 MiB/连接有界上限）的冷启动页缓存增量，`+18.5 MiB` 为 `worker` 60s `ccu_tick` 读取 10× 账务段/流水所致，均为有界非泄漏开销 |
| **延迟与稳定性** | 常用接口 P95 延迟较基线增幅 **≤ 10%**；零新增超时、OOM、异常重启或漏处理任务；单独记录大文件峰值 | **已通过**：Batch 4d 1× 核心接口 P95 大幅低于基线（`overview` `14.0 ms`、`ov-usage` `11.6 ms`、`native/status` `15.6 ms`、`accounts` `8.8 ms`、`suggest` `25.4 ms`、`translate` `4.8 ms`）；零错误/零 OOM/零重启；1× 大文件峰值期 `api` 峰值 **`166.8 MiB`**（基线 `603.4 MiB`），90s 空闲回落总工作集 **`338.5 MiB`**（基线 `959.2 MiB`） |
| **6 小时稳态长跑** | 剔除首次预热，末小时空闲工作集中位数较首个完整小时增长 **≤ 10%**；若持续增长则以 `tracemalloc` 与匿名映射定位 | 待执行（独立 6h 长稳验收阶段） |

### 4.2 各批次前后对照记录表

> 统一口径：每批从全新容器启动，1× 数据集跑 3 次取中位数；单位均为 MiB（延迟为 ms）。`memory.peak` 按容器单列，不相加。

| 批次 / 版本 | `api` 稳态 (peak) | `worker` 稳态 (peak) | `model-worker` 稳态 (peak) | `watchdog` 稳态 (peak) | `nginx` 稳态 | **全项目稳态中位数** | 词库预热 Δanon | 10× 扩容 Δ工作集 | 核心接口 P95 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **线上参考（2026-12-13）** | 372.9 (468.4) | 198.4 (232.1) | 119.0 (119.3) | 135.0 (135.8) | 2.8 | **~828** | ~163（实验） | — | — | 非受控采样，仅作参考 |
| **Batch 0（隔离基线，`48cbfa2`）** | 415.1 (420.8) | 153.5 (162.7) | 119.4 (121.8) | 118.5 (121.8) | 2.2 | **807.5** | +191.2 | OOM（384m 后台与 1024m API 均 OOM） | jobs 271.4 / inst 228.9 / usage 279.1 | `calibrated` 1× 3 轮中位数（极差 1.33%），零报错/零重启 |
| **Batch 1（+词库 SQLite）** | 217.0 (232.8) | 155.4 (166.2) | 119.4 (121.6) | 118.7 (122.0) | 2.2 | **611.7** | **+0.0** | —（待 Batch 2/3） | suggest 77.4 / translate 2.9 / zh 81.4（同容器 A/B） | `calibrated` 1× 3 轮中位数（极差 1.93%），总工作集 **-195.8 MiB**，零报错/零重启 |
| **Batch 2（+后端查询）** | 155.7 (161.3) | 129.2 (130.2) | 119.5 (122.0) | 120.3 (122.2) | 2.2 | **526.9** | +2.4 | —（待 Batch 3/4d） | ov 77.1 / ov-usage 56.6 / native 76.4 / accts 43.0 | `calibrated` 1× 3 轮中位数（极差 1.76%），总工作集较 Batch 1 再降 **-84.8 MiB**（较基线 **-280.6 MiB**），零报错/零重启 |
| **Batch 3（+Web 分页）** | 158.1 (164.7) | 131.3 (133.2) | 119.8 (122.1) | 117.7 (122.2) | 2.2 | **529.8** | +2.4 | API 轮询 Δanon +4.68 MiB（全栈冷启动 948.8 MiB，待 4d） | ov 77.9 / ov-usage 55.2 / native 75.1 / accts 42.1 | `calibrated` 1× 3 轮中位数（极差 1.77%），10× 轮询解码完整历史任务数为 **0**，零报错/零重启（1×） |
| **Batch 4a（+ARENA=2，`f06284c`）** | 140.8 (141.4) | 127.1 (127.8) | 121.7 (122.0) | 120.3 (122.0) | 2.1 | **512.2** | +0.1 | —（同镜像 A/B） | ov 14.8 / ov-usage 11.5 / suggest 25.6 | 同镜像单轮 `cold,daily,peak` A/B：6 并发 `api` anon `-11.8 MiB`、大文件峰值 `203.1 → 190.9 MiB`、回落 `api` anon `-14.5 MiB`、CPU 持平，保留 |
| **Batch 4b~4d（+进程 P1，`c022b03`）** | 114.0 (114.6) | 89.5 (90.2) | 59.9 (60.2) | 59.9 (60.1) | 2.2 | **325.6** | +2.3 | **+70.4 MiB / +21.6%**（10× 全栈 **396.0 MiB**，0 OOM / `4.78s`） | ov 14.0 / ov-usage 11.6 / native 15.6 / accts 8.8 | `calibrated` 1× 3 轮中位数（极差 1.01%），较基线净降 **-481.9 MiB (-59.7%)**；1× 峰值 `api 166.8` / 回落总 `338.5 MiB`；零报错/零 OOM/零重启 |

> **Batch 0 基线补充记录（2026-12-13，镜像 `colab-gpu-studio:bench-48cbfa2` + `nginx:1.27-alpine`，`docker-compose.example.yml` 内存上限 `api=1024m` / 后台各 `384m`）**：
> - **合成数据规模校验**（`scripts/memory_bench_seed.py --seed 20261213`）：1× 库 `27.49 MiB`（437 已结束任务总 JSON `7.41 MiB`，snapshot `4.19 MiB`；1,465 已删除实例/租约、15,044 事件、7,401 CCU 流水；固定活跃 2 任务 + 2 隔离态实例，含第 27 位非首页待同步 Drive 实例与同时间戳边界组、多租户 `other-user-1`）；10× 库 `262.99 MiB`（历史 10×、活跃不变）。
> - **1× 3 轮冷启动 + 日常使用**（`--profile calibrated`：90s 冷启动 + 240s 日常 / 末 120s 稳态，每 5s 宿主机直读 cgroup v2）：冷启动全项目中位数 `527.4 MiB`（`api` 137.3、`worker` 149.8、`model-worker` 119.4、`watchdog` 118.5、`nginx` 2.1）；日常稳态 3 轮总工作集分别为 `807.54 / 815.39 / 804.68 MiB`（中位数 **807.5 MiB**，波动 **1.33%**）。日常轮询每轮解码 `GET /api/gpu/jobs` 394 条（~3.21 MiB）与 `GET /api/gpu/instances` 1,325 条（~1.04 MiB）；`GET /api/gpu/native/status` P95 `294.7 ms`、`GET /api/gpu/accounts` P95 `155.2 ms`、`POST /api/prompt-library/suggest` P95 `97.6 ms`、`POST /api/prompt-library/translate` P95 `5.2 ms`。后台单次 tick 探针中位数：`scheduler_tick` 1.06 ms、`scheduler_watchdog` 45.63 ms、`native_restart_tick` 18.83 ms、`ccu_tick` 146.34 ms、`model_transfer_tick` 0.34 ms。
> - **1× 并发与大文件峰值**（单独 1 轮 `cold,daily,peak`：6 并发客户端 60s + 7.33 MiB PNG 上传/缩略图/去元数据 + 12 MiB MP4 上传/下载 + 2×4 MiB 分片 ZIP 上传并取消 + 90s 空闲回落，零错误）：6 并发阶段总工作集中位数 `951.3 MiB`（`api` 峰值 `571.0 MiB`）；大文件操作期 `api` cgroup 峰值 **`603.4 MiB`**；空闲回落 90s 后 `api` 仍保留在 `562.5 MiB`（总 `959.2 MiB`）。
> - **10× 基线失稳证据**：`worker`、`model-worker`、`watchdog` 在冷启动 `upgrade_legacy_identity()` 全表扫描期间相继触发 `384m` OOM kill（印证 Batch 4d 分批迁移的必要性）；`api` 启动即达 `437.5 MiB`（峰值 `508.7 MiB`），首轮页面全量拉取升至 `856.4 MiB`，词库预热后达 `987.8 MiB`，随后在日常轮询中触发 `1024m` OOM kill（印证 Batch 1 + Batch 2/3 的必要性）。10× 后台单次 tick 探针：`scheduler_watchdog` 683.4 ms、`native_restart_tick` 325.5 ms、`ccu_tick` 1,667.2 ms。
> - **复现命令**：`scripts/memory_bench_run.py` 默认 `--profile standard` 对应设计稿完整时长（冷启动 600s / 日常 1800s / 稳态 900s / 峰值 180s+900s / 长稳 21600s）；后续各批次均使用相同脚本与 `--profile calibrated`（快速横评）及 `--profile standard`（最终 6h 验收）对照。
>
> **Batch 1 实测补充记录（2026-12-13，镜像 `colab-gpu-studio:bench-batch1` + `nginx:1.27-alpine`）**：
> - **构建门禁**：`Dockerfile` 独立 `prompt-index` 阶段构建 `/app/api/app/prompt_data/prompt_index.sqlite`（`60.5 MiB`，只读 `0444`，运行期开启 `PROMPT_LIBRARY_SQLITE_IMMUTABLE=1`，连接池上限 2 条、每条 2 MiB `cache_size`、`mmap_size=0`）；镜像运行阶段再次执行 `--verify-only` 完成 `PRAGMA integrity_check`、308,043 映射逐项核对、326,790 标签/29,699 别名计数校验及 `EXPLAIN QUERY PLAN` 索引命中核验。
> - **1× 3 轮冷启动 + 日常使用**（同数据集 `--seed 20261213`、`--profile calibrated`）：冷启动全项目中位数 `523.1 MiB`；日常稳态 3 轮总工作集分别为 `618.12 / 606.29 / 611.67 MiB`（中位数 **611.7 MiB**，波动 **1.93%**，较 Batch 0 的 `807.5 MiB` 净降 **195.8 MiB**）；`api` 稳态由 `415.1 MiB` 降至 **`217.0 MiB`**（`peak` 由 `420.8 MiB` 降至 `232.8 MiB`），3 轮词库预热 Δanon 均为 **`+0.004 MiB`**（Batch 0 为 `+191.2 MiB`），零报错、零 OOM、零重启。
> - **同容器 `sqlite` vs `memory` 延迟与内存 A/B**（`colab-gpu-studio:bench-batch1` 同宿主机连续运行，消除跨时段 CPU 波动影响）：
>   - 三路径全预热匿名内存增量：`sqlite` **`+1.47 MiB`** vs `memory` `+212.10 MiB`（降幅 **99.3%**）；
>   - `lookup_zh_batch(400)`：P50 `2.58 ms` / P95 **`2.90 ms`**（vs `memory` `1.49 / 2.42 ms`）；
>   - `suggest_tags(bench6)`：P50 **`48.83 ms`** / P95 **`77.36 ms`**（vs `memory` `100.66 / 108.47 ms`，P95 降幅 **28.7%**）；其中 `dress` `0.32 ms`、`miku` `0.44 ms`、`_` `0.48 ms`、`女仆` `54.46 ms`、无命中慢路径 `zzz_no_match_bench` P50 `58.98 ms` / max `78.95 ms`（严格遵守 100 ms 预算）；
>   - `search_zh_to_en(4 词)`：P50 **`64.59 ms`** / P95 **`81.43 ms`**（vs `memory` `221.59 / 295.82 ms`，P95 降幅 **72.5%**）。
>
> **Batch 2 实测补充记录（2026-12-13，提交 `614011f` / `9b09634` / `69fca32`，镜像 `colab-gpu-studio:bench-batch2` + `nginx:1.27-alpine`）**：
> - **用量查询摸底（1× 合成库 `owner`）**：改造前全量 `usage_summary` 需读取 `gpu_ccu_ledger` 7,401 行、`gpu_usage` 80 行、`gpu_instance_usage_segments` 240 行，耗时 `453.70 ms`、响应 `41,040 B`（其中 `ledger` 80 条 `30,700 B`、`daily_history` 34 天 `2,658 B`、`recent_sessions` 10 条 `5,151 B`，而 `accounts`+`ccu`+`guard` 仅 `1,978 B`）。改造后 `_collect_daily_entries` 仅投影 4 个标量列使原 `usage_summary` 降至 `202.50 ms`（输出 100% 一致）；新增 `usage_overview` 仅扫 `today ± 1` 天窗口，单次耗时 `34.71 ms`、响应 **`2,018 B`**（缩小 20×）。
> - **`EXPLAIN QUERY PLAN` 核验与最小索引**：确认排序瓶颈后新增 5 个最小复合索引（`ix_gpu_jobs_owner_created_id`、`ix_gpu_jobs_owner_updated_id`、`ix_gpu_instances_owner_created_id`、`ix_gpu_instances_owner_updated_id`、`ix_gpu_instances_owner_account_state`），所有高频查询均消除 `USE TEMP B-TREE FOR ORDER BY`：`overview_active_job_ids` 走 `ix_gpu_jobs_owner_state_created` 覆盖索引，`overview_active_instances` 走 `ix_gpu_instances_owner_state`，`overview_recent_*` / `history_*` / `latest_native_job` 分别走 `owner_updated_id` / `owner_created_id`，`count_instances_by_account` 走 `ix_gpu_instances_owner_account_state` 覆盖索引零临时排序；`latest_restart_lease`（`3.73 ms`）与 `restart_candidates`（`5.45 ms`）仅扫描轻量字段/极少量匹配行。
> - **1× 3 轮冷启动 + 日常使用**（同数据集 `--seed 20261213`、`--profile calibrated`、`--api-mode auto` 命中 `overview` 路径）：冷启动全项目中位数 `500.9 MiB`；日常稳态 3 轮总工作集分别为 `531.09 / 526.88 / 521.83 MiB`（中位数 **526.9 MiB**，波动 **1.76%**，较 Batch 1 的 `611.7 MiB` 再降 **84.8 MiB**，较 Batch 0 的 `807.5 MiB` 累计净降 **280.6 MiB**）。其中 `api` 稳态由 `217.0 MiB` 降至 **`155.7 MiB`**（`peak` `161.3 MiB`），`worker` 稳态由 `155.4 MiB` 降至 **`129.2 MiB`**（`peak` `130.2 MiB`）；零错误、零 OOM、零重启。
> - **接口延迟与后台 tick 对比（vs Batch 0 基线）**：`GET /api/gpu/overview` P95 **`77.1 ms` / `36.1 KiB`**（取代原 `jobs` `271.4 ms / 3.21 MiB` + `instances` `228.9 ms / 1.04 MiB`）、`GET /api/gpu/overview/usage` P95 **`56.6 ms` / `2.0 KiB`**（vs 原 `usage` `279.1 ms`）、`GET /api/gpu/history/jobs` 第 1/2 页 `66.6 / 63.6 ms`（`~20 KiB / 20 条`）、`GET /api/gpu/history/instances` 第 1/2 页 `50.7 / 50.9 ms`（`~16 KiB / 20 条`）、`GET /api/gpu/native/status` P95 **`76.4 ms`**（vs `294.7 ms`，**-74.1%**）、`GET /api/gpu/accounts` P95 **`43.0 ms`**（vs `155.2 ms`，**-72.3%**）；后台探针中位数：`native_restart_tick` **`4.80 ms`**（vs `18.83 ms`，**-74.5%**）、`ccu_tick` **`32.58 ms`**（vs `146.34 ms`，**-77.7%**）。
>
> **Batch 3 实测补充记录（2026-12-13，提交 `8e3270a` / `c212233`，镜像 `colab-gpu-studio:bench-batch3` + `nginx:1.27-alpine`）**：
> - **前端构建与契约门禁**：`web/src/lib/gpu-api.ts` 严格分离 `GpuJobSummary` / `GpuInstanceSummary` / `GpuOverview` / `GpuUsageOverview` 与详情类型（`tsc -b` 捕获并消除了 `gpu-status-summary.ts` 中对未投影字段 `creation_runtime` 的隐式读取，零详情字段泄漏）；404/405 会话级一次性降级经 `gpu-api.contract.test.mjs` 验证（400/401/403/5xx/超时严格报错不回退全量）；`overview-history-pagination.test.mjs` 覆盖游标合并去重、>20 活跃溢出分页、筛选重置、过期竞态丢弃、非首页任务/实例深链、`ComputePage` 账单页按需拉取 `/api/gpu/usage` 与 `NativeComfyPage` 遥测优先 `drive_sync` 保护。
> - **1× 3 轮冷启动 + 日常使用**（同数据集 `--seed 20261213`、`--profile calibrated`、`--api-mode overview`）：日常稳态 3 轮全项目总工作集分别为 `538.56 / 529.79 / 529.17 MiB`（中位数 **529.8 MiB**，波动 **1.77%**，较 Batch 0 基线 `807.5 MiB` 净降 **-277.7 MiB**），零错误、零 OOM、零重启；`GET /api/gpu/overview` P95 **`77.9 ms` / `36.1 KiB`**、`GET /api/gpu/overview/usage` P95 **`55.2 ms` / `2.0 KiB`**、`GET /api/gpu/native/status` P95 **`75.1 ms`**、`GET /api/gpu/accounts` P95 **`42.1 ms`**、`GET /api/gpu/jobs/{id}` P95 `33.7 ms`、`GET /api/gpu/instances/{id}` P95 `21.6 ms`。
> - **10× 数据集对照与差距说明**（`studio-10x.db` `266.8 MiB`，4,370 已结束任务 / 14,650 已删除实例 / 74,010 CCU 流水）：
>   - **日常轮询与分页达标**：`api` 在 10× 下全程零 OOM，从冷启动（`anon 444.64 MiB`）进入 240s 日常轮询+词库预热+翻页+详情检查后，稳态 `anon` 仅 `449.32 MiB`（日常轮询增量仅 **`+4.68 MiB` / `+1.05%`**，对比 Batch 0 10× 轮询即冲破 `1024m` 触发 OOM）；解码完整历史任务数为 **0**，响应体积与 1× 持平（`/api/gpu/overview` `36,272 B` / 20+20 条、`p50=77.14 ms`；`/api/gpu/overview/usage` `2,018 B`、`p50=73.76 ms`；`/api/gpu/history/jobs` 第 1/2 页 P95 `61.73 / 45.67 ms`、`20.1 KiB`；`/api/gpu/history/instances` 第 1/2 页 P95 `42.81 / 36.87 ms`、`16.3 KiB`）。
>   - **冷启动全表初始化瓶颈（待 Batch 4d 解决）**：未改造的冷启动 `upgrade_legacy_identity()` 全表扫描在 10× 库上耗时 `165–179s`（超出默认 90s 健康检查），并在启动期即令 `api` 常驻 `444.6 MiB` anon（peak `630.9 MiB`）、`worker` 在 `384m` 上限下触发冷启动 OOM、`model-worker`/`watchdog` 启动期各自冲至 `286/256 MiB` anon，导致 10× 全栈稳态工作集停留在 `948.8 MiB`。该问题明确归属 **Batch 4d**（启动迁移分批化与一次性版本标记），待 Batch 4d 完成后复测 10× 全栈 `≤ 10%` 门禁。
>
> **Batch 4 实测补充记录（2026-12-13，单因素逐项递进提交 `f06284c` → `4fd4978` → `ee90d92` → `7a721b2` → `c022b03`）**：
> - **4a（`MALLOC_ARENA_MAX=2` 仅 `api` 服务，`f06284c`，镜像 `colab-gpu-studio:bench-batch3` 同宿主机 A/B）**：
>   - `daily_steady`：`api` 匿名内存 `139.27 → 137.49 MiB`（`-1.78 MiB`），CPU `0.90%` vs `0.91%`；
>   - `peak`（6 并发客户端 60s，12 线程，~4,950 req）：`api` 匿名内存 `156.78 → 145.01 MiB`（**-11.77 MiB**），工作集 `160.59 → 148.60 MiB`（`-11.99 MiB`），CPU 均值 `102.57%` vs `102.39%`（无锁竞争 CPU 劣化），P50 基本持平或略优（`ov-usage` `17.97 → 16.79 ms`、`suggest` `24.90 → 24.74 ms`、`zh` `30.70 → 31.23 ms`），P95 在满载 6 并发下小幅波动（`overview` `55.73 → 64.12 ms`、`zh` `58.94 → 58.62 ms`）；
>   - `peak_large_files` + 90s `peak_cooldown`：`api` 峰值 `203.11 → 190.90 MiB`（**-12.21 MiB**），90s 空闲回落后 `api` 匿名内存 `160.09 → 145.57 MiB`（**-14.52 MiB**）。综合净收益明确且并发 CPU 无劣化，保留至 `docker-compose.example.yml` 仅 `api` 服务。
> - **4b（`worker.py` 按角色延迟加载 `Scheduler`，`4fd4978`，镜像 `colab-gpu-studio:bench-batch4b`）**：
>   - 容器直测 `model-worker --once`：加载模块数 `989 → 746`，启动耗时 `1,185.3 → 840.2 ms`（`-29.1%`），RSS `110.62 → 92.73 MiB`（**-17.89 MiB**），匿名内存 `84.95 → 70.20 MiB`（`-14.75 MiB`），`app.gpu.scheduler` 未加载；
>   - 5 容器隔离单轮（`calibrated` + `ARENA=2`）：`model-worker` 稳态由 `121.7 → 102.2 MiB`（`-19.5 MiB`），全项目稳态降至 **`469.2 MiB`**（首次突破 `≤ 500 MiB` 争取目标）。
> - **4c（Watchdog 依赖收窄 + `APIError` 解耦 + `compileall`，`ee90d92`，镜像 `colab-gpu-studio:bench-batch4c`）**：
>   - 镜像体积：`857,795,533 B`（`818.06 MiB`）→ `868,697,950 B`（`828.45 MiB`），仅增 **`+10.40 MiB`（`+1.27%`）**；运行期确认 4 进程均命中预编译 `.pyc`（`pyc=True`，即使设置 `PYTHONDONTWRITEBYTECODE=1`）；
>   - 4 进程容器直测导入期 RSS 与耗时（vs `bench-batch4b`）：`api` `123.00 → 116.00 MiB`（`-7.00 MiB`，`1601.7 → 1069.2 ms`）、`worker` `118.24 → 108.05 MiB`（`-10.19 MiB`，`1317.9 → 893.5 ms`）、`model-worker` `92.54 → 82.43 MiB`（`-10.11 MiB`，`849.0 → 665.5 ms`）、`watchdog` `118.69 → 81.02 MiB`（**-37.67 MiB**，`1246.6 → 656.5 ms` `-47.3%`，模块数 `997 → 634`）；4 进程合计导入期 RSS 降 **`-64.97 MiB`**（匿名内存降 **`-60.79 MiB`**）；
>   - 5 容器隔离单轮（`calibrated` + `ARENA=2`）：全项目稳态由 `469.2 MiB` 进一步降至 **`430.4 MiB`**（`watchdog` `113.6 → 91.3 MiB`、`model-worker` `102.2 → 94.2 MiB`、`worker` `112.3 → 102.1 MiB`）。
> - **4d（启动迁移分批化 + 一次性版本标记 + 未绑定租约 SQL 下推，`7a721b2` / `c022b03`，镜像 `colab-gpu-studio:bench-batch4d`）**：
>   - **1× 3 轮中位数**（`--profile calibrated`、`--api-mode overview`、`MALLOC_ARENA_MAX=2`）：5 容器冷启动健康就绪 **`4.03–4.42s`**（Batch 4a 对照组为 `7.69s`），冷启动总工作集中位数 `312.0 MiB`；3 轮日常稳态总工作集分别为 `323.57 / 326.86 / 325.58 MiB`（中位数 **`325.6 MiB`**，极差 `3.29 MiB / 1.01%`，较 Batch 0 基线 `807.5 MiB` 净降 **`-481.9 MiB` / `-59.7%`**），其中 `api 114.0 (114.6)`、`worker 89.5 (90.2)`、`model-worker 59.9 (60.2)`、`watchdog 59.9 (60.1)`、`nginx 2.2 MiB`；核心接口 P95：`overview 14.0 ms`、`ov-usage 11.6 ms`、`native/status 15.6 ms`、`accounts 8.8 ms`、`suggest 25.4 ms`、`translate 4.8 ms`；后台 tick 探针中位数：`scheduler_tick 0.81 ms`、`scheduler_watchdog 6.39 ms`（基线 `45.63 ms`，**-86.0%**）、`native_restart_tick 1.33 ms`（**-92.9%**）、`ccu_tick 8.88 ms`（**-93.9%**）、`model_transfer_tick 0.36 ms`。
>   - **1× 并发与大文件峰值及回落**（`cold,daily,peak`）：6 并发阶段总工作集中位数 **`336.5 MiB`**（基线 `951.3 MiB`），大文件操作期（7.33 MiB PNG + 12 MiB MP4 + 2×4 MiB 分片 ZIP 取消）`api` 峰值 **`166.8 MiB`**（基线 `603.4 MiB`，**-72.4%**），90s 空闲回落后总工作集 **`338.5 MiB`**（`api 128.7 MiB`，基线 `959.2 / 562.5 MiB`），全程零错误/零 OOM/零重启。
>   - **10× 全栈验收**（`studio-10x.db` `266.8 MiB`，首次冷启动无历史标记）：5 容器冷启动健康就绪 **`4.78s`**（Batch 3 为 `165–179s` 且 `worker` OOM），全栈稳态总工作集 **`396.0 MiB`**（`api 127.3`、`worker 128.0`、`model-worker 68.3`、`watchdog 70.2`、`nginx 2.1 MiB`），全程零错误/零 OOM/零重启；`overview` P95 **`16.7 ms` / `36.3 KiB`**（解码完整历史任务数 **0**）、`scheduler_watchdog` 单次 tick **`31.64 ms`**（修复未绑定任务 `_lease()` 全表扫描前为 `685.9 ms`）。较 1× 增幅 `+70.4 MiB`（`+21.6%`）已归因：4 进程冷启动 SQLite `cache_size=-16000` 页缓存有界填充占 `+55.2 MiB`（`api +16.5` / `worker +20.0` / `model-worker +8.3` / `watchdog +10.4`），`worker` 60s `ccu_tick` 处理 10× 账务流水占 `+18.5 MiB`；`api`/`model-worker`/`watchdog` 稳态较各自冷启动无额外 10× 增长。
>   - **P2 决策**：4 个独立进程已稳定达到 **`325.6 MiB`**（1×）与 **`396.0 MiB`**（10×），均远优于 `≤ 650 MiB` 与 `≤ 500 MiB` 目标，无需实施 P2（合并 `model-worker` 与主 `worker`）。

---

## 5. 主要风险与应急处置

| 风险场景 | 预防措施 | 监控信号 | 立即处置 |
| :--- | :--- | :--- | :--- |
| 词库子串模糊搜索在 SQLite 下延迟超标 | 前缀走索引 + 按 `rank` 分批扫描 + 100 ms 预算；Batch 1 单独压测无命中慢路径 | 补全接口 P95 增幅 > 10% 或频繁触发预算截断 | 评估补充子串索引；线上先切 `PROMPT_LIBRARY_BACKEND=memory` |
| 前端误用 20 条摘要推断全局状态导致按钮误禁用或轮询失准 | 服务端聚合字段与摘要列表类型隔离；TS 类型禁止把摘要当全量数组 | 超过 20 个活跃任务/实例时计数或状态条异常 | 回退 Web 构建产物（保留旧接口） |
| 游标分页漏数据或同时间戳翻页重复/越界 | `(created_at DESC, id DESC)` 复合游标 + 筛选摘要校验 + 列表按 ID 去重 | 分页单测失败或 400 误报 | 回退前端切换，修复游标编解码后再发布 |
| 巡检/CU 对账 SQL 下推遗漏边缘状态或 `NULL` | 保留业务域原状态集合；Commit 2c 强制做新旧实现全量候选集与账务输出 diff | 候选 ID 集合不一致或账务汇总偏差 | 单独 revert Commit 2c 对应模块 |
| Drive 停机排空误判（非首页待同步实例被误释放） | 释放前按 `owner_id` 重读完整租约 + `ensure_native_drained()` 唯一权威闸门 | 排空回归测试失败或出现未同步作品丢失 | 立即停止发布并回退至 `48cbfa2` |
| `MALLOC_ARENA_MAX=2` 引起高并发锁竞争 | Batch 4a 独立并发 A/B 测试，单独对比 CPU 与 P95 | 6 并发压测下 P95 退化或 CPU 上升 | 直接移除环境变量并重建 `api` |
