# R5 收尾实施计划与回退核验

> 更新于 2026-12-21 · 分支 `refactor/progressive` · 重构基线 `c1a5b90` · R5 前置审计快照 `b10a8f3`
>
> **R5a 至 R5i 已完成离线验收与回退演练。** 各批次提交与离线验证结果见[验收记录](#6-验收记录)。总目标与统计口径见[渐进式重构路线图](./REFACTORING_ROADMAP.md)。

R5 要让内部调用直接找到规则的唯一实现，同时保留 HTTP、客户端和独立进程依赖的入口。优先处理无调用方的转发与确定的重复实现。涉及策略、错误文案、公开导出范围的变化单独评审。

## 1. 执行顺序

每批按表中顺序推进。点击批次查看操作步骤，专项命令见[第 4 节](#4-验证命令)。完成一批后填入提交和验证记录，再推进下一批。

| 批次 | 建议提交顺序 | 完成条件 | 状态 / 提交 |
|---|---|---|---|
| [R5a](#r5a) | 授权失败测试 → 删除不可达分支 → 客户端所有权测试 → 替换三份 `_borrow` | 下载与回读各自可复现，借用客户端不被关闭 | 已完成 · `20ed1d1` → `43a56f3` → `31d325b` → `21527b9` |
| [R5b](#r5b) | 迁移父路由调用与替身 → 删除冗余绑定 | 56 项 Native 操作不变，独立挂载通过 | 已完成 · `22c0fb8` → `bda7650` → `eed6e4d` |
| [R5c](#r5c) | 迁移测试调用 → 删除 copy 的无用导入 | 保留复制编排、顶层服务入口和两套清理授权 | 已完成 · `555583b` → `ca5eee1` |
| [R5d](#r5d) | 工作区规则 → 缓存调用 → 删除旧绑定 | 缓存只有一份，失效与并发刷新正确 | 已完成 · `0df6822` → `699724e` → `de17143` |
| [R5e](#r5e) | 统一任务判定 → 迁移间接导入 → 核对导出范围 | 分配、扣费、恢复和清理行为不变 | 已完成 · `ec42791` → `c9ecca3` → `a6d73c8` |
| [R5f](#r5f) | 租约身份 → 时长与活动规则 → 保活及健康别名 | 不提前释放，锁内复核与回调注入有效 | 已完成 · `c8652f1` → `f40c070` → `651dc8b` → `52cbf97` |
| [R5g](#r5g) | 整数解析 → 预演与租约默认值 | 独立模块可加载，无新增循环依赖 | 已完成 · `19f77f4` → `a97c5d2` → `ade7d7d` → `c90eeec` → `0a03445` |
| [R5h](#r5h) | 核对 Web 导出，按需缩减新增导出 | 基线导出与退出清理行为完整 | 已完成 · `f053bc7` → `ce96760` → `f555272` → `a5df88d` |
| [R5i](#r5i) | 复核公开契约与远端分发 → 全量回归 → 记录对照和回退顺序 | 每项结论可追溯到提交和验证结果 | 已完成 · `03a8802` → `ac1dbdd` |

### 开始前

在仓库根目录执行以下只读检查，记录实际起点。若 HEAD 已推进，先看审计快照之后的增量，重新确认受影响的调用方。

```bash
git status --short --branch
git rev-parse --short HEAD
git diff --stat c1a5b90..HEAD
git diff --stat b10a8f3..HEAD
python3 --version
node --version
```

### 每次删除旧入口前

1. **复核引用。** 分别检索生产代码、测试、脚本和配置。检查 `from … import`、模块别名、`__all__`、装饰器、`importlib`、`getattr`、字符串路径、monkeypatch、读取源码的测试和远端文件清单。表中数量只对应审计快照。
2. **先锁定行为。** 缺少回归用例时先补测试，记录修改前结果。将测试补充与实现变更分开提交。已有故障先留下可复现证据。
3. **迁移调用。** 先迁生产调用、测试替身和行为测试，保证旧入口仍存在时新路径已可用。替身要打在运行时实际查找符号的位置，断言请求或回调次数。
4. **删除并核验。** 确认旧路径没有剩余业务调用，也不承担兼容职责，再同步删除转发和只验证该转发的恒等断言。复查差异及旧符号引用，保留有用途的导入。
5. **记录结果。** 每次提交运行相关专项，每批结束运行完整离线验证。失败按[第 5 节](#5-停止与回退)处理。避免夹带格式化、升级依赖、数据库或协议变更。

## 2. 分批操作

### R5a

**Drive 授权失败与客户端生命周期。** 两项相互独立，各自补测试和提交。

1. 在 [R4b 故障测试](../../tests/gpu/test_drive_account_migration_r4b.py) 补源端 GET 403、401 后刷新成功、刷新后持续 401。已有用例注入的是目标分块 PUT 403 和回读 GET 403。核对暂停原因、检查点、确认偏移、源端无写入、目标无重复对象。
2. 单独覆盖最后一次尝试收到首次 401 的情况，分别记录下载和回读的实际结果。若重试耗尽导致授权失败归类不符，单列修复，不在去重时改变策略。
3. [上传模块](../../api/app/gpu/drive_account_migration_upload.py) 的 `_stream_download_to_path` 在快照第 244–255 行连续判断两次相同的 401/403 条件。前一分支已抛异常，先删除不可达的后一分支。保留首次 401 刷新、暂停码 `DRIVE_ACCOUNT_REAUTH_REQUIRED` 和 `target_state="paused"`。可达分支误用回读文案，纠正文案另提变更。保留 `_stream_readback_hash` 自己的鉴权处理。
4. 为 [native](../../api/app/gpu/native.py)、[native_drain](../../api/app/gpu/native_drain.py)、[native_health](../../api/app/gpu/native_health.py) 验证借用客户端保持打开、自建客户端关闭、上下文不吞异常。随后将三份 `_borrow(client)` 替换为标准库 `contextlib.nullcontext(client)`，保留 `client is None` 分支及原超时参数。

### R5b

**收紧 [Native 父路由](../../api/app/native_routes.py) 的内部导出。** 快照中有 36 个子路由处理函数别名和 22 个辅助绑定，其中 52 个没有生产调用，6 个被父模块自身使用。

1. 将 `_register_pending_workflow_prep`、`_pop_pending_workflow_prep`、`_http_client`、`_local_lease`、`_extract_pure_api_graph`、`fetch_live_native_object_info` 改为通过 [native_route_helpers](../../api/app/native_route_helpers.py) 读取。待准备工作流的锁和字典留在该模块。
2. 同步迁移 [本地存储清理测试](../../tests/test_native_local_storage_cleanup.py) 中 `native_routes._http_client` 的读取、替换和恢复。确认请求实际被拦截。检查 create、workflow、preset 测试已有的新路径。
3. 删除父模块多余的处理函数和辅助别名。保留 `native_routes.router`、前缀 `/api/gpu/native` 与四次子路由挂载。保留 `_fetch_native_telemetry` 和 `invalidate_telemetry_cache`，实例路由与代理仍会调用。
4. 对比实际路由及 OpenAPI。父模块 20 项、setup 4 项、workspace 6 项、workflow/preset 13 项、create 13 项。逐项检查方法、路径、operationId、权限、请求参数、响应及唯一注册。独立挂载父 router 也要通过。作品路由由 [main](../../api/app/main.py) 单独挂载。

### R5c

**清理 [迁移复制模块](../../api/app/gpu/drive_account_migration_copy.py) 的过渡导入。** 快照四组导入共 47 项，21 项缺少 copy 内部生产用途，26 项仍参与编排。

1. [R4a 测试](../../tests/gpu/test_drive_account_migration_r4a.py) 将暂存、指标、异常及磁盘预算用例改测 [staging](../../api/app/gpu/drive_account_migration_staging.py)，分块、URI、Range、租约及恢复用例改测 [upload](../../api/app/gpu/drive_account_migration_upload.py)。工作区写锁直接从 Native 服务获取和释放。迁移 [Phase1a](../../tests/gpu/test_drive_account_migration_phase1a.py) 对 `_prepare_item_staging_dir` 的导入。
2. 逐组复核以下删除候选。清理 `getattr(dam_copy, sym)` 循环中的对应断言，保留实际行为及顶层服务入口覆盖。

| 来源 | 拟移除的 copy 绑定 |
|---|---|
| [controls](../../api/app/gpu/drive_account_migration_controls.py) · 8 项 | `_assert_expected_version`、`_check_existing_command_in_tx`、`_require_idempotency_key`、`pause_migration_job`、`preview_migration_transport`、`resume_migration_job`、`retry_failed_migration_items`、`cancel_migration_job` |
| [target_cleanup](../../api/app/gpu/drive_account_migration_target_cleanup.py) · 5 项 | `_has_any_business_reference_to_file_id`、`preview_target_staged_cleanup`、`execute_target_staged_cleanup`、`preview_migration_cleanup`、`execute_migration_cleanup` |
| staging · 7 项 | `STREAM_READ_BYTES`、`_cleanup_job_staging`、`_current_rss_bytes`、`_ensure_secure_staging_dir`、`_measure_job_staging_usage`、`_read_cgroup_memory_bytes`、`_reject_symlink_strict` |
| upload · 1 项 | `RESUMABLE_CHUNK_GRANULARITY` |

3. 保留实际使用的导入，去掉四组宽泛的 `F401` 豁免与文件末尾空章节。保持 [迁移顶层服务](../../api/app/gpu/drive_account_migration.py) 对外提供命令、清理、验证、`prepare_job_keys` 和 `run_account_migration_job`。
4. 验证暂停、恢复、重试、取消、幂等重放和版本冲突。分别验证切流前目标残留清理、切流后源端回收及限域永久删除。不得放宽账号、owner、作业和文件清单绑定。

### R5d

**分两步迁移 [工作区](../../api/app/gpu/native_workspace.py) 的 39 个规则与缓存别名。**

1. 工作区自身及 `native_workspace_routes`、`native_create_routes`、`native_workflow_routes`、`native_route_helpers` 改读 [rules](../../api/app/gpu/native_workspace_rules.py) 的历史上限、路径校验、插件匹配、依赖提取、manifest 和孤儿对象规则。迁移工作流绑定和预发布回归测试。
2. 加载、保存、失效、TTL、缓存键和后台刷新状态统一使用 [cache](../../api/app/gpu/native_workspace_cache.py)。检查工作流与预设测试、Native 工作区及 canary、加密工作区及治理、迁移 Phase1b–4 和 R4b 的缓存清理调用。
3. 删除旧绑定时保留 `_schedule_background_overview_refresh` 对真实刷新函数的注入。锁、缓存、世代计数与刷新集合只在 cache 中初始化。覆盖失效期间旧请求返回、跨 owner 与账号隔离、vault 签名变化和并发刷新去重。

### R5e

**统一 [scheduler_core](../../api/app/gpu/scheduler_core.py) 的任务判定。**

1. 将 `_is_reverse_job`、`_is_caption_job` 的调用迁至 `is_reverse`、`is_caption`。借用任务判断组合 `borrowed_native` 和 `borrowed_native_caption`，保持 `native_session_reference` 账务条件。
2. [scheduler](../../api/app/gpu/scheduler.py) 直接从 core 取得上述判定和 `is_training_job`。复核 caption 的 `is_caption`、train 的 `is_lora_train` 是否仍需透传。保留业务模块自身使用的导入和 mixin 继承关系。
3. 基线 `__all__` 的 `Scheduler`、`SchedulerError`、`ACTIVE_STATES`、`TERMINAL_STATES` 保留。建议保留 `SpecIneligibleError` 和 `MAX_OUTPUT_BYTES`。当前 `_STAGE_TEXT`、`_START_BUDGET_SECONDS`、`_START_RETRY_DELAYS` 也已进入 `__all__`，确认兼容范围后再决定是否收回。
4. 保留 `_select_spec` 的 provider 调用和异常转换，以及 [watchdog](../../api/app/gpu/scheduler_watchdog.py) 的延迟调度器。复测创建结果未知、重启复用 execution ID、锁外 I/O、重复清理和 CU 归属。

### R5f

**统一租约规则，再清理 Native 别名。** 建议新建轻量 `native_lease_rules.py`，供 Native、drain、keepalive 和 scheduler core 单向依赖。保留 [native_idle](../../api/app/gpu/native_idle.py) 的纯计算边界。

1. 先固定 [keepalive](../../api/app/gpu/native_keepalive.py) 和 scheduler core 的 15 个租约身份字段、顺序及 digest 输入。验证实例转移后旧执行器被拒绝，再共用一个实现。
2. 收敛 `_native_idle_minutes` 与 `_default_idle_minutes`、`active_writes` 与 `_default_active_writes`、`restart_active` 与 `_default_restart_active`。分钟数按租约、实例、启动任务、所属任务、系统配置回退。保持 owner 隔离、非法值过滤、查询异常回退及按需读取配置。
3. 先移除 keepalive 内部无引用的 `_lease_identity`、`_smart_keepalive_allowed`。迁移 Native 旧路径的调用与替身，再逐项清理健康、保活、排空常量和私有别名。重点核对代理的 `record_runtime_check_hint`、LoRA 测试的身份与保活判断、SSH 及停机测试的超时常量。
4. 保留 `admit`、`effective_idle_deadline`、`sync_idle_deadline`、`busy_state`、`native_proxy_healthy`、`sync_output_completions`、`_drain_remote`、`ensure_native_drained`、`protect_lease` 的编排和注入能力。保留 `PluginSyncError` 同一异常类型及默认回调身份判断。
5. 复核 `busy`、`backend_target`、`sync_plugins`、`keepalive_lease`、`_runtime_deleted`、`_drain_remote` 等替身实际生效。排空必须在锁内重读租约和实例，未知结果及隔离状态不得放行。保留并发续期、借用、手动停机和软硬熔断测试。

**本批不统一释放策略。** drain 的锁前与锁内均需计算，缺失活动时间、硬期限和可用状态处理与 `compute_idle_deadline` 有差异。先记录差异用例。保留 `recover_or_quarantine_lost_keys` 的恢复与隔离实现，审计未找到自动触发的生产调用，另行核验。

### R5g

**共享 Drive 基础规则。** 建议新建轻量 `drive_account_migration_rules.py`，不导入迁移顶层服务、copy、ORM、Drive 客户端或加密服务。

1. 统一 migration、extended、staging 的非负整数解析，保留零值、布尔值、负数、非法输入测试。
2. 统一 migration、controls、target cleanup 的预演 TTL 900 秒，以及 migration、upload 的租约 TTL 120 秒。工作区写锁的 120 秒为独立策略，继续分别维护。
3. 复测各模块子进程独立导入、预演过期、租约续期、旧执行器拒绝和断点恢复。保留加密配置与 revision drift 的懒导入。物理账号校验仍在原交易阶段执行，特别是切流消费快照之前。

### R5h

**可选的 Web 兼容面核对。** [gpu-api.ts](../../web/src/lib/gpu-api.ts) 在基线有 317 个导出名，审计快照有 323 个，基线名称全部保留。

- 默认保留全部基线导出。核对新增的 `API_BASE`、`apiPost`、`apiWrite`、`registerLogoutCleanup`、`ReverseJobRecord`、`ReverseNativeSession`。若决定收回，只取消旧入口额外导出，保留实际依赖与新模块导出。若暂缓，记录保留理由。
- 保留 `registerLogoutCleanup(resetLegacyOverviewFallback)`、`ApiError` 身份和[源码契约检查](../../web/scripts/gpu-contract-check.mjs)。静态比较导出名称及类型，再运行请求、OIDC、反推、页面轮询和构建验证。

### R5i

**收尾验收。** 对照下表逐项复核。按[路线图的规模复测脚本](./REFACTORING_ROADMAP.md#规模复测)分别统计 `c1a5b90`、`b10a8f3` 和最终提交。记录每批移除的规则、保留入口、未拆文件、回退依赖及前后各一个真实变更场景。

| 边界 | 需要核验的内容 |
|---|---|
| HTTP / Web | R5b 的 56 项路由及独立 outputs 路由，R5h 的导出集合、会话清理和旧入口调用 |
| [CLI](../AGENT_CLI.md) | 两份项目脚本声明、`ccs`、`studio-cli`、[客户端命令解析与分发](../../packages/studio-client/src/colab_studio_client/cli.py)，核对文档示例的命令、参数、JSON 结果、stderr 进度及退出码 |
| [Agent MCP](../AGENT_MCP.md) | `ccs-mcp`、`ccs mcp`、[stdio 服务](../../packages/studio-client/src/colab_studio_client/mcp_server.py) 的 33 个工具、7 个资源、4 个 Prompt。逐名核对工具组、权限、参数和响应，验证超时续等、图片、脱敏与大整数种子 |
| Python 兼容入口 | 保留 `app.cli`、`app.agent_client`、`app.mcp_server` 和迁移顶层服务。外部直接导入无法仅凭仓内检索排除 |
| [后台进程](../../api/app/worker.py) | `worker`、`watchdog`、`model-worker` 的导入隔离，Drive 两种迁移按需加载，watchdog 仅在需要时创建完整调度器 |
| [动态插件](../../api/app/gpu/newgpu/executor_plugins.py) | 检查 allowlist、`selected.module`、`selected.entrypoint` 与工厂契约，不扩大动态加载权限 |

#### 远端分发与未拆文件

以 [GPU 执行器](../../api/app/gpu/mcp.py) 与 [Native 引导](../../api/app/gpu/native_runtime.py) 为准，保留 `DEFAULT_MODEL_STORAGE_MODE`、`LOCAL_MODEL_MODULES` 和 `drive_module_paths()`。用脱离仓库的临时目录验证，避免本机可编辑安装掩盖漏发依赖。

| 场景 | 文件与边界 |
|---|---|
| 精简任务 | `runtime_worker.py`、`reverse_vm.py` |
| 非精简任务及 Native | 追加 `native_runtime.py`、`node_persistence.py`、`native_drive_client.py`，按存在性选择 `native_drive_sync.py` 和 `drive_crypto.py`。要求交钥时缺失加密模块必须拒绝 |
| 本地模型 | 显式 local 或 Native 省略模式时发送 `native_models.py`、`model_dependencies.py`、`model_sources.py` |
| 冷启动与恢复 | 核对 Drive 文件、本地模型组及 runtime worker 的二次复制，生成 probe、watchdog、状态扩展和启动保护脚本。已有目录依靠保存的状态与参数恢复和重新取钥 |
| 反推与打标 | 内联 reverse VM，落盘 reverse worker、reverse models、runtime worker，打标追加 `caption_batch_worker.py` |
| 模型传输与迁移中继 | 模型传输单独携带 `model_transfer_worker.py`、`model_sources.py`。[迁移中继](../../api/app/gpu/drive_account_migration_colab.py) 另发 `drive_account_migration_worker.py` 和 `drive_crypto.py` |

保留 [runtime_worker.py](../../api/app/gpu/runtime_worker.py) 单文件，精简任务、反推、打标和 Native 的同级依赖不同。保留 [native_drive_sync.py](../../api/app/gpu/native_drive_sync.py) 单文件，兼容旧持久目录、明文最小依赖与加密按需加载。工作区 I/O、迁移复制及切流编排、Web API 和全局样式的剩余拆分另行规划。

## 3. 过渡测试处理

下列位置按 `b10a8f3` 定位。仅在对应旧绑定移除时删减恒等断言，测试文件整体保留。

| 测试 | 可删减部分 | 永久保留部分 |
|---|---|---|
| [R3a](../../tests/gpu/test_native_workspace_rules_and_cache.py) | 660–687 行 `test_reexports_share_exact_single_source_of_truth` | 路径安全、依赖、缓存隔离、失效竞态、独立导入 |
| [R3b](../../tests/gpu/test_native_routes_and_admission_r3b.py) | 540–548 行 `test_parent_router_reexports_match_subrouter_handlers` | 路由唯一性、独立挂载、准入幂等、并发、SSH 复核及导入方向 |
| [R3c](../../tests/gpu/test_native_keepalive_health_drain_r3c.py) | 702–724 行混合测试开头的旧绑定比较 | 第 726 行起的脏状态分类与独立 drain 调用，以及健康、隔离、最终释放测试 |
| [R3d](../../tests/gpu/test_scheduler_r3d.py) | 694–700 行中已收回的内部导出比较 | 输出编码、容量限制、元数据、清理分类、进程恢复与隔离，仍公开的异常兼容性 |
| [R4a](../../tests/gpu/test_drive_account_migration_r4a.py) | 958–1044 行中针对 copy 的动态恒等比较 | 顶层命令可用性、源与目标清理授权、暂存安全、续传及子进程隔离 |

R1 配置、空闲截止与模拟 Drive 二进制尾部测试，R2 请求、轮询、分页、样式和依赖图测试，R4b 六项故障恢复场景与 R4c 七项分发用例均保留。测试数量变化逐项解释，不能以删掉失败场景换取通过。

## 4. 验证命令

以下命令从仓库根目录运行，使用 Python 3.12、Node 22、隔离测试库和模拟服务。示例复用已安装依赖。缺少依赖时按[路线图完整离线验证](./REFACTORING_ROADMAP.md#完整离线验证)准备环境，记录安装与联网情况。

### 专项

```bash
# R5a、R5c、R5g，授权、迁移、治理和加密隔离
.venv/bin/python -m pytest -q tests/gpu/test_drive_account_migration_*.py \
  tests/test_drive_storage_governance.py tests/gpu/test_drive_encryption_fault_injection.py \
  tests/gpu/test_drive_encrypted_governance.py tests/gpu/test_drive_encryption_worker_isolation.py

# R5b，Native 路由、准入与替身
.venv/bin/python -m pytest -q tests/test_native_setup.py tests/test_standalone_release.py \
  tests/gpu/test_native_routes_and_admission_r3b.py tests/test_native_local_storage_cleanup.py \
  tests/test_native_create.py tests/test_native_workflow_manager.py tests/test_native_presets_and_upscale.py \
  tests/test_native_workflow_binding_and_attribution.py tests/gpu/test_native_external_adoption.py \
  tests/test_v050_post_audit_fixes.py

# R5d，工作区规则与缓存，另跑上方迁移专项
.venv/bin/python -m pytest -q tests/gpu/test_native_workspace_rules_and_cache.py \
  tests/test_native_workspace.py tests/gpu/test_native_drive_canary_isolation.py \
  tests/gpu/test_drive_encrypted_workspace.py tests/test_native_workflow_binding_and_attribution.py \
  tests/test_native_presets_and_upscale.py tests/test_v2_pre_release_audit_fixes.py

# R5e，调度与进程角色
.venv/bin/python -m pytest -q tests/gpu/test_scheduler_r3d.py tests/gpu/test_v020_scheduler.py \
  tests/test_allocation_retry.py tests/gpu/test_ccu_reconciliation.py tests/gpu/test_gpu_diagnostics.py \
  tests/gpu/test_image_reverse.py tests/test_lora_training_foundation.py tests/test_worker_roles.py

# R5a 的客户端改动、R5f，保活、健康、租约保护与排空
.venv/bin/python -m pytest -q tests/gpu/test_native_keepalive_health_drain_r3c.py \
  tests/gpu/test_native_idle_deadline.py tests/gpu/test_instance_renewal.py tests/test_native_comfy.py \
  tests/gpu/test_native_stop_drain.py tests/test_native_ssh.py tests/test_native_health_alerts.py \
  tests/gpu/test_native_adoption_lifecycle.py tests/gpu/test_native_external_adoption.py \
  tests/gpu/test_auto_recovery.py tests/test_lora_training_foundation.py tests/test_batch3_perf.py \
  tests/gpu/test_drive_encryption_worker_isolation.py tests/gpu/test_scheduler_r3d.py

# R5h，Web 兼容入口与行为
npm --prefix web run test:contract
(cd web && node --test tests/api-client-and-reverse.contract.test.mjs tests/gpu-api.contract.test.mjs \
  tests/oidc-auth.test.mjs tests/page-state-hooks.test.mjs tests/model-library-styles.test.mjs)

# R5i，客户端及远端分发
.venv/bin/python -m pytest -q tests/test_studio_client_cli.py tests/test_mcp_server.py \
  tests/test_mcp_cli_ux_optimizations.py tests/test_client_audit_fixes.py tests/test_standalone_release.py \
  tests/test_native_bootstrap_artifacts.py tests/gpu/test_native_mountless_boot.py \
  tests/gpu/test_native_drive_sync.py tests/gpu/test_remote_distribution.py tests/gpu/test_mcp_*.py

# R5i 扩展回归，首四个文件为远端分发专项
.venv/bin/python -m pytest -q tests/test_native_bootstrap_artifacts.py tests/gpu/test_native_mountless_boot.py \
  tests/gpu/test_native_drive_sync.py tests/gpu/test_remote_distribution.py tests/gpu/test_mcp_*.py \
  tests/gpu/test_drive_account_migration_phase3.py tests/gpu/test_drive_encryption_colab_bootstrap.py \
  tests/gpu/test_drive_encryption_worker_isolation.py tests/gpu/test_native_stop_drain.py \
  tests/gpu/test_watchdog_orphan_instances.py tests/gpu/test_auto_recovery.py tests/test_worker_roles.py \
  tests/test_native_comfy.py tests/test_native_restart.py tests/gpu/test_image_reverse.py \
  tests/test_lora_dataset_caption.py tests/gpu/test_executor_plugins.py tests/gpu/test_plugin_scheduler_lifecycle.py \
  tests/gpu/test_native_routes_and_admission_r3b.py tests/gpu/test_scheduler_r3d.py
```

### 每批完整离线验证

```bash
git diff --check
uv run --no-sync ruff check api packages/studio-client/src tests
uv run --no-sync pytest -q
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

页面交互变化另跑 `uv run --no-sync python scripts/verify_offline.py` 和桌面、移动端检查。查询、轮询或进程导入变化按[控制面内存优化记录](./CONTROL_PLANE_MEMORY_OPTIMIZATION_IMPLEMENTATION.md)复测。离线与真机结果分开记录。

## 5. 停止与回退

1. 出现新增失败、越权、重复分配或扣费、重复上传、提前释放、错误账号切流、导入隔离破坏或远端漏发时，停止受影响的批次，保留复现测试和脱敏证据。
2. 涉及在途任务时先停止新派发，按 owner、作业、租约、执行 ID、远端对象、上传偏移与检查点核对实际状态。不得重复提交、清空数据库、直接释放实例或删除源件。代码回退不会撤销云端操作，也不会更新既有远端目录。
3. 按实际依赖逆序撤销受影响的实现提交。先恢复被删入口和对应的兼容断言，再回退调用方，最后撤销无依赖的共享实现。保留仍适用于旧实现的行为测试。独立且已验证的批次可保留。
4. 复跑相关专项与完整离线验证，记录回退提交、仍未恢复的外部状态和后续处置。并发超时需同时记录全量与单独复跑结果。

## 6. 验收记录

以下为历史对照。R4c 完整离线结果来自路线图记录的 `101767e`，规模来自审计快照 `b10a8f3`。R5 实测对应 `ac1dbdd`。扩展回归在 R5i 增加了路由、调度、迁移和插件等覆盖，具体文件见第 4 节，两次扩展回归的范围不同。

| 指标 | 重构基线 `c1a5b90` | R5 前 | R5 实测 |
|---|---:|---:|---:|
| 产品代码行数 | 335,333 | 337,771 | 337,552 |
| 测试代码行数 | 107,196 | 115,801 | 116,277 |
| ≥ 2,000 行产品文件数 / 合计行数 | 46 / 149,264 | 43 / 133,901 | 43 / 133,882 |
| ≥ 5,000 行产品文件数 | 5 | 4 | 4 |
| Ruff / pytest | 见 R0 | 0 错误 / 2,126 通过、0 失败、0 跳过 | 0 错误 / 2,175 通过、0 失败、0 跳过 |
| Web 契约 / Node / 构建 | 见 R0 | 6/6、356/356、通过 | 6/6、358/358、通过 |
| 远端分发专项 / 扩展回归 | 见 R0 | 37/37、248/248 | 38/38、404/404 |

每批按以下格式追加记录，收尾时同步总路线图的状态和证据索引。

```markdown
### R5x 实施记录（日期）

- 起点与提交顺序、实际修改范围
- 旧调用方与新调用路径、已删除项、保留项及原因
- 同一变更场景在清理前后需要修改的模块
- 测试增减及原因、专项和完整验证命令、环境、通过 / 失败 / 跳过数
- 既有失败、新增失败、未验证项与外部状态
- 回退顺序、在途任务风险、下一批
```

### R5a 实施记录（2026-12-21）

起点 `239990d`，工作区干净，较审计快照 `b10a8f3` 仅新增本计划。共改动 4 个产品文件，净减少 35 行。与起点对比，排除下述删除、替换及标准库导入后，4 个文件的 Python 语法树一致。两组测试分别在对应实现修改前后通过。

| 提交顺序 | 修改与验证 |
|---|---|
| `20ed1d1` → `43a56f3` | [R4b 测试](../../tests/gpu/test_drive_account_migration_r4b.py) 新增 5 项。[upload](../../api/app/gpu/drive_account_migration_upload.py) 1,047 → 1,041 行，仅删除下载中第二个不可达的 401/403 分支。第 4 节 Drive 专项前后均为 122 通过，0 失败，0 跳过。 |
| `31d325b` → `21527b9` | [R3c 测试](../../tests/gpu/test_native_keepalive_health_drain_r3c.py) 新增 24 项，覆盖 6 个调用点、两种所有权及正常返回与取消。[native](../../api/app/gpu/native.py) 1,761 → 1,753 行，[drain](../../api/app/gpu/native_drain.py) 934 → 923 行，[health](../../api/app/gpu/native_health.py) 248 → 238 行。第 4 节 Native 专项前后均为 383 通过，0 失败，0 跳过。 |

**Drive 授权与恢复**

- 源端媒体 GET 首次 401 只刷新一次，使用新凭据重试成功。403 或刷新后仍为 401 时，作业按 `DRIVE_ACCOUNT_REAUTH_REQUIRED` 暂停，文件保持 `pending` 和 `id_allocated`，确认偏移为 0。恢复后复用同一上传尝试和目标 ID，最终只有一个目标文件，源端仅收到 GET。
- 将来修改源端授权提示时，只需检查 `_stream_download_to_path` 的一个暂停分支。此前带有“源账号”的分支不可达，实际显示“远端流式回读”。R5a 保留原提示，后续由 `06f6fa5` 纠正。`_stream_readback_hash` 的独立鉴权逻辑保持不变。
- **原有问题，已在 `06f6fa5` 修复**　`test_first_401_on_last_stream_attempt` 将尝试次数设为 2，依次返回 503、401。两条路径均刷新一次后耗尽次数，下载与回读分别抛出 `_ItemTransferFailure` 的 `DOWNLOAD_FAILED` 和 `READBACK_FAILED`，未触发重新授权暂停。此为改动前已复现的错误分类问题，本批未调整重试策略。

**Native 客户端**

仓内检索只找到三份私有 `_borrow` 及模块内六处调用。就绪探测、插件同步、完成记录同步、排空、代理健康与忙闲探测均改用 `contextlib.nullcontext(client)`。此前核对请求取消时的借用行为需检查三个上下文类，现在由标准库统一处理。调用方传入的客户端保持打开，取消异常原样传出。`client is None` 仍沿用各自的创建方式、超时和退出关闭逻辑。生产代码、测试和脚本已无旧符号引用。

**完整离线验证**

复用 Python 3.12.16 虚拟环境和 Node 22.23.2 依赖，使用隔离测试库与模拟服务，未安装依赖。按第 4 节完整离线命令执行，`git diff --check` 通过，Ruff 0 错误。pytest 2,155 通过、0 失败、0 跳过，另有 3 个子测试通过，19 条既有弃用警告，耗时 273.93 秒。较 R4c 新增 29 项，无删减。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功。契约检查提示 CJS 下的 `import.meta` 限制，构建提示分块超过 500 kB。未改页面交互，未执行 `verify_offline.py`。未连接真实 Drive、Colab 或 GPU。

**回退与下一批**

两项可独立回退。整体回退时先撤销 `21527b9`，再撤销 `43a56f3`，保留两组测试并复跑专项与完整离线验证。若有在途任务，先停新派发，核对租约、目标文件 ID、检查点和确认偏移，避免重复上传或提前释放。下一批为 [R5b](#r5b)。

### R5a 独立修复（2026-12-21）

从 `44f35e0` 开始，先提交[回归测试](../../tests/gpu/test_drive_account_migration_r4b.py) `72fc541`，再提交[下载与回读修复](../../api/app/gpu/drive_account_migration_upload.py) `06f6fa5`（1,041 → 1,043 行）。

- 原实现下 6 个相关用例中 5 个失败，覆盖源端 403、刷新后持续 401 的提示，单次 GET 即 401 的作业暂停原因，以及下载、回读先 503 后 401 的异常分类。修复后 6 项全过。第 4 节 Drive 专项 123 通过、0 失败、0 跳过。较 R5a 新增 1 项单次 GET 作业恢复测试。
- 首次 401 仍刷新一次。有剩余次数才继续请求，否则直接按 `DRIVE_ACCOUNT_REAUTH_REQUIRED` 暂停，保留文件检查点及目标 ID。下载提示指明“源账号”，回读提示保持“远端流式回读”。未增加请求预算。完整回归包含在 R5b 中。
- 独立撤销 `06f6fa5` 会恢复错误分类和旧提示，保留复现测试。遇到在途作业先核对检查点、账号与目标 ID，避免重新上传。

### R5b 实施记录（2026-12-21）

起点 `06f6fa5`。[父路由](../../api/app/native_routes.py) 1,311 → 1,229 行。按第 4 节运行 Native 路由专项。

| 提交 | 变更 | 专项通过 |
|---|---|---:|
| `22c0fb8` | [R3b 契约测试](../../tests/gpu/test_native_routes_and_admission_r3b.py) 从 32 项扩展到 56 项，核对方法、路径、唯一注册、operationId、两种挂载的完整操作定义及独立挂载未登录请求的 401 | 102 |
| `bda7650` | 6 个辅助函数的 16 处引用改从 [native_route_helpers](../../api/app/native_route_helpers.py) 读取。工作流准备记录与锁仍由该模块管理 | 102 |
| `eed6e4d` | 删除 36 个处理函数别名、22 个辅助绑定和 1 个仅校验转发身份的测试，保留父 router、四组挂载、遥测获取与失效入口 | 101 |

三次专项均为 0 失败、0 跳过。[本地存储清理测试](../../tests/test_native_local_storage_cleanup.py) 原来替换父路由缓存的客户端工厂，现在直接替换 helper 模块的工厂并自动恢复。断言只拦截一次存储 GET 和一次清理 POST，无效输入与非本地模式均未发出上游请求。创建、工作流和预设测试已使用同一替换位置。

改动前后分别读取主应用和独立挂载的实际路由、依赖、处理函数中的管理员检查及完整 OpenAPI，按键排序后逐字节一致。独立挂载包含父模块 20、setup 4、workspace 6、workflow/preset 13、create 13 项，均依赖 `current_user`，其中 21 项显式调用 `admin`。主应用另有 18 项作品操作。仓内未发现其他旧绑定调用方，仓外直接导入这些绑定的代码需改用对应子模块。

**回退**　先撤销 `eed6e4d` 恢复绑定与恒等测试，再撤销 `bda7650` 同步恢复调用与替身，保留扩展契约测试。无需重放任何在途请求。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 与 Node 22.23.2 依赖，不联网安装。差异检查与 Ruff 通过，pytest 2,155 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，275.91 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 与分块提示。未改页面交互，未执行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。下一批为 [R5c](#r5c)。

### R5c 实施记录（2026-12-21）

起点 `c8e4ccb`。改动 1 个产品文件，[复制模块](../../api/app/gpu/drive_account_migration_copy.py) 2,855 → 2,825 行。按第 4 节运行 Drive 专项，以下两次提交均为 123 通过、0 失败、0 跳过。

- `555583b`　[R4a 测试](../../tests/gpu/test_drive_account_migration_r4a.py) 直接从 staging 验证暂存、指标、异常和磁盘预算，从 upload 验证分块、URI、Range、租约和恢复，从 Native 服务获取与释放写锁。补充顶层密钥准备及作业执行入口校验。[Phase1a 测试](../../tests/gpu/test_drive_account_migration_phase1a.py) 直接调用 staging，精确断言越界与符号链接错误码。
- `ca5eee1`　从 47 个导入中移除 21 个无生产用途的绑定，涉及 controls 8 个、target_cleanup 5 个、staging 7 个和 upload 1 个。保留 staging 10 个、upload 16 个。删除 4 处 `F401` 豁免及末尾空章节，仅移除与已删绑定对应的恒等断言，测试数量不变。对比语法树确认所有复制函数未变。

**调用与授权边界**　以取消后核对暂存目录为空为例，测试原先依赖 copy 转发 `_measure_job_staging_usage`，现在直接调用 staging，取消命令仍经[顶层迁移服务](../../api/app/gpu/drive_account_migration.py)进入 controls。核对顶层 14 个相关入口均可调用，复制模块仍提供 `prepare_job_keys` 与 `run_account_migration_job`。专项覆盖暂停、恢复、重试、取消、幂等重放与版本冲突。切流前目标残留清理与切流后源端回收仍分别校验，永久删除继续绑定 owner、物理账号、作业和确认清单。

**回退**　先撤销 `ca5eee1` 恢复导入与对应断言。直接测试实现模块的 `555583b` 可独立保留。在途作业先停新派发，核对目标 ID、已确认偏移、检查点与清理授权，避免重复上传或删除源件。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 与 Node 22.23.2 依赖，不联网安装。差异检查与 Ruff 通过，pytest 2,155 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，289.30 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 与分块提示。未改页面交互，未执行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。下一批为 [R5d](#r5d)。

### R5d 实施记录（2026-12-21）

起点 `704981a`，工作区干净。按第 4 节运行工作区与 Drive 专项，另跑 `tests/test_native_create.py`、`tests/test_native_workflow_manager.py` 和 `tests/gpu/test_native_routes_and_admission_r3b.py`。下表各次专项均无失败或跳过。

| 提交 | 修改 | 工作区 | Drive | 补充路由 |
|---|---|---:|---:|---:|
| `0df6822` | [工作区](../../api/app/gpu/native_workspace.py)、四个路由与辅助模块和相关测试直接使用 [rules](../../api/app/gpu/native_workspace_rules.py) | 141 | — | 24 |
| `699724e` | 工作区、创建和工作流路由及测试直接使用 [cache](../../api/app/gpu/native_workspace_cache.py)，包括加密、治理、canary 与 Phase1b–4、R4b 的失效调用 | 141 | 123 | 24 |
| `de17143` | 删除 21 个规则绑定、18 个缓存绑定和 [R3a](../../tests/gpu/test_native_workspace_rules_and_cache.py) 中 1 个仅比较转发身份的测试 | 140 | 123 | 24 |

**调用与状态**　工作区 5,672 → 5,635 行。以前修改路径校验要核对工作区转发和路由调用，现在各调用方直接使用 `validate_workflow_relpath`。锁、世代、概览、历史与后台刷新集合只在 cache 初始化。`_schedule_background_overview_refresh` 仍注入真实的 `get_workspace_overview`，同键并发只触发一次读取。专项覆盖失效期间旧扫描不能回填内存和持久缓存、owner 与账号隔离、TTL 和 vault 签名变化。将旧引用映射至新路径并排除相应导入、绑定和测试名称变化及删除的恒等测试后，18 个文件的语法树与起点一致。

**回退**　依次撤销 `de17143`、`699724e`、`0df6822`，恢复绑定和测试后再恢复调用方。仓外如有直接导入旧绑定的代码，需改用 rules 或 cache。无缓存格式变更，在途写入先核对 owner、账号与锁，避免重放。下一批为 [R5e](#r5e)。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 和 Node 22.23.2 依赖，未安装依赖。差异检查和 Ruff 通过，pytest 2,154 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，284.31 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 和分块提示。未改页面交互，未运行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。

### R5e 实施记录（2026-12-21）

起点 `b41a409`。按第 4 节运行调度与进程角色专项，以下三次均为 150 通过、0 失败、0 跳过。

- `ec42791`　在原实现上新增 7 项。[R3d](../../tests/gpu/test_scheduler_r3d.py) 覆盖 5 种任务类型与账务模式组合，核对借用租约、跨 owner 拒绝、运行和排队超时。[CU 对账](../../tests/gpu/test_ccu_reconciliation.py) 分别覆盖反推和打标，模拟余额减少 1 CU，验证费用只记在原生会话所属任务。
- `c9ecca3`　[core](../../api/app/gpu/scheduler_core.py) 534 → 524 行。删除 `_is_reverse_job` 和 `_is_caption_job`，队列超时与运行时丢失处理使用 `is_reverse`、`is_caption`。借用判断组合 `borrowed_native` 与 `borrowed_native_caption`，仍要求 `native_session_reference`。对 35 组输入逐一比对三项判定，结果一致。
- `a6d73c8`　[调度器](../../api/app/gpu/scheduler.py) 从 core 直接导入上述四个判定和 `is_training_job`。移除 caption 的 `is_caption`、train 的 `is_lora_train` 两个闲置导入及对应的 `F401` 豁免。另跑 `tests/test_lora_dataset_caption.py`、`tests/test_lora_training_engine.py` 和 `tests/gpu/test_watchdog_orphan_instances.py`，33 通过、0 失败、0 跳过。

**调用与兼容**　以前调整反推任务识别须同时核对两份实现和 reverse 的转发，现在调度与恢复共用 core 的 `is_reverse`。仓内未发现被移除的两个业务模块导入仍有调用方，仓外如有直接使用需转向 core。`scheduler.__all__` 九项及顺序不变。除基线四项、`SpecIneligibleError` 和 `MAX_OUTPUT_BYTES`，继续保留已显式导出的 `_STAGE_TEXT`、`_START_BUDGET_SECONDS`、`_START_RETRY_DELAYS` 及兼容断言，避免影响仓外导入。

**进程与恢复**　复用 [角色测试](../../tests/test_worker_roles.py) 的隔离空队列探针，在改动前后分别运行一次。worker、watchdog、model-worker 加载的 `app.gpu.*` 模块清单逐项一致，分别为 66、22、18 个。后两者未加载完整调度器，mixin 顺序不变。保留 `_select_spec` 的 provider 调用、异常转换和 watchdog 的延迟构造。专项覆盖创建结果未知、重启复用 execution ID、锁外 I/O 和幂等清理。

**回退**　先撤销 `a6d73c8`，再撤销 `c9ecca3`，保留 `ec42791` 的行为测试。涉及在途任务时先停新派发，核对 owner、租约、执行 ID、远端创建状态和 CU 归属，避免重复分配、扣费或提前释放。下一批为 [R5f](#r5f)。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 和 Node 22.23.2 依赖，未安装依赖。差异检查和 Ruff 通过，pytest 2,161 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，272.72 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 和分块提示。未改页面交互，未运行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。

### R5f 实施记录（2026-12-21）

起点 `6a02ed3`。按第 4 节运行 Native 保活、健康、租约保护与排空专项，以下四次均为 393 通过、0 失败、0 跳过。

- `c8652f1`　在原实现上新增 5 项 [R3c 行为测试](../../tests/gpu/test_native_keepalive_health_drain_r3c.py)，覆盖 15 个字段的顺序、缺失值、调度探测缓存的 digest 输入、实例转移后拒绝旧探测结果、写入的 60 秒边界、重启阶段和下述三种排空差异。
- `f40c070`　[租约规则](../../api/app/gpu/native_lease_rules.py) 统一身份元组。保活、排空、Native 写入和插件同步、调度探测、实例提交及 LoRA 测试使用同一实现。今后改身份字段只需改一处，调度器与实例服务仍各自计算 digest。
- `651dc8b`　将 Native 与 drain 重复的时长、活动写入和重启判断迁至租约规则。分钟数按租约、实例、启动任务、所属任务、配置依次读取，保留 owner 限制、非法值过滤和查询异常回退，仅在最后一步读取配置。路由、代理、借用、恢复、重启及 SSH 等调用方直接使用规则模块。
- `52cbf97`　移除 keepalive 的两个旧私有别名及 Native 的健康、保活、排空转发绑定。代理直接调用 `native_keepalive.record_runtime_check_hint`。保活及远端删除探测的替身改在实现模块设置，保留编排时的回调注入、默认回调身份判断及 `PluginSyncError` 类型。R3c 只删已移除绑定的恒等断言，保留脏状态、独立排空、未知结果与隔离保护用例。仓外直接导入旧绑定的调用方需改用相应实现模块。

**释放边界**　[纯截止计算](../../api/app/gpu/native_idle.py) 在没有活动和延长时间时返回空值，未就绪也不生成截止时间，且会取实例硬期限的较早值。[排空](../../api/app/gpu/native_drain.py) 的空闲分支对缺失活动取零，可保护未就绪租约，硬期限仍使用租约的 `deadline_epoch`。保留准入锁前计算、锁内重读租约和实例及复算，未修改续期、借用、手动停机或熔断策略。丢钥恢复与隔离保留在 drain，未增加自动触发。

**补充回归**　另跑 `test_worker_roles.py`、`test_instance_inspector.py`、`test_model_download_priority.py`、`test_native_api.py`、`test_v050_post_audit_fixes.py`、`test_native_routes_and_admission_r3b.py`、`test_watchdog_orphan_instances.py`，70 通过、0 失败、0 跳过。对照起点与本批空队列探针，worker 的 GPU 模块 66 → 67，新增租约规则，watchdog 22 → 24，另加载纯计算的 native_idle，model-worker 仍为 18。各角色重依赖清单不变。

**回退**　依次撤销 `52cbf97`、`651dc8b`、`f40c070`，保留 `c8652f1` 的行为测试。先停新派发，按 owner、实例、租约和执行 ID 核对续期、借用及排空状态，避免提前释放。下一批为 [R5g](#r5g)。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 与 Node 22.23.2，未安装依赖。差异检查和 Ruff 通过，pytest 2,166 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，279.35 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 和分块提示。未改页面交互，未运行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。

### R5g 实施记录（2026-12-21）

起点 `990ca22`。按第 4 节运行 Drive 迁移、治理和加密隔离专项，分步结果如下。

| 提交 | 变更及验证 |
|---|---|
| `19f77f4` | 在原实现上增加 [R4a](../../tests/gpu/test_drive_account_migration_r4a.py) 三项，分别验证三份整数解析、预演到期和租约续期接管、extended 独立导入。保留原有整数输入断言，补充传输和目标清理预演、上传租约和工作区锁的默认时长断言。专项 126 通过，补充断言涉及的 3 项复跑通过。 |
| `a97c5d2` | [共享规则](../../api/app/gpu/drive_account_migration_rules.py) 提供 `parse_nonnegative_int`，替代 migration、extended、staging 的三份实现，复制、上传、切流与两侧清理直接导入。22 组输入分别对照三份旧实现，返回值或异常类型 66/66 一致。新增规则模块的子进程隔离测试，专项 127 通过。 |
| `ade7d7d` | 统一预演默认值 900 秒和作业租约默认值 120 秒，顶层服务仍提供两个同名常量。工作区写锁的 120.0 秒独立保留在 upload。专项 127 通过。 |
| `c90eeec` → `0a03445` | 独立修复既有循环导入，新增 copy 和 cutover 子进程用例。修复前单跑 R4a 的 `-k standalone_subprocess` 为 7 通过、2 失败。修复后专项 129 通过，0 失败、0 跳过。 |

**独立导入**　在修改 Drive 代码之前，逐个启动子进程导入 `drive_account_migration*.py`，12 个模块中 10 个成功。[copy](../../api/app/gpu/drive_account_migration_copy.py) 与 [cutover](../../api/app/gpu/drive_account_migration_cutover.py) 在初始化时导入顶层服务，顶层服务又分别尝试读取尚未定义的 `prepare_job_keys` 与 `accept_migration_job`。现在二者仅在函数内导入所需服务，顶层命令入口保持不变。复测含新增规则的 13 个模块全部成功。规则仅依赖标准库，未加载 ORM、Drive 客户端或加密服务。worker、watchdog、model-worker 空队列探针与 R5f 一致。

**时序与恢复**　今后调整默认预演有效期只需修改规则模块，原先需同步 migration、controls 和 target cleanup。租约在第 90 秒续期，第 209 秒拒绝抢占，第 210 秒允许接管并拒绝旧执行器续租。保留加密配置及版本漂移检查原有导入时机。[R4b](../../tests/gpu/test_drive_account_migration_r4b.py) 覆盖断点恢复、物理账号不符时不消费切流快照、更正账号后继续切流。对照起点，排除已收敛的解析函数，归一化迁移服务导入和规则名称后，196 个顶层函数和类的语法树一致。

**回退**　先停新派发，核对 owner、物理账号、作业、租约代次、目标 ID、已确认偏移、检查点和切流提交状态。若需整批回退，依次撤销 `0a03445`、`c90eeec`、`ade7d7d`、`a97c5d2`，保留 `19f77f4`。前两步会恢复旧的独立导入故障。代码回退不撤销已写入的远端数据。下一步评估可选的 [R5h](#r5h)，再推进 [R5i](#r5i)。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 与 Node 22.23.2，未安装依赖。差异检查和 Ruff 通过，pytest 2,172 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，273.27 秒。Web 契约 6/6，Node 356 通过、0 失败、0 跳过，构建成功，保留既有 CJS 和分块提示。未改页面交互，未运行 `verify_offline.py`，未连接真实 Drive、Colab 或 GPU。

### R5h 实施记录（2026-12-21）

起点 `c96da33`，自审计快照 `b10a8f3` 起 Web 目录无变化。按第 4 节运行 Web 契约和五个测试文件，契约各次均为 6/6。

| 提交 | 变更及专项结果 |
|---|---|
| `f053bc7` | [跨模块用例](../../web/tests/api-client-and-reverse.contract.test.mjs) 在同一份打包代码中核对 `ApiError` 和反推提交函数的身份。旧入口遇到概览 404 后启用降级，反推模块收到 401 后清除令牌、重置降级并只发一次过期事件。原实现 47/47 通过。 |
| `ce96760` | [gpu-api.ts](../../web/src/lib/gpu-api.ts) 收回 6 个新增导出，专项 47/47 通过。保留内部请求依赖、`registerLogoutCleanup(resetLegacyOverviewFallback)` 和原有源码契约检查。 |
| `f555272` | [旧调用方编译用例](../../web/tests/gpu-api-compat.ts) 复现 R2a 后的返回类型变化，专项 47 通过、1 失败。单独编译相同调用，`c1a5b90` 通过，`c96da33` 报 TS2339，推断得到的 `ReverseJobRecord` 缺少 `progress`。 |
| `a5df88d` | 独立修复旧入口的 `createReverseJob` 类型。使用 TypeScript 实例化表达式将返回值恢复为 `Promise<GpuJob>`，继续引用同一个请求函数。专项 48/48 通过。 |

**导出范围**　生产、测试、脚本与配置中均未发现从旧入口使用这 6 个名称的调用方。仓外调用无法排除。若依赖 R2a 新增的转发，`API_BASE`、`apiPost`、`apiWrite`、`registerLogoutCleanup` 改从 [api-client.ts](../../web/src/lib/api-client.ts) 导入，`ReverseJobRecord`、`ReverseNativeSession` 和需要显式泛型参数的 `createReverseJob<T>` 改从 [reverse-api.ts](../../web/src/lib/reverse-api.ts) 导入。原有调用方读取反推任务进度时，修复前需要显式指定结果类型，修复后可直接读取 `job.progress`。调整反推请求仍只需修改反推模块。

**静态对照**　用 TypeScript 5.9.3 读取基线和当前版本的模块导出并解析别名，按名称、值与类型分类比较。旧入口从 323 个名称回到基线的 317 个，含 148 个值和 170 个类型，`ApiError` 同属两类。按 Web 项目编译选项生成临时双向赋值检查，四个泛型接口使用相同类型参数，另测两个带默认参数的接口，合计 640 项，零诊断。`getReverseNativeSession` 的内联返回结构与命名类型等价。对照起点，用相同依赖分别构建，两版 67 个产物逐文件相同。

**回退演练**　在临时目录从 `a5df88d` 分别反向应用补丁。只撤销 `ce96760` 即可恢复 6 个转发，专项 48/48 通过。整批回退依次撤销 `a5df88d`、`f555272`、`ce96760`，保留 `f053bc7` 的行为测试，专项 47/47 通过。两次契约均为 6/6。整批回退后 `gpu-api.ts` 与起点逐字节一致，也会恢复上述编译问题。本批未改变在途作业、请求协议或远端状态。下一步为 [R5i](#r5i)。

**完整离线验证**　按第 4 节命令，复用 Python 3.12.16 与 Node 22.23.2，未安装依赖。差异检查和 Ruff 通过，pytest 2,172 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，280.76 秒。Web 契约 6/6，Node 358 通过、0 失败、0 跳过，较起点新增上述两项。构建成功，保留既有 CJS 和分块提示。未改页面交互、查询或轮询逻辑，未运行 `verify_offline.py` 或真机验证。

### R5i 实施记录（2026-12-21）

从 `40a784e` 开始。R5i 只修改文档与测试，最后一个影响规模统计的提交为 `ac1dbdd`。使用隔离数据库、本机模拟服务及既有依赖，未安装软件或连接真实 Drive、Colab、GPU。

| 提交 | 变更及验证 |
|---|---|
| `03a8802` | 补全 [CLI 速查表](../AGENT_CLI.md#3-常用命令速查) 中固定提示词、预设、工作流、存储和 Key 管理等示例。原有工作流动作测试保留，将文档字符串断言改成独立的 [63 条命令解析检查](../../tests/test_client_audit_fixes.py)，另增 [MCP 中继脱敏测试](../../tests/test_mcp_server.py)。四个客户端测试文件 56/56。 |
| `ac1dbdd` | [远端分发](../../tests/gpu/test_remote_distribution.py) 新增缺少可选模块用例。[Native 冷启动](../../tests/gpu/test_native_mountless_boot.py) 追加四个生成脚本编译检查。[迁移中继](../../tests/gpu/test_drive_account_migration_phase3.py) 加强独立运行验证。分发 38 项及迁移 Phase3 8 项全部通过。 |

#### 公开入口与进程

- **HTTP / Web**　对照 `b10a8f3`，分别挂载 Native router 和主应用，按键排序比较实际操作、依赖、处理函数中的管理员检查及完整 OpenAPI，结果相同。独立挂载 56 项均需登录，其中 21 项检查管理员。主应用另有 18 项 outputs 操作，无重复。重跑 R5h 的基线对照，317 个导出名一致，640 项双向类型检查无诊断，Web 专项 48/48。旧入口反推结果、跨模块异常身份及退出重置均通过。
- **CLI**　根项目和客户端的四项脚本声明一致。解析器有 90 个叶命令（别名去重），除单独处理的 `config` 和 `mcp` 外，15 个顶层名称含别名均与分发表匹配。用本机模拟作业接口分别运行 `ccs`、`studio-cli`，完成返回 0，失败、取消与等待超时返回 1，缺参数返回 2。业务结果可直接解析为 JSON，进度写入 stderr，静默模式不输出进度，超时给出原任务的续等命令。速查表仅解析参数，未执行真实写入或付费任务。
- **Agent MCP**　按 [MCP 清单](../AGENT_MCP.md#4-mcp-tools--resources--prompts-速查) 核对名称。对照 `c1a5b90`，逐组逐档比较注册结果、参数 schema、权限标注、资源与 Prompt 定义，12 组一致。33 个处理函数均返回 `CallToolResult`，未单独声明输出 schema。实际启动 `ccs-mcp`、`ccs mcp`、`studio-mcp`，以 admin / all 连接 stdio，三者均返回相同的 33 个工具、7 个资源与 4 个 Prompt，逐个读取 Prompt 并调用模拟中继状态。行为回归覆盖超时续等、缩略图、文本与结构化结果内的访问码和 URL 脱敏，以及超过 53 位的种子。未对全部写操作逐个执行真机验证。

| 工具组 | readonly | generate | admin |
|---|---:|---:|---:|
| generate | 11 | 16 | 17 |
| native | 6 | 8 | 14 |
| onboarding | 5 | 5 | 7 |
| all（共享工具去重） | 19 | 24 | 33 |

- **Python**　`app.cli`、`app.agent_client`、`app.mcp_server` 分别有 3、8、15 个非私有名称，均直接引用独立客户端的同一对象。按迁移模块定义、顶层服务可见的非私有函数统计，基线 54 个签名全部保留，R4 增加目标暂存清理预演与执行，R5g 增加共享解析函数 `parse_nonnegative_int`，共 57 个。仓外对已删内部别名的直接依赖无法排除。
- **进程与插件**　复用 [角色探针](../../tests/test_worker_roles.py)，空队列单轮 worker、watchdog、model-worker 分别加载 67、24、18 个 GPU 模块，均未加载 Drive 加密迁移与账号迁移执行服务。只有 worker 加载完整调度器。独立调用 watchdog 的推进与取消路径，首次创建、再次复用同一调度器。插件配置和加载代码与基线一致，未命中 allowlist 时未调用导入。命中后按 `selected.module`、`selected.entrypoint` 读取无参工厂，拒绝不可调用、版本不符及缺少生命周期方法的实现。

#### 远端分发与规模

精简、非精简、显式 local 和 Native 默认模式按第 2 节清单核对。旧目录缺少同步与加密模块时可生成普通启动包，要求交钥时缺少 `drive_crypto.py` 会在打包时拒绝。验证了二次复制、probe、watchdog、状态扩展、启动保护脚本、持久目录恢复、重新取钥和拒绝明文回退。反推、打标和模型传输按各自文件集独立启动。迁移中继引导和 worker 均在临时目录使用 `python -S`，仅显式加入第三方依赖目录，确认找不到 `app`，下发的 Python 文件只有中继 worker 和加密模块。模拟源端读取后完成暂存，检查一次性凭据未落盘。

按[规模复测脚本](./REFACTORING_ROADMAP.md#规模复测)分别读取三次提交。R5 改动 34 个产品文件，净减 219 行，测试净增 476 行。相对重构基线，产品净增 2,219 行，≥ 2,000 行产品文件减少 3 个，合计减少 15,382 行。脚本与构建配置 10,158 行、数据库迁移 1,672 行均不变。

仍有四个文件超过 5,000 行。`runtime_worker.py`（5,310）和 `native_drive_sync.py`（5,578）保留独立分发与旧目录恢复能力。`native_workspace.py`（5,635）的工作区 I/O、`gpu.module.css`（9,386）的全局样式另行规划。迁移复制与切流编排、Web API 的剩余拆分也留待后续评估。

#### 变更场景与回退演练

从上至下为本次在临时目录演练的顺序。按各行从左到右反向应用提交，保留仍适用的行为测试。只回退单项时按对应批次记录选择，避免连带撤销独立修复。

| 批次 | 同一场景在修改前后涉及的入口 | 演练撤销顺序 |
|---|---|---|
| R5i | 校验 CLI 示例从查找动作字符串改为解析整张速查表，远端中继从继承安装环境改为隔离验证。无产品变更 | `ac1dbdd` → `03a8802` |
| R5h | 读取反推进度原需手动指定结果类型，现由旧入口提供 `GpuJob`。去除 6 个额外转发，新模块保留原导出 | `a5df88d` → `f555272` → `ce96760` |
| R5g | 预演 TTL 从三处默认值收敛至 rules，整数解析和作业租约也由此共享。保留独立工作区锁与切流前物理账号复核 | `0a03445` → `c90eeec` → `ade7d7d` → `a97c5d2` |
| R5f | 变更身份字段原要同步 scheduler core 和 keepalive，现只改租约规则。移除健康、保活和排空别名，保留锁内复核和回调注入 | `52cbf97` → `651dc8b` → `f40c070` |
| R5e | 反推识别从重复判定和间接导入收敛至 core，调度器 9 项导出不变 | `a6d73c8` → `c9ecca3` |
| R5d | 路径校验和缓存失效从工作区的 39 个绑定迁往 rules 与 cache，工作区继续注入刷新函数 | `de17143` → `699724e` → `0df6822` |
| R5c | 取消后核对暂存用量从 copy 转发改为直接测试 staging，删除 21 个闲置导入，保留复制编排及两侧清理授权 | `ca5eee1` |
| R5b | 清理存储的 HTTP 替身从父路由迁到 helper，删除 58 个绑定，保留 router 与遥测入口 | `eed6e4d` → `bda7650` |
| R5a | 源端授权提示从重复分支收敛到下载暂停处，回读独立处理。借用客户端从三份上下文类改用标准库，保留自建客户端关闭逻辑 | `06f6fa5` → `72fc541` → `21527b9` → `43a56f3` |

24 个补丁均能反向应用，`api/` 与 `web/src/` 的产品源码逐文件对照 `b10a8f3` 一致。回退副本运行 R3a–R3d、R4a、R4b 与进程角色测试 181/181，Web 专项 47/47。只在副本执行，未回退当前分支。完整撤销会恢复末次 401 误分类、copy 与 cutover 独立导入失败、反推结果类型缺失。演练配套撤销对应复现测试，实际排障应保留失败证据。

涉及在途操作先停新派发，按第 5 节核对 owner、物理账号、作业、租约代次、执行 ID、目标对象、确认偏移、检查点、切流状态及 CU 归属。代码回退不会更新已有远端目录或撤销已提交的云端操作，禁止盲目重放和提前释放。

#### 最终离线结果

按第 4 节复用 Python 3.12.16、Node 22.23.2。R5i 指定专项由起点 108 项增至 111 项，远端分发专项 38 项，扩展回归 404 项，全部通过。各组有交集，未相加。Ruff 0 错误，pytest 2,175 通过、0 失败、0 跳过，另有 3 个子测试通过、19 条既有弃用警告，278.14 秒。Web 契约 6/6，Node 358 通过、0 失败、0 跳过，构建成功，仍有 CJS 与大分块提示。未改页面、轮询或生产进程导入，未运行页面交互与真机验收。

工作区与 R5 增量（`git diff --check b10a8f3..HEAD`）检查通过。额外从 `c1a5b90` 比较有 4 处文件末尾空行提示，均已存在于 `b10a8f3`，涉及 Native 父路由、create 路由、R3a 与 R3b 测试。本批未混入格式清理。R5 至此收尾。
