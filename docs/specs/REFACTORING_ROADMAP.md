# Colab GPU Studio 渐进式重构主线

> 更新于 2026-12-21 · 代码基线 `c1a5b90` · **R1 至 R5 已完成离线验收**
>
> **收尾结果**　[规模对照和回退演练](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) 已记录。远端脚本保留独立分发能力，后续拆分另行评估。
>
> 本文同时记录范围、顺序和验收进度。已有功能规范仍定义业务行为。出现冲突时先记录差异，把行为变更单独评审。

## 1. 这一轮要解决什么

让一个业务规则只在一个地方维护。调整 Native 配置时，只需要理解配置路由、配置服务及其测试。调整实例空闲时间时，列表展示、续期与后台回收共用一套计算规则。增加一种 Drive 传输方式时，不能顺带改变切流和删除条件。

日常修复、数据安全问题和兼容性修复继续进行，单独提交。涉及下表热点的大型新功能优先排在对应边界稳定之后。保持现有单体部署和进程分工，本轮不切换框架、不拆微服务、不改数据库结构、磁盘格式或公开协议。

### 起点与衡量方式

| 基线指标 | 数值 | 如何使用 |
| --- | ---: | --- |
| 产品代码 | 335,333 行 | 后端 188,787，Web 133,934，客户端 12,612 |
| 测试 / 脚本与构建配置 / 数据库迁移 | 107,196 / 10,158 / 1,672 行 | 分开跟踪，新增回归测试不计入产品增长 |
| ≥ 2,000 行的产品文件 | 46 个，共 149,264 行 | 占产品代码 44.5%，逐个判断职责和修改频率 |
| ≥ 5,000 行的产品文件 | 5 个 | 涉及远端分发的脚本需先验证打包边界 |

从 `7b47f44` 到 `02e7f8e` 的 395 次主线提交中，`gpu-api.ts` 被改动 81 次、`App.tsx` 75 次、`gpu.module.css` 70 次、`scheduler.py` 60 次、`native.py` 58 次、`native_routes.py` 55 次。提交次数用来选拆分对象，无法单独证明缺陷率或开发耗时。

每批记录涉及的产品文件数、原文件和新模块行数、外部调用方、依赖方向及专项测试。**验收看改动能否局部完成**。选择一个真实变更或已有回归场景，列出以前和现在需要理解、修改的模块。若拆完仍需同步改两份规则、增加循环导入或依赖一组隐式共享状态，这一批尚未完成。新文件超过 1,500 行时说明保留理由或下一处可拆边界，作为评审提示。保留有分发约束的单文件并记录例外，避免为了数字切碎函数或压缩代码。

## 2. 实施顺序与进度

按表自上而下推进。每个编号可以包含多次独立提交，每次只迁移一组行为。完成一项就在本表更新状态，并在第 6 节追加证据和下一步。

| 批次 | 状态 | 工作范围 | 完成条件 |
| --- | --- | --- | --- |
| R0 基线 | 已完成 | 记录规模、离线测试和既有失败，识别直接读源码的测试 | 有可复跑的完整基线，失败与环境限制逐项列明 |
| R1a 配置路由 | 已完成 | 从 `native_routes.py` 迁出 setup 四个操作 | 旧入口可用、四项操作各注册一次、权限及响应一致 |
| R1b 空闲截止时间 | 已完成 | 从 `native.py` 提取计算规则 | 续期、读取、重启和回收结果一致，写入仍受原锁保护 |
| R2 Web | 已完成（R2a/R2b/R2c） | 分离请求基础设施、业务 API、页面轮询和样式 | 一个功能可独立修改，不再同时改三个全局文件 |
| R3 Native 与调度 | 已完成（R3a/R3b/R3c/R3d） | 拆工作区、准入、租约保护和调度决策 | 每个决策有单独测试，未增加重复分配、扣费或提前释放路径 |
| R4 Drive 与远端执行 | 已完成（R4a/R4b/R4c） | 拆迁移复制、命令、清理职责，核验远端脚本依赖 | 中断可恢复，清理仍需独立确认，远端产物可独立加载 |
| R5 收尾 | 已完成（R5a 至 R5i） | 清理已无调用方的内部转发、重复实现和失效测试 | 完整回归通过或既有例外有记录，提交前后对照和保留清单齐全 |

**通用做法**　先用现有公开入口锁定成功、拒绝、失败和重试行为。随后移动实现，保留原入口转发，再逐步迁移内部使用方。把新增测试和实现移动分开提交，方便审核与回退。避免在移动代码时混入格式化、依赖升级或策略调整。

## 3. 首批实施卡

### R1a　先迁四个配置操作

[原路由](../../api/app/native_routes.py) 中的四个处理函数都调用 [native_config](../../api/app/gpu/native_config.py)，[设置向导](../../web/src/components/NativeSetupWizard.tsx) 直接访问这些路径。这里不涉及任务分配，适合作为首批。

1. **先补测试**。在 [test_native_setup.py](../../tests/test_native_setup.py) 复用临时数据库和模拟诊断。检查 `/api/gpu/native/setup` 的 GET、PUT、DELETE 和 `/api/gpu/native/setup/diagnose` 的 POST。逐一核对方法、路径、状态码、响应字段、管理员校验、成功响应的 `Cache-Control: no-store` 及凭据脱敏。保留诊断空请求体、连接模式和 SSH 中继状态的传递。遍历应用路由（含子路由）检查重复注册，单看 OpenAPI 会漏掉被覆盖的重复项。
2. **再移动实现**。建议新建 `api/app/native_setup_routes.py`，子路由仅声明相对路径。由原 `native_routes.router` 统一挂载一次，保留现有前缀、函数名和操作 ID。继续使用 `current_user`、`admin` 和会话用户 ID。保留异步诊断的线程切换。
3. **控制范围**。保持 [main.py](../../api/app/main.py) 和独立挂载原 router 的测试入口不变。配置加密、缓存、启动准入、API 密钥管理及前端均留在原处。子路由不反向导入父路由。
4. **验收**。运行第 5 节专项测试，比较拆分前后四项 OpenAPI 操作与真实请求结果。增加一个配置校验用例应只涉及配置服务与该组测试。回退时撤销路由移动提交，保留对旧入口同样成立的测试。

### R1b　分离时间计算和受锁保护的写入

从 [native.py](../../api/app/gpu/native.py) 的 `effective_idle_deadline` 提取纯计算函数，建议放在 `gpu/native_idle.py`。第一步把配置、仓储读取及回退顺序留在调用层，按需传入已经解析的分钟数。保留原函数签名，检查 [instances.py](../../api/app/gpu/instances.py)、[repository.py](../../api/app/gpu/repository.py) 和 [native_restart.py](../../api/app/gpu/native_restart.py) 三处调用。

| 用例 | 必须保持的行为 |
| --- | --- |
| 租约未就绪、启动失败或已进入不可用状态 | 返回空值，不能凭空生成回收时间 |
| 租约、实例、启动任务、所属任务、系统配置同时给出时长 | 按现有顺序回退，跳过布尔值、非有限数和非正时长，查询按 owner 隔离 |
| 最后忙碌和写入时间不同，有手动延长和硬期限 | 取较晚活动时间加空闲时长，与手动延长取较晚值，再受最早有效硬期限限制 |
| 没有有效活动时间 | 仍可单独使用有效延长时间，两者都缺失则返回空值 |
| 实例已转移、手动停机、排空中或截止时间差不足一秒 | 保留原有实例写入保护，分别断言返回值、租约补丁和实例写入次数 |

`sync_idle_deadline` 仍由持有 `dispatch_lock` 的调用方执行。测试固定时钟，比较新旧结果及数据库写入。不要把纯计算和续期、看门狗释放策略合并到同一次改动中。

## 4. 后续边界与专项验收

### R2　Web 按业务拆分

- **R2a 请求层**。先梳理 [gpu-api.ts](../../web/src/lib/gpu-api.ts) 的 `apiFetch`、错误封装、会话与退出时重置降级状态的关系。抽出单向依赖的请求模块，再以反推接口为首组试点。现有调用可从旧入口导入，新业务模块直接依赖请求层。避免“旧入口重新导出业务模块，业务模块又导入旧入口”的环。比对请求 URL、参数、凭据、取消、超时和错误码。
- **R2b 页面状态**。从 [App.tsx](../../web/src/App.tsx) 提取概览轮询，再分别迁移详情刷新与历史分页。保留旧后端降级、会话切换清理、请求取消和过期响应丢弃。验证快速切页不会重复轮询或用旧账号数据覆盖新会话。
- **R2c 样式**。从 [gpu.module.css](../../web/src/gpu.module.css) 选一个独立面板开始，先列出共用类、主题变量和媒体查询。将该面板专用样式移到相邻 CSS Module，核对桌面、移动端、深浅主题及弹窗滚动。全局样式只保留共享部分。
- **验收**。重点跑 `gpu-api.contract`、`oidc-auth`、`overview-history-pagination`、`compute-layout`、`mobile-ui-fixes` 对应的 Web 测试。部分测试直接读取源文件，先补等价的请求、DOM 或交互断言，再迁移路径相关断言。保留确有价值的架构检查，禁止靠删除断言或留空壳字符串通过测试。

### R3　Native 生命周期与调度

| 顺序 | 先拆什么 | 留在哪一层 | 重点回归 |
| --- | --- | --- | --- |
| R3a | [工作区](../../api/app/gpu/native_workspace.py) 的路径校验、插件匹配与依赖提取，再分离缓存失效 | Drive 连接、写锁续约和离线写入仍由工作区服务管理 | `test_native_workspace.py`、`test_drive_encrypted_workspace.py`，账号切换和缓存过期 |
| R3b | 按 workspace、workflows、create 逐组迁移 HTTP 路由，再分离准入判定 | 复用 `native_admission.py` 已有 SSH 资格检查，事务、重读及写入顺序保留在协调函数 | `test_native_create.py`、`test_native_ssh.py`、`test_native_external_adoption.py`，并发启动与重复提交 |
| R3c | 将保活、健康判断和停机排空分批隔离 | 最终释放前按 owner 重读租约，只有排空返回 `allow` 才允许释放，`wait` 延后，`quarantined` 保持隔离 | `test_native_stop_drain.py`、`test_native_health_alerts.py`、`test_worker_roles.py` |
| R3d | [Scheduler](../../api/app/gpu/scheduler.py) 先拆规格选择、分配重试判断，再处理执行与清理 | 沿用现有 `scheduler_*` 分工及注入的时钟、工厂。每次 tick 的持久化边界不变，不扩大调度锁范围，外部 I/O 仍在锁外执行 | `test_v020_scheduler.py`、`test_allocation_retry.py`、`test_ccu_reconciliation.py`，覆盖分配结果未知、进程重启及重复清理 |

涉及状态机时，逐例列出初态、输入、落库结果、外部调用次数及重试后的终态。不同业务对终态的定义分别保留。持续遵守 [CU 账务与熔断](../CU_ACCOUNTING_AND_FUSES.md)、[自动恢复](./GPU_AUTO_RECOVERY.md) 与 [控制面内存优化约束](./CONTROL_PLANE_MEMORY_OPTIMIZATION_IMPLEMENTATION.md)。

### R4　Drive 和远端脚本

1. **R4a 复制与控制**。在 [迁移复制模块](../../api/app/gpu/drive_account_migration_copy.py) 先分离本地暂存与预算检查、断点上传，再逐个迁出暂停、恢复、重试、取消。盘点已有 `drive_account_migration_*` 的调用关系，区分未切流的目标残留清理与切流后的源端回收。复用现有服务，不合并两者的授权条件。
2. **R4b 失败恢复**。用模拟 Drive 覆盖传输中断、凭据失效、同一幂等键重放、版本冲突、源文件变化和错误账号。核对复制对象、检查点、事务提交与清理清单。物理盘与算力委托分别解析，默认保留源件。永久删除继续绑定已确认的作业、账号和文件清单。跑 `tests/gpu/test_drive_account_migration_*.py`、`tests/test_drive_storage_governance.py`、加密故障注入及 Web 迁移向导测试。
3. **R4c 远端执行**。[mcp.py](../../api/app/gpu/mcp.py) 会读取并传输脚本源码，[native_runtime.py](../../api/app/gpu/native_runtime.py) 也会复制脚本。先核对各启动入口的文件清单，在不含仓库源码的临时目录验证导入和启动，再决定是否拆 `runtime_worker.py` 与 `native_drive_sync.py`。检查启动、恢复和清理路径，运行 `test_native_bootstrap_artifacts.py`、`test_native_mountless_boot.py` 与 `test_native_drive_sync.py`。无法保证独立分发时保留原文件，记录理由。

专项规范见 [跨账号迁移](./GOOGLE_DRIVE_CROSS_ACCOUNT_MIGRATION.md)、[客户端加密](./DRIVE_CLIENT_SIDE_ENCRYPTION.md)、[Drive 同步](./NATIVE_COMFYUI_DRIVE_API_SYNC.md) 和 [运行时协议](../RUNTIME_PROTOCOL.md)。保持流式处理和资源上限，测试及日志不得记录真实凭据、密钥或用户文件内容。

### R5　收尾与回退

- 检查 HTTP、Web、CLI、MCP、后台进程、动态导入、测试替身和远端打包入口。确认无内部调用后再移除临时转发。公开兼容入口继续保留。对照 [CLI](../AGENT_CLI.md) 与 [MCP](../AGENT_MCP.md) 验证命令、工具名称、参数和输出。
- 在同一环境复跑完整基线，记录新旧热点、已移除的重复规则、未拆文件及原因。出现新增失败、越权、重复外部操作或提前释放时，停止推进受影响的批次，保留复现测试，按依赖逆序撤销相关实现提交，复跑专项与完整验证。
- 代码回退无法撤销已发生的云端操作。若涉及在途任务，先停止派发新任务，按作业记录核对远端对象、租约和检查点。不得用重复提交、清空数据库、直接释放实例或删除源件来恢复状态。

## 5. 可复跑的验证

在仓库根目录执行。R0 先在基线代码上跑一次完整离线验证。每次提交跑相关专项，每个批次结束再跑完整验证。记录提交、环境、通过 / 失败 / 跳过数及原因。基线已有失败单独跟踪；若影响本批结论，先定位或补充可独立验证的用例。

### R1 快速检查

已安装测试依赖时可直接使用项目虚拟环境。以下命令只覆盖首批相关行为。

```bash
.venv/bin/python -m pytest -q tests/test_native_setup.py tests/test_standalone_release.py \
  tests/gpu/test_instance_renewal.py \
  tests/test_native_comfy.py::test_native_idle_deadline_syncs_on_writes_busy_and_restart \
  tests/test_native_comfy.py::test_native_idle_deadline_read_fallback_and_skip_clock_bump \
  tests/test_native_comfy.py::test_watchdog_cleans_unprotected_native_lease_even_with_future_idle_deadline
(cd web && node --test tests/native-setup.test.mjs tests/gpu-api.contract.test.mjs \
  tests/overview-history-pagination.test.mjs tests/instance-renewal.test.mjs)
```

### 完整离线验证

对齐 [CI 的测试任务](../../.github/workflows/ci.yml)，使用 Python 3.12、Node 22 和隔离测试库。依赖安装可能需要联网。直接执行下列命令即可验证，手动触发整个 CI 还会构建并推送镜像。

```bash
uv sync --locked --extra test
npm --prefix web ci
uv run --no-sync ruff check api packages/studio-client/src tests
uv run --no-sync pytest -q
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

页面交互变更另跑 `uv run --no-sync python scripts/verify_offline.py`，补充受影响页面的桌面和移动端检查。涉及查询、轮询或进程导入时，按控制面内存优化记录复测对应场景。离线通过与真机验收分别记录，既往真机结果不能代替本次验证。

### 规模复测

将首行的 `HEAD` 换为 `02e7f8e` 可复现初始统计。按 Git 提交内的物理行计数，含注释和空行，排除文档、词库、锁文件和未跟踪产物。若新增语言或移动目录，同步调整口径并重算对照组。

```bash
python3 - HEAD <<'PY'
import collections, pathlib, subprocess, sys

rev = sys.argv[1]
def git(*args):
    return subprocess.check_output(["git", *args])

groups = collections.Counter()
product = {}
for name in git("ls-tree", "-r", "--name-only", rev).decode().splitlines():
    if name.startswith("docs/") or name == "web/src/data/builtin-prompts.ts":
        continue
    if pathlib.Path(name).suffix not in {".py", ".ts", ".tsx", ".css", ".mjs", ".js", ".sh", ".html"}:
        continue
    if name.startswith(("tests/", "web/tests/")):
        group = "tests"
    elif name.startswith("migrations/"):
        group = "migrations"
    elif name.startswith(("api/", "web/src/", "packages/")) or name == "web/index.html":
        group = "product"
    else:
        group = "tools"
    data = git("show", f"{rev}:{name}")
    lines = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
    groups[group] += lines
    if group == "product":
        product[name] = lines
print(git("rev-parse", "--short", rev).decode().strip(), dict(groups), sum(groups.values()))
for limit in (1000, 2000, 3000, 5000):
    sizes = [n for n in product.values() if n >= limit]
    print(">=", limit, len(sizes), sum(sizes))
PY
```

## 6. 实施记录

| 日期 / 基线 | 批次 | 已验证 | 未完成 / 下一步 |
| --- | --- | --- | --- |
| 2026-12-20 · `02e7f8e` | R0 | 规模已复测。Python 3.12.16 首批专项 17 通过，1 条 Starlette TestClient 弃用警告。Node 22.23.2 专项 37 通过 | 尚未跑完整离线基线或实施拆分。先补完整结果，再开始 R1a 契约测试 |
| 2026-12-20 · `c1a5b90` | R0 | 规模复测与 `02e7f8e` 一致；ruff 0 错；pytest 1957 通过 / 1 偶发失败（已定位为 `MockDriveV3` 测试替身缺陷）；Web `test:contract` 6/6、`node --test` 333/333、`vite build` 全部通过；已完成直接读源码测试盘点 | R0 已完成。下一步开始 R1a，首个代码改动只补 `tests/test_native_setup.py` 契约测试 |
| 2026-12-20 · `1cbb1e4` | R1a | 新增 5 项 setup 路由契约与去重测试（`581ff01`）；迁出 `api/app/native_setup_routes.py`（`1cbb1e4`）；OpenAPI 四项操作完全一致；R1 专项后端 67/67、Web 37/37；全量离线 ruff 0 错、pytest 1,962/1,963（1 项同源 `MockDriveV3` 偶发，单文件 11/11 通过）、Web 全量通过 | R1a 已完成。下一步进入 R1b，先补 `effective_idle_deadline` 与 `sync_idle_deadline` 契约测试 |
| 2026-12-20 · `2312d67` | R1b | 先单独修复 `MockDriveV3:947` 偶发问题（`dbb0319`）；新增 19 项固定时钟空闲截止契约测试（`6bc4722`）；提取纯标准库模块 `api/app/gpu/native_idle.py`（`2312d67`）；R1b 专项后端 50/50、Web 37/37；全量离线 ruff 0 错、pytest **1,987/1,987 全绿**、Web `test:contract` 6/6、`node --test` 333/333、`vite build` 全部通过 | R1b 已完成（R1 全部收官）。下一步进入 R2a，梳理 `gpu-api.ts` 请求层并抽离单向请求模块 |
| 2026-12-20 · `1f39a57` | R2a | 先补 8 项请求层与反推接口基线契约测试（`bbb8ec9`）；抽离零依赖请求层 `web/src/lib/api-client.ts`（含退出清理注册钩子 `registerLogoutCleanup`）、将 `RateSource` 归属叶子模块 `web/src/lib/rate-format.ts`、迁出反推试点 `web/src/lib/reverse-api.ts` 并迁移 8 处反推/OIDC 调用方（`4105b4e`）；补 3 项独立模块等价与无环依赖测试（`1f39a57`）；R2a 专项 Web 60/60、全量离线 ruff 0 错、pytest **1,987/1,987**、Web `test:contract` 6/6、`node --test` **344/344**、`tsc -b && vite build` 全部通过 | R2a 已完成。下一步进入 R2b，从 `App.tsx` 提取概览轮询与详情刷新状态 |
| 2026-12-20 · `09911ab` | R2b | 先补 3 项 JSDOM 挂载运行时测试锁定 `useSmartPoll`、`InstanceCenter` 与 `TasksPanel` 分页行为（`e03e58c`）；从 `App.tsx` 抽出 `useMonitorOverview.ts` 与 `useJobDetailPoll.ts` 并补会话切换清理与快速切页不重复轮询验证（`d5bdf7c`）；从 `JobsPage.tsx` 与 `InstanceCenter.tsx` 抽出共用分页钩子 `useCursorHistory.ts`（`09911ab`）；R2b 专项 Web 79/79、全量离线 ruff 0 错、pytest **1,987/1,987**、Web `test:contract` 6/6、`node --test` **350/350**、`tsc -b && vite build` 全部通过 | R2b 已完成。下一步进入 R2c，从 `gpu.module.css` 选独立面板迁出相邻 CSS Module |
| 2026-12-20 · `0b6eee7` | R2c | 先补 5 项 JSDOM 挂载与样式契约测试锁定模型库面板、添加/设置弹窗及详情抽屉的类名与滚动锁（`0831b95`）；从 `gpu.module.css` 迁出模型库家族 87 个专用类（-949 行）至 4 个相邻 CSS Module 并修复 `.modelTransferBanner` 未定义 `var(--surface)`（`9d32a77`）；补 1 项 CSS Module 隔离、主题变量与级联顺序守护测试（`0b6eee7`）；R2c 专项 Web 90/90、Playwright 桌面/移动/深浅主题与弹窗/抽屉滚动实测全过、`scripts/verify_offline.py` 全量离线（ruff 0 错、pytest **1,987/1,987**、`test:contract` 6/6、`node --test` **356/356**、`vite build`、`offline_browser_check` 72 屏 0 错 0 溢出）全部通过 | R2c 已完成（R2 全部收官）。下一步进入 R3a，拆 `native_workspace.py` 路径校验、插件匹配与依赖提取 |
| 2026-12-20 · `2efaa1c` | R3a | 先补 68 项基线契约测试锁定路径校验、插件匹配、依赖提取及账号切换/TTL/在途失效缓存语义（`954a060`）；提取纯规则与依赖分析模块 `api/app/gpu/native_workspace_rules.py` 并迁移 `drive_account_migration_extended.py`（`1904d2e`）；提取零重依赖缓存与失效模块 `api/app/gpu/native_workspace_cache.py` 并解耦 4 个仅读/清缓存的后端调用方（`043f39e`）；补 4 项独立模块等价与子进程单向导入隔离守护（`2efaa1c`）；R3a 专项后端 138/138、全量离线 ruff 0 错、pytest **2,059/2,059**、Web `test:contract` 6/6、`node --test` 356/356、`tsc -b && vite build` 全部通过 | R3a 已完成。下一步进入 R3b，按 workspace、workflows、create 逐组迁移 `native_routes.py` HTTP 路由并分离准入判定 |
| 2026-12-20 · `9cfc249` | R3b | 先补 7 项基线契约测试锁定 32 条路由单次注册/OpenAPI `operationId`、独立挂载与并发启动/重复提交/待命重试/SSH 准入（`f9b07de`）；按 workspace（`e210e52`）、workflows（`262503b`）、create（`bf6c2ff`）逐组迁出至 `native_workspace_routes.py`、`native_workflow_routes.py`、`native_create_routes.py` 与共享叶模块 `native_route_helpers.py`（`native_routes.py` 4,157 → 1,311 行）；将启动准入判定抽离至 `native_admission.py` 复用既有 SSH 资格检查并保留 `native.py` 事务/重读/写入顺序（`24afbcd`）；补 7 项独立准入单测与子进程无环隔离守护（`9cfc249`）；R3b 专项后端 296/296、全量离线 ruff 0 错、pytest **2,073/2,073**、Web `test:contract` 6/6、`node --test` 356/356、`tsc -b && vite build` 全部通过 | R3b 已完成。下一步进入 R3c，将保活、健康判断与停机排空分批隔离 |
| 2026-12-20 · `d830eaa` | R3c | 先补 16 项基线契约测试锁定保活、健康告警、停机排空与最终释放按 owner 重读门禁（`d22f674`）；分批迁出 `native_keepalive.py`（`f6a8219`）、`native_health.py`（`bbce51a`）、`native_drain.py` 并加固 `scheduler.py` / `scheduler_watchdog.py` 最终释放前按 owner 重读租约与仅 `allow` 放行门禁（`a815ba6`，`native.py` 2,836 → 1,761 行）；补 4 项独立单测、非 `allow` 失败关闭守护与子进程无环/懒导入隔离守护（`d830eaa`，既有测试零修改）；R3c 专项后端 51/51（扩展生命周期专项 334/334）、全量离线 ruff 0 错、pytest **2,093/2,093**、Web `test:contract` 6/6、`node --test` 356/356、`tsc -b && vite build` 全部通过 | R3c 已完成。下一步进入 R3d，拆分 `scheduler.py` 规格选择、分配重试判断与执行/清理边界 |
| 2026-12-20 · `c822e33` | R3d | 先补 6 项基线契约测试锁定规格选择、分配重试/未知结果恢复、进程重启恢复、锁外外部 I/O 与重复清理幂等（`49e9edb`）；沿用 `scheduler_*` 分工分批迁出 `scheduler_allocation.py`（`36c1f87`）、`scheduler_execution.py`（`1d7858b`）、`scheduler_cleanup.py`（`63bad28`）并将共享 job-kind 判定与阶段文案收敛至低依赖 `scheduler_core.py`（`a73481e`，`scheduler.py` 3,079 → 679 行）；补 3 项独立纯决策单测与子进程无环/worker 角色懒导入隔离守护（`c822e33`，既有测试零修改）；R3d 专项后端 83/83（清理扩展专项 193/193）、全量离线 ruff 0 错、pytest **2,102/2,102**、Web `test:contract` 6/6、`node --test` 356/356、`tsc -b && vite build` 全部通过 | R3d 已完成（R3 全部收官）。下一步进入 R4a，拆分 `drive_account_migration_copy.py` 暂存、预算、断点上传与控制操作 |
| 2026-12-20 · `f0fb12f` | R4a | 先补 4 项模拟 Drive 基线契约测试锁定本地暂存、磁盘预算、断点上传、暂停/通道预演/恢复/重试/取消与两类清理独立授权（`a68cdab`）；分批迁出 `drive_account_migration_staging.py`（`1db15a1`）、`drive_account_migration_upload.py`（`9c10b68`）、逐个迁出暂停（`63eea62`）/通道预演与恢复（`38bc78a`）/重试（`5b647c9`）/取消（`f276660`）至 `drive_account_migration_controls.py`、隔离未切流目标残留清理至 `drive_account_migration_target_cleanup.py`（`123f73c`）并延迟新模块加密配置/修订比对导入（`a7fa119`，`drive_account_migration_copy.py` 6,034 → 2,855 行，跌出 ≥5,000 行清单）；补 7 项独立模块单一真源与子进程无环/轻依赖隔离守护（`f0fb12f`，既有测试零修改）；R4a 专项后端 **92/92**、全量离线 ruff 0 错、后端全量 `pytest -q` **2,113/2,113**、Web `test:contract` 6/6、`drive-account-migration.test.mjs` 3/3、`tsc -b && vite build` 通过（仅当前预装 `web/node_modules` 缺少 `jsdom` 导致 3 个 JSDOM 前端测试无法执行，与本次后端拆分无关，已如实记录） | R4a 已完成。下一步进入 R4b，用模拟 Drive 系统覆盖失败恢复、加密故障注入与清理清单核验 |
| 2026-12-20 · `8e802a4` | R4b | 补齐上传分块/回读中途 401/403 统一转为 `DRIVE_ACCOUNT_REAUTH_REQUIRED` 安全暂停，并在 `resume_migration_job`、`preview_migration_cutover`、`execute_migration_cutover`（消费预演前）补齐物理账号绑定一致性校验（`dd8df5e`）；新增 6 项模拟 Drive 失败恢复与安全边界测试 `tests/gpu/test_drive_account_migration_r4b.py`（`8e802a4`，覆盖传输中断、凭据失效/撤销、全生命周期幂等重放与冲突、版本冲突、源文件漂移、错误账号/跨 owner/物理盘与算力委托分别解析、默认保留源件与限域永久删除绑定）；R4b 指定专项后端 **117/117**（迁移全集 + `test_drive_storage_governance.py` + `test_drive_encryption_fault_injection.py` + `test_drive_encrypted_governance.py` + `test_drive_encryption_worker_isolation.py`）、Web 迁移/加密/治理专项 **25/25**、`test:contract` 6/6、`tsc -b && vite build` 通过；全量离线 ruff 0 错、后端 `pytest -q` 2,118/2,119（1 项无关 R3b 并发线程 5s join 超时，单文件复跑 14/14 通过；`drive-migration-wizard.test.mjs` 同 R4a 受缺 `jsdom` 限制已如实记录） | R4b 已完成。下一步进入 R4c，核验远端执行脚本独立分发边界并评估 `runtime_worker.py` 与 `native_drive_sync.py` |
| 2026-12-20 · `101767e` | R4c | 核对 MCP 分发及 Native 二次复制，共用脚本清单，修复省略存储模式时漏发本地模型模块。指定专项与独立分发测试 37/37，扩展回归 248/248，后端全量 2,126/2,126，Web 契约 6/6、测试 356/356、构建通过 | R4 已完成。两份远端脚本保留独立入口，进入 R5 |
| 2026-12-21 · `21527b9` | [R5a](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 删除 Drive 下载不可达授权分支，统一 Native 借用客户端上下文。Drive 专项 122/122，Native 专项 383/383，后端全量 2,155/2,155，Web 契约 6/6、测试 356/356、构建通过 | 末次尝试首次收到 401 的错误分类及下载提示已由 `06f6fa5` 修复，Drive 专项 123/123 |
| 2026-12-21 · `eed6e4d` | [R5b](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 移除 Native 父路由 58 个绑定，56 项操作与独立挂载契约保持一致。专项 101/101，后端全量 2,155/2,155，Web 契约 6/6、测试 356/356、构建通过 | 下一批为 R5c |
| 2026-12-21 · `ca5eee1` | [R5c](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 清理迁移复制模块 21 个无用导入，保留顶层入口和独立清理授权。专项 123/123，后端全量 2,155/2,155，Web 契约 6/6、测试 356/356、构建通过 | 下一批为 R5d |
| 2026-12-21 · `de17143` | [R5d](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 清理工作区 39 个规则与缓存绑定，保留后台刷新注入。工作区 140/140，Drive 123/123，补充路由 24/24，后端全量 2,154/2,154，Web 契约 6/6、测试 356/356、构建通过 | 下一批为 R5e |
| 2026-12-21 · `a6d73c8` | [R5e](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 统一调度任务判定，保留全部 9 项导出。调度专项 150/150，补充回归 33/33，后端全量 2,161/2,161，Web 契约 6/6、测试 356/356、构建通过 | 下一批为 R5f |
| 2026-12-21 · `52cbf97` | [R5f](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 统一租约身份、时长与活动判断，清理 Native 别名。专项 393/393，补充回归 70/70，后端全量 2,166/2,166，Web 契约 6/6、测试 356/356、构建通过 | 下一批为 R5g |
| 2026-12-21 · `0a03445` | [R5g](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | 统一 Drive 迁移整数解析与 TTL，修复 copy 和 cutover 独立导入。专项 129/129，后端全量 2,172/2,172，Web 契约 6/6、测试 356/356、构建通过 | 下一步评估可选的 R5h，再进行 R5i |
| 2026-12-21 · `a5df88d` | [R5h](./REFACTORING_R5_IMPLEMENTATION.md#6-验收记录) | Web 旧入口恢复基线 317 个导出名及反推提交结果类型，双向类型检查 640/640，专项 48/48，后端全量 2,172/2,172，Web 契约 6/6、测试 358/358、构建通过 | 两种回退路径已验证，下一批为 R5i |
| 2026-12-21 · `03a8802` / `ac1dbdd` | [R5i](./REFACTORING_R5_IMPLEMENTATION.md#最终离线结果) | 公开入口与分发专项 111/111，扩展 404/404，后端全量 2,175/2,175，Web 契约 6/6、测试 358/358、构建通过。产品 337,552 行，≥ 2,000 行的 43 个文件合计 133,882 行 | [回退演练](./REFACTORING_R5_IMPLEMENTATION.md#变更场景与回退演练)通过。R5 离线验收完成，未连接真机 |

后续每批按下列格式追加。只填写实际取得的证据，未执行项标注原因。

```text
日期 / 批次 / 基线与实现提交
变更边界及保留入口
同一变更场景前后需要修改的模块、文件行数及依赖变化
专项与完整验证结果、既有失败、未验证项
回退范围及在途任务风险
下一步
```

### R0 完整基线记录（2026-12-20 · `c1a5b90`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R0 / 基线 `c1a5b90`（`v0.5.5`，相对 `02e7f8e` 仅增补本路线图与版本元数据，产品代码未变）；本步仅更新路线图文档，无代码改动。
- **规模复测（`c1a5b90`）**：总计 454,359 行，与 `02e7f8e` 完全一致——产品代码 335,333 行（`api/` 188,787、`web/src/` + `web/index.html` 133,934、`packages/` 12,612），测试 107,196 行，脚本与构建配置 10,158 行，数据库迁移 1,672 行。产品文件分布：`>= 1,000` 行 109 个（238,665 行）、`>= 2,000` 行 46 个（149,264 行）、`>= 3,000` 行 21 个（88,934 行）、`>= 5,000` 行 5 个（33,423 行）。
- **完整离线验证结果**：
  - 后端 Lint（`.venv/bin/ruff check api packages/studio-client/src tests`，ruff 0.17.3）：通过（0 错）。
  - 后端全量测试（`.venv/bin/python -m pytest -q`，Python 3.12.16 / pytest 9.2.0）：**1,957 通过，1 失败，0 跳过**，3 个 subtests 通过，19 条警告（1 条 Starlette `TestClient` 弃用警告 + 18 条 Alembic `path_separator` 弃用警告），耗时 264.77s。
  - 前端契约检查（`npm --prefix web run test:contract`，Node v22.23.2）：6/6 脚本全部通过（`gpu-contract-check`、`gpu-diagnostics-check`、`moss-layout-check`、`prompt-parser-check`、`native-workflows-api-check`、`native-external-adoption-check`；esbuild 对 `src/lib/gpu-api.ts:1034` 产出 2 条 `empty-import-meta` 警告）。
  - 前端单元与集成测试（`(cd web && node --test tests/*.test.mjs)`）：**333 通过，0 失败，0 跳过**（55 个测试文件，耗时 2.85s）。
  - 前端构建（`npm --prefix web run build`）：`tsc -b && vite build` 通过（5.79s；`NativeCreatePage` chunk 524.52 kB 触发 Vite 体积提示）。
- **既有失败（1 项，已定位根因）**：
  - `tests/gpu/test_drive_encrypted_workspace.py::test_protected_state_edit_rename_archive_restore_and_fresh_key_material` 在全量回归中抛出 `APIError('WORKSPACE_NOT_FOUND', '未找到工作流：studio/hero.json', 404)`。
  - 复现特征：单跑该文件 11/11 通过；顺序跑 `tests/gpu/` 前 30 个文件（336 例）通过；连续单独复跑 30 次在第 22 次于第 487 行再次失败（`studio/hero_v2.json`）。
  - 根因：`tests/gpu/mock_drive_v3.py:947` 解析 `uploadType=multipart` 请求体时使用 `.rstrip(b"\r\n")` 而非 `.removesuffix(b"\r\n")`。当 `.cgsenc` 密文随机 16 字节 AES-GCM 标签末字节恰好为 `0x0D` 或 `0x0A`（每次 multipart 上传概率 `2/256 ≈ 0.78%`）时，Mock 截断 1 字节导致 `Container size mismatch: actual=637, expected=638`，工作流被逻辑视图隔离。属测试替身缺陷而非产品缺陷，不影响 R1a/R1b；后续可在独立测试修复提交中改用 `removesuffix(b"\r\n")`，避免干扰 R3a/R4 回归。
- **环境限制与未验证项**：
  - 本机 `PATH` 未安装 `uv` CLI（系统默认 `python3` 为 3.11.2），后端验证直接使用已就绪的项目 `.venv`（Python 3.12.16）及现有 `web/node_modules`，未联网重跑 `uv sync --locked --extra test` 与 `npm --prefix web ci`。
  - R0 无页面或交互改动，未执行 `scripts/verify_offline.py`（环境已安装 `.venv` Playwright，默认 `chromium-1248` 二进制缺失但存在 `~/.cache/ms-playwright/chromium-1208` 回退路径）及真机 Colab/Drive 验收。
- **直接读源码测试盘点**：
  - **Web 测试（`web/tests/*.test.mjs`，共 55 个）**：41 个调用 `readFile`/`readFileSync` 直接读取前端源码（其中 9 个纯静态读源码断言、32 个“读源码 + esbuild/运行时执行”混合），仅 14 个纯运行时不读源码；**0 个**读取后端 `api/` 文件。与 R2 热点直接耦合的测试分布：
    - 读 `src/App.tsx`（17 个）：`batch4-perf`、`compute-layout`、`drive-account-migration`、`drive-storage-governance`、`frontend-enhancements`、`gallery-pagination`、`gpu-api.contract`、`gpu-status-popover`、`llm-assistant`、`mobile-ui-fixes`、`overview-history-pagination`、`settings-sections`、`train-studio-stage1`、`train-studio-stage2`、`train-studio-stage3`、`v020-ui-integration`、`v050-audit-fixes`。
    - 读 `src/lib/gpu-api.ts`（7 个）：`frontend-enhancements`、`gallery-pagination`、`gallery-search-and-storage`、`gpu-api.contract`、`instance-inspector`、`model-download-priority`、`oidc-auth`。
    - 读 `src/gpu.module.css`（7 个）：`batch4-perf`、`clipboard-paste`、`compute-layout`、`frontend-enhancements`、`llm-assistant`、`mobile-ui-fixes`、`settings-sections`。
    - 另有多项直接读取页面文件：`SettingsPage.tsx`（13）、`NativeComfyPage.tsx`（7）、`ComputePage.tsx`（5）、`NativeCreatePage.tsx`（3）。
  - **Web 契约脚本（`web/scripts/*.mjs`，共 6 个）**：4 个直接读源码——`gpu-contract-check.mjs`（读 `src/lib/gpu-api.ts`、`src/lib/native-create-api.ts`、`src/App.tsx` 并检查 7 个文件路径存在）、`native-external-adoption-check.mjs`（读 `NativeExternalAdoptionPanel.tsx`、`NativeComfyPage.tsx`）、`native-workflows-api-check.mjs`（读 `NativeWorkflowManagerPage.tsx`）、`prompt-parser-check.mjs`（读 `prompt-parser.ts`、`prompt-batch-params.ts`）。R2 拆分前需按第 4 节先补等价行为/DOM 断言再迁移路径断言。
  - **Python 测试（`tests/**/test_*.py`，共 166 个）**：6 个直接读取或解析仓库源码/发布配置，且**没有任何测试对 `native_routes.py`、`native.py`、`native_workspace.py` 或 `scheduler.py` 做脆弱源码文本断言**：
    - 远端独立分发守护（R4c 保留）：`tests/gpu/test_native_drive_client.py`（`ast.parse` 校验 `native_drive_client.py` 纯标准库导入）、`tests/gpu/test_native_drive_sync.py`（`ast.parse` 校验 + 拷贝至 `tmp_path` 在 `python -S` 下独立导入）、`tests/gpu/test_drive_encryption_colab_bootstrap.py`（以独立脚本启动 `api/app/gpu/runtime_worker.py`）。
    - 发布合规与脚本检查：`tests/test_standalone_release.py`（读 `scripts/init_env.py`、`.env.example`、`web/src/App.tsx`、`web/src/lib/gpu-api.ts` 查品牌残留）、`tests/test_release_audit_fixes.py`（读 `SOURCE_MANIFEST.sha256`、`requirements.lock`、`pyproject.toml`、`web/package*.json`、`uv.lock`、`docker-compose.example.yml`）、`tests/test_client_audit_fixes.py`（读 `docs/AGENT_CLI.md`、`scripts/offline_browser_check.py`）。
    - 另需在 R3/R4 保留的进程懒导入隔离守护（子进程检查 `sys.modules`，不读源码文本）：`tests/test_worker_roles.py`、`tests/gpu/test_drive_account_migration_phase1a.py`、`tests/gpu/test_drive_encryption_worker_isolation.py`。
- **回退范围及在途任务风险**：仅更新路线图基线记录，无产品代码或数据库改动，无在途任务风险。
- **下一步**：启动 R1a，首个代码提交仅在 `tests/test_native_setup.py` 补齐 `/api/gpu/native/setup` 与 `/api/gpu/native/setup/diagnose` 契约测试及路由重复注册检查。

### R1a 实施记录（2026-12-20 · `581ff01` / `1cbb1e4`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R1a / 基线 `c1a5b90`（R0 文档提交 `c3ff742`），契约测试提交 `581ff01`，路由迁移提交 `1cbb1e4`。
- **变更边界及保留入口**：新建 [native_setup_routes.py](../../api/app/native_setup_routes.py)（49 行），仅声明相对路径 `/setup`（GET/PUT/DELETE）与 `/setup/diagnose`（POST），继续使用 `current_user`、`admin`、会话 `user["id"]`、`Cache-Control: no-store` 与 `asyncio.to_thread`。由 [native_routes.py](../../api/app/native_routes.py) 的 `router`（前缀 `/api/gpu/native`）统一 `include_router` 挂载一次并显式重导出四个处理函数；[main.py](../../api/app/main.py)、独立挂载 `native_routes.router` 的测试入口、[native_config.py](../../api/app/gpu/native_config.py) 与前端均未改动。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：在 `/api/gpu/native/setup` 新增一条配置校验或调整响应头/诊断参数透传。拆分前需进入 4,178 行的 `native_routes.py` 定位配置路由；拆分后仅需阅读和修改 49 行的 `native_setup_routes.py`、`native_config.py` 与 `tests/test_native_setup.py`。
  - 文件行数：`api/app/native_routes.py` 4,178 → 4,157 行，新增 `api/app/native_setup_routes.py` 49 行（涉及 2 个产品文件）；测试新增 277 行（计入测试，不计入产品）。
  - 依赖方向：`native_routes` → `native_setup_routes` → `common` / `gpu.native_config`，单向无环，子路由未反向导入父路由；外部调用方（`main.py`、前端 `NativeSetupWizard.tsx`、独立挂载 `native_routes.router` 的测试）零变更。
- **专项与完整验证结果、既有失败、未验证项**：
  - OpenAPI 校验：拆分前后 `/api/gpu/native/setup`（GET/PUT/DELETE）与 `/api/gpu/native/setup/diagnose`（POST）的 `summary`、`operationId`、`requestBody` 与响应结构逐字一致；递归遍历 `app.routes`（含 FastAPI `_IncludedRouter.effective_route_contexts()`）及独立 `FastAPI().include_router(native_routes.router)` 确认四项操作均仅注册 1 次。
  - R1 专项验证：后端 `test_native_setup.py`（11/11）、`test_standalone_release.py`、`test_instance_renewal.py`、`test_native_comfy.py` 3 项空闲截止测试、`test_native_ssh.py`、`test_native_api.py`、`test_worker_roles.py` 共 **67 通过**（0 失败，1 条 Starlette `TestClient` 弃用警告）；前端 R1 专项 **37/37 通过**。
  - 完整离线验证（`1cbb1e4`）：后端 `ruff check` 0 错；`pytest -q` **1,962 通过，1 失败，0 跳过**（较 R0 多 5 项新增契约测试，262.98s）；前端 `test:contract` 6/6、`node --test` 333/333、`vite build` 5.66s 全部通过。
  - 既有失败：全量 `pytest` 中 `tests/gpu/test_drive_encrypted_workspace.py::test_encrypted_api_binding_rename_and_companion_trash` 命中与 R0 同源的 `MockDriveV3:947` `.rstrip(b"\r\n")` 偶发缺陷；单独复跑 `tests/gpu/test_drive_encrypted_workspace.py` 11/11 全部通过（1.86s）。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R1a 无 UI 改动，未跑 `verify_offline.py` 与真机验收。
- **回退范围及在途任务风险**：回退仅需撤销路由迁移提交 `1cbb1e4`，契约测试提交 `581ff01` 对旧入口同样全部通过；本批不涉及实例调度、账务或云端状态机，无在途任务风险。
- **下一步**：进入 R1b，先锁定 `effective_idle_deadline` 与 `sync_idle_deadline` 的完整契约测试（固定时钟、回退顺序、owner 隔离与实例写入保护），再从 `api/app/gpu/native.py` 提取 `api/app/gpu/native_idle.py`。

### R1b 实施记录（2026-12-20 · `dbb0319` / `6bc4722` / `2312d67`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R1b / 前序独立测试修复 `dbb0319`（修复 `tests/gpu/mock_drive_v3.py:948-949` multipart `.rstrip(b"\r\n")` 截断密文尾字节的偶发缺陷并补 5 项参数化回归测试），R1b 固定时钟契约测试提交 `6bc4722`，纯计算提取提交 `2312d67`。
- **变更边界及保留入口**：新建纯标准库模块 [native_idle.py](../../api/app/gpu/native_idle.py)（139 行，仅导入 `__future__`、`math`、`collections.abc`、`typing`），提供 `INACTIVE_LEASE_STATES`、`INACTIVE_INSTANCE_STATES`、`NON_SYNCABLE_INSTANCE_STATES`、`valid_finite_number`、`valid_positive_number`、`first_positive_number`、`is_idle_deadline_eligible`、`compute_idle_deadline` 与 `should_sync_instance_idle_deadline`。[native.py](../../api/app/gpu/native.py) 完整保留 `_native_idle_minutes`、`effective_idle_deadline` 与 `sync_idle_deadline` 原函数签名、仓储与配置回退顺序及 `dispatch_lock` 保护；[instances.py](../../api/app/gpu/instances.py)（2 处）、[repository.py](../../api/app/gpu/repository.py)（1 处）和 [native_restart.py](../../api/app/gpu/native_restart.py)（1 处）调用方式与行为不变，未混入续期或看门狗释放策略改动。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：调整空闲截止时间计算规则（如硬期限截断、有效数值校验或实例写入阈值）。拆分前需在 3,074 行的 `native.py` 中穿梭于隧道/工作区/保活逻辑之间；拆分后仅需修改 139 行零依赖的 `native_idle.py` 与 `tests/gpu/test_native_idle_deadline.py`，且列表展示（`instances.py` / `repository.py`）、续期（`instances.py`）、重启（`native_restart.py`）与写入同步共用同一套规则。
  - 文件行数：`api/app/gpu/native.py` 3,074 → 3,013 行，新增 `api/app/gpu/native_idle.py` 139 行（涉及 2 个产品文件）；测试新增 521 行（`test_native_idle_deadline.py` 481 行 + `mock_drive_v3` 回归 40 行，不计入产品）。
  - 依赖方向：`instances.py` / `repository.py` / `native_restart.py` → `native.py` → `native_idle.py` → Python 标准库，单向无环，`native_idle.py` 不反向导入任何 `app.*` 模块。
- **专项与完整验证结果、既有失败、未验证项**：
  - R1b 专项验证：后端 `test_native_idle_deadline.py`（19/19，覆盖第 3 节全部 5 类用例及跨调用方一致性）、`test_native_setup.py`、`test_standalone_release.py`、`test_instance_renewal.py`、`test_batch2_pushdown_parity.py`、`test_native_comfy.py` 3 项空闲截止测试与 `test_worker_roles.py` 共 **50/50 通过**；前端 R1 专项 **37/37 通过**。
  - 完整离线验证（`2312d67`）：后端 `ruff check` 0 错；`pytest -q` **1,987 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，261.48s；R0 既有 `MockDriveV3` 偶发已清零）；前端 `test:contract` 6/6、`node --test` 333/333、`vite build` 5.74s 全部通过。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R1b 无 UI 改动，未跑 `verify_offline.py` 与真机验收。
- **回退范围及在途任务风险**：回退仅需撤销实现提取提交 `2312d67`，固定时钟契约测试提交 `6bc4722` 对原 `native.py` 同样全部通过；未改变数据库结构、锁边界或释放策略，无在途任务风险。
- **下一步**：进入 R2a，梳理 `web/src/lib/gpu-api.ts` 的 `apiFetch`、错误封装与会话/登出降级状态关系，抽离单向依赖请求模块并以反推接口作为首组试点。

### R2a 实施记录（2026-12-20 · `bbb8ec9` / `4105b4e` / `1f39a57`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R2a / 基线 `5100323`（R1b 收官），基线契约测试提交 `bbb8ec9`（先用旧公开入口锁定 `apiFetch`、错误封装、会话/登出与降级重置及全部反推接口），请求层与反推试点抽离提交 `4105b4e`，独立模块等价与单向无环守护测试提交 `1f39a57`。
- **变更边界及保留入口**：
  - 新建零内部依赖请求基础设施模块 [api-client.ts](../../web/src/lib/api-client.ts)（305 行），承载 `API_BASE`、`ApiEnvelope`、`ApiError`、`apiMessage`、`unwrapGpuResponse`、`apiFetch`、`apiPost`、`apiWrite`、`sessionToken`、`isLoggedIn`、`logout`、`logoutSession`、`AuthConfig`、`getAuthConfig`、`restoreSession`、`buildOidcLoginUrl`、`login`、`reauthSession`，并新增 `registerLogoutCleanup` 钩子以解耦 `logout()` 与旧后端概览降级状态 `legacyRouteFallback` 的直接依赖。
  - 将共享原子类型 `RateSource` 移入零依赖叶子模块 [rate-format.ts](../../web/src/lib/rate-format.ts)（58 行，不再反向导入 `gpu-api.ts`）。
  - 新建反推试点业务模块 [reverse-api.ts](../../web/src/lib/reverse-api.ts)（369 行），完整承接全部 9 个反推请求函数（`getReverseCatalog`、`stageReverseImage`、`deleteReverseStage`、`previewReverseJob`、`createReverseJob`、`getReverseNativeSession`、`getHfReverseSettings`、`saveHfReverseSettings`、`testHfReverseSettings`）、3 个纯格式化/URL 函数（`reverseJobThumbnailUrl`、`formatReverseModelLabel`、`formatReverseStyleLabel`）、`REVERSE_STYLE_LABELS` 与反推类型定义。
  - [gpu-api.ts](../../web/src/lib/gpu-api.ts) 在模块初始化时通过 `registerLogoutCleanup(resetLegacyOverviewFallback)` 注册退出重置，完整重导出 `api-client`、`rate-format` 与 `reverse-api` 的全部公开符号；其余现有调用方（`App.tsx`、`LoginScreen.tsx` 及其他 `*-api.ts`）无需改动即可继续从旧入口工作。
  - 试点迁移 8 处反推/OIDC 调用方（[HfReverseSettings.tsx](../../web/src/components/HfReverseSettings.tsx)、[ReverseTagBreakdown.tsx](../../web/src/components/ReverseTagBreakdown.tsx)、[reverse-tag-filter.ts](../../web/src/lib/reverse-tag-filter.ts)、[oidc-auth.ts](../../web/src/lib/oidc-auth.ts)、[ImageReverseModal.tsx](../../web/src/components/ImageReverseModal.tsx)、[ImageSourceDropzone.tsx](../../web/src/components/ImageSourceDropzone.tsx)、[JobDetailInspector.tsx](../../web/src/components/JobDetailInspector.tsx)、[JobsPage.tsx](../../web/src/pages/JobsPage.tsx)），其中前 4 个文件已完全解除对 `gpu-api.ts` 的依赖。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：为反推接口（如 `getReverseCatalog`、`stageReverseImage`、`createReverseJob` 或 HF Space 配置）调整参数、超时或错误码。拆分前需在 3,059 行的 `gpu-api.ts` 中同时定位类型定义、请求函数与远端的设置函数；拆分后只需修改 369 行且仅依赖 `api-client` 与叶子模块的 `reverse-api.ts`、对应反推组件及 [api-client-and-reverse.contract.test.mjs](../../web/tests/api-client-and-reverse.contract.test.mjs)，无需打开 `gpu-api.ts`。
  - 文件行数与范围：共涉及 12 个产品文件——`web/src/lib/gpu-api.ts` 3,059 → 2,623 行（-436 行），新增 `web/src/lib/api-client.ts`（305 行）与 `web/src/lib/reverse-api.ts`（369 行），`web/src/lib/rate-format.ts` 保持 58 行，8 个调用方仅调整导入路径；新增测试 618 行（`web/tests/api-client-and-reverse.contract.test.mjs`，计入测试不计入产品）。
  - 依赖方向：`reverse-api.ts` → `api-client.ts` + 4 个零依赖叶子模块（`clipboard-paste`、`gpu-spec-order`、`rate-format`、`v020-types`）；`gpu-api.ts` → `api-client.ts` / `reverse-api.ts` / `rate-format.ts`。严格单向无环，已由专项测试递归校验直接与传递依赖。
- **专项与完整验证结果、既有失败、未验证项**：
  - R2a 专项 Web 验证（`api-client-and-reverse.contract`、`gpu-api.contract`、`oidc-auth`、`overview-history-pagination`、`compute-layout`、`mobile-ui-fixes`、`reverse-tag-filter`、`account-selection-strategy`）：**60/60 通过**（0 失败，474ms）；比对 `gpu-api` 与独立 `api-client`/`reverse-api` 的请求 URL、查询参数、凭据、FormData/JSON 头、Idempotency-Key、取消信号、超时（15s/30s/45s/60s）、错误码及 401/确认退出时重置降级状态全部一致。
  - 完整离线验证（`1f39a57`）：后端 `ruff check` 0 错；`pytest -q` **1,987 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，259.87s）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **344 通过，0 失败，0 跳过**（56 个测试文件，较 R1b 新增 11 项，2.60s）；`tsc -b && vite build` 通过（6.64s，`reverse-api` 独立产包 1.74 kB）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R2a 未改动页面渲染结构或交互流程，未运行 `scripts/verify_offline.py` 与真机验收。
- **回退范围及在途任务风险**：回退仅需逆序撤销 `1f39a57`（独立模块测试）与 `4105b4e`（请求层与反推抽离），基线契约测试提交 `bbb8ec9` 对原 `gpu-api.ts` 仍全部通过；本批不涉及后端状态机、数据库或云端实例，无在途任务风险。
- **下一步**：进入 R2b，从 `web/src/App.tsx` 提取概览轮询，再分别迁移详情刷新与历史分页，并先补齐页面状态与轮询的行为断言。

### R2b 实施记录（2026-12-20 · `e03e58c` / `d5bdf7c` / `09911ab`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R2b / 基线 `bbcf2e1`（R2a 收官），基线挂载行为测试提交 `e03e58c`（先用 JSDOM + React 19 锁定 `useSmartPoll`、`InstanceCenter` 与 `TasksPanel` 的轮询/取消/分页/过期丢弃行为），概览与详情轮询抽离提交 `d5bdf7c`，共享游标历史分页抽离提交 `09911ab`。
- **变更边界及保留入口**：
  - 新建概览与资源轮询钩子 [useMonitorOverview.ts](../../web/src/hooks/useMonitorOverview.ts)（283 行），承接 `overview`、`jobs`、`instances`、`accounts`、`accountsLoaded`、`recoveryPlans`、`usage`、`jobError`、`refreshingJobs`、`historyRefreshSeq`、服务端聚合计数与三条 `useSmartPoll` 轮询；补齐手动刷新 `AbortController` 跟踪与 `!loggedIn` 会话切换清理（取消在途手动请求、推进全部序列号并清空旧账号缓存，防止旧会话慢响应覆盖新会话）。
  - 新建任务详情轮询钩子 [useJobDetailPoll.ts](../../web/src/hooks/useJobDetailPoll.ts)（99 行），承接 `getGpuJob` 拉取、`detailSequenceRef` 过期丢弃、非终态独立 `useSmartPoll`（终态/关抽屉/切页/登出立即停轮询并取消请求）。
  - 新建共享游标历史分页钩子 [useCursorHistory.ts](../../web/src/hooks/useCursorHistory.ts)（127 行），统一 [JobsPage.tsx](../../web/src/pages/JobsPage.tsx) 与 [InstanceCenter.tsx](../../web/src/components/InstanceCenter.tsx) 原本重复维护的游标加载、筛选切换取消、单调序列过期保护、切出暂停取消与概览实时覆盖状态机（复用 [history-pagination.ts](../../web/src/lib/history-pagination.ts) 导出的 `HistorySummary` 与纯合并函数）。
  - [App.tsx](../../web/src/App.tsx) 保留路由同步、页面编排与操作入口，调用 `useMonitorOverview` 和 `useJobDetailPoll` 并在 `!loggedIn` 时同步清空 `settings`/`specs`/`specsNote`；[overview-history-pagination.test.mjs](../../web/tests/overview-history-pagination.test.mjs) 与 [gpu-status-popover.test.mjs](../../web/tests/gpu-status-popover.test.mjs) 在补齐挂载运行时测试后迁移了路径相关源码断言，保留全部架构约束（仍禁止 `App.tsx` 与 `useMonitorOverview.ts` 回退到全量轮询）。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：调整概览/详情轮询间隔、会话切换清理或游标历史分页的过期响应丢弃逻辑。拆分前需在 1,470 行的 `App.tsx` 定位轮询状态，并同时在 `JobsPage.tsx`（1,479 行）和 `InstanceCenter.tsx`（887 行）同步维护两份几乎相同的游标分页状态机；拆分后分别只需修改 `useMonitorOverview.ts`（283 行）、`useJobDetailPoll.ts`（99 行）或单一真源 `useCursorHistory.ts`（127 行）及 [page-state-hooks.test.mjs](../../web/tests/page-state-hooks.test.mjs)。
  - 文件行数与范围：共涉及 7 个产品文件——`web/src/App.tsx` 1,470 → 1,314 行（-156 行）、`web/src/pages/JobsPage.tsx` 1,479 → 1,446 行（-33 行）、`web/src/components/InstanceCenter.tsx` 887 → 850 行（-37 行）、`web/src/lib/history-pagination.ts` 保持 254 行，新增 `web/src/hooks/useMonitorOverview.ts`（283 行）、`web/src/hooks/useJobDetailPoll.ts`（99 行）与 `web/src/hooks/useCursorHistory.ts`（127 行）；新增运行时测试 732 行（`web/tests/page-state-hooks.test.mjs`，计入测试不计入产品）。
  - 依赖方向：`App.tsx` → `useMonitorOverview` / `useJobDetailPoll` → `api-client` / `gpu-api` / `smart-poll` / `history-pagination`；`JobsPage.tsx` & `InstanceCenter.tsx` → `useCursorHistory` → `api-client` / `gpu-api` / `history-pagination`。严格单向无环。
- **专项与完整验证结果、既有失败、未验证项**：
  - R2b 专项 Web 验证（`page-state-hooks`、`overview-history-pagination`、`gpu-status-popover`、`gpu-api.contract`、`oidc-auth`、`compute-layout`、`mobile-ui-fixes`、`v020-ui-integration`、`v050-audit-fixes`）：**79/79 通过**（0 失败，775ms）；挂载实测覆盖旧后端 404 降级、>20 活跃溢出分页、账号 A 慢响应在账号 B 登录后到达不覆盖新会话、快速切页仅保留 1 个轮询定时器、非终态详情轮询遇终态自动停止及筛选/失活取消在途分页请求。
  - 完整离线验证（`09911ab`）：后端 `ruff check` 0 错；`pytest -q` **1,987 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，269.76s）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **350 通过，0 失败，0 跳过**（57 个测试文件，较 R2a 新增 6 项挂载行为测试，2.80s）；`tsc -b && vite build` 通过（6.18s，`useCursorHistory` 共享产包 1.32 kB）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R2b 仅迁移状态与轮询钩子未改页面布局或样式，未跑 `scripts/verify_offline.py` 与真机验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `09911ab`（游标分页钩子）或 `d5bdf7c`（概览与详情钩子），基线行为测试提交 `e03e58c` 对原实现全部通过；不涉及后端持久化、调度或云端操作，无在途任务风险。
- **下一步**：进入 R2c，从 `web/src/gpu.module.css` 选一个独立面板先盘点共用类、主题变量和媒体查询，再将该面板专用样式迁至相邻 CSS Module 并核对桌面、移动端、深浅主题及弹窗滚动。

### R2c 实施记录（2026-12-20 · `0831b95` / `9d32a77` / `0b6eee7`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R2c / 基线 `97cfee8`（R2b 收官），基线样式与 DOM 挂载测试提交 `0831b95`（先用严格 CSS Module 插件 + JSDOM 锁定模型库面板、添加弹窗、设置弹窗与详情抽屉的渲染类名、滚动锁与媒体查询），相邻 CSS Module 迁出提交 `9d32a77`，隔离/主题变量/级联顺序守护测试提交 `0b6eee7`。
- **变更边界及保留入口**：
  - 选定模型库独立面板及其独占子浮层（[ModelLibraryPage.tsx](../../web/src/pages/ModelLibraryPage.tsx)、[ModelAddDialog.tsx](../../web/src/components/ModelAddDialog.tsx)、[ModelDetailDrawer.tsx](../../web/src/components/ModelDetailDrawer.tsx)、[ModelLibrarySettings.tsx](../../web/src/components/ModelLibrarySettings.tsx)）为 R2c 试点，先盘点出三类样式边界：
    - **保留在 [gpu.module.css](../../web/src/gpu.module.css) 的共用类**：页面与表单基础（`stack`、`pageTitle`、`titleActions`、`cardHead`、`grid2`、`segmented`、`miniSelect`、`checkboxRow`、`iconGhost`、`progress`、`progressBlock`、`progressText`、`spin`、`kv`、`legendDot`、`storageRowHead`）、依赖状态徽标（`depBtnCount`、`depFilterChip`、`depNoticeStrip`、`depStatusBadge`、`depTag`、`depDoneLine`、`depFileName`、`depHashChip`、`depMetaRow`、`depCopyBtn`、`depProgressBox`）及跨页弹层/抽屉外壳（`dialogBackdrop`、`dialog`、`drawerBackdrop`、`drawer`、`drawerHeader`、`drawerTitleGroup`、`drawerTitleRow`、`drawerHeaderActions`、`drawerBody`、`jobDetailDrawer`）。
    - **主题变量**：提取样式共依赖 20 个 CSS 变量（`--bg`、`--card`、`--card-2`、`--card-3`、`--danger`、`--danger-line`、`--line`、`--line-strong`、`--muted`、`--primary`、`--text`、`--text-2`、`--warning`、`--warning-bg`、`--warning-line`、`--workspace-accent`、`--r-sm`、`--r-md`、`--r-lg`、`--r-full`），全部在 [styles.css](../../web/src/styles.css) 的深色 `:root`、浅色 `:root[data-theme="light"]` 及 `@media (prefers-color-scheme: light)` 中成对定义；同步将 `.modelTransferBanner` 原先未定义的 `var(--surface)` 修正为 `var(--card)`，消除透明背景隐患。
    - **媒体查询**：`@media (max-width: 960px)`（桌面 6 列表格切换为移动端卡片布局）与 `@media (max-width: 799px)`（`.modelSearchBox input { font-size: 16px }` 防 iOS 缩放）随 [ModelLibraryPage.module.css](../../web/src/pages/ModelLibraryPage.module.css) 迁出，原 `gpu.module.css` 该断点其余选择器 `.cuDateField input, .depInlineUrlForm input` 保持不变；`@media (min-width: 640px)`（`.modelAddPrimaryGrid` 双列排布）随 [ModelAddDialog.module.css](../../web/src/components/ModelAddDialog.module.css) 迁出。
  - 新建 4 个互不重叠的相邻 CSS Module，共迁出 87 个专用类：
    - [ModelLibraryPage.module.css](../../web/src/pages/ModelLibraryPage.module.css)（756 行，62 个类：通知行、会话入库队列、工具栏、搜索框、批量栏、紧凑表格/移动端网格、行操作菜单、批量删除预览滚动列表、Colab CPU 下载横幅）。
    - [ModelAddDialog.module.css](../../web/src/components/ModelAddDialog.module.css)（102 行，13 个类：弹窗宽度覆写、主网格、多文件候选滚动列表、重复模型检测提示）。
    - [ModelDetailDrawer.module.css](../../web/src/components/ModelDetailDrawer.module.css)（37 行，5 个类：`drawerQuickBar`、`drawerSection`、`drawerDangerSection`、`drawerCopyVal`、`monoInline`）。
    - [ModelLibrarySettings.module.css](../../web/src/components/ModelLibrarySettings.module.css)（57 行，7 个类：`modelSettingsDialog`、`modelThresholdRow`、`modelSettingsSection`、`modelSettingsSectionHead`、`modelSourceList`、`modelSourceItem`、`modelSourceHead`）。
  - 4 个 TSX 组件均先导入 `../gpu.module.css` 再导入相邻 `*.module.css`，保证 `.modelAddDialog`（640px）与 `.modelSettingsDialog`（600px）稳定覆写共用 `.dialog` 宽度。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：调整模型库表格列宽/移动端卡片断点、批量删除预览列表高度，或修改添加/设置弹窗和模型详情抽屉的局部样式。拆分前需在 10,335 行的 `gpu.module.css` 中跨 5076、6000、6302、6882 四处分散位置查找并冒全局回归风险；拆分后仅需修改对应相邻 CSS Module（37–756 行）与 [model-library-styles.test.mjs](../../web/tests/model-library-styles.test.mjs)，不再触碰 `gpu.module.css`。
  - 文件行数与范围：共涉及 9 个产品文件——`web/src/gpu.module.css` 10,335 → 9,386 行（-949 行），新增 4 个相邻 CSS Module 共 952 行（756 + 102 + 37 + 57），4 个模型库 TSX 组件仅调整类名绑定；新增测试 549 行（`web/tests/model-library-styles.test.mjs`，计入测试不计入产品）。Vite 构建同步将 17.09 kB（gzip 3.44 kB）模型库样式自动拆入按需加载 chunk `ModelLibraryPage-*.css`。
  - 依赖方向：4 个模型库 TSX 各自单向依赖共用 `gpu.module.css` 与自身相邻 `*.module.css`，87 个专用类两两不相交、与 `gpu.module.css` 零重复定义、零未用死类、零未定义主题变量，且不破坏任何已有读源码架构测试。
- **专项与完整验证结果、既有失败、未验证项**：
  - R2c 专项 Web 验证（`model-library-styles`、`gpu-api.contract`、`oidc-auth`、`overview-history-pagination`、`compute-layout`、`mobile-ui-fixes`、`settings-sections`、`drive-storage-governance`、`train-studio-stage3`、`account-selection-strategy`、`batch4-perf`、`frontend-enhancements`）：**90/90 通过**（0 失败，838ms）；其中 `model-library-styles.test.mjs` 6/6 通过。
  - 真实浏览器 Playwright 专项实测（基于 `scripts/offline_server.py` + 本地拦截 mock 模型库数据，覆盖深/浅主题 × 桌面 1440×900 / 移动 390×720 共 4 组组合）：0 页面错误、0 水平溢出；桌面表头 `display: grid`、移动端表头 `display: none` 且搜索输入 `font-size: 16px`；`.modelTransferBanner` 背景色与卡片主题色完全对齐（深色 `rgb(15, 15, 15)` / 浅色 `rgb(246, 246, 246)`）；`ModelAddDialog` 桌面宽 640px / 移动 358px、`ModelLibrarySettingsDialog` 桌面宽 600px / 移动 358px 且内容可滚动（1084/790、1178/633）；`ModelDetailDrawer` 的 `.drawerBody` 可滚动（1217/792、1324/505）且保留 `overscroll-behavior: contain`、`.drawerSection`/`.drawerDangerSection` 深浅色正常；批量删除 `.batchPreviewList` 限高 `220px` 且内容可滚动（716/220、355/220）；全部弹窗/抽屉开启时正确设置 `data-modal-open="true"` 并在关闭后释放。
  - 完整离线验证（`.venv/bin/python scripts/verify_offline.py`，输出至独立临时目录，零真实外部请求）：
    - 后端 Lint（`ruff check`）：通过（0 错）。
    - 后端全量测试（`pytest -q`）：**1,987 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，260.68s）。
    - 前端契约（`test:contract`）：**6/6 通过**。
    - 前端单元与集成（`node --test tests/*.test.mjs`）：**356 通过，0 失败，0 跳过**（58 个测试文件，较 R2b 新增 6 项，3.17s）。
    - 前端构建（`tsc -b && vite build`）：通过（5.22s，`ModelLibraryPage-*.css` 17.09 kB 独立懒加载产包）。
    - 离线浏览器回归（`scripts/offline_browser_check.py`）：通过——72 屏（深/浅主题 × 6 宽度 × 6 主标签）0 页面错误、0 外部请求、0 水平溢出、软键盘视口无溢出、刷新后会话保持。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；未执行真机 Colab/Drive 验收（R2c 仅涉及前端样式模块化，无后端或云端改动）。
- **回退范围及在途任务风险**：回退仅需逆序撤销 `0b6eee7`（隔离测试）与 `9d32a77`（CSS Module 迁出），基线测试提交 `0831b95` 对原 `gpu.module.css` 同样 5/5 全部通过；本批不涉及后端状态机、数据库或云端实例，无在途任务风险。
- **下一步**：R2（R2a/R2b/R2c）已全部完成，下一步进入 R3a，先为 [native_workspace.py](../../api/app/gpu/native_workspace.py) 的路径校验、插件匹配与依赖提取补齐契约测试，再拆分纯逻辑与缓存失效边界。

### R3a 实施记录（2026-12-20 · `954a060` / `1904d2e` / `043f39e` / `2efaa1c`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R3a / 基线 `e52c134`（R2c 收官），基线契约测试提交 `954a060`（先用既有 `native_workspace` 入口锁定 68 项路径校验、插件匹配、清单解析、依赖提取与缓存失效行为），纯规则与依赖分析提取提交 `1904d2e`，缓存与失效层提取提交 `043f39e`，独立模块单一真源等价与子进程无环/轻依赖隔离守护提交 `2efaa1c`。
- **变更边界及保留入口**：
  - 新建纯计算与校验模块 [native_workspace_rules.py](../../api/app/gpu/native_workspace_rules.py)（401 行），承接工作流与插件路径校验（`validate_workflow_relpath`、`validate_plugin_path`）、插件装饰剥离与元数据匹配（`normalize_alnum`、`strip_plugin_decorators`、`build_plugin_lookup`、`match_plugin_by_meta`）、UI 子图/API 提示词依赖提取（`extract_workflow_dependencies`）、清单与停用文档校验解析（`strip_manifest_plugin_entry`、`validate_manifest_doc`、`parse_disabled_doc`、`disabled_entries_digest`）、孤儿归档计算（`compute_orphan_objects`）及标量时间解析（`int_or_zero`、`iso_to_epoch`）。仅依赖 Python 标准库、轻量 `app.errors.APIError`、`drive_crypto` 与 `node_persistence.digest`，零 Drive/DB/FastAPI 依赖。
  - 新建缓存与失效模块 [native_workspace_cache.py](../../api/app/gpu/native_workspace_cache.py)（236 行），承接内存概览缓存（`_OVERVIEW_CACHE` / `_OVERVIEW_LOCK` / 代际号 `_OVERVIEW_GEN` / `_GLOBAL_OVERVIEW_GEN`、`get_cached_overview`、`capture_overview_epoch`、`commit_cached_overview_if_fresh`）、历史清单 JSON 缓存（`get_cached_history_json`、`set_cached_history_json`）、后台刷新去重（`schedule_background_overview_refresh`，由调用方传入刷新回调以彻底无环）、持久化 SQLite 缓存读写与按 `(owner_id, drive_account_id, subdir)` 隔离的失效标记（`workspace_cache_key`、`load_persisted_workspace_cache`、`save_persisted_workspace_cache`、`mark_persisted_cache_invalidated`、`invalidate_workspace_cache`）。仅依赖 Python 标准库、`native_drive_scope` 与 `node_persistence.digest`。
  - [native_workspace.py](../../api/app/gpu/native_workspace.py) 保留全部 Google Drive 连接（`_WorkspaceDrive`）、离线写锁续约（`_WorkspaceWriteLease`）、逻辑视图与加密共存、离线读写与插件提交编排，并将所有既有公开与内部符号精确绑定到 `native_workspace_rules` 与 `native_workspace_cache` 的同一对象/锁/字典（单一真源，避免缓存双份分裂）；`native_routes.py` 等路由调用方保持零改动（留待 R3b 按组迁移）。
  - 迁移 5 处仅依赖纯规则或缓存失效/读取的后端调用方：[drive_account_migration_extended.py](../../api/app/gpu/drive_account_migration_extended.py) 改用 `native_workspace_rules.parse_disabled_doc`；[credential_lifecycle.py](../../api/app/gpu/credential_lifecycle.py)、[drive_account_migration.py](../../api/app/gpu/drive_account_migration.py) 与 [drive_outputs_governance.py](../../api/app/gpu/drive_outputs_governance.py) 改用 `native_workspace_cache.invalidate_workspace_cache`；[native_workflow_prefs.py](../../api/app/gpu/native_workflow_prefs.py) 的 2 处持久化缓存读取改用 `native_workspace_cache.load_persisted_workspace_cache`。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：① 调整工作流/插件路径校验规则、保留目录黑名单或 ComfyUI 节点依赖三层匹配逻辑；② 调整工作区概览 TTL、按账号/金丝雀子目录失效或防在途陈旧回填策略。拆分前需在 6,166 行的 `native_workspace.py` 中穿梭于 Drive 传输、加密容器与写锁编排之间；拆分后分别只需阅读和修改 401 行的 `native_workspace_rules.py` 或 236 行的 `native_workspace_cache.py` 及 [test_native_workspace_rules_and_cache.py](../../tests/gpu/test_native_workspace_rules_and_cache.py)，且仅清缓存的迁移/凭据/治理模块不再被迫拉起完整工作区与 Drive 栈。
  - 文件行数与范围：共涉及 8 个产品文件——`api/app/gpu/native_workspace.py` 6,166 → 5,672 行（-494 行），新增 `api/app/gpu/native_workspace_rules.py`（401 行）与 `api/app/gpu/native_workspace_cache.py`（236 行），5 个后端调用方仅更新 1–2 行导入与调用；新增测试 773 行（`tests/gpu/test_native_workspace_rules_and_cache.py`，72 项，计入测试不计入产品）。
  - 依赖方向：`native_workspace` → `native_workspace_rules` / `native_workspace_cache`；`drive_account_migration_extended` → `native_workspace_rules`；`credential_lifecycle` / `drive_account_migration` / `drive_outputs_governance` / `native_workflow_prefs` → `native_workspace_cache`。`native_workspace_rules` 与 `native_workspace_cache` 互不导入且均不反向导入 `native_workspace`、`native`、`drive`、`fastapi`、`sqlalchemy` 或 `httpx`，已由独立子进程检查 `sys.modules` 守护。
- **专项与完整验证结果、既有失败、未验证项**：
  - R3a 专项后端验证（`test_native_workspace_rules_and_cache.py` 72 项、`test_native_workspace.py`、`test_drive_encrypted_workspace.py`、`test_native_drive_canary_isolation.py`、`test_v2_pre_release_audit_fixes.py`、`test_worker_roles.py`、`test_drive_encryption_worker_isolation.py`）：**138/138 通过**（0 失败，10.15s）；另含迁移与治理扩展专项（`test_drive_account_migration_phase1b.py`、`test_drive_account_migration_phase2.py`、`test_drive_encrypted_governance.py`）**144/144 通过**。覆盖工作流/插件路径边界、保留目录拒绝对照、多级子图与 >64 层深度防护、三层依赖匹配、账号切换隔离、可控时钟 30s TTL 过期、vault 签名变更失效、在途构建并发失效不回填陈旧缓存及后台刷新去重。
  - 完整离线验证（`2efaa1c`）：后端 `ruff check api packages/studio-client/src tests` 0 错；`pytest -q` **2,059 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，261.31s，较 R2c 新增 72 项）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **356 通过，0 失败，0 跳过**（2.95s）、`tsc -b && vite build` 通过（5.93s）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R3a 无前端 UI 改动，未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退仅需按逆序撤销 `2efaa1c`、`043f39e`、`1904d2e`，基线契约测试提交 `954a060` 对原 `native_workspace.py` 全部通过；本批未修改写锁协议、Drive 目录结构、数据库表结构或任何在线任务状态机，无在途任务风险。
- **下一步**：进入 R3b，先为 `api/app/native_routes.py` 中的 workspace、workflows、create 三组路由补齐契约与重复注册检查，再逐组迁出子路由并分离准入判定。

### R3b 实施记录（2026-12-20 · `f9b07de` / `e210e52` / `262503b` / `bf6c2ff` / `24afbcd` / `9cfc249`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R3b / 基线 `a1f3f12`（R3a 收官），基线契约测试提交 `f9b07de`，workspace 路由迁移提交 `e210e52`，workflows 与 presets 路由迁移提交 `262503b`，create 路由迁移提交 `bf6c2ff`，准入判定分离提交 `24afbcd`，独立准入单测与子进程无环隔离守护提交 `9cfc249`。
- **变更边界及保留入口**：
  - 新建单向共享叶模块 [native_route_helpers.py](../../api/app/native_route_helpers.py)（368 行），集中承载跨组共享的参数校验（`_require_bool`、`_optional_account_id`）、HTTP 客户端封装（`_http_client`）、本地/就绪租约检查（`_local_lease`、`_require_ready_native_lease`）、待处理工作流模型预热跟踪（`_register_pending_workflow_prep`、`_pop_pending_workflow_prep`）、按节点类限流的 `/object_info` 拉取（`_extract_api_graph_node_classes`、`_fetch_scoped_object_info`、`fetch_live_native_object_info`）与工作流/可执行 API 图加载器（`_normalize_native_workflow_path`、`_extract_pure_api_graph`、`_load_workflow_doc_for_create`、`_load_executable_api_for_workflow`）。
  - 逐组新建 3 个互不依赖的 FastAPI 子路由（仅声明相对路径），由 [native_routes.py](../../api/app/native_routes.py) 的 `router`（前缀 `/api/gpu/native`）统一挂载一次并显式重导出全部处理函数：
    - [native_workspace_routes.py](../../api/app/native_workspace_routes.py)（168 行，6 条 `/workspace/*` 路由）。
    - [native_workflow_routes.py](../../api/app/native_workflow_routes.py)（1,074 行，13 条 `/workflows*`、`/workflow-prefs`、`/presets*` 路由及 `_write_warmup_api_doc`）。
    - [native_create_routes.py](../../api/app/native_create_routes.py)（1,402 行，13 条 `/create/*` 路由及上传/媒体类型校验辅助）。
  - 全部 56 条路由（含 R1a `setup` 4 条、R3b 迁出 32 条与留在 `native_routes.py` 的核心 20 条）均满足 OpenAPI `operationId` 逐字不变、主应用与独立挂载 `native_routes.router` 均仅注册 1 次；[main.py](../../api/app/main.py) 入口零改动。
  - 在 [native_admission.py](../../api/app/gpu/native_admission.py)（200 → 592 行，改用轻量 `app.errors.APIError`）新增 11 个可独立单测的准入判定函数：`check_idempotent_replay`、`resolve_drive_ready_candidates`、`evaluate_native_instance_blocks`、`evaluate_standby_retry_candidate`、`evaluate_existing_native_session`、`find_lingering_native_lease`、`filter_spec_eligible_candidates`、`verify_ssh_admission`（直接复用本模块既有 `recheck_live`、`cli_authorized`、`eligibility`、`error`、`candidate_error`）、`check_adopted_standby_bindings`、`check_encryption_and_migration_guards` 与 `normalize_native_spec`。
  - [native.py](../../api/app/gpu/native.py) 保留 `admit` 与 `_admit_locked` 协调函数签名、锁外 SSH 实时校验、`dispatch_lock` 边界、锁内重读顺序、`cancel_scheduled_native_plans_in_tx` 的 `db_lock` + `Session.begin` + `begin_immediate` 事务及 `create_job` → `update` → `record_validation_gpu_session` 写入顺序。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：① 调整快捷创作提交/上传参数或工作流导入/绑定/预设接口；② 调整失败待命实例原地重试、并发启动合并或 SSH 准入拒绝规则。拆分前需在 4,157 行的 `native_routes.py` 或 3,013 行的 `native.py`（其中 `_admit_locked` 单函数 403 行）中定位；拆分后分别只需修改对应的独立子路由（168–1,402 行，全部 `< 1,500` 行）或 592 行的 `native_admission.py` 及 [test_native_routes_and_admission_r3b.py](../../tests/gpu/test_native_routes_and_admission_r3b.py)。
  - 文件行数与范围：共涉及 7 个产品文件——`api/app/native_routes.py` 4,157 → 1,311 行（-2,846 行），新增 `native_route_helpers.py`（368 行）、`native_workspace_routes.py`（168 行）、`native_workflow_routes.py`（1,074 行）、`native_create_routes.py`（1,402 行）；`api/app/gpu/native.py` 3,013 → 2,836 行（-177 行），`api/app/gpu/native_admission.py` 200 → 592 行（+392 行）；测试新增 619 行（`tests/gpu/test_native_routes_and_admission_r3b.py`，14 项），并同步迁移 4 个既有测试文件（`test_native_create.py`、`test_native_presets_and_upscale.py`、`test_native_workflow_manager.py`、`test_v050_post_audit_fixes.py`）中指向内部 `_http_client`/`_write_warmup_api_doc`/`_require_ready_native_lease`/`_load_executable_api_for_workflow` 的 monkeypatch 目标。
  - 依赖方向：`native_routes` → `native_{setup,workspace,workflow,create}_routes` → `native_route_helpers`；四个子路由互不导入且均不反向导入 `native_routes`；`native` → `native_admission`，`native_admission` 不反向导入 `native`、`native_routes`、`fastapi` 或 `starlette`，全部由独立子进程检查 `sys.modules` 守护。
- **专项与完整验证结果、既有失败、未验证项**：
  - R3b 专项后端验证：路由组专项（`test_native_routes_and_admission_r3b.py`、`test_native_create.py`、`test_native_presets_and_upscale.py`、`test_v050_post_audit_fixes.py`、`test_native_workflow_manager.py`、`test_native_workflow_binding_and_attribution.py`、`test_native_setup.py`）全部通过；准入与生命周期专项（`test_native_routes_and_admission_r3b.py`、`test_native_ssh.py`、`test_native_external_adoption.py`、`test_native_adoption_lifecycle.py`、`test_native_comfy.py`、`test_auto_recovery.py`、`test_credential_lifecycle.py`、`test_account_selection_strategy.py`）**296/296 通过**（0 失败，23.90s）。
  - 完整离线验证（`9cfc249`）：后端 `ruff check api packages/studio-client/src tests` 0 错；`pytest -q` **2,073 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，275.49s，较 R3a 新增 14 项）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **356 通过，0 失败，0 跳过**（3.05s）、`tsc -b && vite build` 通过（5.98s）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R3b 无前端 UI 改动，未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `24afbcd`（准入分离）或按 create → workflows → workspace 逆序撤销 `bf6c2ff`、`262503b`、`e210e52`，基线契约测试提交 `f9b07de` 对原实现全部通过；本批未改变 `dispatch_lock`、事务边界、数据库结构或任何在线任务状态机，无在途任务风险。
- **下一步**：进入 R3c，先锁定 `native.py` 中保活、健康判断与停机排空的契约测试，再分批隔离，确保最终释放前按 owner 重读租约且仅排空返回 `allow` 才允许释放。

### R3c 实施记录（2026-12-20 · `d22f674` / `f6a8219` / `bbce51a` / `a815ba6` / `d830eaa`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R3c / 基线 `767f599`（R3b 收官），基线契约测试提交 `d22f674`（先用既有 `native` / `Scheduler` / `WatchdogScheduler` 公开入口锁定 16 项保活、健康判断、停机排空与最终释放门禁状态机测试），保活隔离提交 `f6a8219`，健康判断隔离提交 `bbce51a`，停机排空/租约保护隔离与最终释放门禁加固提交 `a815ba6`，独立单测与子进程无环/懒导入隔离守护提交 `d830eaa`。
- **变更边界及保留入口**：
  - 新建保活叶模块 [native_keepalive.py](../../api/app/gpu/native_keepalive.py)（323 行），承接 `lease_identity`（`_lease_identity`）、`smart_keepalive_allowed`（`_smart_keepalive_allowed`）、`keepalive_lease`、`keepalive_active_lease` 与 `record_runtime_check_hint`。保持 `.colab` 与 `.instances` 的函数级懒导入，零反向依赖 `native`/`scheduler`/Web/SSH 栈；同步解耦 [scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)（3 处保活调用，使仅做活跃/待命保活的 watchdog tick 无需导入 `native.py`）、[scheduler.py](../../api/app/gpu/scheduler.py)（`record_runtime_check_hint`）与 [instances.py](../../api/app/gpu/instances.py)（`lease_identity`）。
  - 新建健康判断叶模块 [native_health.py](../../api/app/gpu/native_health.py)（248 行），承接 `NATIVE_TUNNEL_ALERT_SECONDS`（600s）、`NATIVE_PLUGIN_UNSAVED_ALERT_SECONDS`（300s）、`PluginSyncError`、`runtime_deleted`、`native_proxy_healthy`、`read_runtime_state`、`probe_busy_state`、`log_native_health_failure`、`plugin_sync_health`、纯阈值决策函数 `evaluate_native_health` 与持久化/告警入口 `update_native_health`。继续使用 `studio.native` logger 与懒导入 `.colab` / `app.telegram_notify`。
  - 新建停机排空与租约保护模块 [native_drain.py](../../api/app/gpu/native_drain.py)（934 行），承接 `NATIVE_DRAIN_TIMEOUT_SECONDS`、`NATIVE_DRAIN_SLICE_TIMEOUT_SECONDS`、`NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS`、`NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS`、`native_sync_potentially_dirty`、`quarantine_native_lease`、`recover_or_quarantine_lost_keys`、`sync_output_completions`、`drain_remote`、`ensure_native_drained` 与 `protect_lease`；同步将 [instance_routes.py](../../api/app/instance_routes.py) 的 `native_sync_potentially_dirty` 切换至 `native_drain`。
  - [native.py](../../api/app/gpu/native.py) 完整保留全部既有公开与内部符号及常量/异常同一对象绑定，并通过薄转发向三个新模块注入可测试回调（`_drain_remote`、`_runtime_deleted`、`busy`、`busy_state_for`、`sync_plugins`、`backend_target`、`keepalive_lease`、`ensure_native_drained`、`protect_lease`），全部既有测试零修改通过。
  - 在 [scheduler.py](../../api/app/gpu/scheduler.py)（`_cleanup`）与 [scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)（`_cleanup_orphan_lease`）两条最终释放路径上加固门禁：在 `provider.inspect` 之后、`close_ssh_session` 与 `provider.delete(handle)` 之前，按 `owner_id` 重读租约；若已转入 `quarantined`（且非 `force_stop`）保持隔离不释放；对 `native_comfy` 租约严格要求 `ensure_native_drained(...) == "allow"` 才允许关闭 SSH 并释放 VM，`quarantined` 保持隔离，`"wait"` 或任意非 `"allow"` 返回值一律失败关闭延后释放。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：① 调整 Colab 活跃/待命保活节流、失败重试间隔或池准入条件；② 调整隧道失联 10 分钟 / 插件未持久化 5 分钟告警阈值；③ 调整停机排空超时、硬熔断 10 秒快速排空、隔离原因或续期锁重检逻辑。拆分前均需在 2,836 行的 `native.py` 中穿梭于隧道代理、凭据加密、插件镜像与启动准入之间；拆分后分别只需修改 323 行的 `native_keepalive.py`、248 行的 `native_health.py` 或 934 行的 `native_drain.py`（全部 `< 1,500` 行）及 [test_native_keepalive_health_drain_r3c.py](../../tests/gpu/test_native_keepalive_health_drain_r3c.py)，且 `native.py` 降至 1,761 行（跌出 `>= 2,000` 行热点清单）。
  - 文件行数与范围：共涉及 8 个产品文件——`api/app/gpu/native.py` 2,836 → 1,761 行（-1,075 行），新增 `native_keepalive.py`（323 行）、`native_health.py`（248 行）、`native_drain.py`（934 行），`scheduler.py` 3,071 → 3,079 行（+8 行）、`scheduler_watchdog.py` 716 → 719 行（+3 行）、`instances.py` 3,109 → 3,109 行、`instance_routes.py` 532 → 533 行（+1 行）；新增测试 923 行（`tests/gpu/test_native_keepalive_health_drain_r3c.py`，20 项，既有测试文件零修改）。
  - 依赖方向：`native_keepalive` 与 `native_health` 互不导入；`native_drain` 仅单向依赖 `native_health`、`native_keepalive`、`native_idle`；`native` 单向依赖上述模块；三者均不反向导入 `native`、`native_routes`、`scheduler`、`model_library`、`fastapi`、`starlette`、`asyncssh` 或 `PIL`。独立子进程同时验证：执行活跃 Colab 保活的 `WatchdogScheduler.watchdog()` tick 不再导入 `app.gpu.native` 与 `app.gpu.scheduler`。
- **专项与完整验证结果、既有失败、未验证项**：
  - R3c 重点回归（`test_native_keepalive_health_drain_r3c.py` 20 项、`test_native_stop_drain.py`、`test_native_health_alerts.py`、`test_worker_roles.py`）：**51/51 通过**（0 失败，6.46s）；扩展生命周期专项（含 `test_native_comfy.py`、`test_native_ssh.py`、`test_native_adoption_lifecycle.py`、`test_native_external_adoption.py`、`test_instance_renewal.py`、`test_drive_encryption_worker_isolation.py`、`test_auto_recovery.py`、`test_lora_training_foundation.py`、`test_batch3_perf.py`）：**334/334 通过**（0 失败，28.67s）。
  - 完整离线验证（`d830eaa`）：后端 `ruff check api packages/studio-client/src tests` 0 错；`pytest -q` **2,093 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，265.49s，较 R3b 新增 20 项）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **356 通过，0 失败，0 跳过**（3.18s）、`tsc -b && vite build` 通过（5.53s）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R3c 无前端 UI 改动，未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `d830eaa`（独立单测与隔离守护）、`a815ba6`（停机排空与释放门禁）、`bbce51a`（健康判断）与 `f6a8219`（保活），基线契约测试提交 `d22f674` 对原实现全部通过；本批未改变 `dispatch_lock`/`admission_lock` 锁序、数据库表结构或任何在线任务状态机，仅加固释放前按 owner 重读与严格 `allow` 放行门禁，无新增提前释放或重复扣费风险。
- **下一步**：进入 R3d，先锁定 [scheduler.py](../../api/app/gpu/scheduler.py) 规格选择、分配重试判断与执行/清理边界的契约测试，再沿用既有 `scheduler_*` 分工分批拆分，保持每次 tick 持久化边界与锁外外部 I/O 约束不变。

### R3d 实施记录（2026-12-20 · `49e9edb` / `36c1f87` / `1d7858b` / `63bad28` / `a73481e` / `c822e33`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R3d / 基线 `9723d29`（R3c 收官），基线契约测试提交 `49e9edb`（先用既有 `Scheduler` 公开入口锁定 6 项规格选择、分配重试/未知分配恢复、进程重启恢复、锁外外部 I/O 与重复清理幂等测试），规格选择与分配重试提取提交 `36c1f87`，执行阶段提取提交 `1d7858b`，清理与失败结算提取提交 `63bad28`，共享 job-kind 判定收敛至 `scheduler_core.py` 提交 `a73481e`，独立纯决策单测与子进程无环/worker 角色隔离守护提交 `c822e33`。
- **变更边界及保留入口**：
  - 新建规格选择与分配重试模块 [scheduler_allocation.py](../../api/app/gpu/scheduler_allocation.py)（1,047 行），提取独立纯函数 `SpecIneligibleError`、`spec_key_string`、`spec_has_gpu`、`choose_matching_spec`、`build_error_diagnostics`、`classify_colab_create_error`（Option A 仅预 POST 临时异常重试一次 / 既定 `prior_unknown` 不得降级为未分配 / 未知结果进入核验）、`classify_recovery_outcome`，以及 `SchedulerAllocationMixin`（`_ensure_lease`、`_select_spec`、`_recover_unknown_create`、`_sample_allocation_baseline`、`_allocation`、`_allocation_failed`、`_prepare`）。
  - 新建执行阶段模块 [scheduler_execution.py](../../api/app/gpu/scheduler_execution.py)（1,059 行），提取 `MAX_OUTPUT_BYTES`、`_START_RETRY_DELAYS`、`_START_BUDGET_SECONDS`、`_STAGE_TEXT`、纯函数 `encode_inline_outputs` 与 `build_result_metadata`，以及 `SchedulerExecutionMixin`（`_record_native_ssh_probe`、`_fail_native_ssh`、`_load`、`_note_restored`、`_weight_external_context`、`_model_cache`、`_lora_cache`、`_run`、`_result_metadata`、`_write_local_metadata`、`_upload`）。
  - 新建清理与失败结算模块 [scheduler_cleanup.py](../../api/app/gpu/scheduler_cleanup.py)（683 行），提取纯函数 `classify_cleanup_reconciliation` 与 `SchedulerCleanupMixin`（`_trusted_plugin_cleanup`、`_begin_failure`、`_record_usage`、`_finish_cleanup`、`_notify_terminal_job`、`_cleanup`），完整保留 R3c 最终释放前按 owner 重读租约与仅 `allow` 放行门禁。
  - 将共享纯 job-kind 判定（`is_reverse`、`borrowed_native`、`is_caption`、`borrowed_native_caption`、`is_lora_train`、`is_fizgig_native`、`is_training_job`）与阶段文案常量（`CAPTION_STAGE_TEXT`、`TRAIN_STAGE_TEXT`）收敛至零 Web/SSH 依赖的 [scheduler_core.py](../../api/app/gpu/scheduler_core.py)（466 → 534 行），并由 [scheduler_reverse.py](../../api/app/gpu/scheduler_reverse.py)、[scheduler_caption.py](../../api/app/gpu/scheduler_caption.py)、[scheduler_train.py](../../api/app/gpu/scheduler_train.py) 原样重导出，消除三份新模块对 `fastapi`/`starlette` 的传递依赖且无规则重复。
  - [scheduler.py](../../api/app/gpu/scheduler.py) 缩减至 679 行（保留 `__init__`、注入时钟/工厂、`_set_state`、`_validate`、`_check_cu`、`_has_capacity_blocker`、`_advance`、轮转调度 `_claim_next_job`、`tick`、`cancel`、`stop` 及全部公开重导出），每次 `tick()` 的单阶段持久化边界、`dispatch_lock`/`admission_lock` 范围与锁外外部 I/O 语义完全不变。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：① 调整 GPU/CPU 规格匹配或分配重试/未知分配核验判定；② 调整执行启动重试、输出校验编码或原生 SSH 就绪交接；③ 调整释放重试退避、使用账务结算或清理核验文案。拆分前均需在 3,079 行的 `scheduler.py` 中穿梭于完整状态机之间；拆分后分别只需修改对应的独立模块（683–1,059 行，全部 `< 1,500` 行）及 [test_scheduler_r3d.py](../../tests/gpu/test_scheduler_r3d.py)，`scheduler.py` 降至 679 行（跌出 `>= 2,000` 行热点清单）。
  - 文件行数与范围：共涉及 8 个产品文件——`api/app/gpu/scheduler.py` 3,079 → 679 行（-2,400 行），新增 `scheduler_allocation.py`（1,047 行）、`scheduler_execution.py`（1,059 行）、`scheduler_cleanup.py`（683 行），`scheduler_core.py` 466 → 534 行（+68 行），`scheduler_reverse.py` 430 → 423 行（-7 行）、`scheduler_caption.py` 578 → 560 行（-18 行）、`scheduler_train.py` 1,370 → 1,333 行（-37 行）；新增测试 825 行（`tests/gpu/test_scheduler_r3d.py`，9 项，既有测试文件零修改）。
  - 依赖方向：`scheduler` → `scheduler_{core,instances,watchdog,reverse,caption,train,allocation,execution,cleanup}`；三份新模块彼此互不导入且均不反向导入 `scheduler`、`fastapi`、`starlette`、`asyncssh` 或 `PIL`。独立子进程同时守护：`worker.main(["watchdog", "--once"])` 与 `worker.main(["model-worker", "--once"])` 均不导入 `scheduler` 及三份新模块。
- **专项与完整验证结果、既有失败、未验证项**：
  - R3d 重点回归（`test_scheduler_r3d.py` 9 项、`test_v020_scheduler.py`、`test_allocation_retry.py`、`test_ccu_reconciliation.py`、`test_worker_roles.py`）：**83/83 通过**（0 失败，12.55s）；分配专项 **157/157 通过**、执行专项 **99/99 通过**、清理与生命周期专项 **193/193 通过**（含 3 subtests）。覆盖规格拒绝不静默切换、预 POST 单次重试、分配结果未知（缺失重试 / 存在清理 / 既定未知不降级）、进程重启（创建中 / 启动中）、锁外外部 I/O 与重复清理幂等无重复扣费。
  - 完整离线验证（`c822e33`）：后端 `ruff check api packages/studio-client/src tests` 0 错；`pytest -q` **2,102 通过，0 失败，0 跳过**（3 subtests 通过，19 条弃用警告，269.20s，较 R3c 新增 9 项）；前端 `test:contract` 6/6、`node --test tests/*.test.mjs` **356 通过，0 失败，0 跳过**（3.01s）、`tsc -b && vite build` 通过（5.69s）。既有失败 0 项。
  - 未验证项：同 R0 环境说明，未联网执行 `uv sync`/`npm ci`；R3d 无前端 UI 改动，未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `c822e33`、`a73481e`、`63bad28`（清理）、`1d7858b`（执行）与 `36c1f87`（分配），基线契约测试提交 `49e9edb` 对原 `scheduler.py` 全部通过；本批未改变持久化边界、锁边界、数据库结构或任何在线任务状态机，无新增重复分配、重复扣费或提前释放风险。
- **下一步**：R3（R3a/R3b/R3c/R3d）已全部完成，下一步进入 R4a，先用模拟 Drive 锁定 [drive_account_migration_copy.py](../../api/app/gpu/drive_account_migration_copy.py) 的本地暂存、预算检查、断点上传及暂停/恢复/重试/取消契约测试，再分批迁出并核对清理授权边界。

### R4a 实施记录（2026-12-20 · `a68cdab` / `1db15a1` / `9c10b68` / `63eea62` / `38bc78a` / `5b647c9` / `f276660` / `123f73c` / `a7fa119` / `f0fb12f`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R4a / 基线 `620fe71`（R3d 收官），模拟 Drive 基线契约测试提交 `a68cdab`（先用既有 `drive_account_migration` 与 `drive_account_migration_copy` 公开及内部入口锁定 4 组本地暂存/预算、断点上传、生命周期控制与两类清理独立授权契约），本地暂存/信号/预算提取提交 `1db15a1`，断点上传/租约续租/漂移校验提取提交 `9c10b68`，生命周期控制逐个迁出提交 `63eea62`（暂停与幂等/版本校验）、`38bc78a`（通道预演与恢复）、`5b647c9`（失败项重试）、`f276660`（取消），未切流目标残留清理隔离提交 `123f73c`，新模块延迟导入收敛提交 `a7fa119`，独立模块单一真源与子进程无环/轻依赖隔离守护提交 `f0fb12f`。
- **变更边界及保留入口**：
  - 新建零重依赖本地暂存与信号叶模块 [drive_account_migration_staging.py](../../api/app/gpu/drive_account_migration_staging.py)（332 行），承接 `STREAM_READ_BYTES`、`DEFAULT_VPS_STAGING_SAFETY_MARGIN_BYTES`、`_PauseAccountJobSignal`、`_ItemDriftConflict`、`_ItemTransferFailure`、`_RuntimeMetrics`、`_current_rss_bytes`、`_read_cgroup_memory_bytes`、`_reject_symlink_strict`、`_ensure_secure_staging_dir`、`_prepare_item_staging_dir`、`_cleanup_item_staging`、`_cleanup_job_staging`、`_measure_job_staging_usage`、`_reconcile_job_local_staging`、`_check_local_disk_budget` 与 `_hash_regular_file_streaming`。仅依赖 Python 标准库与轻量 [drive_account_migration_jobs_db.py](../../api/app/gpu/drive_account_migration_jobs_db.py)。
  - 新建断点上传、租约护栏与漂移校验模块 [drive_account_migration_upload.py](../../api/app/gpu/drive_account_migration_upload.py)（1,017 行），承接 `RESUMABLE_CHUNK_GRANULARITY`、`DEFAULT_UPLOAD_CHUNK_BYTES`、`DEFAULT_WORKSPACE_LOCK_TTL_SECONDS`、`_DRIVE_ITEM_FIELDS`、`_AccountMigrationLeaseContext`、`_fetch_file_meta`、`_generate_single_file_id`、`_stream_download_to_path`、`_stream_readback_hash`、`_validate_resumable_session_uri`、`_parse_range_confirmed_offset`、`_cancel_resumable_session_best_effort`、`_create_verified_target_folder`、`_verify_source_item_unchanged`、`verify_job_scope_and_verified_targets`、`_reconcile_remote_target_by_id` 与 `_resumable_upload_attempt`。
  - 新建生命周期控制模块 [drive_account_migration_controls.py](../../api/app/gpu/drive_account_migration_controls.py)（1,395 行），承接共享幂等/乐观并发版本校验辅助（`_require_idempotency_key`、`_check_existing_command_in_tx`、`_assert_expected_version`）并按提交逐个迁入 `pause_migration_job`、`preview_migration_transport`、`resume_migration_job`、`retry_failed_migration_items` 与 `cancel_migration_job`。
  - 新建未切流目标残留清理模块 [drive_account_migration_target_cleanup.py](../../api/app/gpu/drive_account_migration_target_cleanup.py)（817 行），显式区分两类独立清理服务：
    - **未切流目标残留清理**（`preview_target_staged_cleanup` / `execute_target_staged_cleanup` + `_has_any_business_reference_to_file_id`）：独立受控于 `copy_enabled`、`cutover_committed_at is None`、`state in {"copy_verified", "cancelled", "failed"}`、`kind == "target_staged_cleanup"` 与 `confirmed=True`，仅对目标 B 未被外部修改且无业务引用的作业新建暂存副本执行 `PATCH {"trashed": True}`（零 `DELETE`、零源端 A 写入）。
    - **切流后源端回收**（复用既有 [drive_account_migration_cleanup.py](../../api/app/gpu/drive_account_migration_cleanup.py) 的 `preview_source_trash_cleanup` / `execute_source_trash_cleanup`）：保持独立受控于 `source_trash_enabled`、`cutover_committed_at is not None`、`validation_json.passed is True`、`accepted_at`、`source_disposition_effective == "trash_after_verify"`、`state in {"awaiting_cleanup", "completed_with_errors"}`、`kind == "source_trash_cleanup"` 及工作负载空闲/目标副本安全校验。
    - `preview_migration_cleanup` 与 `execute_migration_cleanup` 仅作为无合并授权条件的薄分发入口，严禁混用两类预演或合并授权条件。
  - [drive_account_migration_copy.py](../../api/app/gpu/drive_account_migration_copy.py) 缩减至 2,855 行（保留密钥准备 `prepare_job_keys`、目标隔离暂存目录 `_ensure_target_isolated_staging_dir`、单对象复制编排 `_process_single_colab_cpu_item` / `_process_single_migration_item`、`run_account_migration_job` 及全部既有符号原对象重导出；后续若继续细拆，下一处自然边界为将 947 行的 Colab 中转单文件执行与 804 行的本地复制单文件执行分离）。[drive_account_migration.py](../../api/app/gpu/drive_account_migration.py) 门面保持全部公开入口不变并直接指向各权威新模块；[drive_account_migration_routes.py](../../api/app/drive_account_migration_routes.py) 与 [worker.py](../../api/app/worker.py) 零改动。
- **`drive_account_migration_*` 调用关系盘点（R4a 收官态）**：
  - **外部调用方**：[drive_account_migration_routes.py](../../api/app/drive_account_migration_routes.py)（HTTP 路由全量走 `drive_account_migration` 门面）；[drive_storage_routes.py](../../api/app/drive_storage_routes.py) 与 11 个业务服务（`caption_service`、`dataset_service`、`fizgig_session_service`、`google`、`model_library`、`native`、`native_admission`、`native_external_adoption`、`native_outputs`、`native_outputs_routes`、`native_workspace`、`train_service`）调用 `drive_account_migration` 门面的并发保护/撤销停止接口；[drive_storage_governance.py](../../api/app/gpu/drive_storage_governance.py) 复用 `drive_account_migration_cleanup` 的源端永久删除前核验与结果记录；[mcp.py](../../api/app/gpu/mcp.py) 仅调用 `drive_account_migration_colab` 与 `drive_account_migration_worker` 的远端中转脚本拼装；[scheduler_watchdog.py](../../api/app/gpu/scheduler_watchdog.py)、[local_storage.py](../../api/app/local_storage.py) 与 [worker.py](../../api/app/worker.py) 仅通过轻量 `drive_account_migration_jobs_db` 轮询/回收租约与保护暂存目录（`worker.py` 仅在确实存在待跑作业时懒导入 `drive_account_migration`）。
  - **内部无环层次**：`jobs_db`（308 行）→ `staging`（332 行）→ `upload`（1,017 行）→ `controls`（1,395 行）→ `target_cleanup`（817 行）；`copy`（2,855 行）、`cutover`（3,227 行）、`colab`（2,116 行）与 `cleanup`（2,108 行）均已解除对 `copy` 的反向依赖，全部改为直接依赖 `staging` / `upload` / `controls`（及 `drive_encryption_migration._drive_content_revision_drifted`）；`extended`（2,233 行）与 `worker`（1,151 行）保持零迁移内外部循环依赖。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：① 调整本地暂存符号链接/越界防护或磁盘安全余量检查；② 调整 256 KiB 分块续传、409/410 目标 ID 对账或暂停后漂移校验；③ 调整暂停/通道切换恢复/失败重试/取消的幂等与版本并发控制；④ 调整未切流目标残留清理的白名单校验。拆分前均需在 6,034 行的 `drive_account_migration_copy.py` 中穿梭于完整复制与 Colab 中转逻辑之间，且 `cutover`/`colab`/`cleanup` 全部反向耦合 `copy.py`；拆分后分别只需修改对应的独立模块（332–1,395 行，全部 `< 1,500` 行）及 [test_drive_account_migration_r4a.py](../../tests/gpu/test_drive_account_migration_r4a.py)。
  - 文件行数与范围：共涉及 9 个产品文件——`api/app/gpu/drive_account_migration_copy.py` 6,034 → 2,855 行（-3,179 行，跌出 `>= 5,000` 行超大文件清单），新增 `drive_account_migration_staging.py`（332 行）、`drive_account_migration_upload.py`（1,017 行）、`drive_account_migration_controls.py`（1,395 行）、`drive_account_migration_target_cleanup.py`（817 行）；4 个同族模块仅更新导入（`drive_account_migration.py` 4,401 → 4,409、`drive_account_migration_cleanup.py` 2,108 → 2,108、`drive_account_migration_colab.py` 2,116 → 2,116、`drive_account_migration_cutover.py` 3,223 → 3,227）；新增测试 1,185 行（`tests/gpu/test_drive_account_migration_r4a.py`，11 项，既有测试文件零修改）。
  - 依赖方向：4 个新模块顶层均不导入 `drive_account_migration`、`drive_account_migration_copy`、`drive_account_migration_cleanup`、`native`、`fastapi`、`starlette` 或 `PIL`（`staging` 亦不导入 `drive` 与 `httpx`），独立子进程逐一验证零循环导入与轻依赖隔离；`WatchdogScheduler` 轻量隔离测试继续全绿。
- **专项与完整验证结果、既有失败、未验证项**：
  - R4a 专项后端验证（全部 `tests/gpu/test_drive_account_migration_*.py` 含 `r4a` 11 项与 `phase0`/`phase1a`/`phase1b`/`phase2`/`phase3`/`phase4`/`schema` + `tests/test_drive_storage_governance.py` + `tests/test_worker_roles.py` + `tests/gpu/test_drive_encryption_worker_isolation.py`）：**92/92 通过**（0 失败，5 条既有弃用警告，109.14s）。
  - 完整离线验证（`f0fb12f`）：
    - 后端 Lint（`.venv/bin/ruff check api packages/studio-client/src tests`）：通过（0 错）。
    - 后端全量测试（`.venv/bin/python -m pytest -q`）：**2,113 通过，0 失败，0 跳过**（3 subtests 通过，19 条既有弃用警告，851.29s，较 R3d 新增 11 项）。
    - 前端契约（`npm --prefix web run test:contract`）：**6/6 通过**。
    - 前端迁移专项（`(cd web && node --test tests/drive-account-migration.test.mjs)`）：**3/3 通过**；其余非 JSDOM 前端测试 **334/334 通过**。
    - 前端构建（`npm --prefix web run build`）：`tsc -b && vite build` 通过（15.25s）。
  - 环境限制与未验证项：当前容器预装的 `web/node_modules` 未包含 `jsdom`（`web/package.json` 声明为 `^26.1.0`，离线环境未联网执行 `npm --prefix web ci`），导致依赖 `jsdom` 的 3 个前端测试文件（`drive-migration-wizard.test.mjs`、`model-library-styles.test.mjs`、`page-state-hooks.test.mjs`）报 `ERR_MODULE_NOT_FOUND: Cannot find package 'jsdom'`，R4a 未改动任何 `web/` 文件，属环境预装依赖差异而非代码回归；另同 R0 说明未联网执行 `uv sync`，R4a 无 UI 改动未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `f0fb12f`、`a7fa119`、`123f73c`（目标清理）、`f276660`（取消）、`5b647c9`（重试）、`38bc78a`（通道预演与恢复）、`63eea62`（暂停）、`9c10b68`（上传与漂移校验）与 `1db15a1`（暂存与预算），基线契约测试提交 `a68cdab` 对原 `drive_account_migration_copy.py` 全部通过；本批未改变数据库表结构、检查点状态机、租约 fencing 或清理授权条件，无新增在途任务、提前删除或源端误回收风险。
- **下一步**：进入 R4b，用模拟 Drive 系统覆盖传输中断、凭据失效、同一幂等键重放、版本冲突、源文件变化和错误账号，核对复制对象、检查点、事务提交与清理清单，并跑通迁移、治理、加密故障注入及 Web 迁移向导测试。

### R4b 实施记录（2026-12-20 · `dd8df5e` / `8e802a4`）

- **日期 / 批次 / 基线与实现提交**：2026-12-20 / R4b / 基线 `d9280a0`（R4a 收官），安全边界加固提交 `dd8df5e`（将断点上传探测/分块 PUT 与流式回读中的 HTTP 401/403 统一转为 `_PauseAccountJobSignal("DRIVE_ACCOUNT_REAUTH_REQUIRED")` 安全暂停，并在 `resume_migration_job`、`preview_migration_cutover`、`execute_migration_cutover` 补齐 `PHYSICAL_ACCOUNT_CHANGED` 账号绑定前置校验），模拟 Drive 失败恢复与限域永久删除回归套件提交 `8e802a4`。
- **变更边界及保留入口**：
  - [drive_account_migration_upload.py](../../api/app/gpu/drive_account_migration_upload.py)（1,017 → 1,047 行，+30 行）：`_stream_readback_hash`（单次 401 刷新重试之后）、`_resumable_upload_attempt` 的会话探测 `probe`、零字节 `put_zero` 与分块 `put_resp` 遇到 HTTP 401/403 时，与 `_fetch_file_meta`/`_generate_single_file_id`/`_stream_download_to_path`/`init_resp` 保持同一策略，立即抛出 `_PauseAccountJobSignal("DRIVE_ACCOUNT_REAUTH_REQUIRED", ..., target_state="paused")`，保留已确认偏移与检查点而不把单个对象误标为 `failed`。
  - [drive_account_migration_controls.py](../../api/app/gpu/drive_account_migration_controls.py)（1,395 → 1,399 行，+4 行）：`resume_migration_job` 在执行远端漂移检查前校验 `src_drive.account_id == src_acct` 与 `dst_drive.account_id == dst_acct`，不匹配直接报 409 `PHYSICAL_ACCOUNT_CHANGED`。
  - [drive_account_migration_cutover.py](../../api/app/gpu/drive_account_migration_cutover.py)（3,227 → 3,239 行，+12 行）：`preview_migration_cutover` 与 `execute_migration_cutover` 在消费 `cutover` 预演快照与切入 `publishing` 状态**之前**校验 `source_storage`/`target_storage` 物理账号绑定，错误账号立即回滚并保持 `awaiting_cutover` 与预演未消费。
  - 新建模拟 Drive 失败恢复测试套件 [test_drive_account_migration_r4b.py](../../tests/gpu/test_drive_account_migration_r4b.py)（1,340 行，6 项端到端场景），零真实凭据/密钥/用户文件内容落盘或入日志：
    1. **传输中断恢复**：源端流式下载 `httpx.ConnectError` 自动重试恢复 + 目标端分块 PUT 中途 `httpx.ReadTimeout` 保留 `confirmed_offset = 256 KiB` 与原预生成 `new_file_id`；`retry_failed_migration_items` 后从 256 KiB 续传至 `checkpoint = verified`，仅 1 条 attempt 记录、零重复对象、目标 SHA-256 一致、源端全程仅 `GET`。
    2. **凭据失效与撤销防护**：目标端第 1 块 308 后中途触发 HTTP 403 → 作业立即安全暂停（`state="paused"`、`pause_reason="DRIVE_ACCOUNT_REAUTH_REQUIRED"`、`guard_phase="paused"`、条目保持 `pending` 且偏移保留）；流式回读 403 同步转为暂停信号；`stop_migration_on_credential_revoke` 推进 `lease_epoch` 阻断旧执行器并暂停护栏；恢复授权后可顺利续跑完成。
    3. **全生命周期幂等重放/冲突与版本冲突**：覆盖 `consume_preview_and_create_job`、`execute_migration_cutover`（原子切流提交）与 `execute_migration_cleanup(action="source_trash")` 的同键重放（`replayed=True` 且零额外 Drive 写请求）、同键改参 `409 IDEMPOTENCY_CONFLICT` 与过期 `expected_version` `409 VERSION_CONFLICT`，核对 `verified` → `published` → `source_trashed` 检查点演进与零 `DELETE`。
    4. **源文件变化与漂移阻断**：复制前源修改 → 隔离为 `conflict`/`SOURCE_DRIFTED` 且不改源端；暂停期间修改已验证核心文件 → `resume_migration_job` 拒绝（`SOURCE_DRIFTED`）；切流预演后修改源文件 → `execute_migration_cutover` 拒绝且 `cutover_committed_at` 保持为空、作业维持 `awaiting_cutover`。
    5. **错误账号、跨 owner 与物理盘/算力委托分别解析**：算力账号 `acct-compute`（`drive_account_id="acct-a"`、无自有 Drive 凭据）在业务委托路径解析为 `acct-a`，但在物理盘路径 `DriveStorage.for_physical_account(..., "acct-compute")` 严格拒绝委托回退；错误账号在 `preview`、`run`、`resume`、`preview_cutover`、`execute_cutover` 均报 `PHYSICAL_ACCOUNT_CHANGED`；跨 owner 访问报 404；单事务切流原子提交将 `acct-compute.drive_account_id` 从 `acct-a` 切换至 `acct-b`。
    6. **默认保留源件与限域永久删除绑定**：省略 `source_disposition` 默认 `"keep"`，完成 `copy → cutover → validate → accept` 后源端全程仅 `GET` 且 `source_trash` 报 `SOURCE_DISPOSITION_KEEP`；启用 `trash_after_verify` 后，[drive_storage_governance.py](../../api/app/gpu/drive_storage_governance.py) 的限域永久删除拒绝 `trash_empty`、拒绝错误物理账号、拒绝未在确认清单内的回收站文件、拒绝跨作业 ID 绑定（全报 `TRASH_SCOPE_RESTRICTED`），仅对确认子集 `[wf1_id]` 发起 `DELETE`，完整保留未选中的 `wf2_id`、无关回收站文件与目标盘全部文件，并准确写入 6 桶回收报告（`permanently_deleted` / `still_using_quota`）。
- **同一变更场景前后对照与依赖变化**：
  - 变更场景：修改 Drive 分块上传/回读的 401/403 故障处理或补齐切流/恢复前置物理账号守卫。得益于 R4a 拆分，本次加固仅触及 `drive_account_migration_upload.py`（+30 行）、`drive_account_migration_controls.py`（+4 行）与 `drive_account_migration_cutover.py`（+12 行），未触碰 2,855 行的 `drive_account_migration_copy.py` 与 4,409 行的 `drive_account_migration.py`，依赖方向保持无环。
  - 文件行数与范围：共涉及 3 个产品文件（+46 行，0 删除），新增测试 1,340 行（`tests/gpu/test_drive_account_migration_r4b.py`，6 项，既有测试零修改）。
- **专项与完整验证结果、既有失败、未验证项**：
  - R4b 指定专项后端验证（全部 `tests/gpu/test_drive_account_migration_*.py` 含 `r4a`/`r4b`/`phase0`–`phase4`/`schema` + `tests/test_drive_storage_governance.py` + `tests/gpu/test_drive_encryption_fault_injection.py` + `tests/gpu/test_drive_encrypted_governance.py` + `tests/gpu/test_drive_encryption_worker_isolation.py`）：**117/117 通过**（0 失败，5 条既有弃用警告，138.28s）。
  - R4b 前端迁移/加密/治理专项：`npm --prefix web run test:contract` **6/6 通过**；`(cd web && node --test tests/drive-account-migration.test.mjs tests/drive-encryption-migration.test.mjs tests/drive-encryption-governance.test.mjs tests/drive-encryption-settings.test.mjs tests/drive-storage-governance.test.mjs)` **25/25 通过**（672ms）；`npm --prefix web run build`（`tsc -b && vite build`）通过（15.93s）。
  - 完整离线验证（`8e802a4`）：后端 `ruff check api packages/studio-client/src tests` **0 错**；后端全量 `pytest -q` **2,118 通过，1 失败，0 跳过**（3 subtests 通过，19 条既有弃用警告，838.86s）。该 1 项失败为无关测试 `tests/gpu/test_native_routes_and_admission_r3b.py::TestNativeAdmissionContracts::test_concurrent_starts_coalesce_same_spec_and_block_different_spec` 在全量高负载下 5s 线程 `join` 超时，单独复跑 `tests/gpu/test_native_routes_and_admission_r3b.py` **14/14 全部通过**（16.19s），确认非 R4b 回归。
  - 环境限制与未验证项：同 R4a 说明，当前离线环境预装的 `web/node_modules` 缺少 `jsdom`（未联网运行 `npm --prefix web ci`），导致依赖 `jsdom` 的 [drive-migration-wizard.test.mjs](../../web/tests/drive-migration-wizard.test.mjs) 无法在本离线容器执行（R4b 未修改任何 `web/` 文件，纯 Node 迁移向导与 API 契约测试 [drive-account-migration.test.mjs](../../web/tests/drive-account-migration.test.mjs) 3/3 全部通过）；未联网执行 `uv sync`，R4b 无前端 UI 改动未跑 `scripts/verify_offline.py` 与真机 Colab/Drive 验收。
- **回退范围及在途任务风险**：回退可按逆序单独撤销 `8e802a4`（测试）与 `dd8df5e`（401/403 暂停与物理账号前置守卫）；本批仅收紧凭据失效暂停与错误账号拦截条件，未修改数据库结构、检查点格式或删除策略，无新增在途任务或数据损坏风险。
- **下一步**：进入 R4c，核对 [mcp.py](../../api/app/gpu/mcp.py) 与 [native_runtime.py](../../api/app/gpu/native_runtime.py) 的远端脚本分发清单，在不含仓库源码的临时目录验证独立加载和启动，再评估 `runtime_worker.py` 与 `native_drive_sync.py` 是否适合拆分并跑通 `test_native_bootstrap_artifacts.py`、`test_native_mountless_boot.py` 与 `test_native_drive_sync.py`。

### R4c 实施记录（2026-12-20 · `5dacfa6` / `971db83` / `101767e`）

基线 `d620816`。先在 [独立分发测试](../../tests/gpu/test_remote_distribution.py) 锁定现有入口和二次复制（`5dacfa6`），再复现默认配置漏发文件（`971db83`，6 通过、1 失败），最后统一分发规则（`101767e`）。涉及 2 个产品文件，[mcp.py](../../api/app/gpu/mcp.py) 2,546 → 2,532 行，[native_runtime.py](../../api/app/gpu/native_runtime.py) 2,043 → 2,051 行。新增测试 222 行。

**分发清单**　下表列出当前仓库实际下发或复制的 Python 文件。普通任务与 Native 均由 `MCPGPUExecutor.start` 调用 `build_bootstrap_code`。反推、打标、模型传输各有自己的启动入口。

| 入口 | 分发或复用的文件 |
| --- | --- |
| 普通任务，精简模式 | `runtime_worker.py`、`reverse_vm.py`。后者供任务启动时清理过期输入 |
| 普通任务关闭精简模式，或 Native 明文 / 加密启动 | 在上述两文件基础上增加 `native_runtime.py`、`node_persistence.py`、`native_drive_client.py`、`native_drive_sync.py`、`drive_crypto.py`。后两者沿用存在时打包的逻辑，需交钥时缺少加密模块会拒绝启动 |
| 本地模型 | 显式 `local` 或 Native 省略模式时，额外发送 `native_models.py`、`model_dependencies.py`、`model_sources.py` |
| Native 冷启动二次复制 | `native/` 先接收持久化、Drive 客户端、同步及加密四个文件，再接收本地模型三文件和 `runtime_worker.py`。另生成 `probe.py`、`watchdog.py` 和 ComfyUI 的状态扩展及启动保护脚本 |
| Native 恢复 | 已有 `state.json` 时核对连接方式、存储模式、commit、Comfy 和 Manager。Watchdog 自愈和 `build_rekey_sync_code` 依赖持久目录中的脚本与启动参数，不再下发源码 |
| 图片反推 / 批量打标 | 内联执行 `reverse_vm.py`，落盘 `reverse_worker.py`、`reverse_models.py`、`runtime_worker.py`。打标另加 `caption_batch_worker.py` |
| 模型传输 | `model_transfer_worker.py`、`model_sources.py`，使用单独的 `model-transfer/<execution_id>/` 目录 |

**局部变更验证**　原先 MCP 只在显式指定 `local` 时发送三个模型文件，远端却默认按 `local` 复制。省略字段时，冷启动会在复制时找不到文件。现在由 `native_runtime.py` 维护默认模式、模型清单和 Drive 文件选择，MCP 按需读取，普通精简任务不加载 Native 引导模块。增减现有分组内的脚本只需修改该模块及独立清单断言。控制面不导入同步守护和本地模型实现，远端不依赖 `app` 包。

**保留单文件的理由**

- [runtime_worker.py](../../api/app/gpu/runtime_worker.py) 保持 5,310 行。精简任务、反推、打标和 Native 模型目录携带的同级模块不同。后者仅复用模型缓存等能力，不能假定执行目录中的 `reverse_vm.py` 仍可见。增加顶层必需依赖会改变这些入口及独立 CLI 的加载条件。
- [native_drive_sync.py](../../api/app/gpu/native_drive_sync.py) 保持 5,578 行。未启用加密时，与 `native_drive_client.py` 两文件即可在 `python -S` 下导入。恢复时可能只有原持久目录，加密模块按需加载。增加必需文件前要先解决旧目录如何获取匹配版本的问题。本批不改变启动参数、队列格式或清理条件。

**验证**

- Python 3.12.16。运行 `.venv/bin/python -m pytest -q tests/test_native_bootstrap_artifacts.py tests/gpu/test_native_mountless_boot.py tests/gpu/test_native_drive_sync.py tests/gpu/test_remote_distribution.py`，指定 30 项及新增 7 项全部通过。子进程工作目录仅含下发产物与测试数据，`-S` 跳过可编辑安装，仅在需要第三方库时显式加入依赖目录。
- 真实启动代码重放未重复派生进程。用无效输入在模型下载和 GPU 计算前验证各 worker 的拒绝路径。Native 冷启动模拟系统安装与检出，在创建虚拟环境前验证两轮复制。持久目录独立导入模型和加密模块，启动同步守护、请求本机状态、停止再恢复。缺少密钥时 `hydrate` 和保存的 `serve` 命令均拒绝明文回退。
- 扩展回归 **248/248**（包含上述 37 项），覆盖 MCP、加密交钥与重新取钥、Watchdog、断点恢复、停机排空与清理、进程角色懒导入及三类专用 worker。另在临时目录模拟 GPU 与 Comfy 接口，复用已有服务得到 `native-ready.json`，以一条未完成上传验证清理返回 `aborted_unsynced`，队列文件仍在。
- 单独复测最小文件集。在无仓库导入路径的目录中，仅放 `runtime_worker.py` 可导入并执行 `workbench` 和 `teardown` 的无效请求校验。仅放同步守护与客户端可导入并执行 `serve --help`。另模拟缺少可选脚本的旧目录，确认要求交钥时缺少 `drive_crypto.py` 会拒绝启动，MCP 仍要求客户端文件存在。
- Web 使用 Node 22.23.2，`test:contract` 6/6、`node --test tests/*.test.mjs` 356/356、`tsc -b && vite build` 通过。本次环境已安装 `jsdom`。构建有既有分块大小提示。
- 后端完整离线验证（`101767e`）通过。`ruff check api packages/studio-client/src tests` 0 错，`.venv/bin/python -m pytest -q` **2,126 通过、0 失败、0 跳过**（另有 3 个子测试通过，19 条既有弃用警告，283.02 秒）。R4b 记录的并发超时未复现。
- 使用预装虚拟环境与 Web 依赖，未重新安装。未改页面交互，未运行 `verify_offline.py`。本次为离线验收，未连接真实 Colab、Drive 或 GPU。

**回退与下一步**　撤销 `101767e` 会恢复原分发规则及默认模式漏发问题。已有远端目录不会随代码回退而更新，在途任务继续按原标记恢复和排空，避免重复启动或删除未同步目录。R4 收官，下一步按 R5 检查调用方、保留入口及完整回归对照。
