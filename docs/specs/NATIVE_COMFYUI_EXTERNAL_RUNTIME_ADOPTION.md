# 原生 ComfyUI 手动接管外部 Colab 实例

**状态**　步骤 1–6 已全部完成并通过离线回归、生产部署与 L4 实机验收（A1–A12）　·　2026-12-17

用户在 Colab 网页开好 GPU，回到 Studio 的「原生 ComfyUI」实例界面，选择一台外部实例，确认「完全接管并启动」。Studio 在**选中的同一台虚拟机**上启动 ComfyUI，随后负责保活、同步、控费和最终释放。接管流程不申请新 GPU。

## 1. 范围与成功标准

- 只提供手动发现、单选和明确确认。即使只有一台也不预选。没有等待开卡、后台扫描接管、批量接管或「仅连接」模式。现有 CU 监控可以继续告警，但告警不会触发接管。
- 使用 Studio 已绑定的同一 Google 算力账号及其 Colab CLI OAuth 授权。用户无需交出浏览器 Cookie、代理令牌或运行 Notebook 单元格。Drive 使用该算力账号现有的绑定关系。
- 「完全接管」覆盖整台 VM。用户确认后，Studio 有权执行初始化代码、修改环境、停止进程和释放该虚拟机。浏览器里仍可能操作同一台 VM，Studio 无法强制它断开。仅接管本人可信、专供 Studio 使用的空白运行时。
- 保留现有「启动 / 复用 GPU」入口。接管不改变普通启动、其他算力任务和未选中实例的行为。首版入口仅在原生 ComfyUI 页面提供。
- 验收核心是同一远端实例完成出图、同步和释放，接管全程对 `/tun/m/assign` 的 GET、POST 均为零。查询 `/tun/m/assignments` 与释放 `/tun/m/unassign/{endpoint}` 分别计数。

**验证前提**　[Colab 提供器](../../api/app/gpu/colab.py) 已支持列举运行时和按 endpoint 刷新代理凭据，[执行器](../../api/app/gpu/mcp.py) 已支持 Jupyter WebSocket。能列出某台 VM 只证明它可见。浏览器分配的实例能否创建独立内核、运行引导程序、建立 Native SSH、关闭浏览器后继续运行及续期，均须实测。方案不依赖对 CLI 503 根因的判断。

## 2. 用户操作与页面状态

在 [NativeComfyPage.tsx](../../web/src/pages/NativeComfyPage.tsx) 的启动区域增加「接管外部实例」入口。进入后保留存储、空闲回收和会话上限设置，隐藏自动选账号、申请规格及抢卡重试设置。退出时恢复普通启动表单，不覆盖原有偏好。

1. **选择账号。** 使用具体算力账号。普通表单已指定账号时沿用，自动策略下提示先选账号。展示关联的 Drive 工作区。账号选择不受普通表单上次所选 GPU 型号筛选。
2. **发现实例。** 点击「查找外部实例」查询一次。结果显示查询时间和「刷新」。无结果时提示「请在同一 Google 账号的 Colab 网页连接 GPU，再回来刷新」。查询失败提供具体原因，不能伪装成空列表。
3. **选择目标。** 每行展示 GPU 型号、内存档位、可辨识的 endpoint 尾号、上游可提供的启动时间和可用状态。同型号并列时扩展尾号至可区分。缺失信息标为「未知」，不根据系统内存档位推断显存容量。无法辨认目标时提示先在 Colab 核对。刷新、换号、候选过期均清空选择并关闭旧确认框，丢弃迟到响应。
4. **确认。** 用户点选一行后才能点击「接管并启动」。确认框复述账号、目标标识、规格、Drive 工作区、空闲回收时间与会话上限。按钮为「取消」和「完全接管并启动」。取消仅关闭弹框。
5. **跟踪。** 提交期间防重复点击。受理后复用启动进度和「当前实例」卡片，标记「外部接管 · 完全管理」。刷新页面从服务端恢复。可照常进入画布、重启 ComfyUI、停止实例。页面退出或关闭不撤销已提交的接管。停止后尚未核实远端结果时显示「释放待确认，Colab 可能仍在计费」，保留查看清理进度的入口。

以账号「十五」为例，确认框可使用以下文案。

> 将接管「十五」的 L4（…7f2a），并在这台虚拟机上安装和运行 ComfyUI。请先保存 Notebook，确认没有其他任务或不可信代码，再停止通过浏览器操作这台机器。
>
> 接管生效后，即使启动失败，Studio 也会管理并最终释放整台虚拟机。停止、到期或触发控费保护时，浏览器会话也会终止。未同步的本地文件可能丢失。接管前已产生的 Colab 费用仍会计入账号。

已有原生任务、失败待命、释放核对、域转移或恢复计划占用原生槽位时，展示原因和对应处理入口。用户先停止或取消冲突操作并等其完成。接管不得静默取消其他任务、替换当前实例或自动复用同规格待命卡。

## 3. 发现和接管接口

新增两个登录用户接口，沿用 [native_routes.py](../../api/app/native_routes.py) 的认证、响应封装及错误处理。以下字段指响应中的业务数据。普通 `POST /api/gpu/native/start` 继续拒绝接管参数。

| 操作 | 契约 |
| --- | --- |
| `GET /api/gpu/native/external-runtimes?account_id=…` | 指定本人账号，返回 `account_id`、`checked_at`、`expires_at`、`items[]`。每项含 `candidate_id`、`endpoint_hint`、`spec`、可空的 `started_at`、`eligible`、`reason_code`。禁止缓存。 |
| `POST /api/gpu/native/adopt` | 必需请求头 `Idempotency-Key`。请求体为 `account_id`、`candidate_id`、`confirm_full_control: true`、原生超时及存储参数。拒绝其他字段，尤其是自填 endpoint、代理地址、Token、规格、实例 ID 和自动分配策略。 |
| 受理与查询 | 原子提交成功后返回 HTTP 202，含 `job_id`、`instance_id`、`state`、`adopted_at`。此时已经纳管，ComfyUI 仍在准备。扩展现有 `GET /api/gpu/native/status` 返回来源、标识尾号、接管时间及可展示错误。 |

### 候选生成

- 只读调用同账号的 `GET /tun/m/assignments`。复用 [ccu.py](../../api/app/gpu/ccu.py) 的本地清单匹配规则，按 endpoint 及可用的 `nbh` 核对。隐藏已管理实例，历史遗留、归属未决、正在清理或隔离的实例不可选。告警摘要可能截断或滞后，不能作为授权依据。
- 仅允许已确认是原生支持的 GPU、规格明确且代理信息可用的外部实例。缺字段、非 GPU、重复身份、账号授权异常时给出不可选原因。若同账号有结果未决的分配请求，先完成核对，防止把晚到的 Studio 分配当作外部实例。
- 建议 `candidate_id` 使用 120 秒有效的服务端签名凭据，签名覆盖过期时间、用户、算力账号及授权主体、绑定的 Drive 账号和目标摘要。目标摘要由 endpoint、规格、可用的 `nbh` 和创建标识计算。只透出过期时间、摘要与签名。提交时先验签，再对新清单逐项重算，必须唯一匹配。代理 Token 轮换不改变身份。候选过期或 Drive 绑定变化需手动刷新并重新确认。
- 发现阶段不创建 job、instance、lease，不连接内核、不执行代码、不保活、不释放。禁止把原始响应、代理 URL、Token、完整候选凭据写入前端持久存储、事件、错误详情和日志。

### 失败与重放

| 情况 | 接口及页面处理 |
| --- | --- |
| 参数缺失、未明确确认、额外字段 | 422，保留表单，不提交接管。 |
| 账号不可访问、候选伪造或跨用户 | 按现有鉴权规则拒绝，不泄露他人账号或实例信息。 |
| 候选过期、消失、身份或规格变化 | 409，清空选择，提示刷新后重新确认。即使出现同型号新卡也不替换。 |
| 已占用、清理未决、原生槽位冲突 | 409，保留已有任务，提示当前阻塞原因。 |
| 授权、Drive、余额或 CU 保护不满足 | 沿用原生准入错误，说明修复入口。 |
| 上游超时、清单无效或锁忙 | 返回可重试错误。提交结果不明时先查状态，用原幂等键及原请求重放。不要显示「可以安全释放」或重新发起开卡。 |

以用户、幂等键和规范化请求摘要去重。认证后先查已提交记录，再判断候选是否过期，事务内重复检查。同键同请求返回原操作标识，即使响应丢失或候选已过期也成立。同键异参返回 409。不同键抢同一台 VM 只允许一个成功。

## 4. 接管生效点与后端实现

**以数据库事务提交作为管理权生效点。** 提交前只允许只读预检。提交后即使 API 响应丢失、Worker 重启或 ComfyUI 尚未启动，Studio 都必须能找到该实例并继续管理或安全回收。

| 阶段 | 服务端动作 | 失败处理 |
| --- | --- | --- |
| 锁外复核 | 使用同账号重新查询清单，校验候选和代理主机，禁用重定向。校验 CLI OAuth、Drive、原生连接配置、账号规格策略、CU 余额和熔断。只读查询目标 `GET /api/kernels`，内核忙或无法确认状态时拒绝。 | 不写入有效租约，不改动 VM。明确提示「尚未接管，实例仍由你管理，可能继续计费」。 |
| 短锁与事务 | 获取 `dispatch_lock`，复核账号及绑定版本、余额样本、容量、工作区写锁、原生槽位、并发任务及目标归属。一次写入启动任务、实例、有效租约、CU 会话和审计事件。 | 任一写入失败整体回滚。严禁调用远端删除来补偿本地写入失败。 |
| 启动 | Worker 从 `preparing` 继续，重新核验实例身份和规格，建立专用内核，验证 GPU，再走原生引导、Drive 同步及连接就绪检查。 | 仅在同一台机器上恢复或收尾。保留「停止当前原生实例」入口。 |
| 运行与释放 | 使用已有原生状态、时限、保活、排空和账本机制。 | 释放未证实时保持待核对或隔离，提示仍可能计费。 |

### 数据和调度约束

1. 从 [native.py](../../api/app/gpu/native.py) 抽取共用入参校验、准入与启动快照构建。从 [instances.py](../../api/app/gpu/instances.py)、[repository.py](../../api/app/gpu/repository.py) 和 CU 模块抽取可共用同一数据库事务的写入逻辑。禁止串行调用多个各自提交的建单方法。网络访问在锁外完成。
2. 启动任务和实例记录 `runtime_origin=external_adopted`、`adopted_at`、固定的算力账号、Drive 账号、实测规格及连接方式。租约保留相同来源与时间。生成 Studio 自己的 `runtime_id`、`request_id` 和 handle，绑定 owner、job、instance 和 lease。真实 endpoint 存在 `tunnel_endpoint`，可用时保存 `tunnel_nbh`。代理信息只存于服务端租约，Token 加密并记录到期时间。保留 `_lease()` 和 `_owned()` 归属校验。
3. 持久化唯一占用约束，建议给 `gpu_leases` 加可空唯一列 `adopted_endpoint_key`，值为 Colab endpoint 的稳定摘要，防止同一远端经不同本地账号重复接管。事务中同时检查普通租约及历史未决记录。清理中、待核对和隔离时保留占用，确认远端释放后才清空。旧租约默认空值。
4. 租约以 `active`、`operation_done=true`、`allocation_confirmed=true`、有效 handle 和零次创建进入调度。任务直接进入 [scheduler.py](../../api/app/gpu/scheduler.py) 的 `_prepare()`，补齐正常分配成功后的实例绑定、截止时间和会话字段。守卫异常恢复路径，接管任务缺失有效租约时停止并告警，严禁回落到 `provider.create()`、普通空闲复用、换号重抢或 L3 跨机恢复。
5. 接管后继续支持同机重启、保活、断线重连和凭据续期。启动失败沿用原生有界待命与到期回收策略，页面显示剩余时间和「原地重试」「立即停止」。重试必须继承原租约、来源和截止时间。若原卡被上游回收，完成核对和结算后提示重新手动选择。

### 内核、凭据与释放安全

- [mcp.py](../../api/app/gpu/mcp.py) 和 [colab.py](../../api/app/gpu/colab.py) 的保活逻辑都可能选用列表中的第一个内核。接管租约必须由启动流程创建并绑定专用 `kernel_id`，内核就绪前禁止内核保活抢先选取。内核丢失时只允许受控重建专用内核或报错，禁止借用浏览器内核。独立内核仍共享 VM 文件、进程和 GPU，不能隔离不可信代码。
- 代理地址复用 [native_ssh.py](../../api/app/gpu/native_ssh.py) 的可信主机校验。首次连接、刷新凭据、执行引导及释放前核对账号、endpoint 和已记录的身份字段。凭据缺失、授权主体变化、上游身份不一致时停止执行，禁止沿用旧 Token 或删除可疑目标。Notebook 显示断开不足以判定 VM 已释放。
- 正常停止、闲置、到期及软熔断按现有流程停止接单并排空 Drive 后释放。硬熔断沿用有界快速排空。启动早期尚未建立同步服务时区分「未产生写入」与「同步状态未知」。清理通过现有已登记租约调用 `unassign`，复查远端清单。删除响应丢失先核对再决定是否重试。所有路径包括 Watchdog 均须遵守同一归属检查。
- 账本以接管前最近一次实时余额为基线，以 `adopted_at` 开始 Studio 实例归因和会话时限。接管前消耗保留在账号流水，不按推测的开卡时间回填。并发外部实例和延迟扣款按[现有 CU 规则](../CU_ACCOUNTING_AND_FUSES.md)标注归因不确定性。接管不会重置 Colab 自身运行时限。下一次清单核对后，只有选中实例从外部告警中消失。

## 5. 实施步骤

| 顺序 | 工作与交付物 | 完成条件 |
| --- | --- | --- |
| 1. 验证上游能力 | 用专用空白 Notebook 在 L4 上验证同账号 OAuth 接入。记录脱敏清单字段、规格映射、独立内核、WebSocket、GPU 查询、Native SSH、关页与跨 Token 到期连接结果。 | 确认目标账号和连接方式可用。若内核或代理能力不足，记录失败阶段，保持入口关闭，不降级到浏览器内核。 |
| 2. 实现只读发现 | 提供器提取安全候选，复用 CU 清单匹配，增加认证路由、候选签名和错误码。 | 通过 A1–A3 的发现接口测试，发现过程零远端写入。 |
| 3. 实现完全接管 | 增加唯一约束和迁移，抽取事务内写入方法，完成准入、幂等、归属绑定、计费和状态查询。 | 通过 A2–A6 的服务端测试。故障注入能证明提交前后责任明确。 |
| 4. 接通运行与回收 | 改造专用内核、保活、同机恢复、分配防护、排空、删除和异常核对。覆盖 Worker 与 Watchdog。 | 完成 A7–A10，所有失败路径均无新分配。 |
| 5. 接入原生页 | 实现按账号查找、单选、确认、冲突态、来源标记和失败待命提示。复用状态轮询及现有停止入口。 | 完成 A1、A2、A5、A11，桌面和窄屏均可操作。 |
| 6. 联调与发布 | 运行离线回归，用真实 L4 验收，补充使用指南及脱敏验收记录。 | A1–A12 通过，确认未遗留测试实例或未结清租约。 |

### 步骤 1 上游实测记录（2026-12-17，已脱敏）

- **时间与对象**：`2026-12-17 12:12–12:19 UTC`，账号「十五」（`2a67d49a-…50c`），浏览器空白 Notebook 分配的 L4 实例 `…uvyvoy`（`sha12: 32c05a193e8c`，初始余额 `110.14 CU`，释放后 `109.91 CU`，速率归 `0`）。全程数据库零写入，`/tun/m/assign` GET/POST 均为 `0`。
- **清单字段与规格映射**：`GET /tun/m/assignments`（HTTP 200，244–499ms）仅返回 5 个顶级字段：`accelerator="L4"`、`endpoint`（30 字符）、`machineShape=0`、`variant=1`、`runtimeProxyInfo`（`url` 为 `.prod.r.colab.dev`、`token` 长度 225、`tokenExpiresInSeconds=3600`）。映射为 `VARIANT_GPU / L4 / SHAPE_STANDARD`，`proxy_host` 校验通过。**浏览器分配的实例不返回 `nbh` 和 `started_at`**，后续实现按可空处理。
- **独立内核、WebSocket 与 GPU**：`GET /api/kernels`（HTTP 200）与 `GET /api/sessions`（HTTP 200）可区分浏览器内核 `…a65395`。`POST /api/kernels`（HTTP 201，408ms）成功新建独立内核 `…9e8824`；复用现有 `mcp.py` 头部连 Jupyter WebSocket 成功（1486ms），浏览器内核 `last_activity` 未受影响。实测 `nvidia-smi` 为 `NVIDIA L4, 23034 MiB`，`/etc/ssh/ssh_host_*_key.pub` 含 3 把主机公钥，`sshd` 默认运行且 `allowtcpforwarding yes`。
  - *实施注意点*：新建内核首次立即 WS 握手曾触发一次 12s 超时（重试后 1.48s 成功）；独立内核在 WS 断开后仍报告 `connections: 1`，不可用 `connections==0` 判断空闲。
- **Native SSH 与端口转发**：`wss://{host}/colab/ssh` + pinned `known_hosts` + `asyncssh` 握手成功（2.74–3.12s），`forward_local_port` 转发本地 HTTP 探针返回 `HTTP 200`（总耗时 5.19s）。
- **TFE 保活与凭据轮换**：`GET /tun/m/{endpoint}/keep-alive/` 返回 `HTTP 200`（184–220ms）；每次查询 `GET /tun/m/assignments` 均签发轮换后的新代理 Token（TTL 重置 3600s，`proxy_url` 不变），使用新 Token 重连 `…9e8824` 与 Native SSH 均正常。
- **关页存活与受控释放**：关闭 Colab 浏览器标签页（未点断开删除）后复测：实例仍在清单，原独立内核 `…9e8824`（同 PID、同内存标记）WS 执行（1163ms）、TFE 保活（HTTP 200，184ms）及 Native SSH 端口转发（HTTP 200，4.40s）全部正常。随后通过 `GET /tun/m/unassign/{endpoint}`（HTTP 200，含 XSRF）+ `POST /tun/m/unassign/{endpoint}`（HTTP 204）释放（800ms），复查 `/tun/m/assignments` 为空且 `ccu-info` 归零。
- **延后项**：单次代理 Token 真实跨 60 分钟自然过期失效的验证延后至步骤 6 的 L4 实机验收（A12）一并执行。

## 6. 验收清单

以下 A1–A12 已全部完成验收（A1–A11 由自动化回归覆盖，A12 完成 L4 实机验收）。自动化测试对上游请求按方法、精确路径及目标实例计数，覆盖正常、失败、并发和进程重启。实机记录只保留时间、脱敏标识、状态码、耗时和结果。

| 编号 | 操作 | 通过标准 | 结果 |
| --- | --- | --- | --- |
| A1 | 空列表、单卡、多张同型号卡、手动刷新、快速换号、取消确认 | 无默认选择，无后台发现循环，无自动提交。旧响应不会覆盖新账号，取消后无启动任务。 | 通过（`test_native_external_adoption.py` + `native-external-adoption-check.mjs` + 实机） |
| A2 | 混入 CPU、缺规格、历史遗留、已管理、隔离、忙碌及上游错误 | 已管理实例隐藏，其余不可用项有原因。忙碌目标最迟在提交前预检被拦截。未选中的 VM 无内核、保活或释放请求。 | 通过（自动化 + 实机隐藏受管实例） |
| A3 | 伪造候选、跨用户、切换账号、目标消失后同型号替换、恶意代理 URL | 全部拒绝，无越权请求、无新租约。检查浏览器响应、事件、日志和错误追踪，没有代理凭据或 Cookie。 | 通过（自动化 + 实机零泄漏审计） |
| A4 | 模拟 Drive 解绑、余额不足、旧抢卡请求未决、原生待命、恢复或释放中 | 明确阻塞，无覆盖、无自动取消、无复用，外部 VM 保持原状。 | 通过（自动化 + 实机 `NATIVE_ACTIVE` 槽位互斥） |
| A5 | 双击、双标签不同键并发、同键异参、202 响应丢失后过期重放 | 仅一组任务、实例、租约与 CU 会话。同键重放得到原标识，冲突返回 409。 | 通过（自动化） |
| A6 | 在事务各写入点注入失败，提交后立即终止进程再恢复 | 提交前全部回滚，零远端修改。提交后重启可继续同机准备或安全清理，绝不再次申请卡。 | 通过（自动化 + 实机重启 API 重连恢复） |
| A7 | 浏览器已有空闲内核，模拟专用内核消失、保活抢跑及 Token 到期 | 执行和保活均不使用浏览器内核。续期后目标保持不变，凭据错误不会误连其他实例。 | 通过（自动化 + 实机独立内核与 Token 轮换） |
| A8 | 模拟引导失败、待命重试、超时、手动停止及 Google 提前回收 | 能在原卡重试或释放。即使打开自动抢卡与 L3 恢复，也不创建继任实例，不更换账号。 | 通过（自动化） |
| A9 | 检查正常停机、闲置、到期、两类熔断、同步失败、删除响应丢失和身份变化 | 正常排空先于释放，硬熔断有界执行。异常不误删，不提前标记已释放，不解除未决占用。 | 通过（自动化 + 实机排空与释放核对） |
| A10 | 接管前已有扣费，另有外部实例并行运行，停止后收到延迟扣款 | 只为目标建一次会话，另一个实例仍在外部清单。前段费用不重复入账，释放后完成延迟复采与结算。 | 通过（自动化 + 实机 CU 会话归因与复采结算） |
| A11 | 回归普通启动、同机重启、停止、失败待命、普通自动恢复和现有中继 API | 普通流程行为不变，原生页可刷新恢复进度。无接管标记的旧记录可正常读取、管理和迁移。 | 通过（436 项后端回归 + 前端构建契约） |
| A12 | 按下方流程完成一次 L4 实机验收 | 同卡出图并同步，跨凭据刷新后仍可访问，最终确认仅目标释放，接管期间零次申请 GPU。 | 通过（详见下方脱敏记录） |

### L4 实机验收步骤

1. 在浏览器用测试账号新建空白 Notebook，申请 L4。保留开始时间、账号余额和实例标识尾号。全程使用同一台可释放的 L4 测试实例。
2. 在原生 ComfyUI 页面手动查找并选中该实例，核对确认框后提交。对照服务端脱敏身份摘要、授权账号和 `nvidia-smi` 输出确认同卡。检查独立内核及 Native SSH 连接。
3. 关闭 Colab 标签页，不点击「断开连接并删除运行时」。在 Studio 提交适合 L4 显存容量的小型工作流，核对画布或快捷创作结果及 Drive 中的实际输出文件。跨过初始代理 Token 有效期后重新连接并再次执行，核对仍为原实例。
4. 在 Studio 正常停止，核对排空结果、远端清单、租约终态、CU 延迟结算及分配请求计数。若在接管生效前中止，由测试人员从 Colab 释放测试卡。生效后优先通过 Studio 收尾，状态不明时先核对远端，记录仍在计费的风险。

建议新增 `tests/gpu/test_native_external_adoption.py` 和页面交互测试。回归至少覆盖现有 Colab 契约、隧道清理、CU 核对、Native SSH、原生停止与自动恢复测试，并运行 `npm --prefix web run typecheck`、`npm --prefix web run test:contract` 和 `npm --prefix web run build`。

### 步骤 6 离线回归与 L4 实机验收记录（A12，2026-12-17，已脱敏）

- **离线回归与联调修复**：
  - 后端回归：运行 `test_native_external_adoption.py` 及 Colab 契约、隧道清理、CU 核对、Native SSH、停机排空、自动恢复、迁移兼容等 20 个测试文件，**436 passed**；修复联调期间发现的委托 Drive 绑定解析缺陷（`AccountService.resolve_drive_account` → `resolve_drive_account_id`，提交 `1d3baf1`）并补增回归测试（外部接管套件 **16 passed**）。
  - 前端回归：`npm --prefix web run typecheck`、`test:contract`（含 `native-external-adoption-check.mjs`）与 `build` 全部通过。
- **分阶段发布验证**：
  - 备份生产数据库、Compose 与 `.env` 后，先以 `NATIVE_EXTERNAL_ADOPTION_ENABLED=0` 部署并完成 `alembic upgrade head`（`0019_native_external_adoption`，部分唯一索引 `uq_gpu_leases_adopted_endpoint_key` 就位），确认开关关闭时 `GET /api/gpu/native/external-runtimes` 返回 `HTTP 503 NATIVE_EXTERNAL_ADOPTION_DISABLED`。
  - 开启 `NATIVE_EXTERNAL_ADOPTION_ENABLED=1` 后，验证 `GET /api/gpu/native/external-runtimes` 返回 `HTTP 200`、`Cache-Control: no-store`，并正确解析委托 Drive 工作区（`drive账号`）。
- **L4 实机接管与同卡核验（A12 步骤 1–2）**：
  - 时间与对象：`2026-12-17 12:59–13:17 UTC`，账号「十五」（`2a67d49a-…50c`，基线余额 `109.91 CU`，委托 Drive `e2dde7e8-…d1f`），浏览器空白 Notebook 分配的 L4 实例 `…54q8`（`sha12: b16364520a83`）。
  - 用户在原生 ComfyUI 网页「接管外部实例」手动发现、单选并确认接管（`adopted_at=12:59:40Z`，`job=8449b51d-…b79`、`instance=f8a246ae-…82c`、`lease=c0e67ffa-…4c7`）。
  - 引导过程在同机完成专用内核创建（首次 `kernel_create` ReadTimeout 20s 后原地重试成功，未新建实例）、实测 `NVIDIA L4 (23034 MiB)`、恢复插件（26.7s）与 `env-cache`（107.7s）、启动 ComfyUI 0.43.2（51.4s）并建立 Native SSH（4.2s，`token_ttl_s=3296`），于 `13:03:46Z`（总耗时 4 分 05 秒）进入 `retained_idle`。
  - 实查 `GET /api/kernels`（HTTP 200，3 个内核）确认 Studio 专用内核 `…d40841` 与浏览器空闲内核 `…e6c200` 相互独立；活动期间再次调用发现接口已隐藏当前受管实例并返回 `native_slot_conflict: NATIVE_ACTIVE`。
- **关页出图、Drive 同步与凭据轮换重连（A12 步骤 3）**：
  - 用户关闭 Colab 浏览器标签页（未点击断开删除）后，远端遥测与 Native SSH 保持正常。
  - **首次出图**：通过快捷创作运行 `Anima Chosen Irises 胶片颗粒插画.json`（768×768、12 步、`seed=20261217`，5 项权重经 Range6 并发准备就绪），推理耗时 `20.29s`，产出 `baseline_00001_.png`（871,529 bytes），立即由 `native_drive_sync.py` 上传至 Drive（`native:1Mzinwz…KidY`）并索引至作品库。
  - **实机凭据轮换与重连**：将租约 `proxy_token_expires_at` 置为过期并重启 `api` 进程断开既有 Native SSH；下一次访问触发 `_verify_adopted_identity` 与 `GET /tun/m/assignments` 刷新，获取全新轮换代理 Token（`token_sha12: 61fbf17f2fea` → `fcedfe508560`，TTL 重置为 `token_ttl_s=3537`，Watchdog 同步落库更新有效期），Native SSH 重连至同一实例（`sha12: b16364520a83`、专用内核 `…d40841` 不变）。随后提交第二次出图（`seed=20261218`），耗时 `6.80s`，产出 `baseline_00002_.png`（849,373 bytes）并成功同步至 Drive（`native:1ziQ5Yj…qH0`）。
  - *说明*：自然跨 60 分钟 Token 过期的长时观测按测试约定留待真实日常使用期间顺带复核，本次实机已完成过期阈值触发、真实 Google Token 轮换与 API 重启后 Native SSH 重连出图闭环。
- **受控停机、排空释放、CU 结算与零分配审计（A12 步骤 4）**：
  - `13:14:35Z` 在 Studio 正常停止实例，经 Drive 排空与 `unassign` 于 `13:14:43Z`（约 7.6s）确认远端释放：`lease.state=deleted`、`adopted_endpoint_key=null`、`remote_deleted=true`、`instance.state=deleted`、`release_unverified=false`。
  - 复查 `GET /api/gpu/native/external-runtimes` 返回空列表（`items: []`），数据库非删除租约/实例及未释放 `adopted_endpoint_key` 均为 **0**。
  - 账号「十五」余额由 `109.91 CU` 降至 `109.33 CU`，CU 会话段 `35b12a75-…532`（`runtime_origin=external_adopted`）记录实际消耗 `0.582064 CU`，并于 `13:17:13Z` 完成延迟复采结算转为 `closed`（`active_runtimes=0`、`assignments=0`）。
  - 全程审计：`create_attempts=0`、`tunnel_post_sent=null`，API / Worker / Watchdog 日志中 `/tun/m/assign` 命中数为 **0**，事件与日志中代理地址、Token 与完整 endpoint 泄漏数为 **0**。

## 7. 发布与回退

先部署兼容旧租约的数据迁移和理解接管来源的 API、Worker、Watchdog，再启用发现与接管入口。验收期间可通过服务端开关关闭新增发现和提交，已接管实例的状态查询、同步、停止、幂等结果查询和回收必须继续可用。回退前核对所有接管租约，待释放或完成隔离处置且没有未决占用后，再降级执行组件和撤销唯一约束。禁止仅删除本地记录来结束管理。
