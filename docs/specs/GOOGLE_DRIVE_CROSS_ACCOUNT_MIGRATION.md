# Google Drive 跨账号数据迁移（搬家）技术设计方案

> **状态**　Phase 0–4 已完成实施并通过隔离真机验收（2026-12-20，基线 `d6217f0` + 真机回归修复 2 项）。验收证据与实测峰值归档见 §10。
>
> **实施建议**　先建设物理盘访问与并发保护，再在隔离环境验证本机复制。默认保留源件。整批切流、源端回收、永久删除分别授权、分别验收。各阶段的开放条件见 §8。
>
> **关联文档**　[客户端加密规范](./DRIVE_CLIENT_SIDE_ENCRYPTION.md) · [加密实施记录](./DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md) · [存储治理](./GOOGLE_DRIVE_STORAGE_GOVERNANCE.md) · [Drive API 同步](./NATIVE_COMFYUI_DRIVE_API_SYNC.md) · [工作区管理](./NATIVE_COMFYUI_WORKSPACE_MANAGER.md) · [凭据生命周期与账号故障转移](./CREDENTIAL_LIFECYCLE_AND_ACCOUNT_FAILOVER.md)

## 1. 目标、账号边界与不变量

### 1.1 用户目标与可承诺的结果

- **隐私隔离**。把主账号的 Studio 受管数据迁入专用账号，按需将受保护的文件重新加密。用户可在新账号验收后逐项清理旧副本。
- **容量切换**。在原账号配额耗尽或扩容到期前迁移可用工作区，保留已选作品的收藏、归因、历史链接，以及工作流、模型、插件和训练数据之间的引用。
- **覆盖边界**。仅承诺处理当前 Studio 用户在两端可验证的受管对象。结果报告分别列出已迁移、留在源端、无法验证、外部托管和未扫描范围。平台仍能观察账号活动、时间、大小等信息。迁移无法保证平台不关联账号、消除历史记录或证明整个 Drive 没有残留。

采用应用侧重传。A 通过自己的凭据读取，B 通过自己的凭据新建对象。迁移不创建共享权限、不转移所有权、不扩权至全盘 `drive`。这样可以在传输途中改变加密方式，并避免依赖跨账号共享后的可见性。项目使用 [drive.file](https://developers.google.com/workspace/drive/api/guides/api-specific-auth)，可见范围取决于授权。遇到 [403 或 404](https://developers.google.com/workspace/drive/api/guides/handle-errors) 不能直接推断文件已删除。

### 1.2 物理盘与算力委托必须分开

同一 `owner_id` 下，A、B 分别代表源、目标**物理存储账号**，C 代表可能存在的第三账号。算力账号的 `drive_account_id` 决定新工作负载写到哪里。物理盘访问始终使用该账号本身的 Drive 授权。

现有 [resolve_explicit_drive_account](../../api/app/gpu/drive_usage.py#L337) 会跟随委托，[DriveStorage 构造器](../../api/app/gpu/drive.py#L68) 也会解析委托。离线审计复现了 A 改绑到 B 后以 A 请求 [清空预演](../../api/app/gpu/drive_storage_governance.py#L1180) 却列出 B 文件的情况。另有[加密账号保护](../../api/app/gpu/account_lifecycle.py#L331)会拒绝直接改绑已启用加密的 A。必须同时解决这两处问题。

| 使用场景 | 解析与约束 |
| --- | --- |
| 算力调度及新会话 | 保持现有委托解析。向导分别展示账号自身的 Drive 和当前算力写入目的地。 |
| 迁移、恢复、验收、保留资产读取、源盘治理 | 新增服务端 `resolve_physical_drive_account` 和 `DriveStorage.for_physical_account`。只取 owner 名下指定账号自己的健康凭据，禁止委托、推荐账号、匿名默认值和旧凭据回退。不得伪造 `external_adopted` 或接受客户端传入的凭据。 |
| 绑定身份 | 两端各调用 [about.get](https://developers.google.com/workspace/drive/api/reference/rest/v3/about/get)，请求 `user(permissionId),storageQuota,maxUploadSize`。绑定本地账号 ID、[Google 用户 permissionId](https://developers.google.com/workspace/drive/api/reference/rest/v3/User)、授权配置标识、已验证的根目录及子目录 ID。主体相同、不可识别或目录归属不明时阻断。 |
| 改绑后 | 允许 A 同时拥有旧数据的物理读取能力和指向 B 的算力委托。B 必须是可直接绑定的独立存储账号，禁止链式委托和环。撤销、替换或归档 A 前提示全部保留依赖，有未完成作业或仍需 A 的业务引用时阻断。 |

首次使用的 B 可能尚无 Studio 目录。预演记录“缺失”和最近可验证的父目录，禁止预演建目录。作业启动后在同一父目录下复查并按需建目录，登记创建凭证和真实 ID。遇到意外出现的同名项必须重新预演。凭据续期须保持 Google 主体一致，换主体、权限丢失或无法证明身份时停止，不得切换其他账号继续。

### 1.3 全程不变量

1. **预演只缩不扩**。冻结物理对象、业务引用、账号拓扑、选项和权限边界。重扫仅用于发现变化，不把新增对象并入既有作业。
2. **切流前不写 A**。不得改动 A 的文件、回收站、委托或业务引用。目标半成品对 Studio 的普通读写路径不可见。
3. **原子性限于数据库**。一次提交全部业务引用、配置、委托和提交凭证。Drive 写入和 Vault 文件操作有独立检查点，必须能对账和恢复。
4. **任何清理都要有正向证据**。默认保留 A。只有本作业可证明已安全迁移且无剩余引用的对象才有资格进入独立回收预演。取消清理不得触碰 B 的既有对象。
5. **资源有界**。面向 1 GiB VPS，单台主机同时只处理一个大文件，按页枚举、分块读写，限制暂存、队列、日志和索引的峰值。

## 2. 向导选项与默认值

两个预设共用同一套保护规则。**隐私隔离**推荐 `reencrypt_all` 和 `local`，**容量切换**推荐 `preserve` 和 `local`。两者均默认 `source_disposition=keep`。云端中转仅在 §3.3 通过验收后显示，不能因文件大而自动启用。

### 2.1 加密方式 `encryption_mode`

按[加密范围与目录布局](./DRIVE_CLIENT_SIDE_ENCRYPTION.md#21-类别和路径)处理 `output`、`workflow`、`archived`、`warmup`、`input`、`user`。模型、插件清单及归档、训练数据集均按普通文件搬运，**三种模式都不会加密这些内容**。向导逐类展示明文落盘量。

| 模式 | A 的明文 | A 的可读密文 | B 的要求 |
| --- | --- | --- | --- |
| `preserve` | 保持明文 | 透传原容器，生成新 UUID 文件名，保留原指纹 | 按需准备历史读钥。纯明文不要求密钥。若 A 已启用加密，必须明确选择 B 的新写入策略。 |
| `encrypt_plaintext_only` | 用 B 活动密钥封装 | 透传原容器 | 准备历史读钥及已确认备份的 B 活动密钥，切流时开启加密写入。 |
| `reencrypt_all` | 用 B 活动密钥封装 | 先完整验解，再使用新的文件密钥、随机参数和 UUID 重新封装 | B 活动密钥已确认备份，且其指纹不在 A 的密钥集合内。不从 A 导入密钥，切流时开启加密写入。 |

`preserve` 不自动关闭 B 已启用的加密。B 关闭加密时仍须验证迁入密文可读，已加密对象继续按原规范保持加密，明确提示全新独立文件可能以明文写入。保留 B 既有策略与迁入历史明文不兼容时，必须重新选择模式并预演。配置变更影响 B 既有使用者时列明影响，未经确认不得修改。

### 2.2 文件与引用范围 `include_scope`

下表中原生路径相对 `AI-Studio/<owner>/<native_drive_subdir>/`，模型和训练路径相对 `AI-Studio/<owner>/`。用量视图仅用于估算，[统计桶的明细有截断上限](../../api/app/gpu/drive_usage.py#L25)，不得作为执行清单。

| 选项 | 默认值与范围 | 切流条件 |
| --- | --- | --- |
| `native_workspace` | 必选。`user/`、`warmup/`、`workflows-archived/`，含相应密文目录 | 工作流、模板、配置、绑定和依赖均可恢复 |
| `native_plugins` | 随工作区检查 `plugins/`，纳入有效清单、历史及引用归档 | 有依赖时必须完整迁移或验证 B 等价可用 |
| `native_outputs` | `outputs_filter=all`，可选 `favorites` 或 `none` | 收藏快照、附属对象及图床归属一致，未迁作品仍能定位 |
| `native_input` | 默认关闭，显示历史 `input/` 数量、体积和引用 | 按输入策略及工作流依赖判定，禁止隐式丢弃 |
| `models_unlinked` | 默认勾选。已索引且无可用外部来源的私有权重和自训 LoRA | 物理复制或验证 B 既有同内容文件 |
| `models_with_source` | `models_with_source_policy` 默认 `convert_to_remote_only`，另可选 `copy_files` 或 `skip` | 逐条验证可恢复性，详见 §5.4 |
| `datasets` | 默认关闭。按 `dataset_ids` 选择整个数据集 | 每个数据集的目录和全部图片、标注引用一致 |

排除可重建的 `env-cache/`、无引用插件对象、未索引模型、未知目录、历史回收站及 `training-runs/`。单列未知插件、旧版 `custom_nodes`、训练快照及未清理训练记录。排除传输不等于允许清理或忽略依赖。

### 2.3 传输与委托

- `transport=local` 为默认。A → VPS → B，预计流量分别列出下载、上传、校验回读及可能的重试。
- `transport=colab_cpu` 为可选。`colab_account_id` 自动选择时优先合格的 B，排除 A，也可手动选择符合条件的账号。`small_file_local_threshold_mb` 默认 4，按 MiB 计算，0 关闭分流。预演逐项冻结实际通道。
- `rebind_source_account_delegation=true` 维持默认勾选。单独展示原来指向 A 的算力账号，默认勾选全部并冻结具体 ID。默认存储只有实际指向 A 且已确认时才切到 B。原来指向 C 的设置保持不变。取消改绑时必须证明保留的写入路径仍可用。

### 2.4 源端处置 `source_disposition`

| 选项 | 执行语义 |
| --- | --- |
| `keep`（默认） | 作业内始终保留源文件，包括已被替代的明文、复用目标的源件和外链模型。无自动回收任务。 |
| `trash_after_verify` | 仅表示希望在验收后进入回收流程。切流成功、B 验收通过后生成独立清单，用户再次确认才可执行 `trashed=true`。可选择放弃回收。 |

两种模式都禁止迁移执行器永久删除文件。回收与永久删除的候选范围、权限和重试规则见 §6.4。

## 3. 密钥、隐私与执行环境

### 3.1 密钥准备和不可读对象

沿用 [VaultScope](../../api/app/gpu/drive_vault.py) 的 `(owner_id, drive_account_id, native_drive_subdir)` 隔离。两端使用物理账号。预演只读，生成或备份 B 活动密钥需走[独立设置流程](../../web/src/components/DriveEncryptionSettings.tsx)，完成后刷新预演。

1. 预演固定两端 `policy_version`、活动指纹、所需历史指纹、备份确认状态和 B 输入策略。准备密钥时按作用域摘要排序取得 Vault 锁，完成本地读写即释放，禁止跨网络请求持锁。作业执行期间通过迁移保护阻止并发换钥。仅比较 B 活动指纹不能证明两端历史密钥集合完全不相交。
2. 用户经近期重认证明确同意后，按清单从 A 向 B 导入必要的可用历史密钥。新导入的密钥仅为 `decrypt_only`，不继承写入备份确认。相同指纹且相同内容时保留 B 原有状态，属 `pending` 时要求先解决。指纹相同但内容不一致时终止。
3. 先在数据库记录准备意图及 B 既有指纹，再调用 [Vault 文件原子写入](../../api/app/gpu/drive_vault.py#L693)，回读验证后标记 `keys_ready`。崩溃时比较意图与实际文件，幂等补齐。取消或数据库回滚后保留已导入的只读密钥并列出新增指纹，禁止自动删除、覆盖活动密钥或回滚整个 Vault。预演明确告知此影响。
4. [固定头解析](../../api/app/gpu/drive_crypto.py#L718)只能检查格式。必须通过[认证头读取](../../api/app/gpu/drive_crypto.py#L780)验证类别、逻辑路径和元数据，再据此处理冲突和替代关系。未知格式、标记冲突和损坏密文不得降级为普通文件。
5. 三种模式统一检查缺钥。必需工作区、需恢复的输入及其他必选依赖缺钥或损坏时阻断切流，列出 `blocked_missing_key` 或 `corrupt`。可选项允许用户明确排除并重新核算依赖，保留源件。若另做不可读对象保全，只能隔离复制，标注“仅字节一致”，不进入 B 业务目录、不计为成功、不回收源件。

### 3.2 VPS 直传

暂存位于 `${DATA_DIR}/migration-staging/<job_id>/<item_id>/`，目录 0700、文件 0600，拒绝符号链接和越界路径。按需保留可续传的同一份目标字节，及时删除源快照和中间明文。取消、失败、重启时按数据库登记的作业和租约清扫，不能删除仍在使用的暂存。密钥不得出现在暂存文件、日志、任务 JSON 和错误响应中。

### 3.3 Colab CPU 中转的附加条件

此通道单独发布。复用 [CPU 选型与 CuGuard](../../api/app/gpu/model_transfer_colab.py)，使用全新独占实例，拒绝外部接管和共享内核。不得走普通模型传输的[空闲复用路径](../../api/app/gpu/model_transfer_colab.py#L1048)。按 [Colab 使用限制](https://research.google.com/colaboratory/faq.html)核对运行方式及账号资格，不得通过多账号轮换规避限制。无法确认适用条件时只开放本机通道。

| 信息 | 下发边界 |
| --- | --- |
| 两端 Refresh Token、B Access Token | 不下发。VPS 负责刷新和创建 B 的单文件上传会话。 |
| B 上传会话 URI | 视为敏感凭据，仅交给绑定本次租约和文件的 worker。会话可多次请求，[有效期可达一周](https://developers.google.com/workspace/drive/api/guides/manage-uploads)。记录到期及未完成会话，终止实例不等于撤销 URI。 |
| A Access Token | 直接下载需交付 A 的有效令牌，展示实际权限和剩余有效期。`drive.file` 能修改应用获权的其他文件，按 ID 发起读取只是 worker 的行为约束。无单文件只读保证。未接受该信任边界时禁止下发。 |
| 主密钥 | `preserve` 无密钥。`encrypt_plaintext_only` 仅在加密明文时下发 B 活动密钥。`reencrypt_all` 按当前文件所需下发 A 读钥和 B 活动密钥。普通模型、插件和数据集无需密钥。 |

凭据和密钥均走[受控保密通道](../../api/app/gpu/drive_encryption_session.py)，使用 Jupyter WSS 密码输入、一次性挑战和匿名管道，禁止拼入执行代码、命令行、环境变量、日志或持久文件。令牌到期后仅向仍持有效租约的实例补发。所有模式都提示实例可能接触明文，持有主密钥能读取该版本保护的其他密文。

暂停、结束、撤销或失租时停止发放凭据并销毁实例，销毁结果不明时记录待对账，禁止继续分配可能并发写入的 worker。VPS 独立核验传输结果，云端计算、带宽、实例寿命及费用以实际使用为准。

## 4. 迁移编排与切流事务

### 4.1 执行顺序

```mermaid
flowchart TD
    P["只读预演和依赖检查"] --> J["确认清单，取得作业租约和写入保护"]
    J --> K["准备 B 读钥，建立隔离暂存"]
    K --> T["逐文件传输或复用，独立校验"]
    T --> W["等待用户确认切流"]
    W --> R["重新验证两端，阻止 B 业务访问，发布目标文件"]
    R --> Q{"最终复核与数据库提交"}
    Q -->|未提交| H["维持 B 隔离，恢复或撤回发布，A 继续有效"]
    Q -->|已提交| V["失效缓存，验证 B，保留 A"]
    V -->|验收失败| F["保留源件，修复后重新验收"]
    F --> V
    V -->|验收通过且保留源件| E["完成并报告保留项"]
    V -->|验收通过且选择回收| C["按作业独立预演并确认"]
    C --> G["逐项复核与回收，对账后出具报告"]
    G --> E
```

`cutover_committed_at` 是业务归属的唯一提交凭证。任何超时或进程重启先从主数据库读取该凭证。结果未知时停止外部写入，不猜测提交结果。未提交才允许撤回发布，已提交只能继续验收、修复与收尾。

### 4.2 并发控制及目标隔离

- **同一用户最多一个未结束的迁移作业**。创建时在调度锁内检查并设置数据库持久占位。执行时复用[按 owner 唯一的工作区锁](../../api/app/gpu/native.py#L424)，不得为 A、B 分别重复获取。持久占位与短期锁分开维护，数据库唯一约束防止跨进程重复准入。
- **所有相关写入口参与互斥**。启动和切流前排查原生会话、外部接管、插件修改、模型下载、数据集导入与标注、训练、Fizgig、加密迁移、治理清理和其他写租约。账号授权变更、委托、归档、默认盘、加密策略及上述业务入口在创建任务和真正写入前都检查保护状态。不得阻止用户撤销授权，撤销后立即停止迁移。纯读取可以继续，发布期间 B 受影响的读取也要阻断。
- **租约与版本**。每次接管递增 `lease_epoch` 并更换 `lease_token`。数据库更新须同时匹配作业状态、版本、租约和未过期时间。外部写前续租，写后再验证。失租后停止发起请求，旧执行器不得推进检查点。已发出的 Drive 请求可能晚到，新执行器必须先对账。
- **隔离暂存**。在 B 已验证的 `<native_drive_subdir>/_migration_staging/<job_id>/` 下按 ID 暂存，目标名称使用不含业务路径的随机标识。此保留目录须由同步、工作区、画廊、加密、用量治理及清理扫描器显式排除并单独核算空间。遇到非本系统创建的同名目录阻断。模型和数据集仅在允许写入其正式根的环境下发布。
- **暂停和等待切流**。尚未发布时排空在途任务，释放短期锁及 CPU 实例，保留作业占位和暂存隔离。可恢复普通业务写入，仍禁止改绑、换钥和清理暂存。恢复或切流时重新加锁、检查所有准入条件和清单差异。核心差异使旧计划失效，先终止旧作业并处置暂存，再重新预演。
- **发布与撤回**。进入 `publishing` 前设置可跨重启的 B 访问保护，逐项登记预期父目录、名称、版本和移动意图，然后在 B 内将已验证对象移到正式位置。移后复查并记录新版本。只登记复用对象，不移动它。失败时按 ID 对账，未提交可把仍属本作业的未修改新对象移回暂存。发生外部修改或无法证明归属时保持受影响范围隔离，报告待处理项。禁止因短租约过期、服务重启或作业失败就解除发布保护。

### 4.3 切流前最终复核

1. 重新解析物理身份、目录归属与共享权限。对每个选中对象比较 A 的父链、名称、版本、摘要及非回收状态，验证 B 已发布或复用的对象仍位于预期父链、内容未变、可由 B 凭据和密钥读取。目录完整分页复扫，忽略本作业已登记的预期变化。外部新增核心文件、同名冲突、文件移位及不完整扫描均阻断。
2. 校验 B 的[启动恢复清单与密钥](../../api/app/gpu/drive_encryption_session.py#L655)、插件及工作流的全部依赖。复核已冻结的收藏、图床记录、模型引用、数据集成员、配置版本、委托拓扑和默认盘。未搬对象须有经验证的保留访问路径。任何未解决的必需依赖均不得用“跳过失败项”放行。
3. 只可跳过预演允许且用户明确确认的独立可选组。排除后重新计算共享引用、目标发布集合和源端可回收上限。若改变核心依赖、信任边界或工作区语义则重新预演。服务端据此生成切流预演，向用户列出相对初始清单的差异。最终摘要绑定所选对象、预期目标、引用映射、保留清单和委托，不包含发布时由系统自行改变的版本号。确认后若发现计划外变化，立即停止。

### 4.4 单一数据库事务

新增 `execute_cross_account_cutover(...)`。将 [migrate_output_references_atomic](../../api/app/gpu/drive_outputs_governance.py#L1312) 的引用处理抽成接受外部 Session、源和目标账号、完整 ID 映射的批处理函数。保留旧单文件包装供原调用者使用。禁止循环调用[自行开启事务的包装](../../api/app/gpu/drive_outputs_governance.py#L1529)，禁止在事务内发起网络请求、写 Vault 或调用隐式提交的 Repository 方法。

```text
一次数据库事务，SQLite 使用 BEGIN IMMEDIATE，PostgreSQL 按固定顺序锁定相关行
  1. 锁定 owner 占位和作业，验证状态、版本、租约、发布清单摘要、未提交标记
  2. 复核数据库中的配置、账号、引用和依赖版本，校验已准备的 Vault 指纹快照
  3. 写入 B 加密配置、工作区索引、偏好、插件状态及 API 缓存映射
  4. 批量改写作品、重定向、图床、模型、数据集以及保留项的物理盘映射
  5. 仅切换确认过且当前值仍匹配预演的委托和默认存储
  6. 写入提交时间、最终映射摘要、待失效缓存和验收任务，状态改为 validating
任一前置条件失败或写入数不符，整笔事务回滚
```

[加密配置](../../api/app/gpu/drive_encryption_config.py#L196) 存在 `settings`。写入 B 时同步维护 `enabled`、`ever_enabled`、`vault_initialized`、`active_key_id`、`input_sync_policy` 和 `policy_version`。事务期间维持密钥变更互斥，禁止切流时临时生成或轮换密钥。

[账号生命周期](../../api/app/gpu/account_lifecycle.py#L331)和[默认存储变更](../../api/app/gpu/model_library.py#L109)保留普通入口的保护规则。新增仅供切流事务内部使用的迁移校验，逐一核对 A、B 的所有加密子目录、未结束任务、模型、数据集、训练、Fizgig、依赖账号和保留引用。仅当前作业已覆盖或有固定访问路径的依赖可放行。严禁先关闭 A 加密、清空索引或跳过校验直接改账号。保留 A 原有 Vault、加密配置和旧盘管理入口。

### 4.5 提交后验收和故障处理

按提交凭证重放缓存失效，覆盖两端用量、画廊内存及持久快照、模型引用、工作区和凭据路由缓存。旧读缓存失效后释放工作区短锁，将持久保护切换为仅允许本作业验收的状态。自动验证 B 授权、启动所需文件与读钥、写入策略、旧链接、插件、模型及所选训练数据。需要分配实际算力的验收由用户单独触发并记录结果，仅放行绑定本次作业和 B 的验收会话。迁移任务不自动启动计费 GPU。

自动检查通过且用户确认验收后解除发布保护，恢复正常使用。选择保留则完成，选择回收则等待独立确认。验收失败进入 `repair_required`，保留 A 全部源件，列明失败项并允许重试验收。修复期间禁止自动回切、清理 A 或删除 B。若 B 已有新增写入，回迁须以 B 当前数据为源重新预演。外部 Drive 客户端不受 Studio 锁控制，复核与远端写入之间仍存在竞争窗口，保留原件是默认保护措施。

## 5. 逐类资产与业务引用

### 5.1 工作区、插件和配置

- 沿用[同账号迁移的冲突识别](../../api/app/gpu/drive_encryption_migration.py#L1229)。按类别、规范化逻辑路径和认证后的 `supersedes` 证据确定权威版本。大小写、Unicode、同名目录和多份密文冲突均须先解决。已被替代的旧明文单列，默认保留，不能随权威版本自动回收。
- 在 B 的 `(owner_id, account_id, subdir)` 下重建 `drive_workspace_entries`。迁移[工作流偏好](../../api/app/gpu/native_workflow_prefs.py)、封面、画布与 API 绑定、预热和捕获缓存。重写包含旧 ID 或路径的引用，清除不能复用的旧基线。不得以整份覆盖方式冲掉 B 既有偏好。
- 按[插件清单读取逻辑](../../api/app/gpu/native_workspace.py#L2783)检查 `head.json`、`pending.json`、`disabled.json` 和 `history/`，保留清单代次及停用状态。枚举这些清单引用的 [`objects/<sha256>.tar.gz`](../../api/app/gpu/node_persistence.py#L636)，去重后校验归档内容，并迁移账号隔离的插件设置。缺失私有节点、未完成清单变更或未知旧格式须阻断相关工作区切流。禁止把历史归档当作环境缓存删除。

### 5.2 作品、历史链接与图床

1. 全量覆盖受支持的图片、音视频、JSON 和文本。仅收藏模式以冻结的收藏 ID 为准，纳入可证明归属的附属文件，无法判断的关联单列确认。只改写列入清单的收藏、归因、图床映射、工作流封面和预设。
2. 沿用 [NativeOutputRedirectRow](../../api/app/db.py#L160) 的 `(owner_id, old_file_id)` 唯一约束。`data` 保存原始源账号、最终目标物理账号、子目录和迁移作业 ID。新增 `resolve_output_redirect_target`，先解析 owner 内重定向，再用最终物理盘打开对象。压缩 A → B → C 时更新终点并保留最初来源，检测环和超深链。旧记录缺账号时通过已验证的归属映射补齐，歧义时拒绝猜测。
3. 直接访问新 ID 和未搬的旧 ID 也要能定位。持久保存作品 ID 到物理盘的映射，覆盖[画廊列表、缩略图、预览、Range、收藏、归因、ZIP 和回收](../../api/app/gpu/native_outputs.py)。按真实盘及子目录分组读写，旧书签和 `/api/gpu/native/outputs/{file_id}/*` 都要验收。保留在 A 的记录不能因默认盘切为 B 而消失。
4. `native_offloaded_outputs` 仅迁移明确选中的 A 记录，更新账号列及对应 JSON，保留本地缩略图和外部 URL。拉回时使用 B 的配置。无 Drive 原图的图床作品没有可回收源文件，外部内容单独提示。

### 5.3 输入、保留项与部分迁移

`input_sync_policy=ephemeral` 时不枚举或搬运该策略禁止扫描的输入，标为未扫描，不能显示为零。选择迁移输入时验证目标策略支持恢复、重建基线并按现有预算加载。被工作流依赖的未搬输入必须有可验证的替代路径，否则阻断相关切流。

每个业务引用都归入“迁到 B”“留在 A 且可直接访问”“无法证明可用”之一。最后一类禁止改绑影响它的账号。若保留的工作负载仍写 A 或继续依赖 A 文件，保护其文件和账号，提示后续写入位置。Phase 1B 尚无模型、插件或数据集迁移能力时，存在对应未覆盖依赖的作业只能完成隔离复制验证。

### 5.4 模型库

按物理盘 ID 和 `drive_file_id` 建立权重到所有模型记录、工作流、训练及下载任务的反向引用。扫描现有 `remote_only` 和无物理文件的条目，单列非就绪条目。不能仅凭有 `download_url` 就认定权重可恢复。

| 策略 | 处理与验收 |
| --- | --- |
| 无外链权重或 `copy_files` | 保持 `models/<category>/<relative_path>`。流式校验 SHA-256。B 既有同路径、同摘要且归属明确的文件可复用，登记 `reused`。其余冲突不覆盖。 |
| `convert_to_remote_only`（有外链默认） | 复用[来源校验和卸载资格检查](../../api/app/gpu/drive_storage_governance.py#L771)，验证可访问性、版本、大小及可得的摘要。失效、权限不足或内容不符时阻断该转换，用户改选复制或跳过。仅转索引，保留名称、来源、预览、标签、触发词和期望摘要，清除物理文件绑定。**源权重不进入搬家回收清单**。后续释放空间须独立走模型治理。 |
| `skip` | 索引与文件均留在 A。加载、验证、重下及清理须能按物理账号访问。不能保证时禁止影响该条目的切流。 |

一份权重只传一次，映射可关联多个模型 ID。只要存在保留引用或任一关联策略禁止回收，整份权重排除回收。保持稳定模型 ID，更新 `gpu_model_library` 中的账号、文件 ID、大小和实际摘要等字段。[identity_key](../../api/app/gpu/model_library.py#L314) 是创建时生成记录 ID 的局部变量。迁后去重须按目标账号、类别、路径、来源、内容和物理 ID 查重，不能重算主键导致历史引用断裂。外链探测无法保证未来一直可下载，向导须提示这一限制。

### 5.5 数据集与训练

按数据集冻结成员 ID、版本、标签及图片摘要。用 [ensure_dataset_images_folder](../../api/app/gpu/drive.py#L926) 在发布期建立 B 的 `datasets/<dataset_id>/images/`，记录两个目录 ID。逐张验证后，在切流事务内一起更新 [train_datasets 和 train_dataset_items](../../api/app/gpu/train_repository.py#L21) 的账号、目录和图片 ID，保留 caption、tags 及本地缩略图键。

单图失败、成员新增或标注变化都禁止部分更新。允许用户排除整个可选数据集并留在 A，前提是[数据集访问](../../api/app/gpu/dataset_service.py#L366)、训练打包与删除均可使用 A 的物理盘。未结束训练、未清理检查点、训练清单和 Fizgig 绑定须逐项检查，不能通过只改数据集账号令其失效。

## 6. 预检、断点恢复与清理

### 6.1 预演快照和资源门禁

`POST /preview` 在两端只读，返回 `blockers`、`warnings`、分组清单和预计资源。硬门禁不通过时只返回诊断，禁止签发可执行的 `preview_id`。通过后生成服务端不可变快照，默认 15 分钟内可创建一次作业。已创建作业使用持久清单恢复，不能因预演过期扩大范围。

| 检查项 | 必须满足的条件 |
| --- | --- |
| 身份与权限 | 满足 §1.2。验证所有权、父链、可下载和写入能力，按需检查回收能力。仅接收可验证的个人云端硬盘受管目录及普通二进制文件。共享云端硬盘、快捷方式、原生 Docs 和无法确认归属的对象不得自动跟随或转换。 |
| 目录与共享 | 逐层校验 [Drive 写入边界](../../api/app/gpu/native_drive_scope.py#L244)。[权限会从父目录继承](https://developers.google.com/workspace/drive/api/guides/manage-sharing)，首版要求目标目录、暂存目录和复用文件的有效权限仅含 B 自身，无法核验时停止。源端既有共享单列报告，禁止自动修改共享关系。 |
| 完整性与冲突 | 完整分页，检查 `incompleteSearch`、深度限制、保留目录、规范化逻辑路径、[同目录重名](https://developers.google.com/workspace/drive/api/reference/rest/v3/files)、B 既有设置及重复索引。发现覆盖风险阻断。预演保存父 ID、版本、可得的修订及摘要。 |
| 引用与并发 | 确认 §4.2 和 §5 的所有依赖、授权范围及作业占位。列出所有受影响的算力账号、默认存储、B 既有使用者和 A 的残余依赖。创建、恢复、发布和清理各自复核对应条件。 |
| B 配额 | 按去重后的新对象累计大小，封装使用 [estimate_encrypted_container_size_conservative](../../api/app/gpu/drive_encryption_migration.py#L265)。加 `max(256 MiB, 新增总量 × 2%)`，检查单文件上限。仅在已知限额时计算 `limit - usage`，不得预支 A 回收或 B 清理空间。 |
| 配额异常 | 区分[无上限和组织共享配额](https://developers.google.com/workspace/drive/api/reference/rest/v3/about)、获取失败及数据不完整。已确认无上限时仍检查单文件限额，组织池提示并发占用，查询失败或无法判断时暂停。每个文件开传前复核。 |
| VPS 和 Colab 临时盘 | 按实际后端计算并发峰值。沿用[现有换钥流程](../../api/app/gpu/drive_encryption_migration.py#L2826)时，源密文快照、明文快照、目标密文可同时存在。按三者之和加保留暂存、缓冲及安全余量核算。本机分流与降级同样检查。 |
| 中转准入 | 复核 CPU 授权、分配许可、CuGuard、独占实例能力、通道及明文和密钥下发同意。预检通过不保证运行时资源可用。 |

快照还须冻结 `owner_id`、A/B 物理身份、子目录、策略与 Vault 指纹、选项、每个实体及引用的版本、冲突处理、预期传输通道、目标复用证明、清理上限和清单摘要。创建作业时只接受预演 ID 与确认项，重新检查身份、快照有效性和配置版本。换号、改模式、扩大范围或更改委托须重新预演。

### 6.2 文件检查点与传输校验

```text
新建物理副本    pending → id_allocated → staged → uploaded → verified → published
复用既有对象    pending → verified_reuse
仅有业务引用    pending → reference_ready
数据库提交后    由 job.cutover_committed_at 和已提交映射确定生效范围
源端独立回收    eligible → trash_intent → source_trashed 或 uncertain_reconcile
```

1. **预生成 ID**。使用 [files.generateIds](https://developers.google.com/workspace/drive/api/guides/create-file) 后先持久化新 ID、暂存父目录、尝试代次及创建意图。超时、响应丢失或 409 时用 B 查询该 ID，核验归属、父目录、内容和预期状态。不能仅凭 ID 存在判成功，不能盲目分配第二个 ID。
2. **源端防漂移**。下载前后对比版本、可得的 `headRevisionId`、父链、名称、摘要及回收状态。出现 `source_drifted` 时隔离本次结果。核心项阻断切流，源件保持原样。
3. **保持原样**。明文比较源、传输流和目标的字节数及 SHA-256。密文透传比较容器摘要，并验证认证头、内容可解性和 B 的读钥。仅校验固定头、MD5 或长度不足以证明成功。
4. **加密或重加密**。完整读取源明文并计算 SHA-256，旧密文必须逐块验解。用 B 密钥完整验解目标封装，比较明文摘要、大小、类别和逻辑路径。另将已验证封装的摘要与 B 实际存储字节比较。不得要求新旧密文摘要相同。
5. **独立复核**。VPS 从两端读取远端元数据。若 [sha256Checksum](https://developers.google.com/workspace/drive/api/reference/rest/v3/files) 缺失，流式回读计算。云端重封装时由 VPS 独立回读并验解 B，必要时回读 A 推导可信明文摘要，不能只信 worker 报告。全部回读计入费用和流量预估。发布后检查目录和新版本，复用对象也必须重新验证。

### 6.3 暂停、断连和取消

- 断点绑定 `(job_id, item_id, attempt, new_file_id, target_size, target_digest)`。仅当暂存字节与登记摘要完全相同，才可查询原上传会话并按服务器确认偏移继续。308 读取已接收范围，200/201 对账成品，过期或 404/410 先按目标 ID 对账。
- 暂存丢失、随机重封装或目标摘要变化时不得沿用旧偏移。冻结旧尝试，确认已完成对象和在途会话状态，必要时重建会话从零上传当前文件。无法排除旧请求晚到时保持隔离，登记遗留会话和目标 ID，解决冲突前不得发布。已验证且未漂移的其他文件可跳过重传。
- CPU 断连由 Watchdog 回收租约并核对旧实例和 B 端状态。连续 3 次重新分配失败则暂停。切换到本机须重算暂存与流量，切至云端须重新验证账号、权限、近期重认证和显式同意。对剩余清单生成通道变更预演，不能增加对象或改变加密模式。
- 暂停先停止调度并排空或冻结当前传输。取消与切流通过同一版本条件互斥，仅提交前可取消。若已部分发布，先按 §4.2 撤回。目标清理须独立列出本作业创建、当前父链与修订一致、无新引用的 `created` 副本，确认后只移入 B 回收站。`reused`、`metadata_only`、来源不明或后来被改动的对象一律保留。目录仅在本作业创建且确认空时单独处置。

### 6.4 源盘回收和永久删除

**清理范围只能逐步缩小。** 每一次预演都绑定 owner、作业、动作、A 的物理身份、根目录、候选 ID、版本和过期时间。执行器使用服务端记录的物理盘客户端。前端传入 A 的账号 ID 本身不能证明它仍指向源盘。

```text
回收候选 = 初始清理上限 ∩ 已提交且验收通过的物理映射 ∩ 当前仍安全的源件
永久删除候选 = 本作业已确认回收的 ID ∩ A 当前明确入回收站的文件 ∩ 本次确认列表
```

1. 仅 `trash_after_verify` 可在验收通过后生成回收预演。排除跳过、失败、缺钥、仅元数据、已转外链、被其他引用使用、历史旧明文及目录。已被替代的旧明文另走独立治理预演。`keep` 不生成作业回收任务。执行回收或永久删除前须重新取得写入保护，重新核验使用中的工作负载和业务引用，遇到活动会话或冲突任务时停止。
2. 每次回收前复核 A 原件的主体、所有权、父链、未回收状态、版本、摘要和 `canTrash`。同时复核 B 当前副本、权限、可读性与业务映射。任一不符保留 A，报告原因。写入意图后才调用 `trashed=true`，再记录 A 回收后的版本、时间及结果。
3. 超时或崩溃转 `uncertain_reconcile`。按固定 A 和 ID 复查，禁止把 404 视为删除成功。不能证明由本作业回收的文件排除永久删除。重新执行前再次校验，恢复后重新被用户回收的文件不得沿用旧授权。
4. 永久删除由独立的[存储治理流程](../../api/app/gpu/drive_storage_governance.py#L1199)执行，新增按物理盘和迁移作业限域的 `trash_delete` 预演。必须提供非空 ID 白名单、单独确认和近期重认证。复核回收凭证、当前父链、版本、`explicitlyTrashed`、`canDelete`、无剩余引用及 B 副本仍安全。禁止 `trash_empty`、Drive 全盘清空、删除目录或隐式删除子项。
5. 报告区分已回收、仍占配额、已永久删除、保留、受限和未知。提示 [Drive 回收站通常在 30 天后自动删除](https://developers.google.com/workspace/drive/api/guides/delete)。不将回收视为即时释放配额或长期备份。禁止把恢复文件当作自动恢复整套委托和引用的操作。

## 7. 持久化、API 与向导

### 7.1 数据模型

拟以 `0020_drive_client_encryption` 后的下一条 Alembic 修订落地，实施时核实实际 head。以下为逻辑结构，时间统一 UTC，字节数使用 BigInteger，路径使用 Text。使用外键、owner 条件和唯一约束保障归属及幂等，避免把大清单塞入一行 JSON。

| 表或存储 | 必需字段与约束 |
| --- | --- |
| `drive_account_migration_previews` | `id, owner_id, kind, job_id, expires_at, consumed_at, snapshot_digest, scope_json, options_json`。按初始迁移、通道变更、切流、目标清理、源回收分动作，一次性消费。永久删除复用独立治理预演。 |
| `drive_account_migration_jobs` | `id, owner_id, preview_id, idempotency_key, request_hash, source_account_id, target_account_id, subdir`，两端物理身份与拓扑快照、选项、进度、密钥准备记录、发布保护、提交摘要、`cutover_committed_at`、验收和收尾状态、`state, version, lease_epoch, lease_token, lease_until, created_at, updated_at`。唯一 `(owner_id, idempotency_key)` 和初始 `preview_id`。 |
| `drive_account_migration_items` | 预演期即写入，`preview_id, job_id, old_file_id, bucket, source_parent_id, source_version, source_revision, source_digest, source_size` 及源密钥指纹、目标路径、`new_file_id`、目标父链、版本、摘要、大小、密钥指纹、明文摘要、`target_origin, effective_transport, checkpoint, state, error_code`、发布与回收证据。初始清单每个 `(preview_id, old_file_id)` 一行，消费预演后冻结源字段。 |
| `drive_account_migration_refs` | `preview_id, job_id, item_id, entity_type, entity_id, role, group_id, expected_version, action, mapping_json`，按预演和实体引用唯一。允许多条引用指向一个物理文件，纯元数据项允许空 `item_id`。包含未传输的保留依赖、绑定和原值。 |
| `drive_account_migration_attempts` | `item_id, attempt, lease_epoch, new_file_id, target_digest, target_size, staged_path, upload_session_ref, confirmed_offset, state`。唯一 `(item_id, attempt)`。登记每次上传会话及未决写入，`upload_session_ref` 只能保存 `encrypt_secret(...)` 密文。 |
| `drive_account_migration_guards` | `owner_id` 主键，记录当前 `job_id`、保护阶段、发布范围和版本。跨进程互斥，保留未完成发布的访问保护。 |
| `drive_account_migration_commands` | 唯一 `(owner_id, idempotency_key)`，记录动作、请求摘要、作业、执行状态及结果引用。命令受理和状态变更同事务提交，重放只读取原结果，进行中返回同一操作。 |
| `drive_output_locations` 及既有重定向 | 以 `(owner_id, file_id)` 定位物理盘、子目录和当前版本，补齐新旧作品读取路径。保留既有重定向唯一索引及 `data` 扩展字段。 |

初始预演的作业 ID 允许为空，创建作业时回填。后续动作预演绑定作业 ID 和版本，仅引用初始清单内的行及其已验证结果，禁止从请求体追加对象。预演候选和引用按页落库，未消费且过期的预演可清扫。消费后保留其不可变部分及摘要作为审计凭证。元数据项只写引用表。物理对象来源 `target_origin` 取 `created` 或 `reused`，纯引用动作 `metadata_only` 永远不能生成物理清理资格。为作业状态与租约、分组与检查点、源目标文件 ID 建索引。清理子任务沿用治理作业及逐项记录，持久化关联作业、动作和凭证，避免重复分发。

### 7.2 作业状态与 API

```text
queued → preparing → running → awaiting_cutover → publishing → cutting_over
       → validating → completed                              （保留）
                    → awaiting_cleanup → trashing_source → completed / completed_with_errors
```

`paused` 保存原阶段。Phase 1A 的隔离验证作业从 `running` 进入 `copy_verified` 终态，释放占位，禁止升级为可切流作业。`cancelling → cancelled` 仅适用于未提交作业。未提交且已安全撤回可标 `failed`。无法确认发布状态或验收失败进入 `repair_required`，按提交凭证选择修复路径。已提交后的收尾失败禁止回到传输或切流阶段。永久删除有独立治理作业，不改变原迁移提交记录。

新增 `/api/drive/account-migration`，沿用[鉴权与重认证](../../api/app/drive_encryption_routes.py)。所有操作校验 owner 和管理员权限、响应 `Cache-Control: no-store`，写入走 CSRF。启动、密钥操作、切流、扩大运行环境信任范围及清理执行要求 `POST /api/auth/reauth` 的近期凭证。产生副作用的命令使用 `Idempotency-Key`，同键同请求返回原结果，同键不同请求返回 409。先校验调用者身份与权限，再检查幂等记录，最后才对新命令检查预演有效期并消费，避免成功响应丢失后重放失败。作业变更还需校验预期版本。接口不接受客户端自选物理凭据、上传 URL、文件系统路径或任意清理 ID。

| 方法和路径 | 契约 |
| --- | --- |
| `GET /eligibility` | 物理盘、自身授权与委托、配额、加密状态、阶段能力和可选 CPU 账号 |
| `POST /preview` | 提交两端账号和完整选项，返回分组报告、阻断项、清单摘要及可用的 `preview_id` |
| `POST /jobs` | 提交 `preview_id`、`confirmed=true` 和必要的密钥及通道确认，原子消费预演并创建作业 |
| `GET /jobs`、`GET /jobs/{id}`、`GET /jobs/{id}/items` | 分页进度、实际字节数、当前阶段、可用命令、失败与保留原因。不得泄露租约凭据、令牌、会话 URI、暂存路径或密钥 |
| `POST /jobs/{id}/pause`、`/resume`、`/retry-failed` | 安全暂停、同通道恢复或仅重试当前阶段失败项。换通道先调用 `POST /jobs/{id}/transport-preview`，恢复时消费该预演 |
| `POST /jobs/{id}/cutover-preview`、`/cutover` | 仅限 `awaiting_cutover`。先提交需排除的可选组，服务端返回最终清单、摘要及短期预演 ID。用户确认后消费该预演，触发发布与单事务切流，不触发回收 |
| `POST /jobs/{id}/validate`、`/accept` | 重试验收或确认验收结果。未通过检查无法确认验收。选择保留或放弃回收可直接完成 |
| `POST /jobs/{id}/cancel` | 提交前停止，撤回已发布的本次新对象。默认保留隔离副本，另行确认清理 |
| `POST /jobs/{id}/cleanup-preview`、`/cleanup` | `target_staged` 仅允许已取消、隔离验证结束或已安全撤回的失败作业。`source_trash` 仅允许 `awaiting_cleanup`。预演和执行严格绑定同一动作、作业、阶段、物理盘和清单。永久删除只能转入 §6.4 的独立治理入口 |

向导在预演中显式提交 `options.include_scope.outputs_filter`（`all`、`favorites`、`none`）和 `options.rebind_account_ids`（逐个指定算力账号，空数组表示不改绑）。服务端兼容旧向导的 `include_scope.native_outputs` 与 `rebind_compute_account_ids`，字段冲突时返回 422。向导核对响应中的作品范围和 `scope.topology.rebind_account_ids`，不一致时禁止创建作业。

在 `validating` 阶段，从向导进入原生工作区后，用户可选择写入目标盘的算力账号。用户确认启动时，`POST /api/gpu/native/start` 携带 `account_id` 和 `migration_validation_job_id`。验收作业已失效时返回 409。

执行迁移范围内的永久删除时，`POST /api/gpu/storage/drive/cleanup/execute` 除 `preview_id`、`confirmed=true` 和幂等键外，还需提交 `migration_job_id`、源盘 `account_id` 和完整的 `selected_file_ids`。缺失或与预演不一致时返回 409，不消费预演。普通治理清理沿用原契约。前后端应配套升级，旧页面需刷新并重新预演。

返回稳定错误码，至少覆盖 `PHYSICAL_ACCOUNT_CHANGED`、`INCOMPLETE_ENUMERATION`、`DEPENDENCY_BLOCKED`、`MISSING_KEY`、`SOURCE_DRIFTED`、`TARGET_DRIFTED`、`LEASE_LOST` 和 `RECONCILE_REQUIRED`。前端根据服务端给出的允许动作开放重试、重做预演或修复，禁止自动确认。

### 7.3 五步向导

入口放在[存储与维护](../../web/src/components/DriveStorageGovernance.tsx)的 Google Drive 账号栏旁，账号页及加密设置页提供快捷入口。

1. **选择账号与预设**。同时显示 A、B 自身 Drive、算力委托和默认存储，标出第三账号 C 及不会改变的绑定。
2. **选择内容和策略**。展示四组选项，即加密、范围、传输、源端处置与委托。显示插件依赖、明文例外、外链失效风险、暂存峰值和双向流量。
3. **备份密钥与预演**。复用密钥备份界面，区分阻断、保留和可选跳过。分别确认历史读钥导入、云端信任边界、改绑范围及 B 新写入策略。
4. **搬运与切流**。实时展示进度、暂停、重试、通道变更和取消。完成复制后停在“等待确认切流”，用户排除可选组后重新预演，展示最终差异及对现有业务的影响。提交后隐藏取消入口。
5. **验收与收尾**。提供画廊、工作区、模型、数据集验证入口。展示未迁依赖、外部图床、旧明文、未知对象和 A 仍需保留的原因。单独显示“预演回收本次已迁源件”和“查看本次已回收文件”，避免跳到全量清空操作。

## 8. 分阶段实施与放行标准

每个阶段只开放已验收的能力。界面和 API 同时检查功能开关，不能通过直接调用接口绕过。**本次新增的源端回收与永久删除入口在 Phase 4 通过前对真实用户保持关闭。** 已有存储治理功能继续执行其原有保护规则和迁移互斥检查。

| 阶段 | 交付边界 | 最小放行条件 |
| --- | --- | --- |
| Phase 0　基础保护 | 物理账号解析与存储构造、预演持久化、作业互斥、通用批量事务、测试夹具 | T01、T02、T03、T06 的基础组件测试。原有算力委托、加密保护和治理回归通过。仅开放只读预演 |
| Phase 1A　本机复制 | 隔离环境验证三种模式、原生工作区、作品、输入、受控导钥、恢复与取消 | T04、T05、T07、T11。本阶段禁止发布、改绑和源端处置，验证完成后保留隔离结果或确认清理 |
| Phase 1B　整批切流 | 覆盖依赖已满足的工作区，迁移作品与偏好、切换委托、保留源件，接入重启对账与验收 | T01–T08。未覆盖插件、模型、数据集或训练依赖的作业不得切流。验证部分迁移和默认盘 C |
| Phase 2　扩展资产 | 插件清单和引用归档、模型三档策略、整组数据集、跨账号保留读取 | T08、T09。B 可恢复私有节点、加载权重、重新下载外链模型及打包训练数据 |
| Phase 3　可选中转 | 独占 CPU 实例、保密通道、通道变更、抢占与上传恢复 | T05、T10、T11。单独审核运行条件和权限告知，未通过时保持关闭，不影响本机路径 |
| Phase 4　向导与清理 | 完整五步向导、物理盘限域回收、独立永久删除、故障注入及隔离真机演练 | 所有已开放能力的适用用例、前后端回归及真机验收通过，留存脱敏证据 |

### 8.1 必测用例

| 编号 | 注入条件 | 通过标准 |
| --- | --- | --- |
| T01 | 两个本地账号授权同一 Google 主体、预演后换号、令牌撤销、共享上级目录、重复目录、分页中断 | 阻断相关操作，不回退、不创建新共享、不签发不完整清单 |
| T02 | A 已启用加密，A 和 B 的回收站各有无关文件。模拟已提交 A → B 并重启 | 普通改绑仍受保护。迁移路径只访问 A 自身凭据，候选只含本作业 A 文件。空 ID、其他 owner、其他作业及 B 文件均拒绝 |
| T03 | 双进程同时启动、相同幂等键异参、旧租约晚到、清理或训练抢占、暂停后新增核心文件 | 只有一个执行者可推进，冲突写入被拒绝。旧预演不能纳入新对象 |
| T04 | 混合明密文、历史密钥重复导入、必需项缺钥、损坏头、可选作品不可读、B 密钥轮换 | 三模式分别核对容器与明文，未授权不导钥，缺钥不会带入启动恢复目录。B 原有活动密钥和备份状态不受损 |
| T05 | 409、上传最终响应丢失、会话失效、临时密文丢失、重新加密产生不同字节 | 先按 ID 对账。旧偏移不拼接新密文，不重复发布，未决对象可追踪 |
| T06 | SQLite 与 PostgreSQL 分别在密钥写入后、发布一半、引用改写中途、提交结果丢失和缓存失效前崩溃 | 重启后业务引用全部保持旧值或全部为新值。无半成品泄漏、重复改绑或提交后回滚 |
| T07 | 等待切流时修改 A、移动或删除 B、取消复用对象、目标副本被用户修改 | 阻断过期切流。取消仅处理已授权且有创建证据的副本。A 和 B 既有对象保持不变 |
| T08 | 仅迁收藏、保留输入、图床作品、第三账号默认盘、两次连续搬家 | 旧链接与新 ID 均可打开，封面、Range、ZIP、归因、保留项可用。C、未选委托及非目标子目录不变 |
| T09 | 私有节点、停用插件、共享权重、外链返回 403 或内容变化、数据集单图失败、训练记录残留 | 不丢插件状态，不回收共享或仅转索引的权重。数据集无跨盘混合，未覆盖依赖阻断改绑 |
| T10 | CPU 实例被回收、令牌过期、连续分配失败、双向切换通道、销毁未确认 | 无 Refresh Token 或 B Access Token 下发。透传无主密钥。失租停止传密，降级重算资源，升级需明确同意 |
| T11 | 1 GiB 宿主机、生产容器限制、近满暂存盘、大视频、大模型和大量小文件 | 无 OOM、无越界写入，磁盘不足先暂停。记录峰值 RSS、容器内存、临时盘、双向及回读流量、重试次数，结束后对账暂存 |
| T12 | 验收后 B 被修改、回收响应丢失、用户恢复又重新回收、重放永久删除请求 | 不清理不确定项，不扩展候选。重复执行无新增删除。保留 A、B 无关历史垃圾，逐 ID 出具最终报告 |

### 8.2 真机演练与发布证据

使用专用 A、B 测试账号、独立 owner、数据库、DATA_DIR、Vault 和缓存，预置不属于作业的哨兵文件与回收站记录。不得对用户生产盘执行破坏性演练。

- 原生流程在独立 `NATIVE_DRIVE_SUBDIR` 下运行，覆盖三种加密模式及每个拟开放的传输通道。按[Canary 写入边界](../../api/app/gpu/native_drive_scope.py#L58)保持生产模型只读。模型和数据集位于原生子目录之外，另用完全隔离的测试盘及部署演练，不得放宽 Canary 守卫。
- 真实冷启动 B，加载包含私有节点的工作流，验证旧作品链接、归因、收藏、输入恢复和新产物实际落盘账号及加密策略。验证原件仍可由 A 读取，再以测试数据单独执行回收和永久删除。按冻结清单逐项核对两端哨兵、跳过项及所有新建 ID。
- 保存代码版本、环境、能力开关、清单摘要、故障注入结果、峰值、脱敏日志及已知限制。既有同账号加密测试和本次设计审计不能替代跨账号验收。未通过的能力继续关闭。

## 9. 决策记录与修订影响

| 议题 | 修订稿的执行决定 |
| --- | --- |
| 已确认的外链模型三档策略 | 保留 `convert_to_remote_only` 默认值、`copy_files` 与 `skip`。仅转索引不授权处置源权重。 |
| 已确认的 A 自身委托 | 保留 `rebind_source_account_delegation=true` 默认勾选。仅在固定物理盘访问、加密保护和依赖检查通过后执行。不能满足条件时明确阻断，不暗改用户选择。 |
| 缺钥与不可读对象 | 保留默认阻断。可选项可明确排除并留在 A，必选依赖优先补钥或修复。不可读副本不得混入可恢复工作区。 |
| 源端处置 | 从默认自动回收调整为默认 `keep`。选择回收后仍须验收并再次确认。永久删除由独立治理执行。 |
| 发布顺序 | 拆分基础保护、本机隔离复制和业务切流。源端回收最后开放，云端中转独立验收。 |

**评审通过的含义**是允许按 §8 顺序开发和验证。每项能力的上线仍取决于对应实现、测试与真机证据。

## 10. 真机验收证据归档（2026-12-20）

> 验收环境：`ssh bero` 独立隔离容器栈（`mig-accept-api/worker/watchdog`，镜像基线 `colab-gpu-studio:v0.5.4-d6217f0` + 2 项真机修复补丁），完全独立 `owner_id=mig-accept-20261220`、独立 SQLite DB / `DATA_DIR` / `DRIVE_VAULT_DIR`、能力开关 `DRIVE_ACCOUNT_MIGRATION_STAGE=phase4` / `DRIVE_MIGRATION_COLAB_CPU_ENABLED=1` / `DRIVE_MIGRATION_SOURCE_CLEANUP_ENABLED=1`。两端真实 Google Drive 物理账号（源 A `zh***@gmail.com` / `permissionId=05627441340682733724`，目标 B `ji***@gmail.com` / `permissionId=10203893506097524442`）+ 真实 Colab Pro 账号 C1（`26153643…`）与 C2（`2a67d49a…`）。生产 `AI-Studio/owner/` 全程只读零改动。

### 10.1 真机验收矩阵

| 套件 / 用例 | 实测覆盖内容 | 关键实测结果 | 结论 |
| :--- | :--- | :--- | :---: |
| **自动化基线** | Phase 0–4 后端单测 + 前端契约与单测 + 真机修复回归 | 后端迁移测试 `45 passed`（含 2 项新增真机回归）、Web 契约 + 迁移单测 `3/3 passed`、`ruff` 0 错 | 通过 |
| **Suite A：Canary 三模式 + Colab CPU 中转** (`NATIVE_DRIVE_SUBDIR=native-comfy-mig-canary`) | T01 同物理号阻断、T03 幂等冲突 409、Canary `is_models_readonly=True` 写边界、混合明密文 + 5 MiB MP4 三模式（`preserve` 导只读钥 + 取消/`target_staged` 清理；`encrypt_plaintext_only` + 真实 Colab Pro 独占 CPU 中转 + 4 MiB 本机分流；`reencrypt_all` + 切流 + `scripts/cgs_decrypt.py` 离线恢复） | Mode 1 `8/8` (`44.2s`, 保留 B 只读钥与哨兵)；Mode 2 真实独占 Colab CPU 分配 `1` 次、5 MiB 走 `colab_cpu`（`peak_colab_staging=10.0 MiB`、`readback=5.0 MiB`、VPS 暂存仅 `837 B`）、小文件走 `local`、`8/8` (`68.7s`, 退租残留 `0`)；Mode 3 `8/8` (`46.2s`) 切流验收通过、`cgs_decrypt.py verify/decrypt` SHA-256 100% 一致 | 通过 |
| **Suite B：全资产切流 + 真实 Colab T4 冷启动 B** (`owner_id=mig-accept-20261220`, `NATIVE_DRIVE_SUBDIR=native-comfy`) | 混合工作区、真实私有节点 `AcceptEchoNode` 归档 + 停用插件 + 历史清单、收藏/归因/图床/保留未收藏作品、共享权重 1x 去重（M1+M2）、真实 HuggingFace 外链模型 `convert_to_remote_only`（M3）、整组迁移数据集 D1 + 源端保留数据集 D2、选择性改绑（C1→B, C2 保留 A, 默认存储→B）、暂停 → 双向 `transport-preview` → 恢复、提交后禁取消 409、旧链接重定向/Range 206/批量 ZIP、绑定 `migration_validation_job_id` 真实 T4 冷启动 B | `15/15` (`74.4s`) 零错误完成切流与验收；旧重定向/新 ID/Range 206/批量 ZIP/保留读均通过；未绑定 `/native/start` 在 `validating` 态被 `409` 拦截；绑定冷启动真实 T4（`100.6s` 首启、`stdin` 保密取钥 `1,813.5 ms`），恢复全部工作流与私有节点 `AcceptEchoNode`，执行 `AcceptEchoNode → SaveImage` 生成新密文输出落盘 B（`cgs_kid=k_b1`、HTTP 解密 `428 B PNG`、A 新增 `0`），停机退租残留 `0` | 通过 |
| **Suite B 收尾：限域回收 + 独立永久删除（T02 / T12）** | `source_trash` 预演/执行/报告、C2 仍指 A 时自动保护 `workspace`/`plugins`/`input`（10 项 `compute_account_still_writes_to_source`）、排除 M3 外链权重/保留作品/保留数据集/哨兵；独立 `trash_delete` 5 项负向守卫（拒 `trash_empty` 409、拒空名单 422、拒 A 无关历史垃圾 409、拒 B 文件 409、拒 C2 保护文件 409）、确认删除与重放幂等 | 5 项独立已迁源件带 `cgs_mig_trash` 凭证安全入回收站；5 项负向守卫全拦截；限域 `trash_delete` `5/5` 成功（`0` 失败），重放 `0` 新增删除，报告更新 `permanently_deleted=5, retained=10, trashed=0`；两端活跃与历史垃圾哨兵 100% 完好 | 通过 |
| **Suite C：1 GiB 硬上限真机压测（T11）** (`api=640m + worker=288m + watchdog=96m = 1024 MiB`, `swap=0`) | 22 文件（32 MiB MP4 + 8 MiB MP4 + 20 小文件，共 `40.00 MiB`）真实 Drive `reencrypt_all` 本机搬运与暂存对账 | `22/22` 耗时 `130.7s`（`0` 失败、`0` 重试）；三容器合计稳态 **`290.60 MiB`** / 峰值 **`489.35 MiB`**（`api 120.61/253.20`、`worker 108.72/174.63`、`watchdog 61.27/61.52 MiB`，`peak_rss=141.10 MiB`）；cgroup v2 `memory.events` 全 `0`（`oom=0, oom_kill=0`）；暂存峰值 `64.01 MiB` → 结束 `0 B`（`staging_reconciled=true`） | 通过 |
| **生产零影响核验** | 清理隔离测试容器与 `AI-Studio/mig-accept-20261220` 后复核生产 `AI-Studio/owner/`、目标盘 B 及活跃实例 | 生产 `AI-Studio/owner` 子目录 `8` 项、`native-comfy` (`8` 项, `digest=7dc1410fd403b90d`)、`models` (`24` 项, `digest=1636b77ce25a6c02`) 全部 **0 变化**；目标盘 B 恢复 `0` 测试残留；活跃 GPU 实例 `0` | 通过 |

### 10.2 真机验收发现并修复的缺陷与已知限制

1. **已修复（[model_library.py](../../api/app/gpu/model_library.py)）**：`ModelLibrary(repo, owner, drive=src_drive)` 在 `close()` 时误关调用方注入且 `_owns_client=True` 的物理 `DriveStorage.client`（离线单测注入共享 mock client 导致 `_owns_client=False` 未触发），造成真实 Drive 预演/切流后续分页列举报 `INCOMPLETE_ENUMERATION: Cannot send a request, as the client has been closed`。已通过 `self._owns_drive = drive is None` 修复并补齐回归单测。
2. **已修复（[native_routes.py](../../api/app/native_routes.py)）**：`POST /api/gpu/native/start` 参数白名单遗漏 `migration_validation_job_id`，导致 `validating` 阶段无法通过 HTTP 启动绑定验收会话（返回 HTTP 422 `NATIVE_INPUT`）。已补齐白名单并补齐回归单测。
3. **部署前须知**：当前 `bero` 现网容器镜像为 `colab-gpu-studio:v0.5.4-d6217f0`（尚未包含上述 2 项真机修复）；在现网正式发起跨账号搬家前，须将本次修复合入并重新构建部署镜像。
4. **已知设计限制**：遵循 §6.4，若仍有未改绑的算力账号指向源账号 A，源端 `native_workspace` / `native_plugins` / `native_input` 会被自动保留（`compute_account_still_writes_to_source`）而不进入回收清单；需先全部改绑或确认不再依赖后方可回收。
