# Google Drive 客户端加密模式（统一对称加密）设计与实施规范

> **状态**　已实施并通过 Phase 0–5 全量自动化回归、隔离 Canary 真机演练（Native SSH + Cloudflare 双通道）与 1 GiB VPS 压测验收。默认关闭，用户需完成密钥备份确认后按需开启。
>
> **创建与修订日期**　2026-12-14（2026-12-19 完成实施与验收更新）
>
> **关联文档**　[实施与验收记录](./DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md) · [离线恢复工具使用指南](../DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md) · [原生 ComfyUI 指南](../NATIVE_COMFYUI.md) · [Drive API 同步](./NATIVE_COMFYUI_DRIVE_API_SYNC.md) · [存储治理](./GOOGLE_DRIVE_STORAGE_GOVERNANCE.md) · [工作区管理](./NATIVE_COMFYUI_WORKSPACE_MANAGER.md) · [连接与 SSH](./NATIVE_COMFYUI_CONNECTION_AND_NATIVE_SSH.md)

## 1. 决策、目标与信任边界

**VPS 持久管理对称主密钥，可信 Colab 实例在运行期间临时持有本次同步所需的密钥。** 两端使用同一套文件格式和加解密实现。Colab 直接从 Drive 恢复工作区，在本地加密后直传 Drive。VPS 负责画廊、离线工作区、密钥备份及存量迁移。正常启动无需 VPS 中转工作流或参考图，也无需等 ComfyUI 隧道就绪。

本稿取代未发布的 X25519 草案。v1 不实现旧草案的编解码器。若发现旧实验文件，必须先隔离识别，禁止按本格式覆盖或当作明文处理。

### 1.1 使用目标

- 加密默认关闭。未使用该功能的用户沿用原有明文同步。启用后新写入按第 2 节处理，历史明文由用户预览、确认后单独迁移。
- 对受保护文件隐藏内容、原始路径、文件名、提示词、缩略图和业务标签。模型继续直拉和去重。
- 支持明密文共存、视频 HTTP Range、PNG 归因、ZIP、收藏与历史链接。面向 1 GiB VPS 控制内存和临时磁盘用量，性能以第 10 节实测为准。
- 用户只凭相应版本的密钥备份和下载的密文，即可离线恢复文件内容与目录结构。收藏、历史链接、未内嵌的归因等 Studio 数据仍需数据库备份。

### 1.2 威胁模型

| 范围 | 保护与限制 |
| --- | --- |
| Drive 静态存储 | 保护受管密文的内容和真实路径。Drive 仍可见实例目录、类别、月份、对象大小、时间、数量和密钥指纹。同一指纹的文件可关联。 |
| VPS | 信任宿主机、控制面、数据库和本地缓存。索引、临时明文与缩略图可见，需限制文件权限、备份范围和留存时间。 |
| Colab | 信任运行环境、内核及可访问同一实例的代码。工作区 SSD 上有明文。第三方节点若取得主密钥及对应密文，就能解密该版本保护的历史文件，包括未主动下载的作品。终止实例无法撤销已复制的密钥。 |
| 完整性 | AEAD 可检测经校验部分的篡改。持钥者可生成有效密文。协议本身无法识别合法旧版本回放、整文件替换或删除，在线操作仍需校验账号、父目录、ID 和版本。 |
| 剩余明文 | 旧文件、回收站、原目录名、外部图床、用户手动导出及范围外数据可能仍可见。启用开关不自动清除这些副本。 |

设置页明确说明“Google Drive 客户端加密，VPS 和运行中的可信 Colab 可解密”。仅在用户接受上述边界后启用。主密钥泄露后的处置见 §4.3。

## 2. 加密范围与 Drive 布局

### 2.1 类别和路径

下表所有路径相对于 `AI-Studio/<owner>/<native_drive_subdir>/`，用 [native_drive_scope.py](../../api/app/gpu/native_drive_scope.py) 解析及复核写入边界。`cat` 是容器内的类别，`relpath` 相对于对应的**明文根目录**，含文件名。按表中顺序匹配，先匹配专用目录，最后匹配其余 `user/` 文件。

| cat | 明文根目录 | 新密文所在目录 | 规则 |
| --- | --- | --- | --- |
| `output` | `output/` | `output/_enc/YYYY-MM/` | 所有原本可同步的作品和附属文件，包括音视频、图片、JSON、文本。只新增，启动不回拉历史作品。 |
| `workflow` | `user/default/workflows/` | `user/_enc_workflows/` | 画布工作流及子目录。 |
| `archived` | `workflows-archived/` | `workflows-archived/_enc/` | 归档和还原由 VPS 离线工作区管理，保持原有启动不恢复归档的行为。 |
| `warmup` | `warmup/` | `warmup/_enc/` | API 工作流、绑定图及混合工作流，可含完整提示词。 |
| `input` | `input/` | `input/_enc/` | 启用后默认加密同步，可选仅本次会话使用。 |
| `user` | `user/` 的其余同步内容 | `user/_enc/` | 包括 `default/comfy.templates.json`、配置和插件 SQLite 快照。避免通过配置和历史记录再次暴露内容。 |

[在线保存逻辑](../../api/app/gpu/native_models.py) 会将含 prompt 的工作流写入 `warmup/`。[离线工作区](../../api/app/gpu/native_workspace.py) 还管理归档。两条路径与画布工作流共用保护规则。保留原有日志、临时文件、WAL/SHM 等排除规则。SQLite 用一致性快照加密，禁止直接上传活动数据库。

`models/`、`plugins/`、`env-cache/`、`datasets/` 和 `training-runs/` 不在首期范围内。独立插件绕过 Studio 自行上传的数据也不受本方案保护。

### 2.2 输入策略与开关语义

| 情况 | 行为 |
| --- | --- |
| 从未启用 | 保持原有明文读写和输入恢复预算，不需要密钥。 |
| 启用，`input_sync_policy=encrypted`（默认） | Colab 直接解密输入。沿用最近优先、启动 512 MiB、后台总预算 2 GiB 和磁盘余量限制。恢复预算按明文大小计算，磁盘预检另计临时空间。 |
| 启用，`input_sync_policy=ephemeral` | 跳过所有输入的远端列举、启动恢复、后台回填、扫描、显式 flush 和旧队列重试。会话结束清理本地输入，复用 VM 前验证清理结果。云端存量保持原状。 |
| 关闭后仍有密文 | 继续双读，已加密对象的修改、改名和归档保持加密。全新独立文件恢复明文写入，明确提示用户。仅显式解密回滚可将已有密文转成明文。 |

切换策略前先排空旧任务并关闭活跃会话。关闭时提示此前临时输入策略将停止生效，不把残留的会话文件自动当作新文件上传。切换、轮换或回滚期间禁止新会话并发改变策略。缺钥、配置丢失和未知模式均不能解释为用户明确关闭加密。

### 2.3 对象命名与识别

- 每个密文使用随机 UUID 文件名 `<uuid>.cgsenc`，MIME 为 `application/octet-stream`，月份按 UTC 生成。Drive `appProperties` 仅允许 `cgs_enc="1"`、`cgs_cat`、`cgs_kid`（32 位小写十六进制）。加密上传与冲突副本均禁止写入原名、真实路径或其哈希、业务标签及旧 `st_*` 属性。
- 列表通过受管目录、属性或后缀发现候选，读取时核验 magic、版本、文件头认证及解密后的类别。候选损坏、标记冲突或版本未知时隔离并展示原因。即使属性丢失也能通过文件头识别。不能将异常密文回退为普通文件。
- 预检发现与保留目录重名的旧用户文件时单列冲突，不盲目跳过或删除。受管密文目录不得按普通工作区递归恢复。真实用户路径禁止占用受管命名空间。

## 3. 统一对称加密与容器协议

### 3.1 密钥和派生

使用 [cryptography](https://cryptography.io/en/latest/hazmat/primitives/aead/) 的 AES-256-GCM（12 字节 nonce、16 字节 tag）及 [RFC 5869](https://www.rfc-editor.org/rfc/rfc5869.html) HKDF-SHA256。每个作用域、每个版本生成独立的 32 字节随机主密钥 `MK`。文件只存包裹后的随机文件密钥 `FK`。下列字符串按 ASCII 原样编码，无 NUL 结尾。每次 HKDF 都完整执行 Extract 和 Expand，输出 32 字节。

```text
key_id     = SHA256(b"CGSENC/v1/key-id" || MK)[:16]
salt       = random(12)
wrap_nonce = random(12)
FK         = random(32)
wrap_key   = HKDF-SHA256(ikm=MK, salt=salt, info=b"CGSENC/v1/wrap")
meta_key   = HKDF-SHA256(ikm=FK, salt=salt, info=b"CGSENC/v1/meta")
thumb_key  = HKDF-SHA256(ikm=FK, salt=salt, info=b"CGSENC/v1/thumb")
chunk_key  = HKDF-SHA256(ikm=FK, salt=salt, info=b"CGSENC/v1/chunk")
```

每次新封装都从系统密码学随机源重新生成 `FK`、`salt` 和 `wrap_nonce`，包括编辑、改名、归档、替换缩略图和重新加密。禁止同一密钥重复使用 nonce。固定的元数据和缩略图 nonce 仅用于各自独立、一次性使用的派生密钥。重试传输复用完全相同的暂存密文。禁止原地修改任何已认证字段。

### 3.2 二进制格式 v1

多字节整数均为无符号大端，偏移使用左闭右开区间。固定头 `P` 的 Python struct 格式为 `>6sHHI16s12s12sIIH`，恰好 64 字节。

| 偏移 | 字段 | 约束 |
| --- | --- | --- |
| 0–6 | magic | ASCII `CGSENC` |
| 6–8 | version | 1 |
| 8–10 | flags | bit 0 表示有缩略图，其余必须为 0 |
| 10–14 | chunk_size | 65,536 |
| 14–30 | key_id | 16 字节原始指纹 |
| 30–42 | salt | 12 字节 |
| 42–54 | wrap_nonce | 12 字节 |
| 54–58 | enc_meta_len | 含 tag，17 至 65,552 字节 |
| 58–62 | enc_thumb_len | 无图为 0，有图为 17 至 131,088 字节，与 flags 一致 |
| 62–64 | reserved | 0 |

记 `G(key, nonce, bytes, aad)` 为 AES-GCM 加密后紧接 16 字节 tag，`||` 为字节拼接。所有长度与 flags 在封装前确定。文件无额外填充或尾部索引。

```text
W   = G(wrap_key, wrap_nonce, FK, P)                          # 48 bytes
M   = G(meta_key,  zero(12), meta_json, P || b"meta")
T   = G(thumb_key, zero(12), webp,      P || b"thmb")       # absent => b""
C   = 65536
N   = max(1, ceil(plain_size / C))
f_i = 1 if i == N-1 else 0
B_i = G(chunk_key, u64be(i) || u32be(f_i), plain_chunk_i,
        P || b"chk" || u64be(i) || u8(f_i))
file = P || W || M || T || B_0 || ... || B_(N-1)
```

分块从 0 编号，尾块标志在 nonce 中为 4 字节、AAD 中为 1 字节。整块结尾不追加空块。0 字节文件仍有一个尾块，内容仅为 16 字节 tag。每块认证通过后才能释放该块的明文。

### 3.3 元数据、缩略图与路径

元数据为 UTF-8 JSON 对象，无 BOM、重复键和非有限数字。必填字段为 `cat`、`relpath`、`plain_size`（非负整数）、`plain_sha256`（64 位小写十六进制）和 `mime`。文件名从路径末段派生。示例为空文本附属文件。

```json
{
  "cat": "output",
  "relpath": "portraits/2026-12/notes.txt",
  "plain_size": 0,
  "plain_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "mime": "text/plain",
  "created_at": "2026-12-14T10:30:00Z"
}
```

- 可选 `width`、`height`、`duration_ms`、`attribution` 和 UTC 时间戳。只允许受支持的 MIME 内联预览，校验实际类型，下载文件名按响应头规则转义。
- 图片用 Pillow 生成最大边 480 px、目标质量 80 的 WebP，视频有条件时提取首帧。限制像素数、解码内存和时间。缩略图明文最多 128 KiB，超限时降质或省略。工作流不附图。
- 按 §2.1 白名单拼接根目录，路径只允许规范的相对 POSIX 路径。拒绝绝对路径、盘符、反斜杠、空段、`.`、`..`、控制字符、类别越界和符号链接逃逸。拒绝重复目标静默覆盖，处理大小写及 Unicode 规范化碰撞。VPS、Colab、ZIP、恢复脚本都遵守同一规则。
- 输入流不可回退时，先写权限受限的临时快照，计算 SHA256、大小和缩略图，再从稳定快照流式封装。可重读本地文件允许两遍读取，第二遍复算哈希，源改变则丢弃并重排任务。禁止在正文写完后回填加密头。

### 3.4 校验与 HTTP Range

```text
D = 64 + 48 + enc_meta_len + enc_thumb_len
L = D + plain_size + 16 * N
i0 = S // 65536
i1 = E // 65536
cipher_start = D + i0 * 65552
cipher_end   = min(L - 1, D + (i1 + 1) * 65552 - 1)
```

1. 初始请求 `bytes=0-65535`。先检查固定头、长度上限、整数溢出和可用文件长度，再按作用域和指纹解包 W。需要时精确补读至 `D-1`。认证 M、T 后才解析、缓存或使用内容。校验实际总长恰为 L，拒绝截断和尾随数据。
2. 单区间请求规范化为明文闭区间 `[S,E]`。支持开放尾端与后缀区间。不可满足时返回 416 和 `Content-Range: bytes */<plain_size>`，多区间可忽略 Range 并返回完整 200。空文件完整下载仍验证尾块。
3. 所有分段请求绑定同一远端版本，核对上游状态、区间和长度。版本变化、意外全量响应或短读不得当作目标切片。逐块认证并裁切，返回明文 206、长度、范围、MIME 和 `Accept-Ranges: bytes`。禁止透传密文长度及其 ETag 作为明文响应标识。
4. 头部读取和局部 Range 只验证所读部分。完整验解必须验证全部 tag、总长度和明文 SHA256。流中途失败立即终止，不缓存成功结果。恢复写入使用临时文件，通过完整验解后原子发布。

### 3.5 可复现的空文件测试向量

仅供测试。依次取 `MK=bytes(range(32))`、`FK=bytes(range(32,64))`、`salt=bytes(range(64,76))`、`wrap_nonce=bytes(range(76,88))`。按 §3.3 示例的键顺序，去除 JSON 字符串外的空白，无末尾换行，`flags=0`，无缩略图，正文为空。

```text
key_id      = 2c72481f53d63ca878a8a8d0eba7916c
file_length = 353
SHA256(file)= 7c813f9466bf1cac1e89c5b2c1dbff57427c69ddd02962f3a00c2209ce81862e
```

## 4. 密钥生命周期

### 4.1 VPS 存储与备份

- 密钥环按 `(owner_id, drive_account_id, native_drive_subdir)` 隔离，独立于凭据用的 `ENCRYPTION_KEY`。每个作用域一个活动版本和零个或多个历史版本。禁止跨用户、账号或 Canary 边界查找备用密钥。
- 唯一持久密钥来源为 VPS 持久卷 `${DATA_DIR}/vault/<scope_digest>/drive-vault.json`。目录 0700、文件 0600，限定服务账号，拒绝符号链接。作用域摘要取上述三元组按顺序编码为紧凑 UTF-8 JSON 数组后的 SHA256 十六进制。跨进程加锁，同目录临时写入、fsync、原子替换并同步目录。多服务部署确认相关服务读取同一持久卷。缺失或损坏时禁止自动重建覆盖。
- 密钥环保存格式版本、作用域、`active_key_id` 及各版本的 `key_id`、`key`、`state`、`created_at`、`backup_confirmed_at`。数据库仅存非秘密配置和指纹引用，以密钥环为活动版本的唯一依据。指纹相同而密钥不同则拒绝导入。
- 每版本导出独立 `.key` 文件，内容为 UTF-8 JSON，字段为 `format="CGS-VAULT-KEY-1"`、`key_id` 和 `key`（32 字节原始密钥的无填充 Base64url）。导入需严格解码、重算指纹并核对。备份文件含明文密钥，提醒用户保存在独立安全位置，禁止上传至受保护的 Drive。
- 生成后先处于 `pending`。经本人近期重新认证，一次性下载并重新提交完整备份文件，服务端核对完整密钥及指纹后才允许激活。丢失未激活的下载时可废弃待确认版本重新生成。导入已有备份也需完整校验。每个版本单独确认，不得继承其他版本的确认状态。

### 4.2 Colab 临时取钥与进程重启

1. VPS 从已认证的会话解析实际 owner、主 Drive 账号、根目录、子目录和 lease，冻结本次同步策略与配置版本。下发本次写入所需的活动密钥，以及恢复工作流、用户文件、输入和未完成任务所需的历史版本。按受管目录的头部或已校验索引确定指纹，不能仅凭客户端提交的 ID 任意取钥。仅历史输出使用的旧版本无需下发。关闭后仍有密文时也执行这一步。
2. [mcp.py](../../api/app/gpu/mcp.py) 当前把 `native_secrets` 编入启动代码，随后才通过子进程 stdin 转交。**禁止把主密钥直接加入该对象或任何代码字符串**。Base64 和关闭历史记录均不能消除执行代码中的密钥副本。
3. 首选在已认证且校验证书的 Colab 内核 WSS 上为此启动请求单独实现 [Jupyter stdin 消息](https://jupyter-client.readthedocs.io/en/stable/messaging.html#messages-on-the-stdin-router-dealer-channel)。仅受信启动代码允许 `allow_stdin=true`，用密码模式请求。控制面核对目标内核、lease、执行 ID、父消息 ID 和一次性随机挑战后通过 `input_reply` 交付，限制时效和次数。拒绝无关提示、重放、错配和超时。禁止记录消息正文、异常局部变量或完整请求。普通执行继续禁止 stdin。
4. 此路径已在真实 Colab T4 完成 PoC 与双通道 Canary 验收（详见 [实施记录 §4](./DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md#4-前置-poc-冻结结论表phase-0c-回填)）。仅支持 `execute_code` 的后端以及不具备干净隔离来源证明的外部接管运行时（`external_adopted`）在加密模式下均明确报告不兼容并 fail-closed 阻止启动。不得把密钥拼进代码、URL、命令行、环境变量、`drive-auth.json`、状态文件、日志或同步队列。Native SSH 与 Cloudflare 是画布连接方式，均不能作为启动前已就绪的前提。
5. 启动代码在局部作用域内经匿名管道交给 runtime worker。worker 通过专用管道向 hydrate、同步守护进程和负责重启它的 watchdog 分别传递所需密钥。仅显式传递对应文件描述符，读取后关闭。禁止让 ComfyUI、插件安装器和其他子进程继承。清除临时引用，禁用含密钥进程的内存转储，不承诺 Python 可彻底擦除所有内存副本。
6. watchdog 仅在本 lease 有效期内保留内存副本，重启同步进程时重新走匿名管道。若持钥进程全部丢失，暂停写入并由控制面重新鉴权取钥，失败则保留待同步数据并进入隔离状态。正常停机先排空和验收，再终止持钥进程。失败启动、租约结束和 VM 转用前关闭管道、清理工作区与暂存，无法证明清理完成时禁止复用。

### 4.3 轮换、事故与灾难恢复

- 正常轮换在无活跃会话、迁移和待续传写入时执行。新版本完成备份后原子激活，旧版本标记 `decrypt_only`。新封装一律使用当前版本，历史文件按指纹读取。`decrypt_only` 是程序策略，持有对称密钥的进程在密码学上仍有生成密文的能力。
- 轮换不会重新保护旧文件。怀疑泄露时停止受影响会话、撤销相关访问、调查泄露范围，使用新版本完整重加密受影响文件并复核旧副本和回收站。已经外泄的密钥与密文无法收回。
- 密钥缺失时保留对象并显示 `missing_key` 和指纹，禁止覆盖、自动清理或把依赖判为未引用。恢复必要文件缺钥时阻止会话进入 READY，纯历史作品缺钥不阻塞无关工作区。导入密钥后重新扫描并重建索引。不得自动删除历史版本。
- VPS 全部丢失时，在新实例重新授权并核对 Drive 作用域，导入各版本备份，扫描受管目录，用已认证元数据重建逻辑视图。先只读核对，再显式指定活动版本并开放写入。无备份且密钥丢失的密文无法恢复。

## 5. 运行时与同步队列

### 5.1 数据流

```mermaid
flowchart LR
    subgraph VPS["可信 VPS"]
        Vault["持久密钥环"]
        Read["画廊、离线工作区、迁移"]
        Cache["本地索引与缩略图"]
        Vault --> Read
        Read --> Cache
    end
    subgraph VM["可信 Colab 会话"]
        Sync["工作区恢复与增量同步"]
        Queue["SQLite 基线和队列"]
        Local["本地明文工作区"]
        Comfy["ComfyUI"]
        Sync <--> Queue
        Sync <--> Local
        Local <--> Comfy
    end
    Drive["Drive 受管密文与历史明文"]
    Vault -->|"经认证通道临时交付密钥"| Sync
    Sync <-->|"直接恢复与上传"| Drive
    Read <-->|"按需解密和离线写入"| Drive
```

### 5.2 启动与恢复

沿用 [native_runtime.py](../../api/app/gpu/native_runtime.py) 的阶段顺序，保持与环境准备并行的优化。使用 [mcp.py](../../api/app/gpu/mcp.py) 分发共用编解码模块，并验证实际运行 hydrate 和 serve 的 Python 解释器可加载兼容版本的 `cryptography`。不能依赖尚未建好的 ComfyUI venv。

1. **准入**　校验协议版本、作用域、策略版本、密钥指纹、依赖和磁盘预算。旧 worker 不理解加密策略时拒绝运行。读写前验证现有队列属于当前作用域，先处理未完成任务，禁止下载覆盖未上传的本地更改。
2. **hydrate**　Colab 自己列举 `user/`、`warmup/` 和允许恢复的 `input/`。区分物理 Drive 路径和解密后的逻辑路径，先解析密文头、合并并处理冲突，再流式下载、验解、原子写入本地工作区。后台回填也走相同逻辑，跳过本地已修改文件。
3. **建立基线**　写入本地明文属性与云端对象版本。文件落盘与 SQLite 提交间中断时通过恢复记录和哈希补齐，恢复未完成前禁止扫描上传。首次无修改启动应产生零次工作流回传。
4. **启动服务**　hydrate 完成后启动同步守护，再启动 ComfyUI 和连接通道。只有匹配本次策略的同步服务已就绪，才允许开放画布。恢复失败、必要密钥缺失、错误配置或密文认证失败均不得静默改走明文。

### 5.3 扩展现有 SQLite 队列

扩展 [native_drive_sync.py](../../api/app/gpu/native_drive_sync.py) 中的 `sync-queue.db`，以 `file_baselines` 为唯一持久映射，不维护第二份 JSON 映射。保留本地 `relpath` 作为相对于工作区的规范路径，和 §3 的类别内路径显式转换。

| 表 | 新增或重定义的字段 | 不变量 |
| --- | --- | --- |
| `file_baselines` | `relpath, category, local_md5, local_size, local_mtime_ns` | 扫描、防抖和本地变更检测只比较明文属性。 |
| `file_baselines` | `drive_file_id, remote_relpath, remote_md5, remote_size, remote_version, remote_modified_time, encrypted, key_id` | 远端冲突检测使用云端版本和实际上传字节的摘要。 |
| `upload_jobs` | `scope, policy_version, encrypted, key_id, remote_relpath, staged_cipher_path, cipher_md5, cipher_size, plain_sha256` | 与已有本地快照、预分配 ID、会话 URI、确认偏移和预期远端版本共同持久化。偏移始终对应实际上传字节。 |
| 恢复与回填记录 | `drive_file_id, remote_version, remote_relpath, relpath, plain_size, key_id, state` | 按明文预算调度，记录待提交的本地恢复步骤，绝不存密钥。 |

- 对旧表做事务升级。已知明文基线将原 `md5/size` 同时初始化为本地和远端值。无法确认来源的旧任务暂停复核，禁止按新策略继续旧明文会话。
- 上传完成后在同一事务更新任务状态、基线和完成事件。用基线的本地值检测后续扫描，用远端值调用 [native_drive_client.py](../../api/app/gpu/native_drive_client.py) 的冲突检查与上传校验。根据完成事件的逻辑路径和实际文件 ID 在 VPS 绑定归因。
- 加密暂存文件位于扫描树外，目录 0700、文件 0600。在第一次网络写入前持久化目标路径、预分配 ID 和密文摘要。续传前复核暂存文件及会话状态。如果文件丢失，先按目标 ID 查证是否已完成，未完成则作废旧会话和偏移，重新封装后从 0 开始。禁止把新密文续接旧会话。

### 5.4 写入、冲突、删除和停机

- 输出始终新建，使用 §2.3 规定的属性。工作流、配置及可持久输入通过基线的文件 ID 更新。PATCH 前复核作用域、父目录及远端版本。版本改变则保留双方，生成受保护的冲突副本或转人工处理。改名和跨类别移动必须完整重新封装，不能只改头。
- 在线首次修改旧明文时，新建密文并校验，切换基线。将被替代的旧文件 ID 和版本作为 `supersedes` 写入加密元数据，后续编辑保留该记录。旧明文留待 §6 离线确认处理，设置页提示仍有明文副本。迁移时对已被替代的旧版单独列出，不得用旧内容覆盖新版本。
- 合并同路径明密文时，只有内容相同，或已核对作用域、路径、ID 与版本的替代关系仍成立，才自动选用密文。旧版在外部被修改、映射不明或出现多个候选时列为冲突。删除或改名之前先解决未处置的同路径旧版，防止下次恢复时重新出现。按 ID 独立保存的同名输出不参与此合并。
- 保留现有在线删除权限。当前 [native_routes.py](../../api/app/native_routes.py)、[native_models.py](../../api/app/gpu/native_models.py) 和同步服务仅允许在线显式删除 warmup。按逻辑路径查基线并复核远端 ID 后移入回收站，复核同路径旧版，防止下次恢复时重新出现。磁盘文件消失不触发云端删除。离线删除及归档经过工作区写锁。
- 所有上传入口共用策略，包括常规扫描、SQLite 快照、冲突副本、重试、显式 flush、后台回填及停机排空。先停止新写，再排空、确认云端校验和完成事件，最后清理密钥及会话资源。失败沿用现有隔离流程，禁止报告已安全保存。

## 6. 存量加密、换钥与解密回滚

### 6.1 预检与确认

沿用 [存储治理](./GOOGLE_DRIVE_STORAGE_GOVERNANCE.md) 的预览、确认、后台任务流程。三个方向分别为 `encrypt`、`rekey` 和 `decrypt`。预览和确认绑定 owner、Drive 账号、子目录、方向、策略版本、目标密钥指纹、源 ID 与版本清单以及过期时间。

- 枚举 §2 全部类别和非媒体附属文件，返回按类别统计的数量、明文字节、额外云端空间、冲突、缺钥、不可读文件及遗留目录。不能只用画廊缓存估算。分页不完整或作用域不明时禁止确认。
- 历史输入独立选择“保留”“加密迁移”或“移入回收站”。最后一项是独立的显式清理授权，不作为普通加密步骤。回滚前二次提示明文文件名、内容、提示词和预览将重新暴露给 Drive。
- Drive 回收站内的原文件仍占空间。用 [drive_usage.py](../../api/app/gpu/drive_usage.py) 检查配额，按每个文件的 `L` 或目标明文大小估算，未知头部按上限保守估算，不假设固定开销比例。VPS 与 Colab 分别检查明文快照、密文暂存、ZIP 和安全余量，逐文件复核。空间不足时暂停并允许分批，禁止自动清空回收站。
- 加密及换钥要求已确认备份的活动密钥，解密要求所有涉及的源版本可读。迁移与启动、切换配置、离线编辑和清理互斥。worker 持有并续租 [工作区写锁](../../api/app/gpu/native_workspace.py)，作品关联更新另取现有资产锁。暂停、重启或失锁后先重新取锁并验证版本，再继续。
- 加密迁移前先让新写入遵循加密策略。批量回滚期间冻结写入，最终关闭开关需用户显式确认。未完成的回滚保留双读和进度，不自动把剩余密文降为明文。

### 6.2 单文件状态与故障恢复

Drive 和本地数据库之间没有跨系统事务。每一步保存可复核的结果，按实际远端状态恢复。只在用户确认的范围内处理原件，永不永久删除。

```text
pending → id_allocated → staged → uploaded → verified
        → metadata_migrated → source_trashed → done
```

1. **预分配**　记录源文件 ID、[Drive `headRevisionId` / `version`](https://developers.google.com/workspace/drive/api/reference/rest/v3/files)、父目录、大小及校验值（优先以 `headRevisionId` + 校验和判定内容修订，避免 Drive 后台异步元数据计数自增误报漂移；缺失时平滑回退 `version`）。使用 [Drive 预生成 ID](https://developers.google.com/workspace/drive/api/guides/create-file)，在上传前持久化目标 ID 与路径。超时、重启或 409 时先按 ID 查询并核对目标，不另建重复对象。
2. **暂存**　下载稳定快照并核对源版本。按 §3 两遍处理，保存明文 SHA256、目标摘要及大小。对加密和换钥目标用目标密钥完整流式验解，比对源明文 SHA256。解密回滚先验证原密文的每个块和整体摘要，再准备明文目标。清理临时文件时保留续传所需的唯一副本。
3. **上传与校验**　上传新对象，记录会话和确认偏移。核对远端 ID、父目录、长度、可用的云端校验值及目标版本。优先比对 SHA256，只有 MD5 或缺少可信完整摘要时，回读目标并计算 SHA256。加密目标另从云端读头验解，确认指纹、类型和路径。禁止以仅能解开头部作为完整验收。
4. **切换关联**　再次核对源和目标。复用 [drive_outputs_governance.py](../../api/app/gpu/drive_outputs_governance.py) 中的事务逻辑，抽取不依赖图床卸载记录的公共部分。原子迁移收藏、归因、图床映射、工作流封面和旧 ID 重定向，压缩已有重定向链，更新工作流偏好及绑定。提交后刷新索引和缩略图。重复执行不得重复创建记录。
5. **原件入回收站**　在写锁有效时重新验证作用域、父目录、源与目标版本、校验值和授权，确认目标可用后才写 `trashed=true`。源已变化或目标异常时保留原件，标记冲突并复核关联。版本复核与 Drive 写入之间仍可能有外部修改，避免同时从其他客户端改动，操作后复核并对异常报警。超时后先查实际状态，404 不等于成功。
6. **结束**　确认目标和原件状态后清理暂存并标记完成。失败保留最后成功步骤、脱敏错误及重试条件。单文件失败不阻止无关文件继续。暂停、取消只停止后续工作，已提交项通过反向任务恢复。

换钥使用新主密钥和全新容器。解密回滚按 §2.1 恢复原目录，目标同名不同内容不覆盖。原明文目录可能透露用户信息，仅在单独预览确认、复核为空并属于当前作用域时移入回收站。完成页列出仍存在的明文与回收站风险。

## 7. VPS 读取与现有子系统

| 模块 | 实施要求 |
| --- | --- |
| [native_outputs.py](../../api/app/gpu/native_outputs.py) | 全量扫描、子树扫描及 Changes 增量在媒体 MIME 过滤前识别密文。按 §3.4 读头，按作用域、文件 ID 和版本缓存明文元数据及缩略图。无缩略图使用占位符，禁止直接请求密文的 Drive 缩略图。冷启动分批索引，默认并发 4。 |
| [native_outputs_routes.py](../../api/app/native_outputs_routes.py) | 统一可读流覆盖预览、下载、Range、PNG 提取、去元数据和图床上传。先复核文件归属与重定向，缓存按明文表示及版本区分。损坏或缺钥对象可见但不可读，禁止回退直通密文。 |
| [batch_zip.py](../../api/app/batch_zip.py) | 逐文件验解写入有磁盘预算的 ZIP spool。原有去元数据分支会整图缓冲，单独限制文件大小、并发和解码像素，超限明确失败，不能悄悄取消去元数据。 |
| [native_output_attribution.py](../../api/app/gpu/native_output_attribution.py) | 优先使用同步完成事件与文件 ID，必要时读取已认证的内嵌归因。加密对象不能依赖旧 Drive 属性补偿。 |
| [native_workspace.py](../../api/app/gpu/native_workspace.py) | 共用逻辑文件视图，覆盖列表、读取、编辑、导入、改名、归档、恢复、删除及 API 绑定。按 §5.4 保留保护状态和冲突记录。 |
| [drive_storage_governance.py](../../api/app/gpu/drive_storage_governance.py) | 覆盖画布、归档和 warmup 三类工作流。缺钥、未完成索引、损坏、冲突或解析错误均标记引用分析不完整，禁止据此自动清理模型。 |
| [drive_outputs_governance.py](../../api/app/gpu/drive_outputs_governance.py) | 加密作品禁止自动 offload，手动上传图床需单独确认明文外发。恢复到 Drive 时按当前策略写入。 |
| [native_drive_scope.py](../../api/app/gpu/native_drive_scope.py) | 在直接按 ID 读取、更新、冲突处理、清理和回滚前核实账号及父目录。Canary 使用独立 DATA_DIR、数据库、密钥环和缓存，不改生产子树。 |

## 8. 独立离线恢复工具

仓库提供单文件独立工具 [scripts/cgs_decrypt.py](../../scripts/cgs_decrypt.py)，仅依赖 Python 3.11+ 标准库和 `cryptography`，无需 Studio 服务、网络、数据库或 Drive 凭据。支持重复传入 `--key-file` 导入多个历史版本，不接受命令行明文密钥。完整使用步骤、输出格式、退出码与 VPS 灾难恢复手册见 [离线恢复工具使用指南](../DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md)。

```bash
python scripts/cgs_decrypt.py inspect --key-file current.key --input ./downloaded/
python scripts/cgs_decrypt.py verify --key-file current.key --key-file old.key --input ./downloaded/
python scripts/cgs_decrypt.py decrypt --key-file current.key --key-file old.key \
  --input ./downloaded/ --output ./restored/
```

- `inspect` 仅读取并认证头部，展示指纹、类别、路径、大小和缺钥信息，不宣称正文完整。
- `verify` 完整流式验解，不写出明文。`decrypt` 强制完整校验后发布文件。按类别恢复到对应根目录，不依赖 Drive 上的物理文件名。
- 禁止覆盖、路径逃逸及跟随符号链接。遇到同路径多份作品时保留每份数据，以确定性后缀区分并生成路径对照清单。损坏、缺钥和未处理冲突分别汇总并返回非零退出码。失败临时文件不得当作成功结果。
- 仓库随版本提供单文件脚本及独立指南（[DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md](../DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md)），用户可脱离项目目录与 `.key` 分开保存。

## 9. 数据库、API 与交互

### 9.1 持久化

通过 [db.py](../../api/app/db.py) 和 Alembic 新增表，复用现有清理任务的租约、重试和所有者检查。VPS 迁移表与 Colab 同步队列分离。

| 对象 | 关键字段与约束 |
| --- | --- |
| `settings` | 作用域、`enabled`、`input_sync_policy`、`policy_version`、密钥环引用和非秘密状态。备份确认按版本读取。 |
| `drive_encryption_jobs` | `id, owner_id, account_id, subdir, direction, preview_id, idempotency_key, policy_version, target_key_id, scope_json, state, progress_json, lease, created_at, updated_at`。作用域内幂等键唯一。支持 queued、running、paused、completed、partial、failed、cancelled。 |
| `drive_encryption_items` | `id, job_id, category, old_file_id, source_version, source_parent_id, source_digest, new_file_id, target_version, target_path, plain_size, plain_sha256, target_digest, target_size, staged_path, upload_session_ref, confirmed_offset, checkpoint, state, error_code, updated_at`。任务内源 ID 唯一，跨任务按作用域、源 ID、版本、方向及目标密钥复核已完成操作。 |
| 工作区映射 | 保存逻辑路径、权威文件 ID、被替代的旧版本及删除记录，按作用域隔离。数据库丢失时按 §5.4 重新检查冲突。 |

上传会话凭据按秘密保护，禁止通过任务 API 返回。禁止将主密钥写入数据库、预览记录、通用状态接口、诊断或日志。

### 9.2 控制面接口

以下是已实现的 `/api/drive/encryption` 相对路径（见 [drive_encryption_routes.py](../../api/app/drive_encryption_routes.py)）。服务端鉴权、核对作用域和授权，写操作沿用项目请求保护机制。密钥与回滚操作要求近期重新认证（`POST /api/auth/reauth`）。敏感响应使用 `Cache-Control: no-store`，禁止请求体采集和浏览器持久化。Colab 取钥不复用用户下载接口。

| 请求 | 行为 |
| --- | --- |
| `GET /status` | 返回开关、输入策略、指纹、各版本备份状态、缺钥及活动任务。 |
| `POST /keys/generate` | 创建待确认版本并一次性返回备份附件。 |
| `POST /keys/discard-pending` | 废弃尚未激活的 `pending` 待确认密钥版本以便重新生成。 |
| `POST /keys/import` | 校验并导入备份，不自动替换活动版本。 |
| `POST /keys/confirm-backup` | 完整回填验证，绑定当前作用域和具体版本。 |
| `PATCH /config` | 校验预期策略版本、备份、空闲状态和用户确认，切换模式、输入策略或活动版本。 |
| `POST /migrate/preview`、`POST /migrate/start` | 预览并确认加密、换钥或回滚。过期、源变化或范围扩大需重新预览。 |
| `GET /migrate/jobs`、`GET /migrate/jobs/{id}` | 列出当前作用域任务或返回单任务已完成、失败、跳过、冲突、字节进度和可恢复状态（严禁返回 `upload_session_ref` / `lease_token`）。 |
| `POST /migrate/jobs/{id}/{action}` | 支持 `pause`、`resume`、`retry-failed`、`cancel`，复核所有者和状态转换。 |

### 9.3 前端

设置页展示信任边界、备份向导、主开关、输入策略及活动版本。备份确认前禁用写入和迁移，后台仍强制校验。存量区显示预览、空间、冲突、回收站和进度，换钥与明文回滚放在高级操作。画廊和工作流按文件显示加密、缺钥或损坏状态。提供离线工具及多版本恢复说明。

## 10. 实施顺序与验收

| 阶段 | 交付与通过条件 |
| --- | --- |
| 0 · 格式与可行性 | 实现共享 `drive_crypto.py` 和独立离线脚本。复现 §3.5，覆盖 0、1、65,535、65,536、65,537 字节、多块与 100 MiB 文件、含图与无图、随机 Range、非法长度、未知版本、错钥、重排、截断、附加字节、路径逃逸及同名恢复。先用一次性测试值验证 §4.2 的真实 Colab 保密输入能力，确认无代码、日志和状态泄露。 |
| 1 · 密钥管理 | 密钥环、备份确认、导入、配置 API 与前端。验证跨作用域拒绝、轮换、丢失密钥、备份恢复、文件损坏和并发更新。功能开关保持默认关闭。 |
| 2 · VPS 读写 | 全量和增量索引、缩略图、206/416、PNG、ZIP、收藏、离线工作区、模型治理及图床确认。验证删除数据库缓存后可重建、缺钥不误删、旧明文部署无回归。 |
| 3 · Colab 直连同步 | 验证 Native SSH 与 Cloudflare 两种连接、首次恢复零重复上传、加密输入回填和临时输入零上传、各类别原地更新与冲突、密文续传、watchdog 重启、失钥阻断、排空及 VM 复用清理。确认受保护文件无明文路径或业务属性上云。 |
| 4 · 迁移与回滚 | 在每个检查点前后注入崩溃、网络中断、配额不足、锁丢失、外部改动和上传响应丢失。检查重复执行、错误源保护、旧链接、封面、收藏和归因。加密、换钥、回滚及独立恢复后逐文件比对 SHA256。 |
| 5 · Canary 与灰度 | 独立 `NATIVE_DRIVE_SUBDIR=native-comfy-canary` 完成明文生成、预览、迁移、新会话编辑与创作、关机重启、跨版本恢复和回滚。检查生产目录未变。记录首次和缓存命中时的画廊延迟、拖拽延迟、VPS 峰值 RSS、临时磁盘、启动耗时与流量。 |

初始资源预算为读头并发 4、大文件迁移并发 1、VPS 缩略图解码并发 1。以上 6 个阶段已于 2026-12-19 全部完成实施并通过 1 GiB 硬上限压测（三容器合计峰值 `383.41 MiB`、零 OOM、临时盘归零）、真实 Canary 9 步演练（生产目录 `0` 变化）与全仓自动化回归；详见 [实施与验收记录 §5–§6](./DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md#5-性能与资源预算实测记录表phase-5-回填)。
