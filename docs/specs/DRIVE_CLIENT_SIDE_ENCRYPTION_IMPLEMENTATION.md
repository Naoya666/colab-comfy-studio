# Google Drive 客户端加密模式 — 实施步骤与执行记录

> **对应设计规范**：[DRIVE_CLIENT_SIDE_ENCRYPTION.md](./DRIVE_CLIENT_SIDE_ENCRYPTION.md)（`.cgsenc` v1 统一对称加密规范）
>
> **关联基础规范**：[Drive API 同步](./NATIVE_COMFYUI_DRIVE_API_SYNC.md) · [存储治理](./GOOGLE_DRIVE_STORAGE_GOVERNANCE.md) · [工作区管理](./NATIVE_COMFYUI_WORKSPACE_MANAGER.md) · [外部运行时接管](./NATIVE_COMFYUI_EXTERNAL_RUNTIME_ADOPTION.md)
>
> **起始代码基线**：`main @ 14f6e26`（Alembic 基线 `0019_native_external_adoption`）
>
> **数据库迁移**：`0020_drive_client_encryption`（28 字符，适配 PostgreSQL `alembic_version.version_num VARCHAR(32)` 上限；如后续分阶段拆表则按序递增并在此回填）
>
> **当前状态**：`全部 Phase 0–5 已完成并验收通过（Commit 0a ~ 5b 全绿，Canary 9 步演练 + 1 GiB 压测 + 全仓回归全部通过；生产功能开关保持默认关闭，用户完成密钥备份确认后可按需开启）`
>
> **最后更新**：2026-12-19

---

## 1. 总体实施路线与进度总览

本特性横跨加密容器与离线工具、VPS 密钥环与重认证、画廊/Range/ZIP/离线工作区/存储治理、Colab 保密取钥与同步守护进程、跨系统存量迁移状态机及 Canary 验收。为控制风险、确保每阶段可独立验证与回滚，按规范 §10 拆分为 **Phase 0 ~ Phase 5** 共 6 个阶段推进：

```mermaid
flowchart LR
    P0["Phase 0\n容器格式 / 离线工具\n+ Colab 取钥 PoC"]
    P1["Phase 1\n密钥环 / 迁移表\n配置 API 与设置页"]
    P2["Phase 2\nVPS 读写 / Range / ZIP\n离线工作区与治理联动"]
    P3["Phase 3\nColab 保密取钥\n与直连加密同步"]
    P4["Phase 4\n存量加密 / 换钥\n解密回滚与故障注入"]
    P5["Phase 5\nCanary 全流程验收\n1 GiB 压测与灰度"]

    P0 --> P1
    P1 --> P2
    P0 -. "PoC 门禁" .-> P3
    P1 --> P3
    P2 --> P4
    P3 --> P4
    P4 --> P5
```

> **依赖说明**：
> - **Phase 0c（真实 Colab 保密取钥 PoC）** 是 **Phase 3** 的硬前置门禁。必须先在真实 Colab 环境中验证 Jupyter WSS `stdin` 通道可行且无泄露，再展开 Colab 侧同步改造。
> - **Phase 2（VPS 读写）** 与 **Phase 3（Colab 直连同步）** 在 Phase 1 完成后逻辑上可并行推进，但推荐先落地 Phase 2，以便 Phase 3 联调时可直接通过 VPS 画廊与离线工作区验收 Colab 上传的密文。

### 1.1 阶段总览追踪表

| 阶段 | 对应设计章节 | 迁移版本 | 核心交付摘要 | 实施状态 | 离线自动化验收 | 真机 / Canary 验收 | Commit / 更新日期 |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **Phase 0** | §2.1 / §2.3 / §3 / §4.2 / §8 | — | `drive_crypto.py` 容器实现（复现 §3.5 向量）、`scripts/cgs_decrypt.py` 离线恢复工具、真实 Colab Jupyter `stdin` 保密输入 PoC | 已完成 | 已通过（60 passed） | 已通过（0c T4 真机） | `ab6e347` / `7ae2784` / 0c（2026-12-18） |
| **Phase 1** | §4.1 / §4.3 / §9 | `0020` | Alembic `0020` 表结构、`drive_vault.py` 密钥环与 `.key` 备份确认、重认证与 `/api/drive/encryption/*` 配置 API、设置页骨架（默认关闭） | 已完成 | 已通过（后端 34 passed + Web 311 passed + build） | 不适用 | `a65ab6e` / `58a1e91` / `d38573a` / `497a9df`（2026-12-18） |
| **Phase 2** | §2 / §3.4 / §7 | `0020` | VPS 密文读头/元数据与缩略图缓存、206/416 Range、PNG/ZIP/归因/图床外发确认、离线工作区共存合并、存储治理与模型引用保护 | 已完成 | 已通过（后端 335 passed + Web 314 passed + build） | 已通过（随 Phase 5 Canary + 1 GiB 压测验证） | `5acaa7e` / `0e5ffdf` / `ede402c` / `b7173d7`（2026-12-19） |
| **Phase 3** | §2.2 / §4.2 / §5 | `0020` | Colab 保密下发密钥、匿名管道 FD 隔离、watchdog 保活与失钥阻断、`sync-queue.db` 升级、加密/临时输入策略、密文续传与排空 | 已完成 | 已通过（新增 31 项 / 415 passed） | 已通过（Phase 5 真实 T4 Native SSH + CF 双通道） | `d7bf067` / `2d05e38` / `0d049ad`（2026-12-19） |
| **Phase 4** | §6 / §9 | `0020` | 抽取原子元数据迁移公共事务、`encrypt`/`rekey`/`decrypt` 预检与 8 态迁移引擎、工作区锁续租、迁移 API/worker/watchdog/暂存保护、前端迁移面板与全检查点故障注入 | 已完成 | 已通过（后端 130 passed + Web 317 passed + build） | 已通过（全 8 检查点 19 项故障注入 + Phase 5 真机 Drive 迁移/回滚） | `e08dbd7` / `ed33afd` / `5004ff7` / `436bd8a`（2026-12-19） |
| **Phase 5** | §7 / §10 | `0020` | `NATIVE_DRIVE_SUBDIR=native-comfy-canary` 9 步全链路真机演练、Drive v3 `headRevisionId` 兼容修复、1 GiB VPS 硬上限并发压测与指标归档、文档与离线恢复指南收尾 | 已完成 | 已通过（全仓 `pytest` 1,885 passed + `ruff` + Web 317 passed + build） | 已通过（真机 Canary 9 步 0 生产差异 + 1 GiB 压测 0 OOM） | `7c9ed1f` / 本提交（2026-12-19） |

### 1.2 初始资源与并发预算（固定门禁）

| 维度 | 初始预算 | 适用位置 |
| :--- | :--- | :--- |
| VPS 冷启动读头并发 | `4` | `api/app/gpu/native_outputs.py` / 密文索引器 |
| VPS 缩略图解码并发 | `1`（最大边 480 px、WebP 目标质量 80、明文 ≤ 128 KiB） | `drive_crypto.py` / `drive_encrypted_reader.py` |
| 大文件存量迁移并发 | `1`（逐文件流式处理，按文件复核云端配额与本地临时盘） | `api/app/gpu/drive_encryption_migration.py` |
| 1 GiB VPS 混合压测红线 | 并发下载 + ZIP 去元数据 + 迁移同跑不触发 OOM，超限先限流或暂停 | Phase 5 实测验收 |

---

## 2. 全局安全与工程红线（所有阶段必须遵守）

1. **默认关闭、零明文回归**：加密功能默认关闭；未启用用户沿用原有明文同步和预算，不要求密钥或配置。任意阶段的自动化回归必须保证现有明文测试全绿。
2. **主密钥零泄露边界**：
   - 主密钥 `MK` 仅持久化在 `${DATA_DIR}/vault/<scope_digest>/drive-vault.json`（目录 `0700`、文件 `0600`、拒符号链接），独立于凭据用的 `ENCRYPTION_KEY`。
   - **严禁**将 `MK` 写入数据库、预览记录、`native_secrets`、任何启动代码字符串、URL、命令行、环境变量、`drive-auth.json`、`sync-queue.db`、日志、诊断包、通用状态接口或浏览器持久化存储。
   - **严禁**让 ComfyUI、插件安装器或其他非同步子进程继承持钥管道 FD。
   - 敏感 API 响应必须携带 `Cache-Control: no-store`，禁止记录请求体或异常局部变量中的密钥内容。
3. **Fail-Closed 与隔离原则**：
   - 缺钥、密钥环损坏、配置丢失、未知模式、未知容器版本、头/块认证失败、旧 worker 不理解加密策略，**一律阻断或隔离**，绝不静默回退为明文读写，也绝不自动重建覆盖损坏的密钥环。
   - 已有 `runtime_worker.py` 中的 `_MCPManifestStore`（`x25519-aes256gcm-v1`）属于历史批量输出产物封装，**不是**本规范的 Drive `.cgsenc` v1 格式；若在 Drive 中遇到旧 X25519 实验文件，必须识别并隔离展示，禁止按本格式覆盖或当作明文处理。
   - 仅支持 `execute_code` 而无等效保密输入通道的后端（包括不具备该通道的外部接管运行时 `native_external_adoption.py`），在加密会话启用前必须明确报错阻断。
4. **作用域与归属硬边界**：
   - 密钥环、配置、缓存、迁移任务与工作区映射全部按 `(owner_id, drive_account_id, native_drive_subdir)` 严格隔离，严禁跨用户、跨账号或跨 Canary 边界查找备用密钥。
   - 所有按 `file_id` 直接读取、更新、冲突处理、清理和回滚前必须经 [native_drive_scope.py](../../api/app/gpu/native_drive_scope.py) 复核账号与父目录边界。
5. **跨系统写操作与数据安全**：
   - 存量迁移与回滚仅在用户确认范围内将原件移入回收站（`trashed=true`），**永不永久删除**，也绝不自动清空回收站。
   - 任何写入和迁移动作须先校验完整 SHA256 与远端版本；Drive 返回 `404` 不等于删除成功；网络超时标记待对账并核查远端真实状态。
   - 缺钥、损坏、冲突或未完成索引时，工作流引用分析必须标记为不完整，禁止模型存储治理据此自动清理模型。
6. **紧急熔断与回滚纪律**：任一阶段联调或 Canary 中若出现密钥泄露、明文静默回退、跨作用域读取、错误删除原件或生产目录被改动，**立即中止当前阶段、冻结开关并执行该阶段回滚方案**。

---

## 3. 分阶段详细实施清单

---

### Phase 0：容器格式、离线恢复工具与真实 Colab 保密取钥 PoC（§2.1 / §2.3 / §3 / §4.2 / §8）

#### 目标与建议提交粒度
- **目标**：先冻结二进制容器规范、独立离线恢复能力与真实 Colab 保密交付通道可行性，把最高技术风险前置到编码最早期解决。
- **建议拆分提交（3 个 commit）**：
  - **Commit 0a**：共享核心 `api/app/gpu/drive_crypto.py` + 单元测试 `tests/gpu/test_drive_crypto.py`（复现 §3.5 向量及全边界测试）；
  - **Commit 0b**：独立离线恢复脚本 `scripts/cgs_decrypt.py`（+ 可选 `ccs vault decrypt` 薄封装）+ 单元测试 `tests/test_cgs_decrypt_cli.py`；
  - **Commit 0c**：真实 Colab Jupyter WSS `stdin` 保密输入 PoC 探测脚本/最小通道验证 + 回填本文档 §4「PoC 冻结结论表」。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `api/app/gpu/drive_crypto.py`（新增） | • 保持零 FastAPI/SQLAlchemy 依赖，仅依赖 Python 标准库与 `cryptography`（`pyproject.toml` 已包含 `cryptography>=50,<52`），缩略图生成按需延迟导入 `PIL`；<br>• 实现 §3.1 密钥派生：`key_id = SHA256(b"CGSENC/v1/key-id" \|\| MK)[:16]`、`salt`/`wrap_nonce`/`FK` 生成、完整 Extract+Expand 的 HKDF-SHA256（`wrap`/`meta`/`thumb`/`chunk` 四类 info）；<br>• 实现 §3.2 64 字节大端固定头 `>6sHHI16s12s12sIIH` 编解码、严格约束校验（magic=`CGSENC`、version=1、flags 仅 bit0 允许、chunk_size=65536、`enc_meta_len` ∈ [17, 65552]、`enc_thumb_len` 与 flags 一致且 ∈ [17, 131088]、reserved=0）；<br>• 实现 §3.2 流式分块加解密（含 0 字节单尾块 16B tag、每块认证后才释放明文）、两遍本地封装与不可回退流临时快照封装（源变更检测、禁止回填加密头）；<br>• 实现 §3.3 严格 UTF-8 JSON 元数据编解码（拒 BOM、重复键、NaN/Infinity）、规范相对 POSIX 路径校验（拒绝对路径、盘符、反斜杠、空段、`.`/`..`、控制字符、类别越界、大小写与 Unicode 规范化碰撞）、缩略图生成（480 px、WebP q=80、像素/内存上限、≤128 KiB 降质或省略）；<br>• 实现 §3.4 偏移公式（`D`/`L`/`i0`/`i1`/`cipher_start`/`cipher_end`）、Range 规范化（含开放尾端/后缀区间/416/多区间降级 200）与逐块认证裁切；<br>• 提供候选密文识别与异常/旧 X25519 实验文件隔离判定（魔数/版本/属性冲突检测）。 |
| `scripts/cgs_decrypt.py`（新增） | • 单文件自包含工具（仅依赖标准库 + `cryptography`，可直接内联或同步复用 `drive_crypto.py` 纯算法核心），提供 `inspect` / `verify` / `decrypt` 子命令；<br>• 支持重复 `--key-file` 加载多版本 `CGS-VAULT-KEY-1` 密钥文件，**禁止**命令行参数传入明文密钥；<br>• `inspect` 仅认证头部输出指纹/类别/路径/大小/缺钥，不宣称正文完整；`verify` 全量流式验解不落盘；`decrypt` 完整校验（全 tag + 总长 `L` + `plain_sha256`）后临时文件原子发布到 §2.1 对应类别根目录；<br>• 防覆盖、防路径逃逸、拒跟随符号链接；同路径多份作品以确定性后缀保留并写出路径对照清单；损坏/缺钥/冲突分别汇总并返回非零退出码。 |
| `packages/studio-client/src/colab_studio_client/cli.py`（可选） | • 评估为 `ccs vault decrypt`（及 `inspect`/`verify`）提供薄封装，复用离线逻辑且不依赖控制面网络。 |
| `api/app/gpu/colab.py`（PoC 评估与预研） | • 审查当前 `_execute_kernel` / Jupyter WSS `/api/kernels/{kernel_id}/channels`（当前固定 `allow_stdin: False`），验证 `allow_stdin=true` + `getpass` / `input_request(password=True)` + `input_reply` 协议在真实 Colab 运行时中的表现；<br>• 验证控制面对 `kernel_id`、`lease_id`、`exec_id`、`parent_header.msg_id` 与一次性随机挑战的校验流程，以及超时、错配、重放拒绝。 |
| `tests/gpu/test_drive_crypto.py`、`tests/test_cgs_decrypt_cli.py`（新增） | • 精确复现 §3.5 空文件测试向量（`key_id=2c72481f53d63ca878a8a8d0eba7916c`、`file_length=353`、`SHA256=7c813f9466bf1cac1e89c5b2c1dbff57427c69ddd02962f3a00c2209ce81862e`）；<br>• 覆盖边界大小：`0 / 1 / 65,535 / 65,536 / 65,537` 字节、多块与 `100 MiB` 流式加解密（断言内存有界）；<br>• 含图/无图、缩略图超限降质与省略、随机 Range/后缀 Range/416、非法长度、未知版本、flags/reserved 非零、错钥、块重排、截断、尾随字节、源中途修改、JSON 重复键/NaN、路径逃逸、符号链接、大小写/NFC-NFD 碰撞、同名作品冲突清单与非零退出码。 |

#### 自动化验证命令
```bash
uv run ruff check api scripts tests
uv run pytest -q tests/gpu/test_drive_crypto.py tests/test_cgs_decrypt_cli.py
```

#### 退出门禁（Phase 0 Exit Criteria）
- [x] §3.5 空文件测试向量逐字节精确匹配（`key_id`、`file_length=353`、`SHA256` 完全一致）；
- [x] `0 / 1 / 65,535 / 65,536 / 65,537` 字节与 `100 MiB` 流式测试、全异常/篡改/路径逃逸/同名恢复测试全绿；
- [x] `scripts/cgs_decrypt.py` 在脱离 `api/` 目录的独立环境下仅凭标准库 + `cryptography` 运行 `inspect` / `verify` / `decrypt` 全通；
- [x] **真机 PoC 门禁通过**：使用一次性测试值在真实 Colab 上完成 Jupyter WSS `stdin`（`password=True`）交付测试，确认：① 内核执行历史、Colab 输出、控制面日志、本地状态文件及异常堆栈均无测试值残留；② 错配/重放/超时正确拒绝；③ PoC 结论与外部接管兼容性回填至本文档 §4。

#### 回滚方案
- Phase 0 仅为独立模块、离线脚本与 PoC 探测，未接入任何线上运行路径，可直接回退 commit，零业务影响。

---

### Phase 1：密钥生命周期管理、数据库迁移、配置 API 与前端设置页（§4.1 / §4.3 / §9）

#### 目标与建议提交粒度
- **目标**：建立按 `(owner_id, drive_account_id, native_drive_subdir)` 严格隔离的密钥环、备份确认闭环、持久化表结构和控制面配置/设置页，全程保持默认关闭。
- **建议拆分提交（4 个 commit）**：
  - **Commit 1a**：Alembic `0020_drive_client_encryption.py` + `api/app/db.py` 模型 + 升级/回滚与双库方言测试；
  - **Commit 1b**：`api/app/gpu/drive_vault.py` 密钥环存储与锁/原子落盘/备份导入导出 + 并发与损坏测试；
  - **Commit 1c**：重认证检查 + `api/app/drive_encryption_routes.py`（`/api/drive/encryption/*`）+ `api/app/main.py` 注册 + API 安全/权限测试；
  - **Commit 1d**：前端 `drive-encryption-api.ts`、`DriveEncryptionSettings.tsx`、`SettingsPage.tsx` 集成 + Web 契约/单测与构建验收。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `migrations/versions/0020_drive_client_encryption.py`（新增）、`api/app/db.py` | • 新增表 `drive_encryption_jobs`（含 `id, owner_id, account_id, subdir, direction, preview_id, idempotency_key, policy_version, target_key_id, scope_json, state, progress_json, lease_token, lease_until, version, created_at, updated_at`，作用域内 `idempotency_key` 唯一约束）；<br>• 新增表 `drive_encryption_items`（含 `id, job_id, category, old_file_id, source_version, source_parent_id, source_digest, new_file_id, target_version, target_path, plain_size, plain_sha256, target_digest, target_size, staged_path, upload_session_ref, confirmed_offset, checkpoint, state, error_code, meta_json, created_at, updated_at`，任务内 `old_file_id` 唯一约束，且 `upload_session_ref` 使用 `encrypt_secret` 加密落库）；<br>• 新增表 `drive_workspace_entries`（按作用域保存逻辑路径、权威文件 ID、加密标记、密钥指纹、`supersedes` 旧版本及删除/冲突记录）；<br>• `settings` 沿用现有键值存储，保存作用域级非秘密配置（`enabled`、`input_sync_policy`、`policy_version`、密钥环引用与非秘密状态）；<br>• 同时兼容 SQLite 与 PostgreSQL（含 `--sql` 离线模式与 `VARCHAR(32)` 版本号约束），提供完整 `upgrade()` / `downgrade()`。 |
| `api/app/gpu/drive_vault.py`（新增）、`api/app/config.py` | • 计算作用域摘要 `scope_digest = SHA256(compact_utf8_json([owner_id, drive_account_id, native_drive_subdir]))`；<br>• 管理 `${DATA_DIR}/vault/<scope_digest>/drive-vault.json`：目录 `0700`、文件 `0600`、拒绝父路径及目标符号链接、跨进程文件锁（复用 `api/app/filelocks.py`）、同目录临时文件写入 → `fsync` → `os.replace` → 目录 `fsync`；<br>• 密钥版本状态机：`pending`（刚生成未确认）→ `active`（仅一个活动版本）→ `decrypt_only`（轮换后历史版本）；允许废弃未激活的 `pending` 版本重新生成；缺失或 JSON/结构损坏时直接抛明确错误，**禁止自动重建覆盖**；<br>• 导出/导入独立 `.key`（`{"format": "CGS-VAULT-KEY-1", "key_id": "...", "key": "<unpadded base64url 32B>"}`）：严格解码长度校验、重算 `key_id` 核对、指纹同密钥异直接拒绝；导入不自动替换活动版本；<br>• 每版本独立记录 `backup_confirmed_at`，确认备份时要求提交完整备份文件内容并核对完整密钥与指纹，不得继承旧版本确认状态。 |
| `api/app/studio_sessions.py` / `api/app/api_access.py` | • 为高敏感操作（密钥生成、导入、备份确认、切换加密/回滚确认）提供「本人近期重新认证」校验（例如校验会话近期认证时间戳或密码/OIDC 重认证窗口），并在 API 层统一强制执行。 |
| `api/app/drive_encryption_routes.py`（新增）、`api/app/main.py` | • 注册 `/api/drive/encryption` 路由（Phase 1 先交付配置与密钥管理端点，迁移端点在 Phase 4 补齐）：<br>  - `GET /api/drive/encryption/status`（返回开关、输入策略、`policy_version`、活动与历史指纹、各版本备份确认状态、缺钥列表及活动任务摘要）；<br>  - `POST /api/drive/encryption/keys/generate`（近期重认证，生成 `pending` 版本并一次性返回 `.key` 备份附件，`Cache-Control: no-store`）；<br>  - `POST /api/drive/encryption/keys/import`（近期重认证，严格校验并导入历史/恢复密钥）；<br>  - `POST /api/drive/encryption/keys/confirm-backup`（近期重认证，绑定当前作用域与指定 `key_id` 完整回填校验）；<br>  - `PATCH /api/drive/encryption/config`（校验 `expected_policy_version`、目标活动版本已完成备份确认、无活跃会话/迁移/待续传任务、用户显式确认，原子更新 `enabled` / `input_sync_policy` / `active_key_id` 并递增 `policy_version`）；<br>• 所有写接口沿用项目 CSRF/请求保护，所有敏感响应加 `Cache-Control: no-store`，确保请求日志和审计不记录请求体。 |
| `web/src/lib/drive-encryption-api.ts`（新增）、`web/src/components/DriveEncryptionSettings.tsx`（新增）、`web/src/pages/SettingsPage.tsx` | • 在「设置 → 存储与维护 → Google Drive」下（或独立子面板）增加客户端加密设置区：<br>  - 明确展示信任边界文案（“Google Drive 客户端加密，VPS 和运行中的可信 Colab 可解密”）；<br>  - 密钥生成 → 一次性下载 `.key` → 重新上传校验的备份确认向导（备份确认前禁用启用开关与迁移按钮）；<br>  - 主开关（默认关闭）、输入策略选择（`encrypted` 默认 / `ephemeral` 仅本次会话）、历史版本与导入恢复入口、离线恢复工具说明；<br>  - 严禁把明文密钥存入 `localStorage` / `sessionStorage` / URL。 |
| `tests/gpu/test_drive_encryption_schema.py`、`tests/gpu/test_drive_vault.py`、`tests/test_drive_encryption_api.py`、`tests/test_migrate_v2_db.py`、`web/tests/` | • 测试跨作用域拒绝、符号链接拒绝、文件权限 `0700`/`0600`、并发锁更新、损坏密钥环拒重建、指纹冲突拒绝、未确认备份拒绝激活、配置切换遇活跃会话/过期 `policy_version` 返回 409、重认证拦截、`Cache-Control: no-store`、Alembic `0019 → 0020 → 0019` 升降级与双库方言。 |

#### 自动化验证命令
```bash
uv run ruff check api tests
uv run pytest -q tests/gpu/test_drive_encryption_schema.py tests/gpu/test_drive_vault.py tests/test_drive_encryption_api.py tests/test_migrate_v2_db.py tests/gpu/test_repository_schema.py
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

#### 退出门禁（Phase 1 Exit Criteria）
- [x] Alembic `0020` 在 SQLite 与 PostgreSQL 升级、回滚及幂等检查通过；
- [x] 密钥环跨作用域完全隔离，损坏或缺失不自动重建，权限严格为 `0700`/`0600`；
- [x] 未完成完整备份回填确认的密钥无法被激活，无法开启加密；
- [x] 存在活跃会话或进行中迁移时，`PATCH /config` 切换开关/输入策略/轮换均返回 409 拦截；
- [x] 设置页构建与单测通过，功能开关默认关闭，不影响未启用用户任何操作。

#### 回滚方案
- 关闭/移除 `/api/drive/encryption` 路由与前端入口，执行 `alembic downgrade 0019_native_external_adoption`（如无正式启用数据）；`${DATA_DIR}/vault/` 仅包含用户本地密钥文件，不触碰现有业务数据。

---

### Phase 2：VPS 端全链路读写、Range、ZIP、离线工作区与治理联动（§2 / §3.4 / §7）

#### 目标与建议提交粒度
- **目标**：让 VPS 控制面完整具备“明密文双读 + 离线受保护写”能力，同时确保删除本地数据库与缓存后仍能从 Drive 完整重建逻辑视图，且旧明文部署零回归。
- **建议拆分提交（4 个 commit）**：
  - **Commit 2a**：`api/app/gpu/drive_encrypted_reader.py`（密文头拉取、按版本缓存明文元数据/缩略图、流式解密与 206/416 HTTP Range）；
  - **Commit 2b**：`native_outputs.py`、`native_outputs_routes.py`、`native_output_attribution.py`、`batch_zip.py`（画廊索引、流式预览/下载/Range/PNG/去元数据/ZIP 预算与归因）；
  - **Commit 2c**：`native_workspace.py`、`native_models.py`（画布/归档/warmup 逻辑视图、明密文共存合并、保护态编辑/改名/归档/删除与 `supersedes`）；
  - **Commit 2d**：`drive_storage_governance.py`、`drive_outputs_governance.py`、`drive_usage.py`、`native_drive_scope.py`、`account_lifecycle.py` + 前端画廊/工作流状态徽标（加密、缺钥、损坏）。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `api/app/gpu/drive_encrypted_reader.py`（新增） | • 统一封装 VPS 对 Drive `.cgsenc` 对象的只读访问：<br>  - 初始请求 `Range: bytes=0-65535`，校验 64B 固定头与上限，按需精确补读至 `D-1`，认证 `W`/`M`/`T` 并核验总长 `L` 与 `appProperties` 一致性；<br>  - 按 `(scope_digest, file_id, remote_version)` 缓存已认证明文元数据与 WebP 缩略图（控制缓存体积与文件权限），无缩略图返回占位符，**禁止**请求密文的 Drive 原生缩略图；<br>  - 实现严格绑定远端版本（`version`/`md5Checksum`）的流式解密与单区间 HTTP Range（206/416），核对上游状态/区间/长度，拒绝意外 200 全量或短读，绝不透传密文长度或密文 ETag；<br>  - 冷启动并发读头默认限流 `4`，缩略图解码并发限流 `1`。 |
| `api/app/gpu/native_outputs.py`、`api/app/native_outputs_routes.py`、`api/app/gpu/native_output_attribution.py` | • 全量扫描、子树扫描与 Changes 增量扫描在媒体 MIME 过滤前识别受管目录/属性/`.cgsenc` 候选，交由 `drive_encrypted_reader` 解头建索引；损坏/缺钥/冲突/旧实验对象记录明确状态并可见但不可读，绝不回退直通密文；<br>• 统一可读流覆盖预览、下载、Range、PNG 元数据提取、去元数据与图床上传；先按 `native_drive_scope` 复核账号/父目录与 `resolve_output_redirect`，仅允许白名单 MIME 内联预览并校验实际类型，下载文件名按响应头转义；<br>• 缓存键区分明文表示（原图/去元数据/缩略图）及远端版本；<br>• `native_output_attribution.py` 优先采用同步完成事件 + `file_id`，必要时读取已认证的内嵌 `attribution`，加密对象不依赖旧 `st_*` Drive 属性补偿。 |
| `api/app/batch_zip.py` | • 逐文件流式验解写入受磁盘预算约束的 ZIP spool；<br>• 去元数据分支单独施加单文件体积、并发数（默认 1）与解码像素硬限制，超限明确失败并提示，**禁止静默跳过或取消去元数据**；断连 `on_close` 立即释放临时文件与槽位。 |
| `api/app/gpu/native_workspace.py`、`api/app/gpu/native_models.py` | • 构建画布（`workflow`）、归档（`archived`）与 API/绑定（`warmup`）三类工作流的统一逻辑文件视图，覆盖列表、读取、编辑、导入、改名、归档、恢复、删除及 API 绑定；<br>• 遵循 §2.2/§5.4：启用加密时新写入加密；关闭后仍有密文时，对已有密文编辑/改名/归档保持加密，每次操作重新生成 `FK`/`salt`/`wrap_nonce` 完整重封装；<br>• 同路径明密文合并规则：仅在内容一致或已核对作用域/路径/ID/版本的 `supersedes` 仍成立时选用密文，外部改动或映射不明则标冲突；删除/改名前先校验同路径旧版；<br>• 保留目录重名冲突单列报告，拒绝用户路径占用受管命名空间。 |
| `api/app/gpu/drive_storage_governance.py`、`api/app/gpu/drive_outputs_governance.py`、`api/app/gpu/drive_usage.py`、`api/app/gpu/account_lifecycle.py` | • `drive_storage_governance.py`：工作流引用反查覆盖画布、归档和 `warmup` 三类密文与明文；只要任一工作流出现缺钥、未完成索引、损坏、冲突或解析错误，必须标记 `reference_analysis_incomplete=true`，**阻断**基于“未引用”的模型自动清理；<br>• `drive_outputs_governance.py`：加密作品禁止自动 offload 到外部图床；手动上传外部图床必须要求独立明文外发二次确认；从图床恢复回 Drive 时遵循当前作用域加密策略（开启则以活动密钥封装写回）；<br>• `drive_usage.py`：正确将 `_enc` / `_enc_workflows` 受管目录归类到对应业务桶，不误算入 `studio_other`；<br>• `account_lifecycle.py`：存在活动加密配置或迁移任务时保护对应 Drive 账号不被静默归档或切换。 |
| `web/src/components/NativeGalleryPanel.tsx`、`web/src/pages/NativeWorkflowManagerPage.tsx`、`web/src/components/DriveStorageGovernance.tsx` | • 画廊与工作流列表按文件展示加密、缺钥（附 `key_id` 指纹）、损坏或冲突角标；<br>• 手动图床外发加密作品时弹出明文外发确认提示；引用分析不完整时在模型治理界面明示原因并禁用按“未引用”批量清理。 |
| `tests/gpu/test_drive_encrypted_vps.py`、`tests/test_native_outputs.py`、`tests/test_drive_storage_governance.py` | • 覆盖冷启动索引、删除本地 DB/缩略图缓存后重建、206/416/版本切换拦截、ZIP 验解与去元数据超限失败、PNG 提取、收藏与归因、离线工作区全操作与冲突合并、缺钥阻断模型清理、加密作品禁自动 offload、旧明文零回归。 |

#### 自动化验证命令
```bash
uv run ruff check api tests
uv run pytest -q tests/gpu/test_drive_encrypted_vps.py tests/test_native_outputs.py tests/test_drive_storage_governance.py tests/test_native_comfy.py
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

#### 退出门禁（Phase 2 Exit Criteria）
- [x] 全量/增量索引可正确识别并缓存加密作品，删除本地数据库和缩略图缓存后能从 Drive 完整重建逻辑视图；
- [x] 视频 HTTP Range（206/416）、PNG 元数据提取、去元数据下载与批量 ZIP 验解在加密与明文混排下全通，绝不透传密文或密文 ETag；
- [x] 缺钥/损坏/冲突对象可见但不可读，且严格阻断模型治理自动清理；
- [x] 加密作品自动 offload 被拒绝，手动上传图床强制明文外发二次确认，恢复到 Drive 按当前加密策略落盘；
- [x] 离线工作区编辑、改名、归档、恢复、删除均维护 `supersedes` 与保护态不降级；
- [x] 未启用加密的历史明文回归全绿。

#### 回滚方案
- 保持默认开关关闭，新读路径仅对受管密文生效；如出现明文扫描回归，可按子 commit 独立回退对应模块改动。

---

### Phase 3：Colab 运行时保密取钥与直连加密同步（§2.2 / §4.2 / §5）

#### 目标与建议提交粒度
- **目标**：在不经 VPS 中转工作流/参考图、不依赖 ComfyUI 隧道的前提下，让可信 Colab 会话通过 Phase 0c 验证过的保密通道获取本次最小密钥集合，并完成加密 hydrate、增量同步、断点续传、排空与退租清理。
- **建议拆分提交（3 个 commit）**：
  - **Commit 3a**：控制面密钥筛选 + `colab.py` Jupyter `stdin` 保密交付通道 + `mcp.py` 模块打包（`drive_crypto.py`）与不兼容后端/外部接管阻断；
  - **Commit 3b**：`runtime_worker.py` 匿名管道 FD 传递、进程隔离（禁用内存转储、禁子进程继承）、watchdog 租约内重启保活、失钥阻断与退租/VM 复用清理验证；
  - **Commit 3c**：`native_drive_sync.py` & `native_drive_client.py` 扩展（`sync-queue.db` 事务升级、hydrate 加密恢复、加密/临时输入策略、密文暂存续传、原地修改 `supersedes`、冲突副本与停机排空）。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `api/app/gpu/colab.py`、`api/app/gpu/mcp.py`、`api/app/gpu/native.py`、`api/app/gpu/native_external_adoption.py` | • 启动前由 VPS 解析实际 `owner_id`、主 Drive 账号、根目录、`native_drive_subdir` 与 `lease_id`，冻结本次 `policy_version` 与同步策略；<br>• 按受管目录头部或已校验索引确定最小密钥集（本次活动密钥 + 恢复 `workflow`/`user`/`input` 与未完成任务所需的历史版本；**不下发**仅历史 `output` 使用的旧版本；关闭后仍有密文时同样按需下发历史解密密钥）；<br>• `mcp.py` 打包分发 `drive_crypto.py`（与 `native_drive_client.py`/`native_drive_sync.py` 并列），验证实际执行 hydrate/serve 的 Python 解释器可加载兼容版本 `cryptography`（不依赖 ComfyUI venv）；<br>• **严禁**把任何密钥加入 `native_secrets` 或代码字符串；通过 `colab.py` 受控 Jupyter `stdin` 通道（仅受信启动代码 `allow_stdin=true`、`password=True`、核对 kernel/lease/exec_id/parent_msg_id/一次性挑战、限次限时）向启动脚本交付密钥；普通执行维持 `allow_stdin=False`；<br>• 对无等效保密通道的后端或外部接管路径明确报不兼容并阻止加密会话启动；旧 worker 不支持加密策略协议版本时拒绝准入。 |
| `api/app/gpu/runtime_worker.py` | • 启动代码在局部作用域内从保密输入读取密钥并立即经匿名管道写入 `runtime_worker.py`，随即销毁局部引用；<br>• worker 通过专用匿名管道（显式 `pass_fds`）分别向 hydrate、同步守护进程与 watchdog 交付所需密钥，子进程读取后立即关闭 FD；**确保 ComfyUI、模型准备及插件安装子进程绝不继承密钥 FD**；<br>• 在持钥进程中启用 `prctl(PR_SET_DUMPABLE, 0)`（Linux）与 `RLIMIT_CORE=0` 禁用内存转储，严禁在状态文件、日志或异常回报中泄露密钥；<br>• watchdog 仅在本 lease 有效期内内存保活并在重启 sync 进程时重新走匿名管道；若全部持钥进程丢失，暂停写入并请求控制面重新鉴权取钥，失败则保留待同步数据并进入隔离态（`quarantined`）；<br>• 正常停机先排空验收再杀持钥进程；失败启动、退租和 VM 转用前关闭管道、清理本地工作区与暂存，无法验证清理完成则禁止 VM 复用。 |
| `api/app/gpu/native_drive_sync.py`、`api/app/gpu/native_drive_client.py` | • **SQLite `sync-queue.db` 事务升级**：<br>  - `file_baselines` 拆分本地明文属性（`local_md5, local_size, local_mtime_ns`）与远端密文/版本属性（`drive_file_id, remote_relpath, remote_md5, remote_size, remote_version, remote_modified_time, encrypted, key_id`）；旧明文基线迁移时同时初始化本地与远端值；<br>  - `upload_jobs` 新增 `scope, policy_version, encrypted, key_id, remote_relpath, staged_cipher_path, cipher_md5, cipher_size, plain_sha256`；无法确认来源的旧任务暂停复核，禁止按新策略续传旧明文会话；<br>  - 新增/扩展恢复与回填记录表（`drive_file_id, remote_version, remote_relpath, relpath, plain_size, key_id, state`，绝不存密钥）；<br>• **hydrate 与基线**：Colab 自行列举 `user/`、`warmup/` 及允许恢复的 `input/`，区分物理路径与解密后逻辑路径，先解头合并冲突（§5.4），再流式验解并原子落盘，记录完整基线（中断后通过恢复记录补齐），恢复完成前禁止扫描上传；**首次无修改启动必须实现零工作流回传**；<br>• **输入策略**：`encrypted` 按明文预算（启动 512 MiB / 后台 2 GiB + 临时盘预检）解密恢复与回填；`ephemeral` 跳过全部远端输入列举/恢复/回填/扫描/flush/旧队列重试，并在会话结束与 VM 复用前验证本地输入清空；<br>• **加密上传与续传**：密文暂存于扫描树外 `0700`/`0600` 目录，首次网络写前持久化预分配 `file_id`、目标路径与密文摘要；续传前校验暂存文件与会话，暂存丢失时先按目标 ID 核查云端，未完成则作废旧会话并重封装从 0 开始（禁止新密文续接旧会话）；<br>• **命名、冲突与删除**：输出新建 `<uuid>.cgsenc` 且 `appProperties` 仅含 `cgs_enc="1"`、`cgs_cat`、`cgs_kid`（禁传原名/真实路径/路径哈希/旧 `st_*`）；工作流/配置/输入 PATCH 前核对作用域/父目录/远端版本，版本变化生成受保护冲突副本；在线首次修改旧明文时新建密文并将旧 ID/版本写入 `supersedes`；在线删除仍仅限 `warmup` 且复核同路径旧版。 |
| `tests/gpu/test_native_drive_sync.py`、`tests/gpu/test_native_drive_encrypted_sync.py`、`tests/test_native_stop_drain.py` | • Mock Colab Jupyter WSS `stdin` 正常/超时/重放/错配测试、日志/代码零密钥审计；<br>• `sync-queue.db` 旧库升级测试、首次 hydrate 零回传测试、`encrypted` vs `ephemeral` 输入策略测试、密文断点续传与暂存丢失重建测试、watchdog 崩溃重启与全失钥隔离测试、原地修改旧明文 `supersedes` 与冲突副本测试、排空与 VM 复用清理验证测试。 |

#### 自动化验证命令
```bash
uv run ruff check api tests
uv run pytest -q tests/gpu/test_native_drive_sync.py tests/gpu/test_native_drive_encrypted_sync.py tests/test_native_stop_drain.py tests/test_native_comfy.py
```

#### 退出门禁（Phase 3 Exit Criteria）
- [x] 全链路代码与日志审计确认：主密钥未出现在 `native_secrets`、启动代码、环境变量、`drive-auth.json`、`sync-queue.db`、日志或 ComfyUI 子进程 FD 中；
- [x] 加密会话首次无修改启动产生 **0 次**工作流回传；
- [x] `input_sync_policy=ephemeral` 模式下产生 **0 次**输入列举/恢复/上传，且退租前验证本地输入目录清空；
- [x] 密文续传在中断与暂存丢失两种故障下均不产生损坏对象或重复对象；
- [x] watchdog 重启 sync 进程无缝续传，全部持钥进程丢失时阻断写入并进入隔离态而非静默改走明文；
- [x] Native SSH 与 Cloudflare 两种画布连接模式在真机验证均通过，且受保护对象在 Drive 上无明文文件名、明文路径或业务属性泄露（2026-12-19 Phase 5 Canary 真实 Colab T4 实测：Native SSH `100.0s` 就绪、`deliveries=1` / `1829.1 ms`、`0` 回传；Cloudflare Tunnel `102.96s` 就绪、`deliveries=1` / `1759.8 ms`、`0` 回传；三容器日志零密钥泄露，Drive 密文 `100%` 为 `<uuid>.cgsenc` 且仅含 `cgs_enc`/`cgs_cat`/`cgs_kid`）。

#### 回滚方案
- 关闭加密开关后新会话不进入取钥与加密同步路径；如发现明文同步回归，可回退 Phase 3 提交，并通过 `sync-queue.db` 兼容字段保持未启用用户无损。

---

### Phase 4：存量加密、换钥与解密回滚引擎及故障注入验收（§6 / §9）

#### 目标与建议提交粒度
- **目标**：提供可预览、可暂停/恢复/重试/取消、崩溃安全且绝不永久删除原件的存量 `encrypt` / `rekey` / `decrypt` 迁移能力，并通过全检查点故障注入验收。
- **建议拆分提交（4 个 commit）**：
  - **Commit 4a**：从 `api/app/gpu/drive_outputs_governance.py` 抽取不依赖图床卸载记录的原子元数据迁移公共事务（收藏、归因、图床映射、工作流封面、重定向链压缩、工作流偏好与绑定）；
  - **Commit 4b**：`api/app/gpu/drive_encryption_migration.py`（预检、配额与磁盘保守估算、8 态单文件状态机、锁心跳与恢复）；
  - **Commit 4c**：补齐 `drive_encryption_routes.py` 迁移接口 + `worker.py` 后台执行池 + `scheduler_watchdog.py` 僵死作业收敛 + `local_storage.py` 孤儿暂存清理保护；
  - **Commit 4d**：前端迁移/换钥/回滚 UI（预览、冲突、空间、进度、高级操作二次确认）+ 全检查点故障注入测试套件。

#### 涉及文件与关键改动点
| 文件 | 改动内容 |
| :--- | :--- |
| `api/app/gpu/drive_outputs_governance.py` | • 抽取公共事务函数（例如 `migrate_output_references_atomic(...)`）：原子迁移收藏、归因、图床映射、工作流封面、`native_output_redirects` 并压缩重定向链，同步更新 `native_workflow_prefs` 与 API 绑定；幂等可重入，不重复创建记录，供图床恢复与加密迁移共用。 |
| `api/app/gpu/drive_encryption_migration.py`（新增） | • **预检（`preview`）**：枚举 §2 全部类别及非媒体附属文件（不依赖画廊缓存估算），返回按类别统计的数量、明文字节、估算额外云端空间（按每文件实际 `L` 或明文大小，未知头部按上限保守估）、冲突（含被 `supersedes` 替代的旧版、保留目录重名）、缺钥、不可读文件与遗留空目录；分页不完整或作用域不明时禁止确认；历史输入独立选择「保留 / 加密迁移 / 移入回收站（独立显式清理授权）」；<br>• **配额与空间门禁**：调用 `drive_usage.py` 校验云端剩余配额（计入回收站原件占用），VPS 逐文件复核明文快照、密文暂存与安全余量，不足时暂停并支持分批，**严禁自动清空回收站**；<br>• **互斥与锁**：校验无活跃会话、配置切换和冲突清理，持有并心跳续租 [工作区写锁](../../api/app/gpu/native_workspace.py)，更新作品关联时另取现有资产锁；失锁/暂停/重启后必须先重取锁并复核版本再继续；<br>• **8 态单文件状态机**：`pending → id_allocated → staged → uploaded → verified → metadata_migrated → source_trashed → done`：<br>  1. `id_allocated`：使用 Drive 预生成 ID 持久化目标 ID 与路径；超时/409 先按 ID 查证防重复对象；<br>  2. `staged`：下载稳定快照核对源版本，两遍处理并存 `plain_sha256`/目标摘要；加密与换钥目标使用目标密钥完整流式验解比对 `plain_sha256`；解密先验解全块与整体摘要；<br>  3. `uploaded → verified`：上传并记录加密保存的 `upload_session_ref` 与 `confirmed_offset`；核对远端 ID、父目录、长度、目标版本及 SHA256（缺可信完整 SHA256 时回读计算）；加密目标另读头验解指纹/类型/路径（禁止仅凭解头验收）；<br>  4. `metadata_migrated`：复核源与目标后调用公共原子事务切换关联并刷新索引/缩略图；<br>  5. `source_trashed`：写锁有效时复核作用域/父目录/源与目标版本/校验值与授权，确认目标可用后才写 `trashed=true`（永不永久删除）；源变化或目标异常则保留原件标冲突；超时先查远端实际状态，`404` 不等于成功；<br>  6. `done`：清理暂存并完成；单文件失败不阻塞无关文件；<br>• **空明文目录处理**：仅在单独预览确认、复核为空且属于当前作用域时移入回收站；完成页显式提醒剩余明文与回收站风险。 |
| `api/app/drive_encryption_routes.py`、`api/app/worker.py`、`api/app/gpu/scheduler_watchdog.py`、`api/app/local_storage.py` | • 补齐端点：`POST /api/drive/encryption/migrate/preview`、`POST /api/drive/encryption/migrate/start`（含 `Idempotency-Key` 与 `preview_id` 强绑定；回滚要求近期重认证与明文暴露二次提示）、`GET /api/drive/encryption/migrate/jobs/{id}`、`POST /api/drive/encryption/migrate/jobs/{id}/{action}`（`pause`/`resume`/`retry-failed`/`cancel`）；禁止 API 返回 `upload_session_ref`；<br>• `worker.py`：在 `worker` 角色中以受控并发（大文件并发 `1`）后台执行 `drive_encryption_jobs`，不阻塞 GPU 调度（确保 `model-worker`/`watchdog` 维持轻依赖不导入重模块）；<br>• `scheduler_watchdog.py`：回收租约过期的僵死迁移作业（按状态机安全转 `paused`/待重取锁恢复）；<br>• `local_storage.py`：`temp_and_orphans` 保护在途迁移暂存目录，仅回收已终态/孤儿暂存。 |
| `web/src/components/DriveEncryptionMigration.tsx`（新增）、`web/src/components/DriveEncryptionSettings.tsx` | • 存量区：预览报告（分类统计、空间估算、冲突、缺钥、回收站提示、历史输入独立选项）、执行进度条、暂停/恢复/重试失败/取消操作、完成后剩余明文与回收站提示；<br>• 高级操作区：密钥轮换与重加密、明文解密回滚（二次警告明文文件名/内容/提示词/预览将重新暴露给 Drive，回滚未完成不自动关闭双读）。 |
| `tests/gpu/test_drive_encryption_migration.py`、`tests/gpu/test_drive_encryption_fault_injection.py` | • 在 8 个状态机检查点前后逐一注入：进程崩溃重启、网络超时/断开、Drive 409/429/404、配额不足、VPS 盘空间不足、工作区写锁丢失、源被外部修改、最终分块上传响应丢失；<br>• 验证重复执行幂等、原件保护（源变/目标异常不入回收站）、旧链接重定向/封面/收藏/归因完整保留；<br>• 验证 `encrypt → rekey → decrypt` 及 `scripts/cgs_decrypt.py` 独立恢复后逐文件比对 `SHA256` 100% 一致。 |

#### 自动化验证命令
```bash
uv run ruff check api tests
uv run pytest -q tests/gpu/test_drive_encryption_migration.py tests/gpu/test_drive_encryption_fault_injection.py tests/test_drive_storage_governance.py tests/test_local_storage_governance.py tests/test_worker_roles.py
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

#### 退出门禁（Phase 4 Exit Criteria）
- [x] 全 8 个状态机检查点故障注入测试通过，无数据丢失、无重复对象、无错误删除原件；
- [x] 收藏、归因、图床映射、工作流封面、旧 ID 重定向链在迁移与回滚后均准确生效；
- [x] `encrypt`、`rekey`、`decrypt` 及离线脚本恢复后逐文件 `SHA256` 完全一致；
- [x] `upload_session_ref` 加密落库且绝不出现在任何任务 API 响应中；
- [x] `worker`/`watchdog`/`model-worker` 角色内存隔离测试（`tests/test_worker_roles.py`）无回归。

#### 回滚方案
- 暂停或取消在途迁移任务，已提交项可通过反向任务（`decrypt`）安全回滚；未完成回滚期间继续保留双读，绝不自动把剩余密文降级。

---

### Phase 5：Canary 全流程验收、1 GiB VPS 压测与灰度发布（§7 / §10）

#### 目标与建议提交粒度
- **目标**：在完全隔离的 Canary 环境完成真实 Google Colab + Google Drive 端到端全生命周期演练，实测 1 GiB VPS 内存与延迟指标，核验生产目录零改动，并完成文档与发布收尾。
- **建议拆分提交（1–2 个 commit）**：
  - **Commit 5a**：Canary 与 1 GiB 压测中发现的缺陷修复与限流调优；
  - **Commit 5b**：更新 [DRIVE_CLIENT_SIDE_ENCRYPTION.md](./DRIVE_CLIENT_SIDE_ENCRYPTION.md) 状态、补充 [docs/NATIVE_COMFYUI.md](../NATIVE_COMFYUI.md) 与离线恢复工具使用文档，并将实测数据回填至本文档 §5–§6。

#### Canary 隔离验收剧本（强制独立环境）
必须使用独立 `NATIVE_DRIVE_SUBDIR=native-comfy-canary`、独立 `DATA_DIR`、独立数据库、独立密钥环与独立缓存：

1. **生产目录基线快照**：记录生产 `AI-Studio/<owner>/native-comfy/` 下的文件清单与修改时间，用于收尾比对确认零改动。
2. **明文基线生成**：在加密关闭状态下，于 Canary 启动会话并生成图片、视频、附属文本、画布工作流、归档工作流、`warmup` 工作流、参考图与收藏/封面/归因记录。
3. **密钥生成与备份确认**：通过设置页生成 v1 密钥，下载 `.key`，完成备份回填校验并开启加密模式（验证未确认前无法开启）。
4. **存量加密迁移**：运行预览核对统计与配额，执行 `encrypt` 迁移，确认旧链接/收藏/封面/归因/缩略图/视频 Range/批量 ZIP 均正常，且 Drive 上原目录仅剩受控处理结果、新密文均为 `<uuid>.cgsenc` 且无明文路径/旧 `st_*` 属性。
5. **新会话双通道验证**：分别通过 **Native SSH** 与 **Cloudflare** 连接启动加密会话：
   - 核验首次无修改启动工作流回传数为 `0`；
   - 测试在线编辑工作流、生成新作品、上传/使用输入（分别验证 `encrypted` 与 `ephemeral` 两种策略）；
   - 测试中途中断后重启同步与停机排空，确认 VM 释放后无实例残留。
6. **密钥轮换与跨版本恢复**：生成并确认 v2 密钥完成轮换（v1 转 `decrypt_only`），再生成新文件；随后用 `scripts/cgs_decrypt.py` 同时传入 `v1.key` 与 `v2.key` 离线 `inspect` / `verify` / `decrypt`，逐文件比对 `SHA256`。
7. **灾难恢复演练**：清空 Canary 本地数据库与缩略图缓存，仅凭 Drive 授权与 `.key` 备份导入，确认只读重建逻辑视图后恢复正常。
8. **解密回滚与生产目录核验**：执行 `decrypt` 回滚并核对全文件 `SHA256`；比对步骤 1 的生产目录快照确认生产子树零变化。
9. **1 GiB VPS 混合压测**：在 1 GiB 内存上限容器环境中同时运行加密画廊加载、视频 Range 拖拽、大文件批量 ZIP 去元数据与存量迁移，记录峰值 RSS、临时磁盘、延迟与限流表现，回填至 §5。

#### 退出门禁（Phase 5 Exit Criteria）
- [x] Canary 9 步演练全部通过（真实 Google Drive + 真实 Colab T4 Native SSH & Cloudflare 双通道），生产 `native-comfy/` 目录文件清单（`1,525` 项）与修改时间 **0 变化**；
- [x] 灾难恢复（停止并清空 Canary DB、缓存与密钥环，仅凭 `.key` 重建画廊与三类工作流视图）与脱离 `api/` 的独立 `scripts/cgs_decrypt.py` 多版本（`v1.key` + `v2.key`）恢复 `SHA256` **100% 匹配（7/7）**；
- [x] 1 GiB VPS 硬上限（`api=640m` + `worker=288m` + `watchdog=96m` = `1024 MiB`，`swap=0`）混合并发压测零 OOM / 零重启（三容器合计稳态 `302.94 MiB`、峰值 `383.41 MiB`，临时盘峰值 `12.00 MiB` 结束后归零），各项指标已完整记录至 §5；
- [x] 全仓回归（`ruff check` 0 错误 + 全仓 `pytest` `1,885 passed` + Web `test:contract` / `317` 单测 / `npm run build`）全绿；
- [x] 所有验收遗留项清零，设计规范状态、[docs/NATIVE_COMFYUI.md](../NATIVE_COMFYUI.md) 与 [离线恢复与容灾指南](../DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md) 已完成发布收尾（功能默认关闭，用户备份确认后按需开启）。

---

## 4. 前置 PoC 冻结结论表（Phase 0c 回填）

> 在启动 Phase 3 编码前，必须完成真实 Colab 保密取钥通道验证并逐项回填下表。

| 验证项 | 验证日期 | 测试环境 / 账号 / 规格 | 验证方法与结果 | 泄露审计结论 | 冻结定案 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Colab Jupyter WSS `stdin`（`password=True`）** | 2026-12-18 | `ssh bero` (`colab-gpu-studio-api-1`) / Colab Pro CLI-tunnel (`26153643…`) / 真实 T4 (`…9sidu8`)，独立 `python3` kernel (`c4ee217d…`) | 通过 [poc_colab_stdin_secret.py](../../scripts/poc_colab_stdin_secret.py) 发送 `execute_request(allow_stdin=true, store_history=false)`，内核调用 `getpass.getpass(challenge_prompt)`；代理在 `554.1 ms` 转发 `channel="stdin"`、`password=true` 的 `input_request`（代理下发帧为 JSON 文本 `str`，可正常接收 `_ws_pack_default` 二进制封装的 `input_reply`）；58B 一次性随机测试值 SHA256 100% 匹配，总往返 `930.9 ms` | 零泄露：WSS 回传流无测试值；内核 `globals()` / `In`/`Out` / IPython 历史（`:memory:`，0 行）及 VM 常见日志文件均 `hits=[]`；持钥局部作用域内抛异常的 traceback 不含测试值 | **通过，冻结采用**（仅受信启动代码启用 `allow_stdin=true`，普通执行保持 `allow_stdin=false`；WS 握手保留瞬时超时重试） |
| **控制面关联校验（kernel / lease / exec_id / msg_id / challenge）** | 2026-12-18 | 同上真实 T4 独立 kernel | 逐项实测通过：① `allow_stdin=False` 触发 `StdinNotImplementedError`（`deliveries=0`）；② 错配 prompt/challenge 被拒（`prompt_mismatch`，`deliveries=0`）；③ 普通 `input()`（`password=False`）被拒（`password_flag_not_true:False`，`deliveries=0`）；④ 同次执行第二次 `getpass` 被拒（`replay_exceeded`，`deliveries=1`）；⑤ 超过 `1.0s` 交付窗口被拒（`stdin_timeout`，`deliveries=0`）；循环严格按 `parent_header.msg_id` 过滤 | 被拒分支均未下发测试值，内核未获得任何有效密钥字节 | **通过，冻结采用**（绑定 `kernel_id`/`lease_id`/`exec_id`/`parent_header.msg_id`/`password=True`/一次性 `challenge`，限次 `1`、限时窗口，拒绝即 fail-closed 中止启动） |
| **启动脚本 → `runtime_worker` → 子进程匿名管道 FD 隔离** | 2026-12-18 | 同上真实 T4 VM（`uid=0`） | 启动代码收钥后经 `os.pipe()` + `pass_fds` 传给模拟 `worker`（`worker_sha_ok=true`）；`worker` 调用 `prctl(PR_SET_DUMPABLE, 0)` 返回 `0`（`PR_GET_DUMPABLE=0`）、`RLIMIT_CORE=[0, 0]`；再经独立匿名管道传给模拟 `sync` 子进程（`sha_ok=true`）；模拟 `ComfyUI` 子进程以 `close_fds=True` 启动（即使父进程仍有打开管道），对所有探查 FD `[48, 3, 3, 4]` 执行 `os.fstat` 全部返回 `EBADF` | `ComfyUI` 子进程 `ebadf_all=true`、`env_leak=false`、`cmd_leak=false`，WSS 零回显 | **通过，冻结采用**（`os.pipe()` + 显式 `pass_fds` + `close_fds=True` + 读后立即关闭 + `prctl(PR_SET_DUMPABLE, 0)` + `RLIMIT_CORE=0`） |
| **宿主 Python 解释器 `cryptography` 可用性与版本** | 2026-12-18 | 同上真实 T4 VM | 宿主/内核为同一解释器 `/usr/bin/python3`（Python `3.13.18`，`in_venv=false`，完全独立于 ComfyUI venv）；预装 `cryptography 51.0.1`（匹配仓库 `>=50,<52`），实测 `HKDF(SHA256)` + `AESGCM` 往返通过；额外确认宿主预装 `Pillow 13.0.0` 且支持 `WebP` | 不适用 | **通过，冻结采用**（Phase 3 准入仍保留启动时 `cryptography` 版本与算法自检） |
| **外部接管运行时（`native_external_adoption.py`）兼容性** | 2026-12-18 | 同上真实 T4 + 审阅 `colab.py`/`mcp.py`/`native_external_adoption.py` | CLI-tunnel 独立 kernel 技术上支持 WSS `stdin`；但：① v1beta MCP 后端（仅 `execute_code` 工具）无 `stdin` 通道；② `external_adopted` 实例运行于用户既有 `uid=0` Colab VM（共享根文件系统/内存，可能共存浏览器 kernel），无法证明干净来源与独占清理边界 | 不适用 | **冻结 fail-closed 策略**（Phase 3 准入明确阻断 `execute_code`-only 后端与 `external_adopted` 运行时开启加密会话，禁止下发密钥） |

---

## 5. 性能与资源预算实测记录表（Phase 5 回填）

> 以下数据来自 2026-12-19 在 Commit 5a（`7c9ed1f`）最终容器镜像 `colab-gpu-studio:phase5-canary` 上执行的 **1 GiB 硬上限混合并发压测**（`run_id=39be679f`，Docker 严格限额 `api=640m` + `worker=288m` + `watchdog=96m` = `1024 MiB`、`swap=0`，HTTPS Mock Drive v3 38 文件 + 27 存量文件并行迁移）以及 **真实 Google Drive + 真实 Colab T4 Canary 隔离演练**（`NATIVE_DRIVE_SUBDIR=native-comfy-canary`，`run_id=c0a6e603` + Step 5 双通道）。

| 指标项 | 明文基线 | 加密模式（冷启动 / 首次） | 加密模式（缓存命中） | 目标 / 观察结论 | 测试日期与环境 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| 画廊首页加载延迟（P50 / P95） | `12.50 / 324.40 ms`（压测容器）<br>真实 Drive 首次 `1,593.43 ms` | `337.80 ms`（压测容器冷启动）<br>真实 Drive 冷启动 `1,919.21 ms` | `26.87 / 36.42 ms`（压测容器） | 实测冷启动读头最大并发严格为 **`4`**；缓存命中 P95 稳定在 ~36 ms，显著优于冷扫描 | 2026-12-19 · 1 GiB 压测（`39be679f`）& 真实 Drive Canary（`c0a6e603`） |
| 视频 HTTP Range 拖拽首字节延迟（P50 / P95） | `22.32 / 107.57 ms`（16 MiB MP4 随机 256 KiB Range） | `83.58 / 146.10 ms`（16 MiB 密文 MP4，随机 256 KiB Range）<br>真实 Drive 单次 `1,702.96 ms` | 同左（逐块流式解密不整文件缓存） | 单次 256 KiB Range 上游最大拉取 **`327,760 B`**（零整文件缓冲），正确返回 206/416 且不透传密文长度与 ETag | 2026-12-19 · 1 GiB 压测（`39be679f`）& 真实 Drive Canary（`c0a6e603`） |
| VPS 稳态 / 峰值 RSS（1 GiB 上限） | —（同镜像混合压测对照组） | 三容器合计稳态 **`302.94 MiB`** / 峰值 **`383.41 MiB`**（`api 128.87/183.82`、`worker 111.25/136.50`、`watchdog 62.82/63.08 MiB`） | 稳态 `302.94 MiB` | 画廊冷索引 + 16 MiB Range + 双路大图 ZIP 去元数据（`2.84 MiB` × 2，耗时 `699.00 / 753.04 ms`）+ 27 文件后台迁移同跑：**`0` OOM、`0` 重启、`memory.events` 全 0**，距离 1024 MiB 硬顶留有 `>640 MiB` 安全余量 | 2026-12-19 · 1 GiB 压测（`39be679f`，`swap=0`） |
| VPS 临时磁盘峰值（迁移 + ZIP） | — | 峰值 **`12.00 MiB`**（并发 ZIP 去元数据 + 并发 1 存量迁移同跑） | 任务结束后 **`0 B`** | 严格遵守本地盘余量与孤儿暂存清理保护，任务结束后暂存目录完全归零 | 2026-12-19 · 1 GiB 压测（`39be679f`） |
| Colab 会话启动与 hydrate 耗时 | —（同 VM 环境基线 ~95–105 s） | **Native SSH (`encrypted`)**：`100.0 s` 就绪（`stdin` 取钥 `1,829.1 ms`）<br>**Cloudflare (`ephemeral`)**：`102.96 s` 就绪（`stdin` 取钥 `1,759.8 ms`） | 不适用 | 双通道首次无修改启动工作流回传数均为 **`0`**；在线写密文、停机排空与退租释放至 `deleted`（残留 `0`）均一次通过 | 2026-12-19 · 真实 Colab T4 Canary 双通道 |
| Colab 单次启动流量（明文 vs 密文） | Canary 启动恢复明文集 `6,432 B`（画布 + warmup + 参考图） | `encrypted` 含 `.cgsenc` 容器头/元/标签开销；`ephemeral` 跳过远端 `input/` 列举与下载（输入流量为 `0`） | 不适用 | 容器固定开销为 `112 B` + 加密元数据（工作流不附图）+ 每 64 KiB 分块 `16 B` tag（正文膨胀约 `+0.024%`）；未单独抓取同会话明文 T4 字节对比 | 2026-12-19 · 真实 Colab T4 Canary & `.cgsenc` v1 规范核算 |
| 存量迁移吞吐（MiB/s，并发 1） | 不适用 | **`0.58 MiB/s`**（1 GiB 混合压测：`27/27` 文件共 `30.06 MiB`，耗时 `52.14 s`）<br>真实 Drive Canary：`7/7` 文件耗时 `106.64 s`（受 Drive 往返与校验主导） | 不适用 | 含两遍暂存、308 分块上传、远端全量回读 SHA-256 + 读头双重校验、原子关联切换与安全移入回收站；与画廊/Range/ZIP 同跑零失败 | 2026-12-19 · 1 GiB 压测（`39be679f`）& 真实 Drive Canary（`c0a6e603`） |

---

## 6. 实施日志与变更追踪（Execution Log）

> 每次完成一个子批次、运行自动化回归、执行真机/Canary 验证或修改计划时，按时间倒序或顺序追加一行记录，确保全程可追溯。

| 日期 | 阶段 / 子批次 | Commit SHA | 变更摘要 | 离线自动化验证结果 | 真机 / 故障注入验证 | 遗留问题 / 下一步 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| 2026-12-18 | 计划初始化 | `14f6e26`（基线） | 基于 `DRIVE_CLIENT_SIDE_ENCRYPTION.md` 创建本实施步骤与记录规范，对齐 `0019` 迁移基线与现网模块路径 | — | — | 启动 Phase 0a（`drive_crypto.py`）与 Phase 0c（Colab `stdin` PoC） |
| 2026-12-18 | Phase 0c（Colab `stdin` PoC） | 本提交 | 新增零侵入探测脚本 `scripts/poc_colab_stdin_secret.py` 并在 `ssh bero` 真实 T4 GPU（`…9sidu8`）完成 5 项取钥/隔离/依赖/泄露验证并回填 §4 | `ruff check scripts/poc_colab_stdin_secret.py` 通过 | 真实 T4 全 5 项通过；实例已 `unassign`（HTTP 204，残留 0）；零 DB/Drive 写入 | 启动 Phase 0a（`drive_crypto.py` + 复现 §3.5 向量）与 Phase 0b（`scripts/cgs_decrypt.py`） |
| 2026-12-18 | Phase 0a（`drive_crypto.py`） | `ab6e347` | 实现零框架依赖容器核心 `api/app/gpu/drive_crypto.py`（HKDF-SHA256、64B 头、流式分块加解密、两遍/不可回退流封装、严格 JSON/路径校验、WebP 缩略图、HTTP Range 206/416、`.key` 格式及旧 X25519 候选隔离）与 `tests/gpu/test_drive_crypto.py` | `ruff check api tests scripts/poc_colab_stdin_secret.py` 全绿；`pytest tests/gpu/test_drive_crypto.py` 52 passed（精确复现 §3.5 向量及 100 MiB 有界内存流式验解） | 不适用 | 进入 Phase 0b（`scripts/cgs_decrypt.py` + `tests/test_cgs_decrypt_cli.py`） |
| 2026-12-18 | Phase 0b（`cgs_decrypt.py`） | `7ae2784` | 实现单文件独立离线恢复工具 `scripts/cgs_decrypt.py`（`inspect`/`verify`/`decrypt`、多 `--key-file`、禁命令行明文密钥、防覆盖/路径逃逸/符号链接、同名多份确定性后缀与 `cgs_restore_manifest.json`、损坏/缺钥/未知版本/旧 X25519/冲突分桶汇总及非零退出码）与 `tests/test_cgs_decrypt_cli.py`（脱离 `api/` 独立子进程验收） | `ruff check api tests scripts/cgs_decrypt.py scripts/poc_colab_stdin_secret.py` 全绿；`pytest tests/gpu/test_drive_crypto.py tests/test_cgs_decrypt_cli.py` 60 passed | 不适用 | Phase 0 退出门禁全部通过；提交 Phase 0 并进入 Phase 1（Alembic `0020` / `drive_vault.py` / 配置 API / 设置页） |
| 2026-12-18 | Phase 1a（Alembic `0020` + ORM 模型） | `a65ab6e` | 新增 `migrations/versions/0020_drive_client_encryption.py`（revision 28 字符，适配 PostgreSQL `VARCHAR(32)`，支持在线幂等与 `--sql` 离线模式）与 `api/app/db.py` 三张 ORM 表（`DriveEncryptionJobRow`、`DriveEncryptionItemRow`、`DriveWorkspaceEntryRow`）及 `tests/gpu/test_drive_encryption_schema.py` | `ruff check api tests migrations/versions/0020_drive_client_encryption.py` 全绿；`pytest tests/gpu/test_drive_encryption_schema.py tests/test_migrate_v2_db.py tests/gpu/test_repository_schema.py tests/test_worker_roles.py` 20 passed（含 SQLite 0019↔0020 升降级、ORM 1:1 校验、幂等索引修复、64 位字节与 `encrypt_secret` 往返、PostgreSQL `--sql` DDL 编译） | 不适用 | 进入 Commit 1b（`api/app/gpu/drive_vault.py` 密钥环与并发/损坏测试） |
| 2026-12-18 | Phase 1b（`drive_vault.py` 密钥环） | `58a1e91` | 新增 `api/app/gpu/drive_vault.py`（按 `(owner_id, drive_account_id, native_drive_subdir)` 严格隔离、`0700`/`0600` 与 `O_NOFOLLOW` 拒符号链接、跨进程 `file_lock` + 原子写 `fsync`/`os.replace`/目录 `fsync`、`pending→active→decrypt_only` 状态机与逐版本独立 `.key` 备份回填确认、损坏/缺失 fail-closed 拒重建、与 `ENCRYPTION_KEY` 完全独立）、`api/app/config.py` `resolved_drive_vault_dir` 配置及 `tests/gpu/test_drive_vault.py`（含多线程/多进程并发锁、跨作用域拷贝拒绝、12 类损坏密环及灾难恢复测试） | `ruff check api tests` 全绿；`pytest tests/gpu/test_drive_vault.py tests/gpu/test_drive_crypto.py tests/gpu/test_drive_encryption_schema.py tests/test_worker_roles.py` 74 passed | 不适用 | 进入 Commit 1c（近期重认证校验 + `/api/drive/encryption/*` 配置 API 与安全测试） |
| 2026-12-18 | Phase 1c（重认证 + `/api/drive/encryption/*` API） | `d38573a` | 在 `studio_sessions.py`/`common.py`/`main.py`/`config.py` 增加本人近期交互式重认证校验（`reauth_at` 窗口、拒绝静态 `STUDIO_API_TOKEN` 与陈旧会话、新增 `POST /api/auth/reauth`）；新增无 FastAPI 依赖的 `api/app/gpu/drive_encryption_config.py` 与 `api/app/drive_encryption_routes.py`（`GET /status`、`POST /keys/generate`、`POST /keys/discard-pending`、`POST /keys/import`、`POST /keys/confirm-backup`、`PATCH /config`，全接口 `Cache-Control: no-store`、`expected_policy_version` 乐观锁与活跃实例/租约/任务/迁移/清理 409 拦截）及 `tests/test_drive_encryption_api.py` | `ruff check api tests` 全绿；`pytest tests/test_drive_encryption_api.py tests/gpu/test_drive_vault.py tests/gpu/test_drive_encryption_schema.py tests/test_oidc_auth.py tests/test_worker_roles.py` 46 passed | 不适用 | 进入 Commit 1d（前端 `drive-encryption-api.ts`、`DriveEncryptionSettings.tsx` 与 `SettingsPage.tsx` 集成） |
| 2026-12-18 | Phase 1d（前端设置页 + Web 契约/单测） | `497a9df` | 在 `web/src/lib/gpu-api.ts` 增加不触发登出的 `reauthSession`；新增 `web/src/lib/drive-encryption-api.ts`（类型、API 调用、备份确认/空闲门禁校验、`.key` 校验与即刻 `URL.revokeObjectURL` 下载）、`web/src/components/DriveEncryptionSettings.tsx`（信任边界文案、近期重认证引导、一次性内存 `.key` 备份与回填确认向导、默认关闭主开关与 `encrypted`/`ephemeral` 输入策略、历史版本列表与导入、离线工具 `scripts/cgs_decrypt.py` 说明，零 `localStorage`/`sessionStorage`/URL 落盘）并集成至 `web/src/pages/SettingsPage.tsx` 及 `web/tests/drive-encryption-settings.test.mjs` | `ruff` + 后端 Phase 1 全套 34 passed；`npm --prefix web run test:contract` 全绿；`node --test tests/*.test.mjs` 311 passed；`npm --prefix web run build`（`tsc -b && vite build`）通过 | 不适用 | Phase 1 退出门禁全部通过；就绪进入 Phase 2（Commit 2a `drive_encrypted_reader.py`） |
| 2026-12-18 | Phase 2a（`drive_encrypted_reader.py`） | `5acaa7e` | 新增零 FastAPI 依赖的 `api/app/gpu/drive_encrypted_reader.py`：实现 `Range: bytes=0-65535` 初始读头、缺钥/错 `W` 提前阻断与按需精确补读至 `D-1`、总长 `L`/`appProperties`/受管目录类别核验、按 `(scope_digest, file_id, remote_version)` 严格隔离的 `0700`/`0600` 防符号链接 LRU 元数据与 WebP 缩略图盘缓存（零密钥落盘、无缩略图返回本地占位符、禁请求 Drive `thumbnailLink`）、同步/异步流式 O(64 KiB) 解密与 200/206/416 HTTP Range（绑定远端版本/ETag/`x-goog-generation`/`x-goog-hash`、拒意外 200/压缩/短读/超读、不透传密文长度与密文 ETag）、冷启动读头并发 4（含 401 刷新与 429 `Retry-After` 退避）与缩略图解码并发 1 限流、MIME 白名单与魔数嗅探；新增 `tests/gpu/test_drive_encrypted_reader.py`（19 项单测） | `ruff check api tests` 全绿；`pytest tests/gpu/test_drive_encrypted_reader.py tests/gpu/test_drive_crypto.py tests/gpu/test_drive_vault.py tests/test_drive_encryption_api.py tests/test_worker_roles.py` 95 passed | 不适用 | 进入 Commit 2b（`native_outputs.py`、`native_outputs_routes.py`、`native_output_attribution.py`、`batch_zip.py`） |
| 2026-12-18 | Phase 2b（画廊/Range/PNG/归因/ZIP） | `0e5ffdf` | `native_outputs.py` 全量/子树/Changes 增量扫描在媒体 MIME 过滤前识别受管密文并批量解头建索引（并发 4），隔离缺钥/损坏/旧实验/冲突对象（可见不可读、绝不回退直通密文），统一缩略图（内嵌 WebP/本地占位符、禁请求 `thumbnailLink`）、高清预览（独立 `enc-preview-*` 缓存键与 1 并发解码）、下载、PNG 工作流提取及回收站父链验证与缓存清理；`native_outputs_routes.py` 新增 `_serve_encrypted_output_content` 实现 200/206/416/304 流式解密、不透传密文长度与 ETag、内联 MIME 白名单与魔数防伪装降级、去元数据与明密文混排批量 ZIP；`native_output_attribution.py` 优先同步完成事件 + `file_id` 与已认证内嵌 `attribution`，加密对象绝不依赖旧 `st_*` 属性；`batch_zip.py` 新增去元数据单文件体积/40M 像素/1 并发硬上限（超限明确 413 拒绝不静默跳过）、临时盘余量预检与断连幂等 `on_close` 清理；新增 `tests/gpu/test_drive_encrypted_vps.py` | `ruff check api tests` 全绿；`pytest tests/gpu/test_drive_encrypted_vps.py tests/gpu/test_drive_encrypted_reader.py` + 7 套历史明文画廊/预览/图床/归因/ZIP/worker 角色回归共 58 passed | 不适用 | 进入 Commit 2c（`native_workspace.py`、`native_models.py` 离线工作区共存合并与保护态写） |
| 2026-12-18 | Phase 2c（离线工作区逻辑视图与保护态写） | `ede402c` | `native_workspace.py` 构建 `comfy`（`workflow`）/`archived`/`warmup` 三类工作流统一逻辑文件视图（`build_workflow_logical_view`），并发解头隔离缺钥/损坏/旧 X25519/类别冲突对象、单列报告保留目录重名冲突并拒用户路径占用 `_enc`/`_enc_workflows`、同步镜像至 `drive_workspace_entries` 且支持删库+删缓存灾难重建、overview 缓存纳入非秘密密钥环签名自动感知导入恢复；严格实现 §5.4 明密文共存合并（仅内容字节一致或已核对作用域/类别/路径/ID/版本的 `supersedes` 仍成立时选用密文，外部修改/映射不明/多候选/大小写与 NFC-NFD 碰撞均标冲突并 fail-closed）；覆盖读取/导入/编辑（`edit_workflow_offline`）/改名（`rename_workflow_offline` 与 `action="rename"`）/归档/恢复/删除与 API 绑定：启用加密时新写加密、关闭后对已有密文编辑/改名/归档/恢复保持加密且每次重新生成 `FK`/`salt`/`wrap_nonce` 完整重封装、首次修改旧明文记录并延续 `supersedes`、删除/改名/归档前校验并复核同路径旧明文（`trash_legacy` 显式确认后才移入回收站防复活）；`drive_usage.py` 补齐 `version`/`md5Checksum`/`appProperties` 列表字段、`native_workflow_prefs.py` 新增改名偏好与 API 绑定迁移、`native_routes.py` 透传 `trash_legacy`；`native_models.py` 拒绝保留命名空间与 `.cgsenc`/控制字符、遍历跳过 `_enc`、拦截大小写/NFC-NFD 碰撞并对 `/delete` 409 冲突 fail-closed；新增 `tests/gpu/test_drive_encrypted_workspace.py`（11 项全链路单测） | `ruff check api tests` 全绿；`pytest` 13 套套件（含 `test_drive_encrypted_workspace.py`、`test_drive_encrypted_vps.py`、`test_drive_encrypted_reader.py` 及全部历史明文工作区/工作流/本地模型/治理/Canary/同步/worker 角色回归）共 319 passed；Web `test:contract` 与 311 项单测全绿 | 不适用 | 进入 Commit 2d（`drive_storage_governance.py`、`drive_outputs_governance.py`、`drive_usage.py`、`account_lifecycle.py` 与前端画廊/工作流状态徽标） |
| 2026-12-19 | Phase 2d（存储治理/图床策略/账号保护与前端徽标） | `b7173d7` | `drive_storage_governance.py` 工作流引用反查通过 `build_workflow_logical_view` 覆盖画布/归档/`warmup` 三类明密文，并将非秘密密钥环签名纳入缓存键；任一工作流出现缺钥/损坏/冲突/截断/解析错误即标记 `reference_analysis_incomplete=true`（附 `missing_key_ids`），阻断 `only_unreferenced` 自动清理与未确认 `models_delete`；`drive_outputs_governance.py` 与 `native_outputs_routes.py` 禁止加密作品自动/单图 offload 到图床（409 `ENCRYPTED_OUTPUT_OFFLOAD_FORBIDDEN` + 批量排除与执行期复核），手动单图/批量上传图床强制 `confirm_plaintext_export=true` 明文外发二次确认（409 `PLAINTEXT_EXPORT_CONFIRMATION_REQUIRED`），图床拉回 Drive 遵循当前作用域加密策略（开启则以活动密钥自检封装写回 `output/_enc/YYYY-MM/`，仅写规范 `cgs_enc`/`cgs_cat`/`cgs_kid` 属性并支持预分配 ID 幂等重试，密钥环异常 fail-closed）；`drive_usage.py` 将全部 `_enc`/`_enc_workflows` 受管目录准确归类到对应业务桶且补充 `drive_workspace_entries`/`drive_encryption_items` 回收站归属证明；`native_drive_scope.py` 新增 `assert_drive_account_matches` / `verify_drive_object_scope` / `assert_drive_object_in_scope`；`account_lifecycle.py`（联动 `accounts.py`/`model_library.py`）在存在活动加密配置或进行中/暂停中迁移任务时阻断静默归档、断开、删除、停用、委派或切换存储账号（409 `DRIVE_ENCRYPTION_ACCOUNT_IN_USE`）；前端在 `NativeGalleryPanel`、`GalleryViewer`、`ImgBedAssetModal`、`ImgBedBatchModal`、`NativeWorkflowManagerPage`、`NativeWorkflowDetailDrawer`、`DriveStorageGovernance` 补齐加密/缺钥（含 `key_id` 指纹）/损坏/冲突状态角标、图床明文外发二次确认及引用不完整时禁用按“未引用”批量清理；新增 `tests/gpu/test_drive_encrypted_governance.py`（7 项）与 `web/tests/drive-encryption-governance.test.mjs`（3 项） | `ruff check api tests` 全绿；`pytest` 19 套套件共 335 passed；Web `test:contract` 全绿、`node --test tests/*.test.mjs` 314 passed、`npm --prefix web run build`（`tsc -b && vite build`）通过 | 不适用 | Phase 2 退出门禁全部通过；就绪进入 Phase 3（Commit 3a：Colab 保密取钥通道与控制面最小密钥集筛选） |
| 2026-12-19 | Phase 3a（控制面最小密钥集 + Jupyter `stdin` 保密取钥 + 打包与不兼容后端/接管阻断） | `d7bf067` | 新增零 FastAPI 依赖的 `api/app/gpu/drive_encryption_session.py`：解析并冻结 `(owner_id, drive_account_id, native_drive_subdir, lease_id)` 作用域策略与 `policy_version`，按受管可恢复目录（`user/_enc_workflows`、`warmup/_enc`、`user/_enc` 及非 `ephemeral` 时的 `input/_enc`）经 `DriveEncryptedReader` 认证头部筛选最小密钥集合（严格排除仅历史 `output/_enc/` 与 `workflows-archived/_enc/` 使用的旧密钥；关闭后仍有密文时按需下发历史解密密钥；缺钥/坏头/活跃迁移/跨作用域全部 fail-closed，旧 X25519 隔离）；在 `api/app/gpu/colab.py` 实现受控 Jupyter WSS `stdin` 保密交付控制器 `StdinSecretDelivery`（绑定 `kernel_id`/`lease_id`/`execution_id`/`parent_header.msg_id`/`channel=stdin`/`password=True`/一次性随机挑战、限次 1、紧超时窗口、单次交付即清空内存引用、拒错配/重放/超时/密钥回显）；在 `api/app/gpu/mcp.py` 打包分发 `drive_crypto.py`（联动 `native_runtime.py` 拷贝至 `ROOT`）、强制禁止密钥进入 `payload`/`native_secrets`/启动代码、启动前在宿主 Python 自检 `cryptography`（独立于 ComfyUI venv）与校验 `runtime_worker` 协议版本（`DRIVE_ENCRYPTION_PROTOCOL_VERSION = 1` + `--drive-keys-fd`）、仅受信加密启动启用 `allow_stdin=True`（普通执行维持 `allow_stdin=False`）并在局部函数作用域内经 `os.pipe()` + `pass_fds` + `close_fds=True` 交付密钥；在 `api/app/gpu/runtime_worker.py` 增加 fail-closed `--drive-keys-fd` 匿名管道读取与协议/作用域/指纹校验；在 `api/app/gpu/native.py`、`api/app/gpu/native_external_adoption.py` 与 `mcp.py` 全面阻断 `execute_code`-only 后端与 `external_adopted` 外部接管实例开启加密会话；新增 `tests/gpu/test_drive_encryption_colab_bootstrap.py`（16 项单测含真实子进程匿名管道与零泄露审计） | `ruff check api tests` 全绿；`pytest` 18 套套件（含 `test_drive_encryption_colab_bootstrap.py`、`test_mcp_*`、`test_native_external_adoption.py`、`test_native_drive_sync.py`、`test_native_stop_drain.py`、`test_native_comfy.py`、`test_worker_roles.py` 及 Phase 0–2 全套加密回归）共 405 passed | 不适用 | 进入 Commit 3b（`runtime_worker.py` 进程隔离 `PR_SET_DUMPABLE`/`RLIMIT_CORE`、hydrate/sync/watchdog 匿名管道 FD 传递、失钥隔离与退租/VM 复用清理） |
| 2026-12-19 | Phase 3b（持钥进程隔离 + 匿名管道 FD 分发 + watchdog 租约保活/失钥隔离 + 退租/VM 复用纯净度门禁） | `2d05e38` | 在 `runtime_worker.py`、`native_drive_sync.py` 与 `native_runtime.py`（含 `WATCHDOG`）全部持钥进程入口实现 `harden_key_holding_process()`（读取密钥前强制启用 Linux `prctl(PR_SET_DUMPABLE, 0)` 与 `RLIMIT_CORE=(0, 0)` 禁内存转储，失败即阻断）；扩展 `_DriveEncryptionKeyHolder` 提供 `spawn_with_keys_pipe` / `run_with_keys_pipe` 专用匿名管道（显式 `pass_fds` + `close_fds=True` + 读后立即关闭 + `gc.collect()` 销毁局部引用），在 `native_runtime.py` 分别向 `hydrate`、`sync` 守护进程与 `watchdog` 交付密钥并落盘无密钥的 `drive-encryption-policy.json`（`0600`），启动完成后清除 worker 内存持钥引用；对 ComfyUI、`cloudflared`、模型准备、插件安装与 `worker._run` 强制 `close_fds=True` 杜绝任何密钥 FD 继承；`native_drive_sync.py` 接入 `--drive-keys-fd` 严格校验并在缺失时 fail-closed 拒走明文，且向 `sync-state.json` 写入 `args` 时剥离瞬时 `--drive-keys-fd`；`WATCHDOG` 实现租约绑定与过期/换租即清内存密钥、崩溃重启 `sync` 时重新走匿名管道、全部持钥进程丢失时写入 `sync-keys-lost.json` 并阻断明文重启与空闲销毁（联动 `EXTENSION` 上报 `drive_keys_lost`）；在 `mcp.py` 新增 `build_rekey_sync_code` / `rekey_native_sync` 与 `native.py` 新增 `recover_or_quarantine_lost_keys` 实现控制面重新鉴权取钥、失败自动转 `quarantined` 保护待同步数据；在 `runtime_worker.py` 增强 `run_teardown`（先排空再停持钥进程、保护失钥未同步工作区、清理失败启动残留持钥进程与 `enc-staging`）及 `verify_vm_purity`（新增 `workspace_clean_ok` 与 `key_holders_stopped_ok` 校验，未通过禁止 VM 复用）；新增 `tests/gpu/test_drive_encryption_worker_isolation.py`（7 项真实子进程与隔离验证测试） | `ruff check api tests` 全绿；`pytest` 19 套套件（含 `test_drive_encryption_worker_isolation.py` 7 passed、`test_drive_encryption_colab_bootstrap.py`、`test_auto_recovery.py`、`test_native_stop_drain.py`、`test_native_drive_sync.py`、`test_native_comfy.py`、`test_worker_roles.py` 及 Phase 0–2 回归）共 378 passed | 不适用 | 进入 Commit 3c（`native_drive_sync.py` & `native_drive_client.py`：`sync-queue.db` 事务升级、加密 hydrate 与零回传基线、`encrypted`/`ephemeral` 输入策略、密文暂存续传、`supersedes` 与冲突副本、停机排空） |
| 2026-12-19 | Phase 3c（`sync-queue.db` 事务升级 + 加密 hydrate/回填 + `encrypted`/`ephemeral` 输入策略 + 密文暂存续传、`supersedes` 冲突与排空） | `0d049ad` | 在 `api/app/gpu/native_drive_client.py` 补齐 `version` 默认字段、`download_range`（严格校验 206/Content-Range/拒意外全量 200 与短读）、`verify_file_scope` 与作用域/版本强校验的 `patch_existing_file`（联动 `upsert_by_file_id` 支持 `expected_version`）；在 `api/app/gpu/native_drive_sync.py` 保持顶层纯 stdlib 零第三方依赖（延迟导入 `drive_crypto`）并完成：① `sync-queue.db` 事务升级（`file_baselines` 拆分本地明文与远端密文/版本并回填旧行、`upload_jobs` 新增 `scope`/`policy_version`/`encrypted`/`key_id`/`remote_relpath`/`staged_cipher_path`/`cipher_md5`/`cipher_size`/`plain_sha256`/`supersedes_json`、旧未验证来源或策略不匹配任务转 `paused_review` 禁续传旧明文会话、新增 `hydrate_records` 与扩展 `input_backfill_queue`/`completed_uploads`、队列跨作用域 fail-closed）；② 加密 hydrate 与 §5.4 明密文共存合并（Range 读头认证 W/M/T、隔离旧 X25519/坏头/缺钥/大小写与 NFC-NFD 及保留目录重名冲突、`supersedes` 或字节一致自动合并、流式验解原子落盘、崩溃后经 `hydrate_records` 补齐基线、恢复未完成前禁扫描上传、首次无修改启动工作流回传为 `0`）；③ 输入策略：`encrypted` 按明文预算（512 MiB/2 GiB）并计入密文临时盘余量恢复与后台回填，`ephemeral` 跳过全部远端输入列举/恢复/回填/扫描/flush/旧队列重试并在停机排空后清理验证本地 `input/` 为空；④ 密文暂存于扫描树外 `enc-staging/`（`0700`/`0600`），先持久化预分配 ID/目标路径/密文摘要再上传；暂存丢失时先核查远端目标 ID，未落地则作废旧会话与偏移并重封装从 0 开始；输出仅写 `cgs_enc`/`cgs_cat`/`cgs_kid` 与 `<uuid>.cgsenc`（禁写原名/路径/旧 `st_*`）；PATCH 前校验作用域/父目录/远端版本，漂移时生成无 `.conflict-` 泄露的受保护冲突副本；首次在线修改旧明文新建密文并写入/延续 `supersedes`；关闭后保留已有密文加密态；`warmup/` 显式删除核验同路径旧明文（未确认返回 HTTP 409 防复活，确认 `trash_legacy` 且证明有效后联动软删）；排空遇 `paused_review` fail-closed；同步在 `tests/gpu/mock_drive_v3.py` 维护单调 `version` 并新增 `tests/gpu/test_native_drive_encrypted_sync.py`（8 项全场景测试） | `ruff check api tests` 全绿；`pytest` 16 套套件（含 `test_native_drive_encrypted_sync.py` 8 passed、`test_native_drive_sync.py`、`test_native_drive_client.py`、`test_drive_encryption_worker_isolation.py`、`test_drive_encryption_colab_bootstrap.py`、`test_native_stop_drain.py`、`test_auto_recovery.py`、`test_native_comfy.py`、`test_worker_roles.py` 及 Phase 0–2 回归）共 415 passed | 不适用（真机 SSH + CF 双通道随 Phase 5 Canary 执行） | Phase 3 离线实施与门禁全部通过；就绪进入 Phase 4（Commit 4a：从 `drive_outputs_governance.py` 抽取原子元数据迁移公共事务） |
| 2026-12-19 | Phase 4a（抽取原子元数据迁移公共事务 + 重定向链压缩 + 工作流偏好/绑定同步） | `e08dbd7` | 从 `api/app/gpu/drive_outputs_governance.py` 抽取不依赖 `native_offloaded_outputs` 的公共原子事务 `migrate_output_references_atomic(...)` 与提交后缓存/缩略图清理助手 `invalidate_migrated_references_caches(...)`（保留 `_migrate_output_metadata_atomic` 向后兼容封装并重构 `restore_offloaded_output_to_drive` 复用）：① 按规范无死锁锁序（`_FAVORITES_LOCK → _IMGBED_MAP_LOCK → attribution._LOCK → dispatch_lock → db_lock → BEGIN IMMEDIATE`）在单事务内原子迁移收藏（兼容 dict 与旧 list）、图床映射、归因（修复原代码未迁移主存储 `by_file_id` 的缺陷并兼容旧 `items`，且用富归因覆盖空 `png_scanned` 占位）、工作流与预设封面（`cover_asset_id`）；② 实现 `native_output_redirects` 写入与全量入向重定向链 1 跳压缩（含历史未压缩多跳链、非标准行 ID 原地更新及回环/自环清理）；③ 支持按 `drive_account_id` 严格隔离的工作流偏好键迁移、画布↔API 绑定（`bound_api_path`）、本地 warmup API 缓存（`file_id` 与路径）、捕获画布 API 缓存及归因 `workflow_key` 同步更新，以及同事务 `drive_workspace_entries` 原子 upsert/改名；④ 严格幂等可重入（重跑零重复记录、零多余版本递增，任一步失败整事务回滚，跨 owner 严格隔离）；新增 `tests/gpu/test_drive_metadata_migration.py`（8 项全场景测试） | `ruff check api tests` 全绿；`pytest` 11 套套件（含 `test_drive_metadata_migration.py` 8 passed、`test_drive_storage_governance.py`、`test_drive_encrypted_governance.py`、`test_drive_encrypted_vps.py`、`test_drive_encrypted_workspace.py`、`test_drive_encrypted_reader.py`、`test_drive_encryption_schema.py`、`test_drive_vault.py`、`test_drive_encryption_api.py`、`test_v051_audit_fixes.py`、`test_worker_roles.py`）共 105 passed | 不适用 | 进入 Commit 4b（`api/app/gpu/drive_encryption_migration.py`：预检、配额与磁盘保守估算、8 态单文件状态机、锁心跳与恢复） |
| 2026-12-19 | Phase 4b（`drive_encryption_migration.py` 预检、配额/磁盘门禁、8 态状态机、锁心跳与恢复） | `ed33afd` | 新增零 FastAPI 依赖的 `api/app/gpu/drive_encryption_migration.py`：① **直连 Drive 预检**（`create_migration_preview`）：不依赖画廊缓存直接枚举 §2 全部 6 类目录及非媒体附属文件（含 0 字节文件），并发 4 读头认证密文，识别保留目录重名、`supersedes` 替代旧版、共存冲突、缺钥与不可读文件及遗留空明文子目录；分页不完整/作用域不明/解密存在缺钥或损坏对象时禁止确认；按每文件未知头部上限保守估算额外云端空间，历史输入独立支持 `keep`/`encrypt`/`trash`（`trash` 须独立 `confirm_trash_history_input=true`）；② **启动与作业控制**（`start_migration_job`/`get_migration_job`/`list_migration_jobs`/`control_migration_job`）：强绑定 `preview_id`/`policy_version`/`Idempotency-Key`/有效期与范围（拒扩大范围），解密回滚强校验 `confirm_plaintext_exposure=true`，互斥校验阻断活跃会话/清理/迁移，支持 `pause`/`resume`/`retry-failed`/`cancel`，序列化严禁暴露 `upload_session_ref`；③ **8 态单文件状态机与锁心跳**（`run_migration_job`/`reclaim_stale_migration_jobs`/`pick_next_queued_migration_job_id`/`active_staging_job_ids`）：全局并发 1 逐文件推进 `pending → id_allocated → staged → uploaded → verified → metadata_migrated → source_trashed → done`，每次 Drive 写前续租任务租约与工作区写锁（失锁/配额不足/VPS 盘不足自动暂停且绝不自动清空回收站），预分配 ID + `encrypt_secret` 加密落库 `upload_session_ref` 支持 256 KiB 对齐 308 续传及尾块响应丢失对账，暂存丢失自动作废旧会话回退重封装，远端全量回读 SHA-256 + 密文头双重验解，调用 4a 原子事务切换关联与重定向压缩，原件仅 `trashed=true`（永不永久删除、源漂移/目标异常标冲突保原件、404 不视为成功），支持独立确认空目录复核后软删与 watchdog 僵死租约回收；新增 `tests/gpu/test_drive_encryption_migration.py`（7 项测试含 6 类全量 `encrypt→rekey→cgs_decrypt.py→decrypt` SHA-256 100% 校验与多检查点崩溃/续传/锁丢失恢复） | `ruff check api tests` 全绿；`pytest` 11 套套件（含 `test_drive_encryption_migration.py` 7 passed、`test_drive_metadata_migration.py` 8 passed、`test_drive_storage_governance.py`、`test_drive_encrypted_governance.py`、`test_drive_encrypted_vps.py`、`test_drive_encrypted_workspace.py`、`test_drive_encrypted_reader.py`、`test_drive_encryption_schema.py`、`test_drive_vault.py`、`test_drive_encryption_api.py`、`test_worker_roles.py`）共 98 passed | 不适用 | 进入 Commit 4c（补齐 `drive_encryption_routes.py` 迁移接口 + `worker.py` 后台执行 + `scheduler_watchdog.py` 僵死回收 + `local_storage.py` 暂存保护） |
| 2026-12-19 | Phase 4c（迁移 HTTP 接口 + `worker` 并发 1 后台执行 + `watchdog` 僵死回收 + `local_storage` 暂存保护） | `5004ff7` | 抽取零重依赖纯 SQL 助手 `api/app/gpu/drive_encryption_jobs_db.py`（确保 `watchdog`/`model-worker` 及空队列 `worker` 不引入 `PIL`/`fastapi`/`model_library`/`scheduler`/`drive_encryption_migration`）并为 `run_migration_job` 增加 `stopping` 优雅退出放回队列钩子；在 `api/app/drive_encryption_routes.py` 补齐 `POST /migrate/preview`、`POST /migrate/start`（强绑定 `Idempotency-Key` 与 `preview_id`，`decrypt` 回滚强制近期重认证 + `confirm_plaintext_exposure=true`）、作用域隔离的 `GET /migrate/jobs`、`GET /migrate/jobs/{job_id}` 与 `POST /migrate/jobs/{job_id}/{action}`（`pause`/`resume`/`retry-failed`/`cancel`），全响应携带 `Cache-Control: no-store` 且严禁暴露 `upload_session_ref`/`lease_token`；在 `api/app/worker.py` 增加独立 `drive_migration_pool`（`max_workers=1`）非阻塞执行迁移并支持 `SIGTERM` 优雅退出；在 `api/app/gpu/scheduler_watchdog.py` 接入 `reclaim_stale_migration_jobs(..., now_epoch=self.clock())` 回收过期租约；在 `api/app/local_storage.py` 的 `temp_and_orphans` 保护 `queued`/`running`/`paused` 在途迁移暂存目录与 `vault/`，仅在删除前二次复核并回收已终态/过宽限期孤儿暂存与空作用域目录；扩充 `tests/test_drive_encryption_api.py`、`tests/test_worker_roles.py`、`tests/test_local_storage_governance.py`（新增 4 项端到端与子进程角色隔离测试） | `ruff check api tests` 全绿；`pytest` 12 套套件（含 `test_drive_encryption_api.py`、`test_worker_roles.py`、`test_local_storage_governance.py`、`test_drive_encryption_migration.py`、`test_drive_metadata_migration.py`、`test_drive_storage_governance.py` 及 Phase 1–2 加密回归）共 111 passed | 不适用 | 进入 Commit 4d（前端迁移/换钥/回滚 UI 与全 8 检查点故障注入测试套件） |
| 2026-12-19 | Phase 4d（前端迁移/换钥/回滚 UI + 全 8 检查点故障注入测试套件） | `436bd8a` | 在 `web/src/lib/drive-encryption-api.ts` 补齐迁移类型、API 封装（`Idempotency-Key` + `cache: 'no-store'`）与门禁/进度纯函数（`canPreviewMigrationDirection`/`canStartMigrationFromPreview`/`migrationProgressPercent`/`formatMigrationBytes`）；新增 `web/src/components/DriveEncryptionMigration.tsx` 并集成至 `web/src/components/DriveEncryptionSettings.tsx`（存量 6 类迁移预览、历史 `input/` 保留/加密/独立授权移入回收站、配额与 VPS 盘余量展示、冲突/缺钥/不可读/遗留空目录单独勾选确认、实时轮询进度条与暂停/恢复/重试失败/取消、完成后剩余明文与回收站提示，以及可折叠高级操作区含密钥轮换重加密 `rekey` 与强制近期重认证 + 明文暴露二次确认的解密回滚 `decrypt`，零浏览器密钥存储）；新增 `web/tests/drive-encryption-migration.test.mjs`（3 项）；新增 `tests/gpu/test_drive_encryption_fault_injection.py`（19 项故障注入测试：覆盖全部 14 个 `before_*`/`after_*` 检查点进程崩溃 + `WatchdogScheduler` 租约回收恢复、Drive 409/429/网络超时/404 不视为删除成功、Drive 配额与 VPS 盘不足暂停且绝不清空回收站、工作区写锁丢失、源被外部修改/移动父目录保护原件并隔离单文件冲突、308 偏移续传/尾块响应丢失对账/本地暂存丢失作废旧会话重封装，以及 6 类全量 `encrypt → rekey → scripts/cgs_decrypt.py` 多版本恢复 → `decrypt` 100% SHA-256 与全关联/1 跳重定向链一致校验） | `ruff check api tests` 全绿；`pytest` 13 套套件共 130 passed；Web `test:contract` 全绿、`node --test tests/*.test.mjs` 317 passed、`npm --prefix web run build`（`tsc -b && vite build`）通过 | 19 项全检查点故障注入全绿（零数据丢失、零重复对象、零永久删除） | Phase 4 退出门禁全部通过；就绪进入 Phase 5（Canary 独立环境 9 步演练 + 1 GiB VPS 压测与发布收尾） |
| 2026-12-19 | Phase 5a（Canary 9 步真机演练 + Drive v3 `headRevisionId` 修复 + 1 GiB 硬上限混合压测） | `7c9ed1f` | 针对首次真实 Google Drive Canary 演练发现的 Drive v3 异步元数据计数自增误报 `TARGET_VERSION_DRIFT_BEFORE_TRASH` 缺陷，在 `drive_encryption_migration.py`、`drive_encrypted_reader.py`、`native_drive_client.py`、`native_outputs.py`、`drive_usage.py`、`native_workspace.py`、`drive_encryption_session.py` 统一引入 `headRevisionId`（存在时以 `headRevisionId` + 校验和/父目录/属性判定内容修订，缺失时平滑回退 `version`），同时修复 `mcp.py` / `native_runtime.py` 对历史无加密调用方关键字参数向后兼容并补齐 3 项回归单测 | `ruff check` 0 错误；全仓 `pytest` **1,885 passed (0 failed)**；Web `test:contract` + **317 unit tests** + `npm run build` 全绿 | 独立 Canary 9 步真机全通过（真实 Drive 7/7 迁移 + Native SSH/CF 真实 T4 双通道 0 回传 0 泄露 + v1→v2 轮换与 `cgs_decrypt.py` 7/7 SHA-256 一致 + 删库灾难恢复 + `decrypt` 8/8 回滚 + 生产 `native-comfy/` 1,525 项 **0 变化**）；1 GiB VPS 硬上限压测（`640m+288m+96m`，`swap=0`）稳态 `302.94 MiB`、峰值 `383.41 MiB`、临时盘 `12.00 MiB→0 B`、0 OOM、`27/27` 迁移 `0.58 MiB/s` | 进入 Commit 5b（规范状态更新、使用文档与离线恢复指南补齐及 §5–§6 实测数据归档） |
| 2026-12-19 | Phase 5b（文档、离线恢复指南与实测指标收尾） | 本提交 | 更新 `docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md` 为已实施验收状态并同步 API/修订校验说明；新增独立用户手册 `docs/DRIVE_CLIENT_SIDE_ENCRYPTION_RECOVERY.md`（覆盖 `scripts/cgs_decrypt.py` 离线依赖、`inspect`/`verify`/`decrypt` 多版本恢复、防覆盖与 `cgs_restore_manifest.json`、退出码分桶及 VPS 整机灾难恢复步骤）；补充 `docs/NATIVE_COMFYUI.md` 客户端加密章节与 `DRIVE_VAULT_DIR`/`DRIVE_ENCRYPTION_REAUTH_MAX_AGE_SECONDS` 环境变量说明并更新 `README.md` 文档索引；将 Phase 5a 真实 Canary 与 1 GiB VPS 实测数据回填至本文档 §1.1 / §3 / §5–§7 | 文档链接与 `cgs_decrypt.py` CLI 帮助/全套加密单测/离线验证通过 | 沿用 Commit 5a（`7c9ed1f`）最终镜像真机与 1 GiB 压测验收结论 | Phase 0–5 全部收口，验收遗留项清零；生产开关维持默认关闭，用户完成 `.key` 备份确认后可按需启用 |

---

## 7. 风险台账与阻塞决策记录

| 编号 | 风险 / 待决事项 | 影响阶段 | 缓解与兜底方案 | 当前状态 |
| :---: | :--- | :---: | :--- | :---: |
| R1 | Colab 代理 WSS 对 Jupyter `input_request`/`input_reply` 的消息帧格式、超时或缓冲行为存在非标准差异 | Phase 0c / Phase 3 | Phase 0c 已在真实 T4 验证：代理下发 JSON 文本帧、可接受 `_ws_pack_default` 二进制封装的 `input_reply`，首包往返 ~0.93s；连续建连偶发瞬时握手超时，Phase 3 须保留建连重试与紧超时窗口 | 已验证并缓解（2026-12-18） |
| R2 | 外部接管运行时（`0019`）与加密模式的交互边界 | Phase 3 | Phase 0c 已冻结策略：v1beta `execute_code`-only 后端与 `external_adopted`（共享 `uid=0` VM、无干净来源与独占清理证明）在加密模式下均默认 fail-closed 阻断启动 | 已在 Commit 3a 落地阻断（2026-12-19） |
| R3 | 1 GiB VPS 同时承载加密迁移、画廊冷索引与批量 ZIP 去元数据导致内存峰值超限 | Phase 2 / Phase 4 / Phase 5 | 严控读头并发 4、缩略图解码并发 1、迁移并发 1；ZIP 去元数据施加像素/大小/并发硬上限；Phase 5 在 `api=640m + worker=288m + watchdog=96m`（`swap=0`）硬顶下实测三容器合计峰值 `383.41 MiB`、稳态 `302.94 MiB`、临时盘峰值 `12.00 MiB→0 B`、零 OOM | 已通过 1 GiB 压测验证（2026-12-19） |
| R4 | Drive API 冷启动批量 Range 读头触发 429 限流 | Phase 2 / Phase 5 | 冷启动分批索引 + 并发上限 4（1 GiB 压测实测最大读头并发严格为 `4`）+ 指数退避（尊重 `Retry-After`）+ 按 `(scope_digest, file_id, remote_version)` 持久化版本索引缓存（缓存命中画廊 P95 `36.42 ms`），避免重启重复全量读头 | 已通过压测与真机验证（2026-12-19） |
| R5 | 历史环境中若残留旧 X25519 实验文件，可能与 `.cgsenc` v1 混淆 | Phase 0 / Phase 2 / Phase 4 | 识别魔数/版本/属性异常后一律隔离并展示明确原因，严禁按 v1 覆盖或当作明文读取/迁移 | 已在 Phase 0a / 2a 落地 |
