# Google Drive 客户端加密离线恢复与容灾指南（`scripts/cgs_decrypt.py`）

本文说明如何在**不依赖 Colab GPU Studio 服务、网络、数据库或 Google Drive 凭据**的前提下，仅凭 `.key` 密钥备份文件与从 Google Drive 下载的 `.cgsenc` 密文文件，使用单文件工具 [scripts/cgs_decrypt.py](../scripts/cgs_decrypt.py) 完成检视、完整性校验与明文恢复，并附带 VPS 整机灾难恢复步骤。

> **相关文档**：[设计规范（`.cgsenc` v1）](specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md) · [原生 ComfyUI 指南](NATIVE_COMFYUI.md) · [实施与验收记录](specs/DRIVE_CLIENT_SIDE_ENCRYPTION_IMPLEMENTATION.md)

---

## 1. 运行前提与文件准备

### 1.1 依赖要求

- **Python 3.11+**
- **`cryptography`**（推荐与本仓库一致的 `cryptography>=50,<52`，安装命令见下）
- `scripts/cgs_decrypt.py` 为**完全自包含的单文件脚本**，可直接复制到任意离线机器运行，不导入仓库中的 `api/` 模块。

```bash
# 如在本仓库虚拟环境中直接运行：
uv run python scripts/cgs_decrypt.py --help

# 如在独立离线机器上运行（仅需脚本本体 + cryptography）：
python3 -m venv .venv-decrypt
.venv-decrypt/bin/pip install "cryptography>=50,<52"
.venv-decrypt/bin/python cgs_decrypt.py --help
```

### 1.2 密钥备份文件（`CGS-VAULT-KEY-1`）

在 Studio **「设置 → 存储与维护 → Google Drive 客户端加密」** 生成或轮换主密钥时，系统会一次性下载独立的 `.key` JSON 文件：

```json
{
  "format": "CGS-VAULT-KEY-1",
  "key_id": "2c72481f53d63ca878a8a8d0eba7916c",
  "key": "<32 字节原始主密钥的无填充 Base64url>"
}
```

- **多版本恢复**：若历史曾执行过密钥轮换（例如 `v1.key`、`v2.key`），可重复传入多个 `--key-file`，脚本会自动校验每个文件的 `key_id` 指纹并按容器头指纹自动匹配。
- **安全红线**：
  - `.key` 包含明文主密钥，请与 `.cgsenc` 密文**分开离线保存**（例如密码管理器或离线加密介质），**严禁上传至受保护的 Google Drive**；
  - `scripts/cgs_decrypt.py` **不接受**通过命令行参数直接传入明文密钥，防止泄露到 shell 历史与进程列表；
  - 若所有备份均丢失，对应 `key_id` 的密文在密码学上**不可恢复**。

### 1.3 从 Google Drive 获取密文文件

从 Google Drive 网页端或 Google Takeout 下载以下受管目录中的 `.cgsenc` 文件到本地任意目录（例如 `./downloaded/`），无需保持 Drive 上的原始目录结构，恢复路径完全由容器内已认证的加密元数据决定：

```text
AI-Studio/<owner>/<NATIVE_DRIVE_SUBDIR>/
  output/_enc/YYYY-MM/*.cgsenc       # 作品与附属文本/JSON
  user/_enc_workflows/*.cgsenc       # 画布工作流
  workflows-archived/_enc/*.cgsenc   # 归档工作流
  warmup/_enc/*.cgsenc               # API / 绑定 / 混合工作流
  input/_enc/*.cgsenc                # 参考图与输入素材
  user/_enc/*.cgsenc                 # 用户配置、模板与快照
```

---

## 2. 常用命令与恢复目录映射

工具提供三个子命令：`inspect`、`verify`、`decrypt`，均支持 `--json` 输出机器可读摘要。

### 2.1 `inspect`：检视密文头与所需密钥指纹

仅读取并认证 64 字节固定头与加密元数据（**不校验正文分块**），适合在准备密钥或排查 `missing_key` 时快速盘点目录内容：

```bash
# 不传 --key-file 时可盘点各密文所需的 key_id（状态显示为 missing_key）
python3 scripts/cgs_decrypt.py inspect --input ./downloaded/

# 传入一个或多个密钥文件以解密并认证头部元数据（类别、原始相对路径、明文大小）
python3 scripts/cgs_decrypt.py inspect \
  --key-file ./keys/v2.key \
  --key-file ./keys/v1.key \
  --input ./downloaded/
```

> **提示**：`inspect` 仅验证头部与元数据认证标签，不会宣称正文完整；完整校验请使用 `verify` 或 `decrypt`。

### 2.2 `verify`：全量流式验解（不落盘）

对每个 `.cgsenc` 执行完整流式解密校验（固定头 + `W`/`M`/`T` 标签 + 全部 64 KiB 分块 AEAD 标签 + 总长度 `L` + `plain_sha256`），**不写出任何明文文件**，适合离线演练备份可用性：

```bash
python3 scripts/cgs_decrypt.py verify \
  --key-file ./keys/v2.key \
  --key-file ./keys/v1.key \
  --input ./downloaded/
```

### 2.3 `decrypt`：完整验解并原子恢复明文目录树

完整通过所有认证与 `SHA-256` 校验后，将文件通过同目录临时文件原子发布到 `--output` 下对应的明文类别根目录：

```bash
python3 scripts/cgs_decrypt.py decrypt \
  --key-file ./keys/v2.key \
  --key-file ./keys/v1.key \
  --input ./downloaded/ \
  --output ./restored/
```

恢复后的目录布局严格对应规范 §2.1：

| 容器类别 (`cat`) | 恢复目标根目录（相对于 `--output`） | 说明 |
| :--- | :--- | :--- |
| `output` | `output/` | 原生图片、视频与附属 JSON/文本 |
| `workflow` | `user/default/workflows/` | ComfyUI 画布工作流及子目录 |
| `archived` | `workflows-archived/` | 离线工作区归档工作流 |
| `warmup` | `warmup/` | API 工作流、绑定图与混合工作流 |
| `input` | `input/` | 参考图与上传素材 |
| `user` | `user/` | ComfyUI 模板、前端配置与快照 |

如需供脚本进一步解析（例如批量核对 `SHA-256` 或统计缺钥指纹），可追加 `--json`：

```bash
python3 scripts/cgs_decrypt.py decrypt \
  --key-file ./keys/v2.key \
  --key-file ./keys/v1.key \
  --input ./downloaded/ \
  --output ./restored/ \
  --json > restore_report.json
```

---

## 3. 安全保护、重名处理与退出码说明

### 3.1 防覆盖与路径安全

- **零静默覆盖**：若 `--output` 目标路径已存在同名文件（含大小写或 Unicode NFC/NFD 规范化碰撞），绝不覆盖已有文件；
- **同路径多份作品保留**：当输入集合中多个密文对应同一逻辑路径（例如不同时间产出的同名作品）时，工具会保留全部数据，为后续副本附加确定性后缀（状态 `renamed_duplicate`），并在 `--output` 根目录原子写入对照清单 `cgs_restore_manifest.json`；
- **严格路径边界**：拒绝绝对路径、Windows 盘符、反斜杠、空路径段、`.`/`..`、控制字符、类别越界及符号链接（输入或输出路径链中含符号链接时直接拒绝并计入 `conflicts`）；
- **无半成品残留**：验解中途任何分块标签或总长度/`SHA-256` 校验失败时立即删除临时文件，绝不将未通过校验的数据发布到目标路径。

### 3.2 退出码与状态分桶

| 退出码 | 含义 |
| :---: | :--- |
| `0` | 全部输入文件均通过对应操作（允许 `ok` 与已写入 `cgs_restore_manifest.json` 的 `renamed_duplicates`），且所有失败/异常分桶均为 `0` |
| `1` | 至少存在一个 `missing_key`、`corrupt`、`unsupported_version`、`legacy_x25519` 或 `conflicts` 项；已通过的文件仍会完成处理并汇总报告 |
| `2` | 命令行参数错误、缺少必填 `--key-file`、`.key` 文件格式非法/指纹冲突、或输入/输出根目录不可用 |

各分桶状态含义：

- `ok_header` / `verified` / `decrypted`：对应子命令校验或恢复成功；
- `renamed_duplicate`：逻辑路径冲突但数据完整，已按确定性后缀保留并记入 `cgs_restore_manifest.json`；
- `missing_key`：未提供容器头 `key_id` 对应的 `.key` 文件（摘要中会给出缺失的 32 位十六进制 `key_id`）；
- `corrupt`：魔数/固定头非法、长度截断/尾随字节、AEAD 认证失败或明文 `SHA-256` 不匹配；
- `unsupported_version`：魔数为 `CGSENC` 但容器版本号超出当前工具支持范围（v1）；
- `legacy_x25519`：检测到未发布的历史 `x25519-aes256gcm-v1` 实验密文，隔离跳过不覆盖；
- `conflict`：符号链接、目标已存在冲突或非法路径等文件系统安全冲突。

---

## 4. VPS 整机灾难恢复（新建实例重建视图）

当 VPS 宿主机、本地数据库与缓存全部丢失，但 Google Drive 密文与离线 `.key` 备份完好时，可按以下步骤恢复 Studio 服务：

1. **部署新实例并重新授权 Drive**：完成新 VPS 部署、登录账号，并在「设置 → 账号与授权」重新绑定原 Google Drive 账号，确认 `NATIVE_DRIVE_SUBDIR`（默认 `native-comfy`）与原作用域一致。
2. **保持加密关闭先导入历史 `.key`**：进入 **「设置 → 存储与维护 → Google Drive 客户端加密」**，完成本人近期重认证后，通过 **「导入已有备份密钥」** 依次导入所有相关版本的 `.key` 文件（`v1.key`、`v2.key` 等）。导入仅校验并写入 `${DATA_DIR}/vault/<scope_digest>/drive-vault.json`（`0700`/`0600`），不会自动开启写入或替换活动密钥。
3. **只读核对重建结果**：打开 **「作品」** 与 **「资产 → 工作流」**，触发扫描后即可仅凭 Drive 密文与已认证头部自动重建画廊索引、缩略图缓存及画布/归档/`warmup` 三类工作流视图，核对无 `missing_key` 或异常冲突。
4. **显式确认活动密钥并恢复写入**：确认无误后，在设置页选定活动密钥版本（按需确认备份）并开启客户端加密开关，或继续保持只读/双读后执行 `decrypt` 回滚。

> **关于 Studio 业务元数据**：仅凭 `.key` + `.cgsenc` 可 100% 恢复全部受保护文件内容与原始目录结构（以及内嵌在密文元数据中的作品归因）；而作品收藏、旧 `file_id` 重定向表、图床映射、工作流偏好与未内嵌归因保存在 Studio 数据库中，需配合 [scripts/backup.py](../scripts/backup.py) / [scripts/restore.py](../scripts/restore.py) 的定期备份一并恢复。
