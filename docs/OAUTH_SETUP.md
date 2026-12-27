# Google Colab 与 Drive 授权配置指南

本项目不会内置任何人的 Google 账号或令牌。为了同时兼顾 **「纯自用账号」**、**「第三方交付 CU（Colab CLI）+ 自有 Drive」** 以及 **「原生 ComfyUI 官方 REST API 额外抢卡通道」** 三种场景，Studio 在同一账号下将凭据拆分为三个独立槽位：

- **Colab CLI（基础算力底座 · 必选）**：通过网页内置的 **Colab CLI 授权（推荐）** 完成，负责实时 CU 余额采样、熔断保护与 CLI 隧道抢卡，免开 GCP Colaboratory API、免安装命令行、自动处理最小权限与加密入库。
- **官方 REST API（额外抢卡通道 · 可选附加）**：基于自建 GCP **Web OAuth 应用**（需启用 **Colaboratory API**），作为同账号的独立官方开卡入口，供原生 ComfyUI 显式切换使用（强校验与 CLI 底座为同一 Google 主体，防止串号）。
- **Google Drive 存储（模型库与持久化必需）**：统一通过自建 **Google Web OAuth 应用** 授权（启用 **Google Drive API**，申请最小权限 `drive.file`）。多个 Colab 算力号可以通过「Drive 存储来源」共用同一个 Drive 主账号。

> **为什么即使纯自用也建议 Drive 独立使用自己的 Web OAuth 应用？**
> Google Drive 的 `drive.file` 权限是按 **OAuth Client ID 隔离可见性** 的——不同客户端创建的文件互不可见。将模型库、自定义节点与原生输出固定在自己可控的 Web OAuth 应用下，以后无论切换或增删多少个 Colab 算力号，都永远不会丢失已有模型与缓存。

---

## 第一步：连接 Colab CLI 基础算力底座（推荐 · 必选）

官方 Docker 镜像与 Python 3.12+ 运行环境已内置 `google-colab-cli` 客户端定义（源码不硬编码任何密钥）。在网页端 2 步即可完成授权：

1. 登录 Studio → 进入 **设置 → 账号与授权**，点击 **新增账号**（例如命名 `Colab算力号` 或 `主账号`）。
2. 在该账号卡片中点击 **「Colab CLI 授权」** 打开向导，系统会自动生成一条 30 分钟有效的 Google 授权链接（刷新或切页不会丢失会话）：
   - **纯自用**：点击 **「新窗口打开」**，登录自己的 Google 账号并确认授权，复制页面显示的 `4/0A...` 授权码。
   - **第三方 / 异地交付 CU**：点击 **「复制授权链接」** 发送给交付方，等待对方在浏览器完成登录并将 `4/0A...` 授权码发回给你。
3. 将授权码粘贴回向导第 2 步的输入框，点击 **「提交授权码并连接」**。
4. 后端会直接换取刷新令牌、使用 `.env` 中的 `ENCRYPTION_KEY` 加密存库，并自动探测一次实时 CU 余额与可用 GPU 规格。

**相比手工在宿主机终端运行 `google-colab-cli` 的优势**：
- **零环境折腾**：无需手动安装 `uv`、`google-colab-cli` 或 `keyrings.alt`，不产生宿主机明文 keyring 文件；
- **零 `Scope has changed` 报错**：向导从源头仅请求 Colab 最小必要权限（`openid`、`userinfo.profile`、`userinfo.email`、`colaboratory`），**不请求** `drive.file` 与 `cloud-platform`，交付方无需手动取消勾选、更安心；
- **输错可重试、不断线**：PKCE 会话持久化在数据库 30 分钟，手滑贴错授权码可直接修正重试，不必反复麻烦对方重开链接；
- **支持复用已有凭据**：若本机或别处已有 `google-colab-cli` 导出的凭据 JSON（含 `refresh_token`），可在向导底部展开 **「已有现成 Colab CLI 凭据 JSON 或 Refresh Token？直接导入」** 校验入库。

---

## 第二步：配置自建 Google Web OAuth 应用（Drive 存储与官方 REST API 抢卡通道共用）

同一个自建 Web OAuth 应用可同时服务于 **Google Drive 存储**（必填，只需给一个主账号授权，其余算力号可直接复用）与 **原生 ComfyUI 官方 REST API 抢卡通道**（可选附加）。

### 1. 在 Google Cloud 创建 Web OAuth 客户端 JSON

1. 打开 [Google Cloud Console](https://console.cloud.google.com/)，新建或选择一个个人项目。
2. 在“API 和服务 → 库”中，搜索并启用：
   - **Google Drive API**（模型库与作品持久化必填）
   - **Colaboratory API**（如需在原生 ComfyUI 启用官方 REST API 抢卡通道时必填；未启用时探活会返回 `COLAB_REST_API_DISABLED` 并附带直跳启用链接）
3. 进入“Google Auth Platform / OAuth 同意屏幕”：
   - 受众选“外部”；若处于“测试（Testing）”模式，务必把自己的 Google 邮箱加入 **测试用户（Test users）** 列表。
   - 在数据访问权限（Scopes）中添加：
     - `https://www.googleapis.com/auth/drive.file`（仅允许访问本站创建的缓存目录与作品，不扫描网盘中其他文件）
     - `https://www.googleapis.com/auth/colaboratory`（官方 REST API 抢卡通道使用）
4. 进入“客户端（Clients）”创建凭据，类型必须选 **Web 应用（Web application）**：
   - **已获授权的 JavaScript 来源**：填你的网站地址，例如 `https://studio.example.com`（本地测试填 `http://127.0.0.1:8788`）
   - **已获授权的重定向 URI**：必须精确填写 `https://studio.example.com/api/gpu/auth/google/callback`（把域名换成你实际配置的 `SITE_URL`）
5. 创建完成后，下载客户端 **JSON 文件**。

### 2. 在网页导入 JSON 并完成 Drive / 官方 REST API 授权

1. 登录 Studio → **设置 → 账号与授权**，展开底部的 **「Google Web OAuth 应用配置（Drive 存储与官方 REST API 抢卡通道共用）」**。
2. 上传刚才下载的 Web 客户端 JSON，勾选确认并保存（Client Secret 会用 `.env` 中的 `ENCRYPTION_KEY` 加密存库，前端不回显；保存或更换 Web 客户端不会影响已授权的 Colab CLI 算力底座凭据）。
3. **授权 Google Drive**：在账号卡片或配置弹窗中点击 **「授权独立 Drive」**，支持新窗口打开、跨设备复制链接或手动粘贴回调链接完成授权。其余算力号可在 **「Drive 存储来源」** 中选择复用该主账号。
4. **可选绑定官方 REST API 抢卡通道**：在已完成 **Colab CLI 基础底座** 授权的算力号卡片中，找到 **「官方 REST API」** 栏点击 **「绑定 REST API」**，使用与 CLI 底座**完全相同的 Google 账号**登录授权（后端会强校验不可变 `google_sub` 一致，防止串号），完成后会自动执行零配额只读探活（`subscription` + `runtimespecs`）。

> **备用方式**：也可将 `GPU_GOOGLE_CLIENT_ID`、`GPU_GOOGLE_CLIENT_SECRET` 直接写入 `.env` 再重启容器。

### 3. 原生 ComfyUI 双通道与独立抢卡设置

- 在 **原生 ComfyUI** 启动页可显式切换 **「Colab CLI 隧道（默认）」** 或 **「官方 REST API」**：CLI 失败不会静默切 REST，REST 失败也不会静默切 CLI。
- **官方 REST API 通道**严格**锁定所选 GPU 规格，不做升/降配**；可在 **设置 → 算力与调度 → 自动排队抢卡** 的 **「官方 REST API 抢卡与配额设置」** 页签（或原生启动页内嵌的「REST 抢卡配置」）独立配置发包最小间隔、单次/单号预算、防突刺阈值与可选本地 4h/24h 软上限。

---

## 第三步：开启真实 GPU 与 CU 熔断保护

授权完成后，默认仍保持关闭真实 GPU 防止误操作。确认准备就绪后，编辑服务器的 `.env`：

```ini
GPU_REAL_ENABLED=1
GPU_STORAGE=drive
STUDIO_TIMEZONE=Asia/Shanghai
```

重启服务后：
1. 进入 **算力** 页，点击 **检查可用 GPU** 确认可申请的显卡规格；
2. 在 **CU 熔断保护** 中按需设置 **今日总上限（温和熔断）** 与 **余额底线（强制熔断）**（今日扣费按工作台本地自然日切日，配置持久化至数据库）；
3. 随后即可在 **「资产 → 工作流」** 导入内置预设工作流或本地 JSON/PNG，并在 **「原生 ComfyUI」** 启动 GPU 会话开始创作。

---

## 安全与运维提示

- **单独解绑官方 REST API 不会连坐同项目 Drive**：由于 `colab_rest` 与 `drive` 共用同一 GCP Web OAuth 应用，单独解绑 `colab_rest` 时**默认仅清除本地凭据（`revoke_remote=false`）**；若显式勾选远端项目级撤销，前端会弹出二次确认并提醒将同时失效同 GCP 项目下的 Drive 授权。
- **解绑/删除 Colab CLI 账号不会误作废远端令牌**：在账号卡片点击「解除授权」或「删除账号」时，对于 Colab CLI 凭据，**「同时向 Google 远端吊销令牌」默认不勾选**（仅清除本站加密记录），避免误将第三方交付或本机仍在复用的 CLI 凭据在 Google 侧吊销。
- **本机非 Docker 部署要求**：网页内置的 Colab CLI 授权向导依赖 `google-colab-cli`（需 **Python 3.12+**）；使用官方 Docker 镜像（`python:3.12-slim`）或 `uv sync`（Python 3.12）即可开箱即用。如在 Python 3.11 环境运行，仍可通过向导底部的「直接导入 CLI 凭据 JSON」或设置 `GPU_COLAB_CLI_CLIENT_ID` / `GPU_COLAB_CLI_CLIENT_SECRET` 环境变量启用。
