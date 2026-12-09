# v0.4.0 更新说明

`v0.4.0` 是一个包含大量新特性的里程碑版本，涵盖 **Native SSH 原生连接**、**创作提示词库 / PoseWear / Danbooru / Wildcards**、**自部署 Colab 图片提示词反推**、**创作产物可选 E2EE 端到端加密传输**、**CU 动态费率与双轴多维分析**、**OIDC 单点登录**、**多账号选号策略与凭据健康治理** 以及多项稳定性与安全加固。

> **升级提示**：本版本包含数据库结构变更（新增 `0010_reverse_stages` 与 `0011_studio_auth` 迁移）。升级前请务必备份数据库与 `.env`（切勿丢失 `ENCRYPTION_KEY`），启动新版本后需执行 `alembic upgrade head`。

---

## 核心新功能

### 1. 原生 ComfyUI：Native SSH 传输与连接设置
- 新增基于 Colab `/colab/ssh` 的 **Native SSH** 传输通道（全新部署默认启用，已有 Cloudflare Tunnel 配置平滑兼容），支持在网页「连接配置」中切换连接模式并执行免开机预检。
- 内部 worker / watchdog 中继隔离至独立内部端口，启用请求级 HMAC 签名与路由白名单；支持软排空、强制断开代际隔离，以及跨域名实例转移协同。
- 优化原生 ComfyUI 会话概览与资源监控布局，并修复原生 ComfyUI LayerStyle 的 OpenCV 环境归一化问题。

### 2. 创作工作台：提示词库、PoseWear、Danbooru、Wildcards 与编辑器升级
- 集成完整**提示词工具体系**：内置中英提示词库、**PoseWear** 动作/服饰/表情/光影场景词库、全量 **Danbooru 中英标签词典**、**Wildcards** 动态展开与输入框自动补全。
- 新增**双语标签胶囊编辑器**（支持权重调节、单标签静音/删除与一键整理）以及**增强预设选择器**（封面预览、收藏与改动检测）。
- 优化创作页桌面 2:3 布局；作品库与生成结果卡片新增「引用为参考图 / 反推提示词」分体按钮，并在当前工作流缺少图像输入口时主动提示。

### 3. 自部署 Colab 图片提示词反推
- 零商业视觉 API、宿主机零模型负担，全部推理在 Colab 侧完成；支持 **WD14 v3**、**JoyCaption Beta One** 与 **Qwen-VL** 模型。
- 支持**自然语言 Caption + Danbooru 标签双模式联动反推**、实时阶段耗时与 Drive 缓存下载进度上报、WD14 置信度零算力二次微调，以及去元数据的私密低清缩略图留存。
- 反推任务与冒烟测试接入**全局自动排队重试分配**，并展示动态小时费率标签。

### 4. 创作产物可选端到端加密传输（E2EE）
- 新增 Colab 创作任务产物回传的**可选 E2EE 端到端加密**通道，可在设置页按需启用与管理，保障产物传输链路隐私。

### 5. CU 动态费率、双轴面积图与多维下钻分析
- 新增基于历史结算账单自动计算的**动态 GPU 费率**与概览卡片，并在创作、原生 ComfyUI 与图片反推的算力规格选择器中联动展示。
- 每日 CU 趋势升级为**「CU 消耗 + 生图数量」双轴平滑面积图**，补齐所有鉴权模式下的原生 ComfyUI 生图计数与 Drive 输出历史追踪。
- 新增**按账号 / GPU 维度拆解**的多序列面积图对比与下钻分析视图。

### 6. 认证安全与设置中心重构
- 支持可选 **OIDC 单点登录（如 Authentik）**、Back-channel 退出注销、会话恢复以及可配置浏览器会话有效期（`STUDIO_SESSION_TTL_SECONDS`）。
- 「设置」页重构为响应式分类结构（账号与授权 / 算力与调度 / 通知与图床 / 存储与维护 / 外观与会话），并优化桌面布局与归档账号展示。
- 顶栏 GPU 状态浮窗升级为**多实例实时状态卡片**。

### 7. 多账号治理、模型下载优先级与工作流检查器
- **OAuth 凭据健康治理与故障摘流**：精细区分配置错误与令牌吊销，自动摘流失效账号并由健康备号接管，支持一键换号迁移。
- **多账号选号策略**：跨 GPU 申请与模型传输入口支持智能调度、轮询、余额最多、空闲优先四种策略。
- **热配置模型下载源优先级**：支持在设置中即时切换云盘优先（`drive_first`）或外链优先（`external_first`），统一生效于原生、创作与反推场景。
- **工作流检查器弹窗**：支持查看节点图与缺失模型依赖，并一键移交模型库补齐。

---

## 安全与稳定性修复

- 加固任务准入控制、Wildcards 展开限制、E2EE 传输校验与 CU 账本核对边界。
- 完善创建重试围栏、运行中状态持久化、Drive 完整性校验失败即止损（fail-closed）与输入清理机制。
- 修复工作流节点图预览裁剪、依赖移交死锁、标签胶囊按钮悬停样式覆盖及移动端账号卡片横向溢出等问题。

---

## 升级方式

### Docker Compose 云端镜像升级（推荐）

1. 先按 README 说明备份 `studio-data` 数据卷与 `.env`。
2. 在 `.env` 中将 `STUDIO_IMAGE` 更新为 `ghcr.io/naoya666/colab-comfy-studio:v0.4.0`（如使用默认 `docker-compose.example.yml`，请同步更新本地 `docker-compose.yml`）。
3. 拉取镜像、重启并执行数据库迁移：

```bash
docker compose pull
docker compose up -d --no-build
docker compose exec api alembic upgrade head
```

### 源码构建升级

```bash
git pull
docker compose up -d --build
docker compose exec api alembic upgrade head
```
