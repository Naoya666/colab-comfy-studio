# GitHub 维护与版本发布说明

如果你 Fork 或克隆了本仓库自己改代码，发布新版本时请注意以下几点：

## 1. 千万别把私密文件提交上去

提交代码前先用 `git status` 看一眼，确保以下内容**绝对不会**进入 Git：
- `.env` 及任何备份配置文件
- `data/` 目录（含 SQLite 数据库和本地素材）
- Google OAuth 客户端 JSON 文件、令牌或日志

## 2. 版本号与发布前检查

正式打 Tag 发布新版本前，请同步完成以下检查：
- 同步更新版本号：
  - `api/app/__init__.py`
  - `pyproject.toml`
  - `packages/studio-client/pyproject.toml`（及 `packages/studio-client/src/colab_studio_client/__init__.py`）
  - `web/package.json`（及 `web/package-lock.json`、`uv.lock`）
- 正式发布分支/Tag 提交中，将 `docker-compose.example.yml`（本地 `docker-compose.yml` 不入库，改它不算版本变更）与文档中的推荐镜像固定到与该候选提交对应的版本 Tag（如 `ghcr.io/naoya666/colab-comfy-studio:v<版本号>`）或不可变镜像摘要，避免正式安装跟随 `:latest` 开发分支滚动。
- 从最终候选提交重新生成并校验源码清单 `SOURCE_MANIFEST.sha256`：
  ```bash
  git ls-files -z | grep -zv '^SOURCE_MANIFEST\.sha256$' | LC_ALL=C sort -z | xargs -0 sha256sum > SOURCE_MANIFEST.sha256
  sha256sum -c SOURCE_MANIFEST.sha256
  ```

注意区分 **程序版本号**（如 `0.4.3`）与单个 **工作流模板版本号**（如 H3 ref2v 的 `1.4.0`），避免混淆。

## 3. 本地检查命令

推送前建议跑一遍测试、依赖审计、离线验收和构建（`verify_offline.py` 默认将日志、审计报告与截图写入被 `.gitignore` 忽略的 `artifacts/offline-evidence/`，不会改写纳入 `SOURCE_MANIFEST.sha256` 的历史基线文件）：

```bash
uv run pytest -q
uv run ruff check api tests
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
uv run python scripts/verify_offline.py
sha256sum -c SOURCE_MANIFEST.sha256
git diff --check
```
