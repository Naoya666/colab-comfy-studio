# Danbooru 中英标签词典数据说明

本目录包含前端按需懒加载的 Danbooru 标签中英对照静态词典 `danbooru-tags-zh.json`。

## 数据来源与许可

- **基准词表（WD14 v3 `selected_tags.csv`）**
  - 仓库：`SmilingWolf/wd-swinv2-tagger-v3`
  - 锁定 Revision：`627aef95638667ddcaa3ac8ae625e88ea5b02f51`
  - 文件 SHA-256：`298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217`
- **中文翻译词源**
  - 仓库：`https://github.com/amenorira/danbooru-tags-data-zh`
  - 锁定 Commit SHA：`f0d42acfb101688977439f81ecd9f84dc4c253f4`
  - 开源许可证：`MIT`（允许修改与再分发）
  - 原始文件校验：
    - `tags/general.csv` SHA-256：`276b729393ba0dc14ab76ca5e3d79e68bfb5b4eebc524457356159beecd9474e`
    - `tags/character.csv` SHA-256：`bf6dce546210f9ed3f46c3875d5532d2ecdca412de616cc172c4445b0cf8499c`

## 可复现构建命令

```bash
python3 scripts/build_danbooru_tag_dict.py
```

如需离线复现，可通过 `--selected-tags`、`--general-csv`、`--character-csv` 传入本地已校验文件。

## 统计摘要

- 基准标签总数（`category in {0, 4}`）：`10,857`
- 总命中数：`10,449 / 10,857`（`96.24%`）
- 通用标签（`category == 0`）：`7,800 / 8,106`（`96.23%`）
- 高频通用标签 Top 2000：`1,949 / 2,000`（`97.45%`，验收门禁 ≥ 90%）
- 角色标签（`category == 4`）：`2,649 / 2,751`（`96.29%`）
- 产物体积：`353,892 B` 原始 JSON / `140,071 B`（`136.8 KB`）gzip（验收门禁 ≤ 180 KB）
