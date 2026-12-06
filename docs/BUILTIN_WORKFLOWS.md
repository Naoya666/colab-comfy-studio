# 内置工作流说明

仓库里自带了 8 套已经调好参数和节点连接的真实工作流模板（位于 `api/app/gpu/templates/builtin/`）。你可以直接拿来用，不用自己从零拼 ComfyUI 节点。

## 1. 包含哪 8 套工作流？

| 模板文件 | 工作流名称 | 版本 | 推荐显卡 | 特点说明 |
|---|---|---|---|---|
| `krea2-moss-dual-t2i-1.0.0.json` | Krea-2 + MOSS 双采 (原模版) | 1.0.0 | T4 HighRAM | 先用 Krea-2 Turbo 快速铺构图，再用 MOSS 0.36 降噪精修细节 |
| `krea2-moss-dual-t2i-1.1.1.json` | Krea-2 + MOSS 双采 (胶片精修版) | 1.1.1 | T4 HighRAM | 串联 4 个公开可下载的胶片与 MJ 质感 LoRA（胶片 2、写实引擎、影视柔光、风格滤镜），权重随任务从 Hugging Face 拉取 |
| `moss-image-sft-t2i-1.0.0.json` | MOSS 单图 | 1.0.0 | T4 | OpenMOSS SFT (int8) 标准文生图 |
| `minimax-h3-i2v-1.1.0.json` | MiniMax H3 首尾帧视频 | 1.1.0 | L4 | 上传首帧（可加尾帧）生成带原生声音的短视频，挂了 8 步加速 LoRA |
| `minimax-h3-ref2v-1.4.0.json` | MiniMax H3 多参考图视频 | 1.4.0 | L4 | 最多垫 6 张参考图锁角色/画风生成有声视频，功能最全（见下） |
| `upscale-fast-1.0.0.json` | 极速像素超分（写实 / 二次元） | 1.0.0 | T4 | 4 款公开 `.safetensors` 超分模型（`4x-UltraSharp` / `RealESRGAN_x4plus` / `4xNomos8kSC` / 二次元专用 `4x-AnimeSharp`）按需下载，支持 1x–4x 倍率或锁定 2K–6K 最长边，默认无损原图直传 |
| `moss-image-refine-1.0.0.json` | MOSS-Image AI 超分精修 | 1.0.0 | L4（可升 A100） | 复用内置 MOSS-Image SFT（int8）权重 + 可选写实/二次元前置超分 + 分块 VAE + LAB 锁色，通过总像素（0.5–16 MP）灵活适配 L4/A100 |
| `seedvr2-upscale-1.0.0.json` | SeedVR2 扩散超分修复（免提示词） | 1.0.0 | L4（3B 可用 T4，7B 推荐 L4/A100） | ComfyUI v0.46 原生核心节点单步扩散修复，支持 `3B` / `7B` / `7B Sharp` 按需下载与 1x–4x / 2K–4K 灵活输出 |

### Krea2 胶片精修：为什么内置只带 4 个 LoRA

1.1.0 曾把 7 个 LoRA 全串进图里，但仓库并不分发这 7 份权重，任务一开始就报
`LoRA 文件没有随任务下发`（而且此时 Colab 运行时已经分配，白烧配额）。1.1.1 起只内置能公开下载的 4 个：

| LoRA | 来源 |
|---|---|
| `KR2-电影胶片2-TJFilmStyleKrea2_V2` | Hugging Face `Alex995647/loras-krea-2` |
| `realism_engine_krea2_v3.1_new` | Hugging Face `yufusoft/realism_engine_krea2_v3.1` |
| `krea2-Cc-MJ-影视柔光` / `krea2-Cc-MJ-风格滤镜` | Hugging Face `RunningHubAI/rh-krea2-cc-mj-lora` |

另外 3 个作者私有 LoRA（`Krea_2_zidiusArt_Melancholy`、`feverdream-epoch-07`、`TJFilmMoss_V1`）不在本仓库分发，可自行取得：

- 作者整合包（含全部 7 个 LoRA 与对应 custom nodes）：<https://pan.quark.cn/s/695385ff7182>
- C 站：TJFilm Style（含 `TJFilmMoss_V1`）<https://civitai.com/models/2840370>；Fever Dream Mood（含 `feverdream-epoch-07`）<https://civitai.com/models/2675439>；zidius 的 Melancholy（C 站为 ZImageTurbo 版）<https://civitai.com/models/2334593>

想用满 7 个 LoRA 的图，参考 `workflows/krea2-moss-dual-t2i/1.2.0/`（原生 ComfyUI API 图 + 权重清单），把它们放进自己 ComfyUI 的 `models/loras/` 后手动挂载。

### H3 多参考图 (`1.4.0`) 网页可选配置

这套工作流专门针对二次元/CG 和日常视频做了整合，在网页上可以直接点选切换：

- **5 种采样模式**：
  - `快速 4步`：4-step v0.1 Turbo LoRA，最省 CU
  - `快速 8步 v1.1`（默认推荐）：新版 8-step v1.1 768p Turbo LoRA，五官和肢体比 4 步稳得多
  - `4步+精修` / `8步 v1.1+精修`：一采跑完后，经过 3D 潜空间放大 `1.2x` 再做 8 步二采精修，画面明显更清晰
  - `高质量 20步`：不用加速 LoRA，原模直采 20 步
- **2 种视频 VAE 切换**：
  - `二次元/CG 无缝 VAE`（默认推荐）：专门改善原版 VAE 解码二次元画面容易脸红、色块抖动和网格纹的问题
  - `官方原版 VAE`：随时可切回原版对比
- **内置精选 SFW LoRA 库**：代码里配好了动作自然修复、运镜控制、2D 动漫风格锁定滑块、CG 动态壁纸等 LoRA（每次最多叠加 3 个），也可以在网页上传你自己的 `.safetensors` LoRA 到 Google Drive。

## 2. 为什么刚装好是“草稿”状态？

你第一次登录网页点开“工作流”标签页时，这 4 套工作流会自动注册进去，但状态都是 **草稿（Draft）**，对应的真实模型也是 **未启用（Disabled）**。

这样设计是为了安全：
- 防止有人刚部署完、还没看清显卡要求和预算设置，手滑点生成直接去拉几十 GB 权重并扣 Colab CU。
- 重复重启服务不会覆盖你后来改过的参数或已经发布的工作流版本。

## 3. 怎么把内置草稿变成可用状态？

**网页上就能做，不用敲命令。**

`工作流` 页面每个未发布的版本右侧有 **一键启用** 按钮，点开是五步向导：

1. 校验模板
2. 确认模型来源与许可
3. 锁定权重、ComfyUI commit 与节点白名单
4. 真实 GPU 冒烟（最长 5 分钟，按分钟计费）
5. 验收冒烟结果并发布为当前版本

勾选「我知道会真实开 GPU 并产生费用」后点 **一键跑通并启用**，页面会按顺序执行并在冒烟阶段自动轮询任务状态；
失败会停在那一步并显示原因，按钮可重试。要求页面已经绑好 Google OAuth（见 `OAUTH_SETUP.md`），
且服务端 `.env` 里 `GPU_REAL_ENABLED=1` 与费率已配置，否则向导会直接列出阻塞原因。

下面是同样的流程用管理员 API 手动执行的版本（排查问题或脚本化时用）：

1. 在“工作流”页面找到你想用的内置草稿，点 **校验**（变成 `validated`）。
2. 按照 `WORKFLOW_REVIEW.md` 里的管理员接口依次执行：
   - 审核通过对应模型（确认来源和模型许可证）
   - 审核通过该工作流（自动锁定 ComfyUI commit、节点白名单和权重 SHA-256）
   - 跑一次最长 5 分钟的真实 GPU 冒烟测试（`real-smoke`）
   - 冒烟成功且 runtime 自动销毁后，调用 `accept-smoke` 验收并点 **确认发布**。

发布成功后，你就能在“创作”页面的下拉框里选到它，随时在手机上提交生成任务了。
