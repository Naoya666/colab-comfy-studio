# 内置原生预设工作流说明

v2 移除了旧版「托管草稿 → 审核 → 冒烟 → 发布」五步工作流封装，改为内置 **15 套原生 ComfyUI 预设工作流**（**核心精选 8 套 + 进阶拓展 7 套**，定义于 [native_presets.py](../api/app/gpu/native_presets.py)）。

所有内置预设具备以下特点：
- **零自定义节点**：100% 使用 ComfyUI v0.46+ 官方核心节点，无需安装任何第三方插件即可运行；
- **公开可直连权重**：全部采用公开的 Hugging Face 权重（无需 Token），且自带完整的 `KNOWN_MODEL_LIST` 源地址与哈希/体积元数据；
- **一键导入即用**：在 Web 界面 **「资产 → 工作流 → 内置预设工作流」** 点击导入即可直接写入 Google Drive 原生工作流目录，立即在 **「创作」**（快捷表单）与 **「原生 ComfyUI」**（官方画布）中使用；
- **自动模型预热**：在「创作」页或「原生 ComfyUI」点击准备模型时，Colab 本地 SSD 模式可自动命中模型库 Drive 副本或经 **6 路并发 Range 206** 从公开源直接拉取校验。

---

## 1. 核心精选（8 套）

| 预设 ID | 名称 | 分类 | 推荐 GPU | 简介与特点 |
| --- | --- | --- | --- | --- |
| `anima-base-t2i` | **Anima Base 文生图** | 图像 | `T4` | 基于 Anima Base v1.0 + Qwen3-0.6B 编码器，仅 9 个原生节点，整套权重约 5.5 GB，T4 显卡高速流畅生成 |
| `illustrious-sdxl-t2i` | **Illustrious / SDXL 文生图** | 图像 | `T4` | 使用公开的 WAI Illustrious SDXL v17 单文件大模型（免单独配 TE/VAE），最契合 Danbooru 标签词典、图片反推与 SDXL LoRA 生态 |
| `moss-image-sft-t2i` | **MOSS-Image SFT 文生图 (INT8)** | 图像 | `T4 / L4` | OpenMOSS SFT INT8 量化底模 + Qwen3.5-9B W4A8 文本编码器，擅长自然语言精细控图、写实摄影与复杂光影材质 |
| `krea2-moss-dual-t2i` | **Krea-2 + MOSS 双采文生图** | 图像 | `T4 HighRAM / L4` | 先由 Krea-2 Turbo FP8 以 8 步快速铺构图与电影氛围，再自动转入 MOSS-Image SFT INT8 做 0.36 重绘精修 |
| `minimax-h3-i2v` | **MiniMax H3 多关键帧 / 首尾帧视频 (INT8 · 8步)** | 视频 | `L4` | MiniMax H3 FL2VA INT8 底模 + 8 步 Turbo v1.2 (768p) LoRA + 动态 `MiniMaxH3AddGuide`，支持单首帧、首尾帧及 3–9 张多关键帧时间轴锚定与 `17k+5` / 32px / H.264 CRF 自动控制 |
| `minimax-h3-ref2v` | **MiniMax H3 多参考图视频 (INT8 · 8步)** | 视频 | `L4` | MiniMax H3 Ref2VA INT8 底模 + 8 步 Turbo v1.1 LoRA，支持动态上传 1–9 张参考图（`<Picture 1>`~`<Picture 9>` 锁角色与画风），直出带原生音频视频 |
| `upscale-fast` | **极速像素超分（写实 / 二次元）** | 超分 | `T4` | 内置 4 款公开 `.safetensors` 超分模型（`4x-UltraSharp` / `RealESRGAN_x4plus` / `4xNomos8kSC` / 二次元专用 `4x-AnimeSharp`），支持倍率与最长边控制 |
| `seedvr2-upscale` | **SeedVR2 扩散超分修复（免提示词）** | 超分 | `T4 (3B) / L4 (7B)` | 基于 ComfyUI v0.46 原生 SeedVR2 核心节点，支持 `3B` / `7B` / `7B Sharp` INT8 切换与单步扩散修复 |

## 2. 进阶拓展（7 套）

| 预设 ID | 名称 | 分类 | 推荐 GPU | 简介与特点 |
| --- | --- | --- | --- | --- |
| `moss-image-refine` | **MOSS-Image AI 超分精修** | 超分 | `L4` | 复用 MOSS-Image SFT INT8 权重，支持自定义目标总像素（0.5–16 MP）、自由开关前置像素超分、调节重绘幅度与 LAB 锁色 |
| `illustrious-sdxl-img2img` | **Illustrious / SDXL 图生图与重绘** | 图像 | `T4` | 上传参考图并配合 `ImageScaleBy` 与可调 Denoise 重绘，适合线稿上色、细节修改，与文生图版共享底模 |
| `minimax-h3-ref2v-hq20` | **MiniMax H3 多参考图高画质 (INT8 · 20步)** | 视频 | `L4` | 与快速版共享 MiniMax H3 Ref2VA INT8 底模，去除加速 LoRA 直接 20 步原生采样，支持 1–9 张参考图，一致性与画面细腻度更高 |
| `minimax-h3-continue` | **MiniMax H3 视频尾段惯性续写 (INT8 · 8步)** | 视频 | `L4` | 路线 B 尾段续写：共享 FL2VA INT8 底模，基于官方 `LoadVideo` + `GetVideoComponents` + `MiniMaxH3AddGuide` 锚定上一段末尾 5 帧或 22 帧及对应音频，可选叠加 1–8 张目标关键帧引导后半段走向 |
| `seedvr2-video-upscale` | **SeedVR2 视频扩散超分修复（免提示词）** | 超分 | `L4 (3B) / A100 (7B)` | 零插件原生 SeedVR2 视频时序高清重建，保留原视频音轨与帧率，内置低显存 720p / 均衡 1080p / 高画质 2K 一键档位与 H.264 CRF 画质控制 |
| `illustrious-sdxl-inpaint` | **Illustrious / SDXL 局部涂鸦重绘** | 局部重绘 | `T4` | 复用 Illustrious SDXL 底模，配合交互式画笔蒙版编辑器、`VAEEncodeForInpaint` 与 `ImageCompositeMasked` 实现未涂抹区无损保留 |
| `moss-image-inpaint` | **MOSS-Image SFT 局部涂鸦重绘 (INT8)** | 局部重绘 | `L4` | 复用 MOSS-Image SFT INT8 + Qwen3.5-9B，支持中英文自然语言精准改图改字，通过 `GrowMask` + `SetLatentNoiseMask` + `ImageCompositeMasked` 自然融合 |

---

## 3. 使用流程

1. **导入预设工作流**：
   - 进入 **「资产 → 工作流」**，打开内置预设库，选择目标预设点击 **「导入」**（调用 `POST /api/gpu/native/presets/{preset_id}/import`）；
   - 预设会自动写入 Google Drive 原生工作流目录并保留已知模型来源元数据，无需任何审核或冒烟流程。
2. **准备模型（按需）**：
   - 可在 **「资产 → 模型库」** 提前通过零 GPU 流式入库 / Colab CPU 云端下载将权重存入 Google Drive；
   - 或在启动原生 ComfyUI（本地 SSD 模式）后，直接在 **「创作」** 或 **「原生 ComfyUI」** 页点击模型准备，系统将按当前下载源优先级（`drive_first` / `external_first`）自动拉取并校验至 Colab 本地 SSD。
3. **开始出图 / 二次定制**：
   - 在 **「创作」** 页选择导入的工作流，系统会自动解析可调表单（正负提示词、画面尺寸、步数、CFG、Seed、参考图、LoRA、一键生图前高清放大开关等）并直连在线原生实例实时出图；
   - 也可以在 **「原生 ComfyUI」** 官方画布中直接打开该工作流自由增删节点、串联自定义 LoRA（例如 7-LoRA 版 Krea-2 参考图见 [workflows/krea2-moss-dual-t2i/1.2.0/](../workflows/krea2-moss-dual-t2i/1.2.0/README.md)），保存后回到「创作」页自动同步表单。
