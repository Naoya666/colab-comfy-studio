[简体中文](README.md) | **English**

# Colab GPU Studio

Colab GPU Studio is a self-hosted AI creation workbench built on a **unified Native ComfyUI architecture (v2)** powered by on-demand Google Colab GPUs. Your web control plane, model ingestion pipeline, CU accounting ledger, and instance lifecycle watchdog stay on your own machine or VPS, while image/video inference, the official ComfyUI node editor, and image prompt reversal run on Google Colab GPUs on demand — with workflows, plugins, models, and outputs persisted directly to your own Google Drive.

Fresh deployments keep real GPUs disabled by default (`GPU_REAL_ENABLED=0`). After linking a Google account and setting `GPU_REAL_ENABLED=1`, you can launch Colab GPUs on demand and drive **Quick-Create forms, the official ComfyUI canvas, the Native Relay API (SillyTavern, etc.), and Agent CLI / MCP** from the same Native ComfyUI runtime, protected by an authoritative CU ledger, two real spending fuses, and L0–L3 keepalive & recovery.

| Mobile Create View | Desktop Create View |
| --- | --- |
| <img src="docs/screenshots/mobile-create.png" width="240" alt="Mobile Create page"> | <img src="docs/screenshots/desktop-create.jpg" width="640" alt="Desktop Create page"> |

> **Upgrading from v1 (v0.4.x or earlier)?** v2 unifies the studio on Native ComfyUI and removes legacy managed Creation Mode, Creation API, Projects, and the local Studio Gallery tab. Export any local Studio media you wish to keep before upgrading and follow the [v1 → v2 Migration Guide](docs/MIGRATION_V2.md) (Alembic `0015_v2_cleanup`).

---

## Key Capabilities

[Read the v0.6.1 upgrade notes (Chinese)](docs/RELEASE_NOTES_0.6.1.md). This release introduces the official Colab REST API allocation channel for Native ComfyUI (with quota ledger, cross-channel reconciliation, multi-account retry rotation, and Web/CLI/MCP support; Alembic upgrades to `0022_colab_rest_quota_events`). Back up your database, confirm Drive sync, and stop active Native instances before upgrading.

### 1. Native Quick-Create, Built-in Presets & Five Prompt Tools
- **Auto-Parsed Native Quick-Create (`Create`)**: Reads ComfyUI workflows directly from Google Drive and automatically generates an editable form (positive/negative prompts, aspect ratios & resolution, multi-stage samplers, Shift / CLIP Skip, Seed, `LoadImage` & `LoadVideo` uploads, interactive inpainting mask editor, visual MOSS coordinate layout editor with reference comparison, MiniMax H3 1–9 keyframes/multi-ref & tail continuation with `17k+5`/32px alignment and H.264 CRF controls, SeedVR2 video tiled VAE controls, LoRA weights, pre-upscale toggle, JSON prompt detection, and custom pinned node fields) connected live to your active Native ComfyUI instance.
- **15 Zero-Plugin Built-in Native Presets** (8 Core + 7 Advanced): 100% ComfyUI v0.46+ core nodes and public Hugging Face weights covering **Anima Base, Illustrious / SDXL (T2I, I2I & Inpaint), MOSS-Image SFT (T2I, Inpaint & AI Refine), Krea-2 + MOSS Dual-Sampling, MiniMax H3 (Multi-Keyframe I2V, Tail Continuation, and 1–9 Multi-Ref Video, 8-step & 20-step with audio), Fast Pixel Upscale, and SeedVR2 Image/Video Diffusion Upscale** — one-click import into Drive with no review/smoke gate ([Built-in Presets](docs/BUILTIN_WORKFLOWS.md)).
- **Integrated Prompt Workspace**:
  - **Built-in LLM Prompt Assistant**: Connects to any OpenAI-compatible API with SSE streaming, prompt rewrite/vision presets, workflow context notes, and SSRF controls.
  - **Multi-Engine Image Prompt Reversal**: Supports GPU-free **HF Space WD14**, **LLM Vision API**, and self-hosted **Colab engines** (WD14 v3, JoyCaption Beta One, Qwen-VL) with zero-compute WD14 threshold tuning and immediate source-image destruction after processing.
  - **Prompt & Wildcard Library**, **Bilingual Danbooru Tag Capsule Editor**, **PoseWear Library**, plus per-workflow fixed prompts and parameter presets.

### 2. Visual Workflow Manager & Unified Drive Gallery
- **Native Workflow Manager (`Assets → Workflows`)**: Online/offline import via JSON, metadata-embedded PNG, URL fetch, or built-in presets; compact card grid, architecture categories, paginated Drive-output cover picker, node graph preview, dependency inspection, API binding, and one-click **SillyTavern template export**, backed by SQLite incremental metadata caching and SWR loading.
- **Native Gallery (`Gallery`), CloudFlare-ImgBed & Drive Storage Governance**: Manages Google Drive `native-comfy/output` directly (zero extra VPS disk usage) with incremental Drive sync, persisted SQLite index, live/PNG workflow & multi-select origin filtering (`quick-create` / `canvas` / `relay`), batch ZIP download, metadata-stripped privacy download, fullscreen zoom/pan viewer, CloudFlare-ImgBed upload with **Drive offload & idempotent restore**, plus a full **Google Drive Storage Governance Center** (quota breakdown, preview-locked cleanup, trash ownership verification, and local storage governance) ([Drive Storage Governance Spec](docs/specs/GOOGLE_DRIVE_STORAGE_GOVERNANCE.md)).

### 3. Native ComfyUI Proxy, Offline Workspace & Fast Cold Starts
- **Official ComfyUI Transparent Proxy (`Native ComfyUI`)**: Proxies the official ComfyUI editor (with `--enable-manager` and full HTTP/WebSocket support) under Studio authentication. Fresh deployments default to **Native SSH** (no Cloudflare required); **Cloudflare Tunnel + Access** remains supported ([Native ComfyUI Guide](docs/NATIVE_COMFYUI.md)).
- **Offline Workspace Manager (No GPU Required)**: Organize Drive workflows, inspect cross-workflow custom-node dependency graphs, disable heavy plugins before startup, roll back to any of the last 20 verified plugin snapshots, inspect plugin import timings, and reclaim `env-cache` / orphaned plugin archives.
- **Local SSD Storage & 6-Way Range 206 Downloads**: Downloads verified weights directly to Colab instance local SSD via **6-way concurrent HTTP Range 206 segmented transfers (`range6`)** with automatic LRU cleanup. Workflows, inputs and outputs sync incrementally through the Google Drive API v3. Legacy `drive_mount` settings map to `local`. Includes in-place ComfyUI restart (preserving the GPU instance), live VRAM/RAM telemetry, one-click `/free` memory release, and optional automatic VRAM release on API workflow switches.
- **Custom Nodes Persistence & Multi-Phase Cold-Start Acceleration**: Immutable verified plugin archives on Drive with `torch`/`triton`/`nvidia-*` constraint pinning, parallel bootstrap/restore, fast binary-skip scanning, `uv` batched installs, and incremental `.dist-info` `env-cache` ([Custom Nodes Persistence](docs/CUSTOM_NODES_PERSISTENCE.md)).

### 4. Unified Model Library (Zero-Disk Streaming & Cloud Transfer)
- **Zero-Host-Disk Direct-to-Drive Streaming**: The dedicated CPU-only `model-worker` resolves Hugging Face (Model/Dataset/Space), Civitai (including `civitai.red`), and HTTPS URLs and streams safe weights (`.safetensors` / `.gguf` / `.onnx`) in **16 MiB chunks** directly to Google Drive with live SHA-256 verification and zero VPS disk footprint. Optional **Colab CPU cloud transfer** (no GPU) and browser resumable uploads are also built in.
- **Hot-Switchable Download Source Priority & Remote-Only Virtual Links**: Toggle between `drive_first` and `external_first` in Settings (hot-synced to running Native sessions), register **remote-only (`remote_only`) virtual model links** without occupying Drive space, search Civitai & `civitai.red` with base-model/hash filters, with workflow dependency scanning, deduplication, Ultralytics (`bbox`/`segm`), SeedVR2 support, and `drive.file` storage breakdown ([Model Library Guide](docs/MODEL_LIBRARY.md)).

### 5. Multi-Account OAuth, Authoritative CU Ledger & Auto-Recovery
- **Decoupled Compute & Drive Auth**: Built-in web **Colab CLI OAuth wizard** (minimal Colab scope, supports self-use and third-party CU delivery without CLI tools) paired with your own **Google Drive Web OAuth app** (`drive.file` scope shared across compute accounts), credential health failover, account archiving, and one-click account replacement ([OAuth Setup](docs/OAUTH_SETUP.md)).
- **Authoritative CU Ledger, Untracked Runtime Reconciliation & Two Real Fuses**: Tracks real Google account balance deltas by local calendar day (`STUDIO_TIMEZONE`), reconciles untracked external/orphan Colab runtimes (read-only alerts under the unified `Monitor` tab), computes dynamic hourly GPU rates from settled sessions, renders dual-axis daily CU + output charts, sends P0/P1/P2 Telegram alerts, and enforces two real fuses configured in the UI: **Daily CU Soft Cap** (drains gracefully) and **Account Balance Hard Floor** (immediate stop-loss) ([CU Accounting & Fuses](docs/CU_ACCOUNTING_AND_FUSES.md)).
- **L0–L3 Keepalive & Recovery**: Default-on **L0** TFE keepalive and **L1/L2** in-VM tunnel/mount/ComfyUI self-heal, plus opt-in **L3** cross-VM auto-recovery (`GPU_AUTO_RECOVERY_ENABLED=1`) within strict account, spec, and fuse boundaries ([Auto-Recovery Spec](docs/specs/GPU_AUTO_RECOVERY.md)).

### 6. Colab LoRA Training Studio & Native Fizgig Workbench (Opt-in UI)
- **Datasets & Multi-Engine Batch Captioning (`#/train/datasets`)**: Local multi-image upload (EXIF orientation, RGBA background compositing, SHA-256 deduplication, PNG prompt inheritance), same/cross-account gallery streaming import, resumable chunked ZIP import & standard ZIP + `dataset.toml` export, plus GPU-free (HF Space WD14 / LLM Vision) and Colab batch captioning (CPU WD14 v3, T4 Qwen3-VL, `anima-dual`) with incremental `acked_seq` persistence and optimistic-lock conflict resolution.
- **3-Layer Recipe Light Training (`#/train/runs`)**: Powered by pinned **`shootthesound/Fizgig` (`v9.9.5`)** with **6 recipes across Anima, Krea-2 RAW, and MOSS-Image Base**, `external_first` concurrent Range downloads (zero Drive quota, with optional one-click Drive binding), isolated single-slot `POOL_TRAINING`, upward-only allocation retry with dynamic `auto` precision/block-swap recalculation, live Loss/sample matrix picking, and two-phase copy-only promotion to the Unified Model Library.
- **Resumable Checkpoints & Same-VM Native Fizgig Hot-Switch (`#/train/fizgig`)**: Generational `state/` verification and zero-wait warm-reuse `--resume`, bidirectional same-VM hot-switching between Headless CLI and Native Fizgig WebUI (Heatmaps / Repair Studio over Native SSH only), one-click "Send to Repair Studio" from Model Library LoRAs, and automatic resumable Drive sync via `OutputSyncSidecar`. Hidden by default under **Settings → General** ([LoRA Training Guide](docs/LORA_TRAINING.md)).

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/architecture-light.png">
  <img alt="Colab GPU Studio Architecture" src="docs/images/architecture-light.png">
</picture>

Docker Compose runs four decoupled services sharing the `studio-data` volume and `.env`:

| Service | Responsibility |
| --- | --- |
| `api` | Serves the React 19 UI, Studio HTTP API, Native ComfyUI HTTP/WS proxy, Native SSH tunnel holder, and internal relay |
| `worker` | Executes Native ComfyUI startup, Colab image reversal, and Colab CPU model transfer jobs |
| `model-worker` | Runs CPU-only 16 MiB streaming model ingestion, verification, and Drive indexing (no GPU) |
| `watchdog` | Runs periodic L0 keepalive, idle/hard-limit draining, CU balance polling, fuse enforcement, and L3 auto-recovery |

---

## Quick Start

### Option 1: Prebuilt Multi-Arch GHCR Docker Image (Recommended)

Supports `linux/amd64` and `linux/arm64` out of the box (requires Git, Docker, Docker Compose, and `uv`):

```bash
git clone https://github.com/Naoya666/colab-comfy-studio.git
cd colab-comfy-studio
uv run python scripts/init_env.py --site-url http://127.0.0.1:8788
cp docker-compose.example.yml docker-compose.yml
docker compose pull
docker compose up -d --no-build
```

Open `http://127.0.0.1:8788` and sign in with `STUDIO_PASSWORD` from `.env`. For VPS deployments, pass your public HTTPS domain to `--site-url` and reverse-proxy `127.0.0.1:8788` with Nginx or Caddy. Optional Authentik / OIDC SSO configuration is documented in [`.env.example`](.env.example).

> **Outbound Proxy for Local Deployments in Restricted Networks**: Set `OUTBOUND_PROXY_URL` (and optionally `GOOGLE_PROXY_URL` / `OUTBOUND_NO_PROXY`) in `.env` — supports `http://`, `https://`, `socks5://`, and `socks5h://` (`http://` or `socks5h://` recommended for remote DNS). Loopback and internal worker-to-API relay traffic always bypass it. Under Docker Compose on Linux, uncomment `extra_hosts: ["host.docker.internal:host-gateway"]` in `docker-compose.yml`, enable Allow LAN in your host proxy, and use `OUTBOUND_PROXY_URL=http://host.docker.internal:7890`.

### Option 2: Build Docker Locally

```bash
docker compose up -d --build
# or run the build + healthcheck helper:
./scripts/deploy.sh
```

### Option 3: Local Single-Machine Launcher / Android Termux

```bash
uv sync
npm --prefix web ci
npm --prefix web run build
PYTHONPATH=api uv run python -m app.launcher --host 127.0.0.1 --port 8788
```

For Android Termux, run `bash scripts/termux_setup.sh`.

### Option 4: Offline Mock Mode (Zero Cloud Calls)

```bash
uv sync
npm --prefix web ci
npm --prefix web run build
uv run python scripts/offline_server.py --port 18788
```

Open `http://127.0.0.1:18788` with password `mock-local-only`.

---

## APIs, SillyTavern & AI Agent Integration

- **Studio HTTP API**: Full REST API authenticated via `Authorization: Bearer <STUDIO_API_TOKEN>` — see [API Reference](docs/API调用文档.md) or live `/docs`.
- **Native ComfyUI Relay API**: Supports three concurrent auth modes — strong Bearer API Keys, **weak URL path short-codes** (`<SITE_URL>/comfy/n/<code_id>`, allowing direct SillyTavern connection without an Nginx relay), and loopback/LAN no-auth — over subpaths, dedicated HTTPS domains, or dedicated ports (`1024–65535`), while strictly blocking `/manager/*` and `/customnode/*` endpoints ([Native ComfyUI API](docs/NATIVE_COMFYUI.md#专用-api-接入)).
- **Standalone Agent CLI & MCP Server (`colab-studio-client`)**: Lightweight pure-client package (`ccs` / `ccs-mcp`, only depends on `httpx`, `pillow`, and `mcp`) for T3 Code, Codex CLI, Claude Desktop, and Cursor without cloning the server repository or using SSH:
  ```bash
  uv tool install "git+https://github.com/Naoya666/colab-comfy-studio.git#subdirectory=packages/studio-client"
  ```
  See [studio-client README](packages/studio-client/README.md), [Agent CLI Guide](docs/AGENT_CLI.md), and [Agent MCP Guide](docs/AGENT_MCP.md).

---

## Development & Offline Verification

```bash
uv sync --extra test
npm --prefix web ci
uv run ruff check api packages/studio-client/src tests
uv run pytest -q
npm --prefix web run test:contract
(cd web && node --test tests/*.test.mjs)
npm --prefix web run build
```

Run end-to-end local Playwright browser verification with `uv run python scripts/verify_offline.py`. All automated tests run against isolated local databases and mock transports without calling Google or spending CU. GitHub Actions CI runs on manual `workflow_dispatch` triggers to test and publish multi-arch (`amd64` / `arm64`) GHCR images (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [Release Checklist](docs/GITHUB_RELEASE.md)).

---

## Documentation Index

- **Setup & Migration**: [v1 → v2 Migration](docs/MIGRATION_V2.md) · [OAuth & Drive Setup](docs/OAUTH_SETUP.md) · [Built-in Native Presets](docs/BUILTIN_WORKFLOWS.md)
- **Native ComfyUI & Models**: [Native ComfyUI Guide](docs/NATIVE_COMFYUI.md) · [Unified Model Library](docs/MODEL_LIBRARY.md) · [Custom Nodes Persistence](docs/CUSTOM_NODES_PERSISTENCE.md) · [Runtime Protocol](docs/RUNTIME_PROTOCOL.md)
- **LoRA Training Studio**: [LoRA Training Guide](docs/LORA_TRAINING.md) · [LoRA Training Spec](docs/specs/LORA_TRAINING_STUDIO.md) · [Implementation & Verification Tracker](docs/specs/LORA_TRAINING_STUDIO_PROGRESS.md)
- **Compute & Billing**: [CU Ledger & Fuses](docs/CU_ACCOUNTING_AND_FUSES.md) · [Auto-Recovery Spec](docs/specs/GPU_AUTO_RECOVERY.md) · [Credential Failover Spec](docs/specs/CREDENTIAL_LIFECYCLE_AND_ACCOUNT_FAILOVER.md)
- **APIs & Agents**: [Studio HTTP API](docs/API调用文档.md) · [Agent CLI (`ccs`)](docs/AGENT_CLI.md) · [Agent MCP (`ccs-mcp`)](docs/AGENT_MCP.md) · [`colab-studio-client`](packages/studio-client/README.md)
- **Security, Releases & Archive**: [Security Policy](SECURITY.md) · [Release Checklist](docs/GITHUB_RELEASE.md) · [Archived v1 Design Docs & Release Notes](docs/archive/README.md)

---

## Credits & License

- Evolved from [TizenryA/colab-gpu-studio](https://github.com/TizenryA/colab-gpu-studio) under the [GNU AGPL-3.0](LICENSE) license.
- Native ComfyUI proxy and tunnel design references [FireTable/comfy-colab-kit](https://github.com/FireTable/comfy-colab-kit) (MIT notice preserved in [docs/licenses/comfy-colab-kit.txt](docs/licenses/comfy-colab-kit.txt)).
- LoRA Training Studio integrates a pinned commit of [shootthesound/Fizgig](https://github.com/shootthesound/Fizgig) (Apache-2.0).
- ComfyUI, ComfyUI-Manager, Fizgig, third-party custom nodes, and model weights remain subject to their own licenses. No model weights are bundled in this repository.
