---
name: studio-generate
description: Generate images or videos with Colab GPU Studio via the `ccs` CLI in Native ComfyUI (and SillyTavern Native Relay templates), including hot-instance reuse, model preparation, waiting/downloading outputs, gallery search, image prompt reverse, and visual inspection/iteration.
---

# Colab GPU Studio Generation (`ccs`)

Use `uv run ccs ...` over HTTPS to generate images/videos in **Native ComfyUI**, inspect/download gallery works, reverse-engineer prompts from images, and download outputs locally for visual inspection.

## 1. Preflight (Always Run First)

```bash
uv run ccs status
uv run ccs accounts list --idle-only
uv run ccs native quota   # Inspect official Colab REST API quota & 429 cooldowns before using --channel rest
```

Check:
- Current CU usage & fuse guard (`usage`)
- Whether a **Native ComfyUI** instance is already running (`native.ready` / `active_instances`) — prefer reusing a warm instance over booting a new GPU, or pick an idle account via `ccs accounts list --idle-only`.
- Check `rest_channels` in `ccs status` (or `ccs native quota`) before requesting `--channel rest`. CLI (`--channel cli`, default) and official REST API (`--channel rest`) are strictly separate and never silently switch; REST locks the requested GPU spec with **no upgrade/downgrade**.
- Confirm GPU spec, allocation channel (`cli` vs `rest`), and CU budget with the user before starting a new GPU instance.

## 2. Native ComfyUI Generation

### Option A · Native Quick-Create (Recommended for Saved Drive Workflows)

1. Discover saved Drive workflows or built-in presets (works **offline** before booting a GPU):
   ```bash
   uv run ccs native workflows list
   uv run ccs native presets list
   uv run ccs create schema <name>.json
   ```
2. Check readiness (`uv run ccs native status`). Start if needed (confirm GPU spec and channel with user first):
   ```bash
   # Default: Colab CLI tunnel (supports optional GPU pool fallback)
   uv run ccs native start --gpu L4 --channel cli --storage local --wait

   # Optional: official Colab REST API (locks requested GPU spec, no upgrade/downgrade)
   uv run ccs native start --gpu L4 --channel rest --storage local --wait
   ```
3. Run via Quick-Create form values (automatically records output attribution, supports `--image field=<path-or-native:id>`, `--prep`, `--batch`, `--randomize-seed`):
   ```bash
   uv run ccs create run <name>.json \
     --set positive="your prompt here" \
     --set seed=42 \
     --prep --out ./tmp-outputs/create/

   # Resume waiting if a long cold-load timed out (do NOT re-submit)
   uv run ccs create status <prompt_id> --wait --out ./tmp-outputs/create/
   ```

### Option B · Raw ComfyUI API JSON / SillyTavern Template

1. Check readiness (`uv run ccs native status`). Start if needed (confirm GPU spec and channel with user first):
   ```bash
   uv run ccs native start --gpu L4 --channel cli --storage local --wait
   # Or via official Colab REST API (check `ccs native quota` first):
   uv run ccs native start --gpu L4 --channel rest --storage local --wait
   ```
2. Optionally inspect saved ComfyUI workflows or pull one locally (works online or offline):
   ```bash
   uv run ccs native workflows list
   uv run ccs native workflows pull <name>.json -o ./tmp-outputs/workflow.json
   ```
3. Ensure workflow models exist on local SSD (accepts local JSON or `--ref comfy:<name>.json`, or pass `--prep` directly to `native run`):
   ```bash
   uv run ccs native prep <workflow.json> --wait
   ```
4. Run either a concrete ComfyUI API graph or a SillyTavern placeholder template:
   ```bash
   # Raw ComfyUI API JSON (add --prep to prepare local models first)
   uv run ccs native run <workflow-api.json> --prep --out ./tmp-outputs/native/

   # Resume waiting if a long cold-load timed out (do NOT re-submit)
   uv run ccs native wait <prompt_id> --out ./tmp-outputs/native/

   # Inspect queue / logs / plugins / node specs if troubleshooting
   uv run ccs native queue
   uv run ccs native logs --tail 200
   uv run ccs native plugins
   uv run ccs native object-info --node KSampler --node "Image Saver"

   # SillyTavern placeholder JSON (%prompt%, %negative_prompt%, %seed%, %width%, %height%, %nl%)
   uv run ccs native-api test <st-native.json> \
     --prompt "your prompt here" \
     --negative "" \
     --seed 42 --width 1024 --height 1024 \
     --out ./tmp-outputs/native/
   ```
5. Visually inspect the downloaded image(s) from `outputs[].local_path`, then iterate on prompt/parameters if needed.
6. If switching to a heavy different workflow on the same native instance, optionally free VRAM first:
   ```bash
   uv run ccs native free-memory
   ```

## 3. Gallery, Jobs & Image Prompt Reverse

- Search, filter, inspect workflow metadata, or download past works from the Native Drive gallery (IDs are prefixed with `native:<file_id>`):
  ```bash
  uv run ccs gallery --q "keyword" --start-date 2026-12-01 --origin create --limit 20 --offset 0
  uv run ccs gen download native:<file_id> -o ./tmp-outputs/work.png
  uv run ccs gen workflow native:<file_id> -o ./tmp-outputs/extracted-workflow.json
  uv run ccs gen favorite native:<file_id> --on
  ```
- Inspect, resume waiting on, or cancel Studio jobs:
  ```bash
  uv run ccs jobs list --active
  uv run ccs jobs status <job_id> --wait --out ./tmp-outputs/
  uv run ccs jobs cancel <job_id>
  ```
- Reverse-engineer prompts/tags from an image (defaults to free Hugging Face Space WD14 tagger; also supports `--provider llm_api` for zero-GPU Vision LLM and `--asset-id native:<file_id>` from gallery):
  ```bash
  uv run ccs reverse catalog --provider hf_space
  uv run ccs reverse run --file ./reference.png --provider hf_space --wait
  uv run ccs reverse run --asset-id native:<file_id> --provider llm_api --wait
  ```

## 4. Instance Management

- List live instances: `uv run ccs instances list`
- Stop an idle instance when finished: `uv run ccs instances stop <instance_id>`
