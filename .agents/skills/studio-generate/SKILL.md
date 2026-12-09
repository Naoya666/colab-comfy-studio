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
```

Check:
- Current CU usage & fuse guard (`usage`)
- Whether a **Native ComfyUI** instance is already running (`native.ready` / `active_instances`) — prefer reusing a warm instance over booting a new GPU, or pick an idle account via `ccs accounts list --idle-only`.
- Confirm GPU spec and CU budget with the user before starting a new GPU instance.

## 2. Native ComfyUI Generation

1. Check readiness (`uv run ccs native status`). Start if needed (confirm GPU spec with user first):
   ```bash
   uv run ccs native start --gpu L4 --storage local --wait
   ```
2. Optionally inspect saved ComfyUI workflows or pull one locally:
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

- Search or download past works from the Native Drive gallery (IDs are prefixed with `native:<file_id>`):
  ```bash
  uv run ccs gallery --q "keyword"
  uv run ccs gen download native:<file_id> -o ./tmp-outputs/work.png
  ```
- Inspect, resume waiting on, or cancel Studio jobs:
  ```bash
  uv run ccs jobs list --active
  uv run ccs jobs status <job_id> --wait --out ./tmp-outputs/
  uv run ccs jobs cancel <job_id>
  ```
- Reverse-engineer prompts/tags from an image (defaults to free Hugging Face Space WD14 tagger; use `--provider mock` for zero-cost dry runs):
  ```bash
  uv run ccs reverse catalog --provider hf_space
  uv run ccs reverse run --file ./reference.png --provider hf_space --wait
  ```

## 4. Instance Management

- List live instances: `uv run ccs instances list`
- Stop an idle instance when finished: `uv run ccs instances stop <instance_id>`
