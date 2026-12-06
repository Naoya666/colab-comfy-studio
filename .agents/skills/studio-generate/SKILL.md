---
name: studio-generate
description: Generate images or videos with Colab GPU Studio via the `ccs` CLI in either Creation Mode or Native ComfyUI, including hot-instance reuse, local reference image upload, waiting/downloading outputs, and visual inspection/iteration.
---

# Colab GPU Studio Generation (`ccs`)

Use `uv run ccs ...` over HTTPS to generate images/videos in **Creation Mode** or **Native ComfyUI** and download outputs locally for visual inspection.

## 1. Preflight (Always Run First)

```bash
uv run ccs status
uv run ccs accounts list --idle-only
```

Check:
- Current CU usage & fuse guard (`usage`)
- Whether a **Native ComfyUI** or **Creation pool** instance is already running (`native.ready` / `instances`) — prefer reusing a warm instance over booting a new GPU, or pick an idle account via `ccs accounts list --idle-only`.
- Use `--provider mock` whenever doing a zero-cost parameter/schema dry run.

## 2. Creation Mode Generation

1. Discover published workflows (compact summary by default; `--full` for complete graph) and inspect exact parameter schema:
   ```bash
   uv run ccs workflow list --state published
   uv run ccs workflow schema <workflow_key_or_id>
   ```
2. Submit and wait for outputs (local `--ref` files are uploaded automatically and bound to both `asset_ids` and `params.<key>`; `--negative` automatically maps to `negative_prompt` or `negative` based on the workflow schema):
   ```bash
   uv run ccs gen run <workflow_key> \
     --prompt "your prompt here" \
     --negative "low quality" \
     --seed 42 \
     --param width=832 --param height=1248 \
     --ref ref_1=./reference.png \
     --provider colab \
     --wait \
     --out ./tmp-outputs/
   ```
   - Pass `--gpu L4` / `--lifecycle smart` / `--account-id <id>` / `--instance-id <id>` / `--max-attempts <N>` when explicitly requested.
   - If a long cold-start times out waiting, do **not** re-submit `gen run`; resume waiting or inspect/cancel jobs via:
     ```bash
     uv run ccs jobs list --active
     uv run ccs jobs status <job_id> --wait --out ./tmp-outputs/
     uv run ccs jobs cancel <job_id>
     ```
3. Visually inspect the downloaded image(s) from `outputs[].local_path`, then iterate on prompt/parameters if needed.
4. Search or download past works from the gallery:
   ```bash
   uv run ccs gen gallery --q "keyword"
   uv run ccs gen download <asset_id> -o ./tmp-outputs/work.png
   ```

## 3. Native ComfyUI Generation

Use Native ComfyUI when running a raw ComfyUI API JSON (including arbitrary custom nodes) or a SillyTavern Native Relay template:

1. Check readiness (`uv run ccs native status`). Start if needed (confirm GPU spec with user first):
   ```bash
   uv run ccs native start --gpu L4 --storage local --wait
   ```
2. Ensure workflow models exist on local SSD (accepts local JSON or `--ref comfy:<name>.json`, or pass `--prep` directly to `native run`):
   ```bash
   uv run ccs native prep <workflow.json> --wait
   ```
3. Run either a concrete ComfyUI API graph or a SillyTavern placeholder template:
   ```bash
   # Raw ComfyUI API JSON (add --prep to prepare local models first)
   uv run ccs native run <workflow-api.json> --prep --out ./tmp-outputs/native/

   # Resume waiting if a long cold-load timed out
   uv run ccs native wait <prompt_id> --out ./tmp-outputs/native/

   # Inspect queue / logs / plugins / node specs if troubleshooting
   uv run ccs native queue
   uv run ccs native logs --tail 200
   uv run ccs native plugins
   uv run ccs native object-info --node KSampler --node "Image Saver"

   # SillyTavern placeholder JSON (%prompt%, %negative_prompt%, %seed%, %width%, %height%)
   uv run ccs native-api test <st-native.json> \
     --prompt "your prompt here" \
     --negative "" \
     --seed 42 --width 1024 --height 1024 \
     --out ./tmp-outputs/native/
   ```
4. If switching to a heavy different workflow on the same native instance, optionally free VRAM first:
   ```bash
   uv run ccs native free-memory
   ```

## 4. Instance Management

- List live instances: `uv run ccs instances list`
- Preview or execute domain transfer between `native` and `creation` (avoids releasing and re-allocating a scarce GPU):
  ```bash
  uv run ccs instances transfer <instance_id> --target creation --preview
  uv run ccs instances transfer <instance_id> --target creation
  ```
- Stop an idle instance when finished: `uv run ccs instances stop <instance_id>`
