---
name: studio-workflow-onboarding
description: Onboard ComfyUI workflows into Colab GPU Studio via the `ccs` CLI without SSH. Supports 3 independently stoppable milestones: (M1) model inspection, deduplication & source discovery, (M2) model library ingestion, and (M3) Native ComfyUI validation, canvas workflow delivery & Native Relay SillyTavern API generation/testing.
---

# Colab GPU Studio Workflow Onboarding (`ccs`)

Drive the entire workflow onboarding lifecycle over HTTPS using `uv run ccs ...` (never SSH into the server or touch SQLite directly for routine onboarding).

## Prerequisites & Preflight

1. Verify CLI configuration (reads `STUDIO_BASE_URL` + `STUDIO_API_TOKEN` or `~/.config/colab-comfy-studio/cli.json`):
   ```bash
   uv run ccs config show
   uv run ccs status
   uv run ccs accounts list --idle-only
   ```
2. Check CU budget, running instances, idle accounts, and native ComfyUI readiness from `ccs status` / `ccs accounts list` before starting any GPU work.
3. Honor the user's requested stopping milestone (**M1–M3**). Do not automatically download large models or allocate a real GPU without confirmation.

---

## M1 · Model Inspection, Deduplication & Source Discovery (Zero Download, Zero GPU)

Use this milestone whenever a workflow arrives with model/LoRA filenames that lack verified download URLs or may already exist in the Model Library.

1. Run inspection and fuzzy deduplication against the Studio Model Library (use `--summary` for compact output; automatically detects embedded Civitai AIR URNs and unique ready filename matches):
   ```bash
   uv run ccs models inspect <workflow.json-or-url> --summary
   ```
2. Examine `summary` / `dedupe_report`:
   - `ready_exact`: Already in library and ready to reuse (`match_kind`: `identity` or `exact_filename`).
   - `ready_needs_path_rewrite`: Basename matches an existing ready model in library; rewrite node path to `suggested_reference`.
   - `suspected_duplicates`: Missing by exact name, but `near_duplicates` shows likely same-model files already in library (different filename/quantization).
   - `missing_with_hint`: Missing, workflow already embeds a source hint (including Civitai AIR URNs).
   - `missing_no_source`: Missing with no embedded URL (common for LoRAs or community checkpoints).
3. For missing items without a verified link:
   - Query the library directly when needed via `uv run ccs models list --summary [--type <type>] [--q <keyword>] [--state ready|pending|failed]`.
   - Search via `uv run ccs models search "<query>"` (Hugging Face / Civitai) and/or web search.
   - Verify every candidate link with `uv run ccs models resolve "<url>"` (or `resolve-batch`) to confirm exact filename, file size, and non-dead download URL.
   - Never fabricate a URL for private/author-trained LoRAs that cannot be found.
4. **STOP and present a 4-section confirmation table** before downloading anything:
   - **库内已有（精确命中）**：可直接复用
   - **库内疑似重复/可替代**：列出工作流文件名 vs 库内已有文件名，请用户决定“复用改引用”还是“另下”
   - **缺失且已找到候选链接**：模型类型、文件名、HF/Civitai 链接、大小、置信度
   - **未找到公开来源（疑似私炼 LoRA/私有权重）**：请用户补链接、换用库内模型或删除节点

---

## M2 · Batch Model Ingestion (Zero GPU)

After the user confirms which items to ingest/remap:

1. Ingest confirmed model(s) (`models add` automatically calls `/prepare` to enqueue downloads and streams progress when `--wait` is passed; no GPU allocated):
   ```bash
   # Single model:
   uv run ccs models add --url "<url>" --type <checkpoints|diffusion_models|loras|vae|text_encoders|...> [--filename "<name>"] --wait
   # Batch concurrent ingestion (repeatable --url or JSON list of {url, type, filename?, sha256?}):
   uv run ccs models add --from-json ./tmp-onboarding/models-to-add.json --wait
   # Or enqueue without --wait, then wait concurrently on all IDs / active models:
   uv run ccs models wait <id1> <id2>    # or: uv run ccs models wait --all-active
   ```
   - To retry or resume preparation on an existing model ID: `uv run ccs models prepare <model_id> --wait`
   - To inspect or cancel active transfer tasks: `uv run ccs models tasks` / `uv run ccs models cancel-task <task_id>`
   - To preview or safely merge duplicate Model Library index records sharing the same physical Drive file + SHA-256 (never deletes Drive files):
     ```bash
     uv run ccs models dedupe           # dry-run preview
     uv run ccs models dedupe --apply   # merge metadata, rebind references, remove redundant index rows
     ```
2. Record any filename remapping (where the user chose an existing library model or different filename) and update the workflow JSON node inputs accordingly before M3.
3. If the user only asked for model onboarding, stop here and report the ingested models.

---

## M3 · Native ComfyUI Run, Canvas Delivery & Native Relay SillyTavern API

1. Check if Native ComfyUI is already ready (`uv run ccs native status`; compact by default, pass `--events` or `--full` for history). If a startup is already running, wait for it instead of calling `native start` again (`uv run ccs native status --wait`). Otherwise confirm GPU spec with the user and start it:
   ```bash
   uv run ccs native start --gpu L4 --storage local --wait
   ```
2. Prepare workflow models onto the native instance's local SSD (accepts local canvas/API JSON or `--ref comfy:<name>.json`):
   ```bash
   uv run ccs native prep <workflow-api.json> --wait
   ```
3. Run the workflow with a **fixed seed** to produce a visual baseline and save outputs locally (or pass `--prep` to combine prep + run in one command):
   ```bash
   uv run ccs native run <workflow-api.json> --out ./tmp-onboarding/native-baseline
   ```
   - If a long cold-load times out, resume waiting with the returned `prompt_id` instead of re-submitting:
     ```bash
     uv run ccs native wait <prompt_id> --out ./tmp-onboarding/native-baseline
     ```
   - Inspect the generated image(s) visually (read the local PNG) to confirm no black frames, NaN artifacts, or broken wiring.
   - If execution fails or behaves unexpectedly, inspect queue/plugins/logs/nodes without SSH:
     ```bash
     uv run ccs native plugins
     uv run ccs native logs --tail 200
     uv run ccs native queue
     uv run ccs native object-info --node KSampler --node "Image Saver"
     ```
   - To check for duplicate/overlapping recipes across saved Native ComfyUI workflows:
     ```bash
     uv run ccs native workflows fingerprint --compare <workflow.json>
     ```
   - To convert an API graph into a clean, grouped Native LiteGraph canvas JSON (with semantic stage groups and Note info card) before pushing:
     ```bash
     uv run ccs native api-to-canvas <workflow-api.json> --from-native --title "<title>" -o ./tmp-onboarding/<name>-canvas.json
     ```
   - To deliver or update a ComfyUI sidebar canvas workflow on Drive (works both online & offline) and bind its executable API workflow, category, and cover in a single step so Quick-Create works out of the box:
     ```bash
     uv run ccs native workflows list --refresh
     uv run ccs native workflows push <canvas.json> --name <name>.json --api-file <workflow-api.json> --category "<category>" [--cover-asset-id native:<file_id>] --overwrite --sync-local
     # Or one-step import + auto canvas conversion + API binding (works offline too):
     uv run ccs native workflows import <workflow-api.json> --name <name>.json --bind-api --overwrite
     # Or bind from a historical Drive PNG output:
     uv run ccs native workflows bind-api <name>.json --from-output native:<file_id> --set-cover-if-empty
     uv run ccs native workflows pull <name>.json -o ./tmp-onboarding/readback.json
     ```
   - Note: `ccs native-api settings` redacts `path_code` and tokenized URLs by default; pass `--show-secrets` only when the user explicitly requests the raw URL.
4. Generate the **Native Relay SillyTavern API template** (supports `%prompt%`, `%negative_prompt%`, `%seed%`, `%width%`, `%height%`, `%nl%`):
   ```bash
   uv run ccs native-api template <workflow-api.json> -o ./tmp-onboarding/<name>-native-st.json
   # Or export directly from a saved Drive workflow (including its fixed prompts):
   uv run ccs native workflows export-tavern <name>.json -o ./tmp-onboarding/<name>.tavern.json
   ```
   - Review `template_bindings`, `warnings`, `live_nodes`, and `model_inspection`.
   - If the user uses `approved` mode on a key or weak channel, verify compatibility (pass `--summary` for compact output):
     ```bash
     uv run ccs native-api check ./tmp-onboarding/<name>-native-st.json --key-id <key_id> --summary
     # or --weak
     ```
5. End-to-end test the Native Relay SillyTavern template through `/comfy/native` (output JSON directly includes `elapsed_seconds` and each image's `width`, `height`, `bytes`, `sha256`; pass `--nl "<text>"` for dual-prompt templates using `%nl%` as a second text channel):
   ```bash
   uv run ccs native-api test ./tmp-onboarding/<name>-native-st.json --seed 42 [--nl "<natural language>"] --out ./tmp-onboarding/native-api-test
   ```
   - Visually confirm the test output. At this point, the Native ComfyUI workflow and Native Relay SillyTavern API template are ready to deliver!

---

## Safety & Cost Rules

- Never guess or fabricate model URLs; stop at M1 when models are missing or duplicated.
- Never start a real GPU (`native start`) without checking `ccs status` for reusable hot instances and CU limits.
- Never deliver a SillyTavern JSON without inspecting the generated output image locally.
