---
name: studio-workflow-onboarding
description: Onboard ComfyUI workflows into Colab GPU Studio via the `ccs` CLI without SSH. Supports 5 independently stoppable milestones: (M1) model inspection, deduplication & source discovery, (M2) model library ingestion, (M3) Native ComfyUI validation & Native Relay SillyTavern API generation, (M4) Creation Mode adaptation (core-node replacement + real GPU smoke + publish), and (M5) Creation Relay SillyTavern API export & verification.
---

# Colab GPU Studio Workflow Onboarding (`ccs`)

Drive the entire workflow onboarding lifecycle over HTTPS using `uv run ccs ...` (never SSH into the server or touch SQLite directly for routine onboarding).

## Prerequisites & Preflight

1. Verify CLI configuration (reads `STUDIO_BASE_URL` + `STUDIO_API_TOKEN` or `~/.config/colab-comfy-studio/cli.json`):
   ```bash
   uv run ccs config show
   uv run ccs status
   ```
2. Check CU budget, running instances, and native ComfyUI readiness from `ccs status` before starting any GPU work.
3. Honor the user's requested stopping milestone (**M1–M5**). Do not automatically download large models or allocate a real GPU without confirmation.

---

## M1 · Model Inspection, Deduplication & Source Discovery (Zero Download, Zero GPU)

Use this milestone whenever a workflow arrives with model/LoRA filenames that lack verified download URLs or may already exist in the Model Library.

1. Run inspection and fuzzy deduplication against the Studio Model Library:
   ```bash
   uv run ccs models inspect <workflow.json-or-url>
   ```
2. Examine `dedupe_report`:
   - `ready_exact`: Already in library and ready to reuse.
   - `suspected_duplicates`: Missing by exact name, but `near_duplicates` shows likely same-model files already in library (different filename/quantization).
   - `missing_with_hint`: Missing, workflow already embeds a source hint.
   - `missing_no_source`: Missing with no embedded URL (common for LoRAs or community checkpoints).
3. For missing items without a verified link:
   - Search via `uv run ccs models search "<query>"` (Hugging Face / Civitai) and/or web search.
   - Verify every candidate link with `uv run ccs models resolve "<url>"` to confirm exact filename, file size, and non-dead download URL.
   - Never fabricate a URL for private/author-trained LoRAs that cannot be found.
4. **STOP and present a 4-section confirmation table** before downloading anything:
   - **库内已有（精确命中）**：可直接复用
   - **库内疑似重复/可替代**：列出工作流文件名 vs 库内已有文件名，请用户决定“复用改引用”还是“另下”
   - **缺失且已找到候选链接**：模型类型、文件名、HF/Civitai 链接、大小、置信度
   - **未找到公开来源（疑似私炼 LoRA/私有权重）**：请用户补链接、换用库内模型或删除节点

---

## M2 · Batch Model Ingestion (Zero GPU)

After the user confirms which items to ingest/remap:

1. Ingest each confirmed model (uses host `model-worker` or configured Colab CPU transfer — no GPU allocated):
   ```bash
   uv run ccs models add --url "<url>" --type <checkpoints|diffusion_models|loras|vae|text_encoders|...> [--filename "<name>"] --wait
   ```
2. Record any filename remapping (where the user chose an existing library model or different filename) and update the workflow JSON node inputs accordingly before M3.
3. If the user only asked for model onboarding, stop here and report the ingested models.

---

## M3 · Native ComfyUI Run & Native Relay SillyTavern API (High-Frequency Primary Path)

Always validate the workflow in Native ComfyUI first before attempting Creation Mode adaptation.

1. Check if Native ComfyUI is already ready (`uv run ccs native status`). If not, confirm GPU spec with the user and start it:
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
   - If execution fails or behaves unexpectedly, inspect queue/plugins/logs without SSH:
     ```bash
     uv run ccs native plugins
     uv run ccs native logs --tail 200
     uv run ccs native queue
     ```
   - To deliver or update a ComfyUI sidebar canvas workflow on Drive and verify its readback SHA-256:
     ```bash
     uv run ccs native workflows list --refresh
     uv run ccs native workflows push <canvas.json> --name <name>.json --overwrite
     uv run ccs native workflows pull <name>.json -o ./tmp-onboarding/readback.json
     ```
4. Generate the **Native Relay SillyTavern API template** (supports `%prompt%`, `%negative_prompt%`, `%seed%`, `%width%`, `%height%`, `%nl%`):
   ```bash
   uv run ccs native-api template <workflow-api.json> -o ./tmp-onboarding/<name>-native-st.json
   ```
   - Review `template_bindings`, `warnings`, `live_nodes`, and `model_inspection`.
   - If the user uses `approved` mode on a key or weak channel, verify compatibility:
     ```bash
     uv run ccs native-api check ./tmp-onboarding/<name>-native-st.json --key-id <key_id>
     # or --weak
     ```
5. End-to-end test the Native Relay SillyTavern template through `/comfy/native`:
   ```bash
   uv run ccs native-api test ./tmp-onboarding/<name>-native-st.json --seed 42 --out ./tmp-onboarding/native-api-test
   ```
   - Visually confirm the test output. At this point, the Native Relay SillyTavern API workflow is ready to deliver!

---

## M4 · Creation Mode Adaptation, Core-Node Replacement, Smoke & Publish

Run this while the Native ComfyUI instance from M3 is **still running** so `scaffold` pulls exact live `/object_info` and node rewrites can be A/B tested immediately with zero extra cold start.

1. Generate the Creation Mode draft + compliance report:
   ```bash
   uv run ccs workflow scaffold <workflow-api.json> --from-native --key <workflow_key> --model-id <model_id> --version 1.0.0 --gpu L4 -o ./tmp-onboarding/<name>-draft.json
   ```
2. Handle `report.dangerous_nodes` and `report.unsupported_custom_nodes`:
   - **Priority 1 (Equivalent core-node rewrite)**: Replace non-allowlisted custom nodes with official ComfyUI core nodes (e.g., `CLIPTextEncode`, `EmptyLatentImage`/`EmptySD3LatentImage`, `LoraLoader`, `KSampler`, `SaveImage`).
   - Immediately test the rewritten `api_graph` on the **already-running Native ComfyUI using the exact same fixed seed** as M3:
     ```bash
     uv run ccs native run ./tmp-onboarding/rewritten-api.json --out ./tmp-onboarding/native-rewritten
     ```
   - Visually compare `native-baseline` vs `native-rewritten`. Once equivalent, re-run `ccs workflow scaffold ./tmp-onboarding/rewritten-api.json --from-native ...`.
   - **Priority 2 (Degradation options)**: If a custom node cannot be equivalently replaced by core nodes, **STOP and present clear degradation choices** to the user (e.g., drop optional upscale/detailer branch, simplify multi-pass, or keep this workflow Native-Relay-only) before continuing.
3. Refine `draft.json`:
   - Verify `manifest.parameters` exposes the exact knobs needed by the Creation UI and SillyTavern (`prompt`, `negative`, `width`, `height`, `steps`, `cfg`, `seed`, `ref_*`, or `json` prompt).
   - Verify `report.missing_models` is empty and `dependencies.weight_files` contains locked Drive/HF weights.
4. Upsert & validate (in-place update works on unpublished `draft`/`validated` workflows — no delete-and-reimport needed):
   ```bash
   uv run ccs workflow upsert ./tmp-onboarding/<name>-draft.json
   ```
   Fix any `validation_error` locally and re-run `upsert` until `validation` succeeds.
5. Review model + workflow:
   ```bash
   uv run ccs workflow review <workflow_id>
   ```
6. Confirm GPU spec and CU budget with the user, then run real GPU smoke test (waits for job completion AND lease deletion):
   ```bash
   uv run ccs workflow smoke <workflow_id> --gpu L4 --wait --out ./tmp-onboarding/smoke-out
   ```
   - Visually inspect the downloaded smoke image(s) before accepting!
7. Accept smoke result and publish:
   ```bash
   uv run ccs workflow publish <workflow_id> --smoke-job <smoke_job_id>
   ```

---

## M5 · Creation Relay SillyTavern API Export, Match Check & Test

1. Export the SillyTavern template from the published workflow and verify unique match:
   ```bash
   uv run ccs creation-api export <workflow_id> -o ./tmp-onboarding/<name>-creation-st.json [--key-id <key_id>]
   ```
   - Verify `check.status == "matched"` with exactly 1 match and expected extracted parameters.
   - If `ambiguous`, narrow the target key's authorized versions; if `unmatched`, inspect `check.differences`.
2. Authorize a specific Creation API key if requested:
   ```bash
   uv run ccs creation-api authorize --key-id <key_id> --add <workflow_id>
   ```
3. Run an end-to-end test through `/comfy/creation` and visually inspect the result:
   ```bash
   uv run ccs creation-api test ./tmp-onboarding/<name>-creation-st.json --workflow-id <workflow_id> --seed 42 --out ./tmp-onboarding/creation-api-test
   ```

## Safety & Cost Rules

- Never guess or fabricate model URLs; stop at M1 when models are missing or duplicated.
- Never start a real GPU (`native start`, `workflow smoke`, `creation-api warmup`) without checking `ccs status` for reusable hot instances and CU limits.
- Never accept smoke or deliver a SillyTavern JSON without inspecting the generated output image locally.
