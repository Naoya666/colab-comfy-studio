"""Tests for Inpaint mask topology detection in native_form.py and built-in Inpaint presets."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))


def test_illustrious_inpaint_preset_topology_and_form_binding():
    from app.gpu import native_form, native_presets

    preset = native_presets.get_preset("illustrious-sdxl-inpaint")
    assert preset is not None
    assert preset["tier"] == "advanced"
    assert preset["category_label"] == "局部重绘"
    assert len(preset["models"]) == 1
    assert preset["models"][0]["name"] == "wai_illustrious_sdxl_v17.safetensors"

    form = native_form.inspect_api_graph_form(preset["api_graph"], preset_id="illustrious-sdxl-inpaint")
    by_key = {f["key"]: f for f in form["fields"]}

    # Base image & BW mask detected with paired base_image_key
    assert by_key["image_3"]["image_role"] == "image"
    assert "mask_mode" not in by_key["image_3"]
    assert by_key["image_4"]["image_role"] == "mask"
    assert by_key["image_4"]["mask_mode"] == "bw_image"
    assert by_key["image_4"]["base_image_key"] == "image_3"

    # VAEEncodeForInpaint.grow_mask_by exposed in options
    assert "grow_mask_by" in by_key
    assert by_key["grow_mask_by"]["section"] == "options"
    assert by_key["grow_mask_by"]["default"] == 8

    patched, resolved, _ = native_form.apply_form_values(
        preset["api_graph"],
        form["fields"],
        {
            "image_3": "portrait_01.png",
            "image_4": "mask_12345.png",
            "grow_mask_by": 12,
            "denoise": 0.78,
        },
    )
    assert patched["3"]["inputs"]["image"] == "portrait_01.png"
    assert patched["4"]["inputs"]["image"] == "mask_12345.png"
    assert patched["6"]["inputs"]["grow_mask_by"] == 12
    assert patched["9"]["inputs"]["denoise"] == 0.78
    assert resolved["grow_mask_by"] == 12


def test_moss_inpaint_preset_topology_and_grow_mask_option():
    from app.gpu import native_form, native_presets

    preset = native_presets.get_preset("moss-image-inpaint")
    assert preset is not None
    assert preset["tier"] == "advanced"
    model_names = {m["name"] for m in preset["models"]}
    assert {
        "moss_image_sft_int8_convrot.safetensors",
        "qwen3.5_9b_w4a8_gptq.safetensors",
        "flux2-vae.safetensors",
    } <= model_names

    form = native_form.inspect_api_graph_form(preset["api_graph"], preset_id="moss-image-inpaint")
    by_key = {f["key"]: f for f in form["fields"]}

    assert by_key["image_5"]["image_role"] == "image"
    assert by_key["image_6"]["image_role"] == "mask"
    assert by_key["image_6"]["mask_mode"] == "bw_image"
    assert by_key["image_6"]["base_image_key"] == "image_5"

    assert "grow_mask_expand" in by_key
    assert by_key["grow_mask_expand"]["section"] == "options"
    assert by_key["grow_mask_expand"]["default"] == 8

    patched, _, _ = native_form.apply_form_values(
        preset["api_graph"],
        form["fields"],
        {"image_5": "poster.png", "image_6": "mask_99.png", "grow_mask_expand": 16},
    )
    assert patched["5"]["inputs"]["image"] == "poster.png"
    assert patched["6"]["inputs"]["image"] == "mask_99.png"
    assert patched["8"]["inputs"]["expand"] == 16


def test_single_load_image_alpha_mask_and_load_image_mask_detection():
    from app.gpu import native_form

    # Case 1: Single LoadImage with slot 1 (MASK) connected -> alpha mask mode
    alpha_graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "photo.png"}},
        "3": {
            "class_type": "VAEEncodeForInpaint",
            "inputs": {"pixels": ["2", 0], "vae": ["1", 2], "mask": ["2", 1], "grow_mask_by": 6},
        },
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "test", "clip": ["1", 1]}},
    }
    alpha_form = native_form.inspect_api_graph_form(alpha_graph)
    by_key = {f["key"]: f for f in alpha_form["fields"]}
    assert by_key["image_2"]["image_role"] == "image"
    assert by_key["image_2"]["mask_mode"] == "alpha"

    # Case 2: LoadImageMask node paired with base LoadImage -> bw_image mask role
    lim_graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "scene.png"}},
        "2": {"class_type": "LoadImageMask", "inputs": {"image": "scene_mask.png", "channel": "red"}},
        "3": {"class_type": "GrowMask", "inputs": {"mask": ["2", 0], "expand": 10, "tapered_corners": True}},
    }
    lim_form = native_form.inspect_api_graph_form(lim_graph)
    lim_by_key = {f["key"]: f for f in lim_form["fields"]}
    assert lim_by_key["image_1"]["image_role"] == "image"
    assert lim_by_key["image_2"]["image_role"] == "mask"
    assert lim_by_key["image_2"]["mask_mode"] == "bw_image"
    assert lim_by_key["image_2"]["base_image_key"] == "image_1"
    assert lim_by_key["grow_mask_expand"]["default"] == 10
