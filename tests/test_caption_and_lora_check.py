"""Tests for caption appearance stripping and LoRA/base-model compatibility detection.

These import modules that need torch/transformers/diffusers, so they are skipped
when those libraries are not installed (they run on Colab or a local GPU setup).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from caption import format_caption, strip_appearance_phrases  # noqa: E402
from img2img import detect_lora_type, infer_model_type  # noqa: E402


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a man with short black hair wearing a red shirt", "a man wearing a red shirt"),
        ("a woman with brown hair and blue eyes smiling", "a woman smiling"),
        ("a man in a dark room", "a man in a dark room"),
        ("a red car with white wheels", "a red car with white wheels"),
    ],
)
def test_strip_appearance_phrases(text: str, expected: str) -> None:
    assert strip_appearance_phrases(text) == expected


def test_format_caption_prepends_trigger_once() -> None:
    assert format_caption("sks person", "a man smiling") == "sks person, a man smiling"
    assert format_caption("sks person", "sks person, a man smiling") == "sks person, a man smiling"


def test_infer_model_type() -> None:
    assert infer_model_type("stabilityai/stable-diffusion-xl-base-1.0") == "sdxl"
    assert infer_model_type("stable-diffusion-v1-5/stable-diffusion-v1-5") == "sd15"
    assert infer_model_type("/content/drive/MyDrive/excel_models/sd15") == "sd15"
    assert infer_model_type("SG161222/RealVisXL_V5.0") == "sdxl"
    assert infer_model_type("/content/models/juggernautXL") == "sdxl"
    assert infer_model_type("/content/data/xlsx_stuff/sd15") == "sd15"


def test_detect_lora_type() -> None:
    sdxl = ["unet.down_blocks.2.attentions.0.transformer_blocks.2.attn1.to_q.lora_A.weight"]
    sd15 = ["unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight"]
    kohya = ["lora_unet_input_blocks_4_1_transformer_blocks_2_attn1_to_q.lora_down.weight"]
    assert detect_lora_type(sdxl) == "sdxl"
    assert detect_lora_type(sd15) == "sd15"
    assert detect_lora_type(kohya) is None  # unknown format: do not block
