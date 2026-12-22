"""Tests for checkpoint-type detection (no GPU, torch or diffusers needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
from safetensors.numpy import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from convert_checkpoint import detect_checkpoint_type, read_keys  # noqa: E402

SDXL_KEYS = [
    "model.diffusion_model.label_emb.0.0.weight",
    "conditioner.embedders.0.transformer.text_model.embeddings.position_ids",
    "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
]
SD15_KEYS = [
    "model.diffusion_model.input_blocks.0.0.weight",
    "cond_stage_model.transformer.text_model.embeddings.position_ids",
    "first_stage_model.encoder.conv_in.weight",
]


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (SDXL_KEYS, "sdxl"),
        (SD15_KEYS, "sd15"),
        (["cond_stage_model.model.transformer.resblocks.0.attn.in_proj_weight",
          "model.diffusion_model.input_blocks.0.0.weight"], "sd2"),
        (["model.diffusion_model.joint_blocks.0.x_block.attn.qkv.weight"], "sd3"),
        (["double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight"], "flux"),
        (["something.else.weight"], None),
    ],
)
def test_detect_checkpoint_type(keys: list[str], expected: str | None) -> None:
    assert detect_checkpoint_type(keys) == expected


def test_read_keys_from_safetensors_file(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    save_file({k: np.zeros((2,), dtype=np.float32) for k in SDXL_KEYS}, str(path))
    assert sorted(read_keys(path)) == sorted(SDXL_KEYS)
    assert detect_checkpoint_type(read_keys(path)) == "sdxl"
