"""Tests for the model registry (no GPU, torch or diffusers needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from models import FAMILIES, get_family, infer_family  # noqa: E402


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("black-forest-labs/FLUX.1-dev", "flux"),
        ("stabilityai/stable-diffusion-3.5-medium", "sd3"),
        ("stabilityai/stable-diffusion-xl-base-1.0", "sdxl"),
        ("SG161222/RealVisXL_V5.0", "sdxl"),
        ("stable-diffusion-v1-5/stable-diffusion-v1-5", "sd15"),
        ("/content/drive/MyDrive/excel_models/sd15", "sd15"),
    ],
)
def test_infer_family(name: str, expected: str) -> None:
    assert infer_family(name) == expected


def test_unknown_family_lists_valid_keys() -> None:
    with pytest.raises(ValueError, match="sd15"):
        get_family("nope")


def test_registry_is_consistent() -> None:
    for key, fam in FAMILIES.items():
        assert fam.key == key
        if fam.trainer == "diffusers_example":
            assert fam.example_script and fam.status == "experimental"
            assert fam.min_vram_gb
        else:
            assert fam.trainer == "builtin" and fam.example_script is None
