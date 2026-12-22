"""Tests for YAML training configuration loading and validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("peft")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_lora import load_config


def test_load_sdxl_config() -> None:
    """Default SDXL config loads with expected research-backed training defaults."""
    cfg = load_config(REPO_ROOT / "configs/train_sdxl.yaml")
    assert cfg.model_type == "sdxl"
    assert cfg.base_model == "stabilityai/stable-diffusion-xl-base-1.0"
    assert cfg.vae_model == "madebyollin/sdxl-vae-fp16-fix"
    assert cfg.resolution == 1024
    assert cfg.rank == 16
    assert cfg.learning_rate == pytest.approx(1e-4)
    assert cfg.train_text_encoder is True
    assert cfg.text_encoder_lr == pytest.approx(2e-5)
    assert cfg.snr_gamma == pytest.approx(5.0)
    assert cfg.noise_offset == pytest.approx(0.05)
    assert cfg.cache_latents is True
    assert cfg.optimizer == "adamw8bit"
    assert cfg.checkpoints_total_limit == 6


def test_load_sd15_config() -> None:
    """Default SD 1.5 config loads with 512px resolution for T4 smoke tests."""
    cfg = load_config(REPO_ROOT / "configs/train_sd15.yaml")
    assert cfg.model_type == "sd15"
    assert cfg.resolution == 512
    assert cfg.rank == 16
    assert cfg.snr_gamma == pytest.approx(5.0)


def test_missing_required_config_key_raises(tmp_path: Path) -> None:
    """Missing required keys in YAML raises a clear ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.safe_dump({"resolution": 1024}), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required config keys"):
        load_config(bad_yaml)


def test_invalid_optimizer_raises(tmp_path: Path) -> None:
    """Unsupported optimizer name raises ValueError."""
    bad_yaml = tmp_path / "bad_opt.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
                "optimizer": "sgd_invalid",
                "resolution": 1024,
                "max_train_steps": 100,
                "trigger_word": "sks person",
                "output_dir": "outputs/test",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="optimizer must be"):
        load_config(bad_yaml)


def test_load_sdxl_t4_preset() -> None:
    """The T4 preset keeps SDXL but shrinks it to fit a 15 GB GPU."""
    cfg = load_config(REPO_ROOT / "configs/train_sdxl_t4.yaml")
    assert cfg.model_type == "sdxl"
    assert cfg.resolution == 768
    assert cfg.rank == 32
    assert cfg.train_text_encoder is False
    assert cfg.optimizer == "adamw"
