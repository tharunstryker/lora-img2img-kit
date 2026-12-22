"""Tests for scripts/train.py: argument mapping, flag verification and dry runs (no GPU needed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train  # noqa: E402
from models import get_family  # noqa: E402


def _dataset(folder: Path) -> Path:
    folder.mkdir(parents=True)
    for i in (1, 2):
        Image.new("RGB", (32, 32)).save(folder / f"{i:04d}.png")
        (folder / f"{i:04d}.txt").write_text("sks person, x")
    return folder


def _fake_script(path: Path, flags: list[str]) -> Path:
    path.write_text("\n".join(f'parser.add_argument("{f}")' for f in flags))
    return path


def test_flux_args_mapping() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/train_flux.yaml").read_text())
    args, flags = train.build_official_args(cfg, get_family("flux"), Path("ds"), Path("out"), None)
    pairs: dict[str, str] = {}
    for i, token in enumerate(args):
        if token.startswith("--") and i + 1 < len(args) and not args[i + 1].startswith("--"):
            pairs[token] = args[i + 1]
    assert pairs["--pretrained_model_name_or_path"] == "black-forest-labs/FLUX.1-dev"
    assert pairs["--caption_column"] == "text" and pairs["--optimizer"] == "AdamW"
    assert "--gradient_checkpointing" in args and "--guidance_scale" not in args
    assert "--pretrained_model_name_or_path" in flags


def test_unsupported_optimizer_is_rejected() -> None:
    with pytest.raises(ValueError, match="optimizer"):
        train.build_official_args({"optimizer": "lion"}, get_family("sd3"), Path("d"), Path("o"), None)


def test_8bit_adam_and_resume_flags() -> None:
    args, _ = train.build_official_args({"optimizer": "adamw8bit"}, get_family("flux"), Path("d"), Path("o"), "latest")
    assert "--use_8bit_adam" in args and args[-2:] == ["--resume_from_checkpoint", "latest"]


def test_missing_flag_detection() -> None:
    assert train.missing_flags('"--rank" "--seed"', ["--rank", "--seed", "--gone"]) == ["--gone"]


def test_dry_run_flux_with_matching_script(tmp_path: Path) -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/train_flux.yaml").read_text())
    _, flags = train.build_official_args(cfg, get_family("flux"), Path("d"), Path("o"), None)
    script = _fake_script(tmp_path / "script.py", flags)
    out = tmp_path / "out"
    code = train.main(["--config", str(REPO_ROOT / "configs/train_flux.yaml"), "--dataset_dir",
                       str(_dataset(tmp_path / "ds")), "--output_dir", str(out), "--dry_run",
                       "--script_path", str(script)])
    assert code == 0
    assert not (out / "_dataset_imagefolder").exists()   # a dry run writes nothing


def test_dry_run_fails_when_official_script_lacks_a_flag(tmp_path: Path) -> None:
    script = _fake_script(tmp_path / "script.py", ["--rank"])
    with pytest.raises(RuntimeError, match="does not define"):
        train.main(["--config", str(REPO_ROOT / "configs/train_sd3.yaml"), "--dataset_dir",
                    str(_dataset(tmp_path / "ds")), "--output_dir", str(tmp_path / "o"), "--dry_run",
                    "--script_path", str(script)])


def test_builtin_families_dispatch_to_train_lora(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    code = train.main(["--config", str(REPO_ROOT / "configs/train_sdxl_t4.yaml"), "--dataset_dir", "d",
                       "--output_dir", "o", "--dry_run"])
    assert code == 0 and "train_lora.py" in caplog.text


def test_unknown_model_type_is_a_clear_error(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("model_type: banana\n")
    with pytest.raises(ValueError, match="Valid values"):
        train.main(["--config", str(cfg), "--dry_run"])
