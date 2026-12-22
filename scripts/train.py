#!/usr/bin/env python3
"""One entry point for training, for every supported model family.

    python scripts/train.py --config configs/train_sdxl_t4.yaml --dataset_dir data/processed --output_dir outputs/char

* sd15 / sdxl  -> runs our own trainer (scripts/train_lora.py). Tested.
* flux / sd3   -> EXPERIMENTAL. Converts your dataset to the Hugging Face imagefolder layout, downloads the
  official diffusers example script that matches your installed diffusers version, checks that every flag
  we pass really exists in it, and launches it. We do not re-implement these trainers.

Use --dry_run to print the exact command without running anything.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import logging
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

import yaml

from export_dataset import export_imagefolder
from models import ModelFamily, get_family

logger = logging.getLogger(__name__)

SCRIPTS_DIR = Path(__file__).resolve().parent
FALLBACK_DIFFUSERS_VERSION = "0.32.2"  # the version pinned in requirements.txt
OFFICIAL_URL = "https://raw.githubusercontent.com/huggingface/diffusers/v{version}/examples/dreambooth/{name}"


def load_raw_config(path: Path) -> dict[str, Any]:
    """Read the YAML config as a plain dict."""
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping.")
    return data


def pick_mixed_precision(requested: str) -> str:
    """'auto' means bf16 on Ampere or newer GPUs and fp16 on older ones."""
    if requested != "auto":
        return {"bf16": "bf16", "fp16": "fp16", "no": "no"}.get(requested, requested)
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
            return "fp16"
    except Exception:  # torch missing or unusable: best-effort check only
        pass
    return "bf16"


def installed_diffusers_version(override: str | None) -> str:
    """Version of diffusers to match the official script to."""
    if override:
        return override
    try:
        return metadata.version("diffusers")
    except metadata.PackageNotFoundError:
        logger.warning("diffusers is not installed; using %s for the official script.", FALLBACK_DIFFUSERS_VERSION)
        return FALLBACK_DIFFUSERS_VERSION


def fetch_official_script(name: str, version: str, cache_dir: Path) -> Path:
    """Download (once) the official example script at the tag matching `version`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / f"{Path(name).stem}_v{version}.py"
    if dest.is_file():
        return dest
    url = OFFICIAL_URL.format(version=version, name=name)
    logger.info("Downloading official script: %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            dest.write_bytes(response.read())
    except OSError as exc:
        raise RuntimeError(
            f"Could not download {url} ({exc}). Download it manually and pass --script_path."
        ) from exc
    return dest


def build_official_args(cfg: dict[str, Any], family: ModelFamily, dataset_folder: Path, output_dir: Path,
                        resume: str | None) -> tuple[list[str], list[str]]:
    """Translate our config into the official script's flags.

    Returns (arguments, flags_to_verify). Every flag name in the first list is checked against the
    downloaded script before launching, so a renamed flag fails loudly instead of silently.
    """
    trigger = str(cfg.get("trigger_word", "sks person"))
    optimizer = str(cfg.get("optimizer", "adamw")).lower()
    if optimizer not in ("adamw", "adamw8bit", "prodigy"):
        raise ValueError(f"optimizer '{optimizer}' is not supported for {family.key}. Use adamw, adamw8bit or prodigy.")

    args = [
        "--pretrained_model_name_or_path", str(cfg.get("base_model", family.example_base)),
        "--dataset_name", str(dataset_folder),
        "--caption_column", "text",
        "--instance_prompt", str(cfg.get("instance_prompt", trigger)),   # only a fallback; captions are used
        "--output_dir", str(output_dir),
        "--resolution", str(cfg.get("resolution", 512)),
        "--center_crop",
        "--train_batch_size", str(cfg.get("batch_size", 1)),
        "--gradient_accumulation_steps", str(cfg.get("gradient_accumulation", 4)),
        "--rank", str(cfg.get("rank", 16)),
        "--learning_rate", str(cfg.get("learning_rate", 1e-4)),
        "--lr_scheduler", str(cfg.get("lr_scheduler", "constant")),
        "--lr_warmup_steps", str(cfg.get("lr_warmup_steps", 0)),
        "--max_train_steps", str(cfg.get("max_train_steps", 500)),
        "--checkpointing_steps", str(cfg.get("checkpoint_every", 100)),
        "--seed", str(cfg.get("seed", 42)),
        "--mixed_precision", pick_mixed_precision(str(cfg.get("mixed_precision", "auto"))),
        "--optimizer", "prodigy" if optimizer == "prodigy" else "AdamW",
    ]
    if cfg.get("validation_prompt"):
        args += ["--validation_prompt", str(cfg["validation_prompt"]),
                 "--num_validation_images", str(cfg.get("num_validation_images", 1))]
    if family.key == "flux" and cfg.get("guidance_scale") is not None:
        args += ["--guidance_scale", str(cfg["guidance_scale"])]
    if cfg.get("gradient_checkpointing", True):
        args.append("--gradient_checkpointing")
    if cfg.get("cache_latents", True):
        args.append("--cache_latents")
    if cfg.get("random_flip", False):
        args.append("--random_flip")
    if optimizer == "adamw8bit":
        args.append("--use_8bit_adam")
    if cfg.get("train_text_encoder", False):
        args.append("--train_text_encoder")
    if resume:
        args += ["--resume_from_checkpoint", resume]
    flags = sorted({a for a in args if a.startswith("--")})
    return args, flags


def missing_flags(script_text: str, flags: Iterable[str]) -> list[str]:
    """Flags we pass that do not appear in the official script's source."""
    return [f for f in flags if f'"{f}"' not in script_text]


def print_banner(family: ModelFamily) -> None:
    """Tell the user plainly what they are about to run."""
    logger.warning("=" * 70)
    logger.warning("%s: status = %s", family.label, family.status.upper())
    if family.status != "tested":
        logger.warning("This path launches the OFFICIAL diffusers script and has never been run by the")
        logger.warning("author of this repo. Expect a %s GB-class GPU, not a Colab T4.", family.min_vram_gb)
    if family.gated:
        logger.warning("The model is gated: accept its license on Hugging Face and log in")
        logger.warning("(huggingface-cli login, or set HF_TOKEN) before the first run.")
    logger.warning("=" * 70)


def warn_if_gpu_too_small(family: ModelFamily) -> None:
    """Warn (never block) when the detected GPU is below the expected memory."""
    try:
        import torch

        if family.min_vram_gb and torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if gb < family.min_vram_gb:
                logger.warning("Your GPU has %.0f GB; %s usually needs about %d GB. Expect out-of-memory errors.",
                               gb, family.label, family.min_vram_gb)
    except Exception:  # torch missing or unusable: best-effort check only
        pass


def run_builtin(args: argparse.Namespace, dataset_dir: Path, output_dir: Path) -> int:
    """sd15 / sdxl: hand over to our own trainer unchanged."""
    cmd = [sys.executable, str(SCRIPTS_DIR / "train_lora.py"), "--config", str(args.config),
           "--dataset_dir", str(dataset_dir), "--output_dir", str(output_dir)]
    if args.resume_from_checkpoint:
        cmd += ["--resume_from_checkpoint", args.resume_from_checkpoint]
    logger.info("Command: %s", " ".join(cmd))
    return 0 if args.dry_run else subprocess.run(cmd, check=False).returncode


def run_official(args: argparse.Namespace, cfg: dict[str, Any], family: ModelFamily,
                 dataset_dir: Path, output_dir: Path) -> int:
    """flux / sd3: export the dataset, fetch the official script, verify flags, launch."""
    assert family.example_script is not None
    print_banner(family)
    warn_if_gpu_too_small(family)

    if args.script_path:
        script = args.script_path
    else:
        script = fetch_official_script(family.example_script, installed_diffusers_version(args.diffusers_version),
                                       args.cache_dir)
    script_text = script.read_text(encoding="utf-8")

    hf_dir = output_dir / "_dataset_imagefolder"
    if args.dry_run:
        logger.info("Dry run: would export the dataset to %s", hf_dir)
    else:
        n = export_imagefolder(dataset_dir, hf_dir)
        logger.info("Exported %d images + captions to %s", n, hf_dir)

    official_args, flags = build_official_args(cfg, family, hf_dir, output_dir, args.resume_from_checkpoint)
    absent = missing_flags(script_text, flags)
    if absent:
        raise RuntimeError(
            f"The official script {script.name} does not define: {', '.join(absent)}. "
            "It probably changed between diffusers versions; check its --help and adjust."
        )

    cmd = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", "1", str(script), *official_args]
    logger.info("Command: %s", " ".join(cmd))
    return 0 if args.dry_run else subprocess.run(cmd, check=False).returncode


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Train a LoRA for any supported model family.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset_dir", type=Path, default=None, help="Default: dataset_dir from the config.")
    p.add_argument("--output_dir", type=Path, default=None, help="Default: output_dir from the config.")
    p.add_argument("--resume_from_checkpoint", default=None, help="'latest' or a checkpoint folder.")
    p.add_argument("--dry_run", action="store_true", help="Print the command; do not train.")
    p.add_argument("--script_path", type=Path, default=None, help="Use this local copy of the official script.")
    p.add_argument("--diffusers_version", default=None, help="Tag of the official script to download.")
    p.add_argument("--cache_dir", type=Path, default=SCRIPTS_DIR / "_official")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    """Entry point. Returns the trainer's exit code."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    cfg = load_raw_config(args.config)
    family = get_family(str(cfg.get("model_type", "")))
    dataset_dir = args.dataset_dir or Path(str(cfg.get("dataset_dir", "data/processed")))
    output_dir = args.output_dir or Path(str(cfg.get("output_dir", "outputs/lora")))
    if family.trainer == "builtin":
        return run_builtin(args, dataset_dir, output_dir)
    return run_official(args, cfg, family, dataset_dir, output_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
