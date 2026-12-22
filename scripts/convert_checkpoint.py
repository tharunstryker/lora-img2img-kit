#!/usr/bin/env python3
"""Convert a single-file Stable Diffusion checkpoint into a diffusers folder.

Civitai and similar sites ship models as ONE .safetensors file. The scripts in this repo
(train_lora.py, txt2img.py, img2img.py) read diffusers-format folders, so convert once:

    python scripts/convert_checkpoint.py --input realvisxl.safetensors --output models/realvisxl

Then point your config at the folder (and match model_type):

    base_model: "models/realvisxl"
    model_type: "sdxl"

Supports SDXL and SD 1.5 checkpoints in the original (Stability / A1111) layout. Flux, SD 3 and
SD 2.x checkpoints are detected and rejected with a clear message. Only .safetensors files are
accepted: pickled .ckpt files can run code when loaded.

STATUS: the type detection is unit-tested. The conversion itself uses diffusers'
from_single_file and has not been run end to end by the author. It needs several GB of disk
and downloads small config files from the Hugging Face Hub.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

UNSUPPORTED = {
    "flux": "Flux (needs a different trainer; not supported by this repo)",
    "sd3": "Stable Diffusion 3 / 3.5 (not supported by this repo)",
    "sd2": "Stable Diffusion 2.x (not supported by this repo)",
}


def detect_checkpoint_type(keys: Iterable[str]) -> str | None:
    """Guess the model family from the tensor names of an original-format checkpoint.

    Returns 'sdxl', 'sd15', 'sd2', 'sd3', 'flux', or None if the layout is not recognized.
    """
    names = list(keys)

    def has(fragment: str) -> bool:
        return any(fragment in k for k in names)

    if has("double_blocks.") and has("single_blocks."):
        return "flux"
    if has("joint_blocks."):
        return "sd3"
    if has("conditioner.embedders.1") or has("label_emb"):
        return "sdxl"
    if has("cond_stage_model.model.transformer.resblocks"):
        return "sd2"
    if has("cond_stage_model.transformer") or has("model.diffusion_model.input_blocks"):
        return "sd15"
    return None


def read_keys(path: Path) -> list[str]:
    """Read tensor names from a .safetensors file without loading any weights."""
    from safetensors import safe_open

    with safe_open(str(path), framework="np") as handle:
        return list(handle.keys())


def convert(
    src: Path,
    dst: Path,
    model_type: str,
    dtype_name: str,
    config_repo: str | None,
    overwrite: bool,
) -> None:
    """Load the single file with diffusers and save it as a diffusers folder."""
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} already exists. Use --overwrite to replace it.")
        shutil.rmtree(dst)

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    kwargs: dict[str, object] = {"torch_dtype": dtype, "use_safetensors": True}
    if config_repo:
        kwargs["config"] = config_repo
    if model_type == "sdxl":
        pipeline_cls = StableDiffusionXLPipeline
    else:
        pipeline_cls = StableDiffusionPipeline
        kwargs["load_safety_checker"] = False

    logger.info("Loading %s as %s (%s)...", src.name, model_type, dtype_name)
    pipe = pipeline_cls.from_single_file(str(src), **kwargs)
    logger.info("Saving diffusers folder to %s ...", dst)
    pipe.save_pretrained(str(dst), safe_serialization=True)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Convert a single-file SD/SDXL checkpoint to diffusers format.")
    p.add_argument("--input", type=Path, required=True, help="Path to the .safetensors checkpoint.")
    p.add_argument("--output", type=Path, default=None, help="Output folder (default: models/<file name>).")
    p.add_argument("--model_type", choices=["sdxl", "sd15"], default=None,
                   help="Force the model family. Default: detected from the file.")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16",
                   help="Saved precision (default fp16, about half the size of fp32).")
    p.add_argument("--config_repo", default=None,
                   help="Optional Hugging Face repo or folder with the matching pipeline config.")
    p.add_argument("--dry_run", action="store_true", help="Only detect the model family; do not convert.")
    p.add_argument("--overwrite", action="store_true", help="Replace the output folder if it exists.")
    return p.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    src: Path = args.input
    if not src.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {src}")
    if src.suffix.lower() != ".safetensors":
        raise ValueError(
            "Only .safetensors files are accepted (pickled .ckpt files can run code when loaded). "
            "Re-download the model as safetensors."
        )

    detected = detect_checkpoint_type(read_keys(src))
    logger.info("Detected model family: %s", detected or "unknown")
    if detected in UNSUPPORTED and args.model_type is None:
        raise ValueError(f"This looks like {UNSUPPORTED[detected]}.")
    model_type = args.model_type or detected
    if model_type not in ("sdxl", "sd15"):
        raise ValueError("Could not detect the model family. Pass --model_type sdxl or --model_type sd15.")
    if detected and detected != model_type and detected in ("sdxl", "sd15"):
        logger.warning("You forced %s but the file looks like %s.", model_type, detected)

    if args.dry_run:
        logger.info("Dry run: nothing converted. Use --model_type %s in your config.", model_type)
        return

    dst = args.output or Path("models") / src.stem
    convert(src, dst, model_type, args.dtype, args.config_repo, args.overwrite)
    logger.info("Done. In your config set:  base_model: \"%s\"   model_type: \"%s\"", dst, model_type)
    logger.info("For SDXL training keep vae_model: madebyollin/sdxl-vae-fp16-fix.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
