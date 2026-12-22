#!/usr/bin/env python3
"""Text-to-image generation with a trained LoRA (SDXL or SD 1.5).

This is the main way to use a character or identity LoRA: describe a new scene in
the prompt and the LoRA supplies the person. Use --compare_base to also render the
same seeds WITHOUT the LoRA so you can see what the LoRA changes.

Families: sd15 and sdxl are tested. flux and sd3 are EXPERIMENTAL here (never run by the author;
they need a 24 GB-class GPU, or --cpu_offload and patience).

Examples:
    python scripts/txt2img.py \
        --base_model stabilityai/stable-diffusion-xl-base-1.0 \
        --lora_path outputs/sdxl_char \
        --prompt "zxchar, portrait photo of a woman, studio lighting, photorealistic" \
        --seeds 1-4 --width 768 --height 768 --compare_base \
        --output_dir outputs/test

    python scripts/txt2img.py --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
        --lora_path outputs/sd15_char --prompt "zxchar, photo of a woman in a cafe"
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import torch
from diffusers import AutoencoderKL, AutoPipelineForText2Image
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from img2img import letterbox_tile, resolve_lora_safetensors, validate_lora_matches_base
from models import FAMILIES, ModelFamily, get_family, infer_family

logger = logging.getLogger(__name__)

DEFAULT_NEGATIVE = (
    "painting, illustration, drawing, cartoon, anime, 3d render, blurry, "
    "deformed face, watermark, text"
)


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed spec such as '42', '1,2,3', '1-4' or '1-3,10' into a list of ints."""
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part[1:]:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"Invalid seed range '{part}': end is smaller than start.")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"No seeds found in '{spec}'.")
    return seeds


def pick_dtype(family: ModelFamily) -> torch.dtype:
    """bf16 on Ampere or newer GPUs, fp16 on older ones (a T4 only emulates bf16, slowly).

    Flux and SD 3 are meant to run in bf16, so they always use it on a GPU.
    """
    if not torch.cuda.is_available():
        return torch.float32
    if family.key in ("flux", "sd3"):
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load_pipeline(
    base_model: str,
    family: ModelFamily,
    vae_model: str | None,
    disable_safety_checker: bool,
    cpu_offload: bool,
) -> AutoPipelineForText2Image:
    """Load the base text-to-image pipeline on the best available device."""
    dtype = pick_dtype(family)
    kwargs: dict[str, object] = {"torch_dtype": dtype}
    if vae_model:
        logger.info("Loading VAE: %s", vae_model)
        kwargs["vae"] = AutoencoderKL.from_pretrained(vae_model, torch_dtype=dtype)
    if disable_safety_checker and family.key == "sd15":
        kwargs["safety_checker"] = None
    logger.info("Loading base pipeline: %s (%s)", base_model, dtype)
    pipe = AutoPipelineForText2Image.from_pretrained(base_model, **kwargs)
    if cpu_offload:
        pipe.enable_model_cpu_offload()   # slower, but fits big models on smaller GPUs
    else:
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def render(
    pipe: AutoPipelineForText2Image,
    prompt: str,
    negative_prompt: str,
    seeds: list[int],
    width: int,
    height: int,
    steps: int,
    guidance: float,
    lora_scale: float | None,
    family: ModelFamily,
) -> list[Image.Image]:
    """Render one image per seed. lora_scale=None means no LoRA scaling is passed."""
    device = pipe.device
    images: list[Image.Image] = []
    for seed in seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        extra: dict[str, object] = {}
        if lora_scale is not None:
            extra[family.lora_kwarg] = {"scale": lora_scale}
        if family.supports_negative_prompt and negative_prompt:
            extra["negative_prompt"] = negative_prompt
        result = pipe(
            prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
            **extra,
        )
        images.append(result.images[0])
    return images


def save_images(
    images: list[Image.Image], seeds: list[int], out_dir: Path, tag: str, meta: dict[str, object]
) -> None:
    """Save each image as PNG with the generation settings embedded as metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for img, seed in zip(images, seeds):
        info = PngInfo()
        info.add_text("lora_img2img_kit", json.dumps({**meta, "seed": seed}, default=str))
        img.save(out_dir / f"{tag}_seed{seed}.png", pnginfo=info)


def build_grid(rows: list[list[Image.Image]], tile: int) -> Image.Image:
    """Arrange rows of images into a contact sheet, keeping each image's aspect ratio."""
    cols = max(len(r) for r in rows)
    grid = Image.new("RGB", (tile * cols, tile * len(rows)), "white")
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            grid.paste(letterbox_tile(img, tile), (tile * c, tile * r))
    return grid


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Text-to-image with an optional trained LoRA.")
    p.add_argument("--base_model", default="stabilityai/stable-diffusion-xl-base-1.0",
                   help="Hugging Face model ID or local path of the base model.")
    p.add_argument("--model_type", choices=list(FAMILIES), default=None,
                   help="Force the model family. Default: guessed from the --base_model name.")
    p.add_argument("--vae_model", default=None,
                   help="Optional VAE. Defaults to madebyollin/sdxl-vae-fp16-fix for SDXL.")
    p.add_argument("--lora_path", type=Path, default=None,
                   help="LoRA folder (with pytorch_lora_weights.safetensors) or a .safetensors file.")
    p.add_argument("--lora_scale", type=float, default=1.0, help="LoRA strength (default 1.0).")
    p.add_argument("--prompt", required=True, action="append",
                   help="Prompt. Repeat the flag to render several prompts.")
    p.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE)
    p.add_argument("--seeds", default="42", help="Seeds, e.g. '42', '1,2,3' or '1-4'.")
    p.add_argument("--width", type=int, default=None, help="Default: 512 (SD 1.5), 1024 (SDXL, Flux, SD 3).")
    p.add_argument("--height", type=int, default=None, help="Default: 512 (SD 1.5), 1024 (SDXL, Flux, SD 3).")
    p.add_argument("--steps", type=int, default=None, help="Default depends on the model family.")
    p.add_argument("--guidance", type=float, default=None, help="Default depends on the model family.")
    p.add_argument("--cpu_offload", action="store_true",
                   help="Keep weights on the CPU and move parts to the GPU as needed (for big models).")
    p.add_argument("--compare_base", action="store_true",
                   help="Also render the same seeds without the LoRA (first row of the grid).")
    p.add_argument("--disable_safety_checker", action="store_true",
                   help="SD 1.5 only: skip the safety checker (it can return black images by mistake).")
    p.add_argument("--output_dir", type=Path, default=Path("outputs/txt2img"))
    return p.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    family = get_family(args.model_type or infer_family(args.base_model))
    if family.status != "tested":
        logger.warning("%s is EXPERIMENTAL here: this path has never been run by the author.", family.label)
    width = args.width or family.default_size
    height = args.height or family.default_size
    steps = args.steps or family.default_steps
    guidance = args.guidance if args.guidance is not None else family.default_guidance
    if width % 8 or height % 8:
        raise ValueError("--width and --height must be multiples of 8.")
    seeds = parse_seeds(args.seeds)

    lora_file: Path | None = None
    if args.lora_path is not None:
        if family.key in ("sdxl", "sd15"):
            validate_lora_matches_base(args.lora_path, family.key)
        else:
            logger.warning("Skipping the LoRA/base compatibility check (only available for SDXL and SD 1.5).")
        lora_file = resolve_lora_safetensors(args.lora_path)
    elif args.compare_base:
        raise ValueError("--compare_base needs --lora_path.")

    vae_model = args.vae_model
    if vae_model is None and family.key == "sdxl":
        vae_model = "madebyollin/sdxl-vae-fp16-fix"

    pipe = load_pipeline(args.base_model, family, vae_model, args.disable_safety_checker, args.cpu_offload)

    base_rows: dict[str, list[Image.Image]] = {}
    if args.compare_base:
        for i, prompt in enumerate(args.prompt):
            logger.info("Rendering %d base images (no LoRA) for prompt %d", len(seeds), i)
            imgs = render(pipe, prompt, args.negative_prompt, seeds, width, height,
                          steps, guidance, None, family)
            base_rows[prompt] = imgs
            save_images(imgs, seeds, args.output_dir, f"p{i}_base",
                        {"prompt": prompt, "lora": None, "base_model": args.base_model})

    if lora_file is not None:
        logger.info("Loading LoRA: %s (scale=%.2f)", lora_file, args.lora_scale)
        pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)

    grid_rows: list[list[Image.Image]] = []
    for i, prompt in enumerate(args.prompt):
        logger.info("Rendering %d images for prompt %d: %s", len(seeds), i, prompt)
        imgs = render(pipe, prompt, args.negative_prompt, seeds, width, height, steps,
                      guidance, args.lora_scale if lora_file else None, family)
        save_images(imgs, seeds, args.output_dir, f"p{i}_lora" if lora_file else f"p{i}",
                    {"prompt": prompt, "negative_prompt": args.negative_prompt,
                     "lora": str(lora_file) if lora_file else None, "lora_scale": args.lora_scale,
                     "base_model": args.base_model, "steps": steps, "guidance": guidance,
                     "family": family.key})
        if prompt in base_rows:
            grid_rows.append(base_rows[prompt])
        grid_rows.append(imgs)

    grid_path = args.output_dir / "grid.png"
    build_grid(grid_rows, tile=384).save(grid_path)
    logger.info("Saved %d images and %s", sum(len(r) for r in grid_rows), grid_path)
    if args.compare_base:
        logger.info("Grid rows: no LoRA first, then LoRA, repeated for each prompt.")


if __name__ == "__main__":
    main()
