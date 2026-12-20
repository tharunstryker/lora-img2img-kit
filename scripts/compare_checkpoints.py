"""Generate a 1D or 2D comparison grid of img2img outputs across LoRA checkpoints.

Uses the same input image and random seed across every checkpoint in an output
directory (plus an optional base-model baseline). Pass multiple --prompts to
render a multi-row grid (rows = prompts, columns = checkpoints) with
aspect-preserving letterboxed tiles.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from img2img import (
    infer_model_type,
    letterbox_tile,
    load_img2img_pipeline,
    prepare_init_image,
    validate_lora_matches_base,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def discover_checkpoints(checkpoints_dir: Path) -> list[tuple[str, Path]]:
    """Find checkpoint .safetensors files sorted by step number, with final last."""
    if not checkpoints_dir.exists():
        raise FileNotFoundError(f"Checkpoints directory not found: {checkpoints_dir}")

    items: list[tuple[int, str, Path]] = []
    seen_labels: set[str] = set()
    for path in sorted(checkpoints_dir.rglob("*.safetensors")):
        if path.name == "pytorch_lora_weights.safetensors":
            parent_name = path.parent.name
            match = re.search(r"checkpoint-(\d+)", parent_name)
            if match:
                step = int(match.group(1))
                items.append((step, f"step-{step}", path))
            elif "final" in parent_name.lower():
                items.append((10**9, "final", path))
            elif path.parent == checkpoints_dir:
                if not (checkpoints_dir / "final" / "pytorch_lora_weights.safetensors").exists():
                    items.append((10**9, "final", path))
            else:
                items.append((10**8, parent_name, path))
        else:
            match = re.search(r"(\d+)", path.stem)
            step = int(match.group(1)) if match else 10**8
            items.append((step, path.stem, path))

    items.sort(key=lambda x: x[0])
    deduped: list[tuple[str, Path]] = []
    for _, label, p in items:
        if label not in seen_labels:
            seen_labels.add(label)
            deduped.append((label, p))
    return deduped


def build_labeled_grid(
    rows: list[list[tuple[str, Image.Image]]],
    tile_size: int = 512,
    header_height: int = 36,
    padding: int = 12,
) -> Image.Image:
    """Assemble a 2D grid of labeled (label, image) tiles preserving aspect ratio."""
    if not rows or not rows[0]:
        raise ValueError("No images provided to build comparison grid.")

    num_rows = len(rows)
    num_cols = max(len(row) for row in rows)
    width = num_cols * tile_size + (num_cols + 1) * padding
    height = num_rows * (tile_size + header_height) + (num_rows + 1) * padding
    canvas = Image.new("RGB", (width, height), color=(24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for r_idx, row in enumerate(rows):
        for c_idx, (label, img) in enumerate(row):
            x = padding + c_idx * (tile_size + padding)
            y = padding + r_idx * (tile_size + header_height + padding)
            tile = letterbox_tile(img, tile_size)
            canvas.paste(tile, (x, y + header_height))
            draw.text((x + 6, y + 10), label[:48], fill=(244, 244, 245), font=font)

    return canvas


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for checkpoint comparison."""
    parser = argparse.ArgumentParser(
        description="Render a side-by-side comparison grid across LoRA checkpoints."
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="stabilityai/stable-diffusion-xl-base-1.0",
        help="Hugging Face model ID or local path for the base model.",
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=Path,
        required=True,
        help="Training output directory containing checkpoint folders or .safetensors files.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Input reference image for img2img.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        nargs="+",
        required=True,
        help="One or more prompts (each prompt becomes a row in the output grid).",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="blurry, low quality, deformed, distorted face",
        help="Negative prompt.",
    )
    parser.add_argument("--strength", type=float, default=0.55, help="Denoising strength.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed for all checkpoints.")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps.")
    parser.add_argument("--guidance", type=float, default=7.0, help="Guidance scale.")
    parser.add_argument("--lora_scale", type=float, default=0.85, help="LoRA adapter scale.")
    parser.add_argument(
        "--include_base",
        action="store_true",
        help="Include input image and base-model-only (no LoRA) output on the left.",
    )
    parser.add_argument(
        "--tile_size",
        type=int,
        default=512,
        help="Square display size for each tile in the output grid (default: 512).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/checkpoint_comparison.png"),
        help="Output path for the comparison grid PNG.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point for checkpoint comparison grid generation."""
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    checkpoints = discover_checkpoints(args.checkpoints_dir)
    if not checkpoints:
        raise ValueError(f"No .safetensors checkpoints found in {args.checkpoints_dir}")

    model_type = infer_model_type(args.base_model)
    for _, ckpt_path in checkpoints:
        validate_lora_matches_base(ckpt_path, model_type)

    target_long_side = 1024 if model_type == "sdxl" else 512
    vae_model = "madebyollin/sdxl-vae-fp16-fix" if model_type == "sdxl" else None
    pipe = load_img2img_pipeline(
        base_model=args.base_model,
        lora_paths=None,
        vae_model=vae_model,
    )
    init_image = prepare_init_image(args.image, target_long_side=target_long_side)
    grid_rows: list[list[tuple[str, Image.Image]]] = [[] for _ in args.prompt]

    if args.include_base:
        for p_idx, prompt in enumerate(args.prompt):
            grid_rows[p_idx].append((f"input | P{p_idx + 1}", init_image))
            gen = torch.Generator(device=pipe.device).manual_seed(args.seed)
            base_out = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                strength=args.strength,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=gen,
            ).images[0]
            grid_rows[p_idx].append((f"base | P{p_idx + 1}", base_out))

    for label, ckpt_path in checkpoints:
        logger.info("Evaluating checkpoint %s (%s)", label, ckpt_path)
        pipe.unload_lora_weights()
        pipe.load_lora_weights(str(ckpt_path), adapter_name="identity")
        pipe.set_adapters(["identity"], adapter_weights=[args.lora_scale])

        for p_idx, prompt in enumerate(args.prompt):
            gen = torch.Generator(device=pipe.device).manual_seed(args.seed)
            out_img = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt or None,
                image=init_image,
                strength=args.strength,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=gen,
            ).images[0]
            tile_label = label if len(args.prompt) == 1 else f"{label} | P{p_idx + 1}"
            grid_rows[p_idx].append((tile_label, out_img))

    grid = build_labeled_grid(grid_rows, tile_size=args.tile_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    logger.info("Saved comparison grid (%dx%d) to %s", len(grid_rows), len(grid_rows[0]), args.output)


if __name__ == "__main__":
    main()
