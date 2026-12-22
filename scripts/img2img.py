"""Run img2img inference using a base SDXL or SD 1.5 model and trained LoRA(s).

Features:
- Automatic base-model resolution scaling (long side ~1024 for SDXL, ~512 for SD 1.5).
- Safetensors key validation to catch SDXL/SD 1.5 LoRA mismatches early.
- Single-image mode and batch folder mode.
- Multi-LoRA stacking (pass multiple --lora_path / --lora_scale values).
- 2D Strength x LoRA-scale sweep grid (--sweep_strengths / --sweep_scales) with aspect-preserving tiles.
- Optional two-pass detail refinement (--two_pass) and embedded PNG metadata.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Iterable

import torch
from diffusers import AutoPipelineForImage2Image, AutoencoderKL, DPMSolverMultistepScheduler
from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.PngImagePlugin import PngInfo
from safetensors import safe_open
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import SUPPORTED_EXTENSIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


_SDXL_NAME_RE = re.compile(r"sdxl|xl(?![a-z])")


def infer_model_type(base_model: str) -> str:
    """Infer 'sdxl' or 'sd15' from the base model name or path.

    Matches 'sdxl' or 'xl' not followed by a letter (e.g. 'stable-diffusion-xl-base-1.0',
    'RealVisXL_V5.0', 'juggernautXL'), so paths such as '.../excel/...' or 'xlsx' are not
    mistaken for SDXL. If a model name still fools it, pass --model_type explicitly.
    """
    return "sdxl" if _SDXL_NAME_RE.search(base_model.lower()) else "sd15"


def detect_lora_type(keys: list[str]) -> str | None:
    """Return 'sdxl' or 'sd15' for diffusers-format LoRA keys, or None if unrecognized.

    Only diffusers/peft-style keys (prefixed 'unet.' or 'text_encoder') are judged.
    Other formats (e.g. kohya 'lora_unet_...' files from other tools) return None
    so valid third-party LoRAs are never blocked by a wrong guess.
    """
    if not any(k.startswith(("unet.", "text_encoder")) for k in keys):
        return None
    is_sdxl = any(
        "text_encoder_2" in k or "add_embedding" in k or "transformer_blocks.2." in k
        for k in keys
    )
    return "sdxl" if is_sdxl else "sd15"


def resolve_lora_safetensors(lora_path: Path) -> Path:
    """Resolve a LoRA file path or directory to the .safetensors file."""
    if lora_path.is_file():
        return lora_path
    if lora_path.is_dir():
        default_file = lora_path / "pytorch_lora_weights.safetensors"
        if default_file.exists():
            return default_file
        candidates = sorted(lora_path.glob("*.safetensors"))
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"LoRA weights not found: {lora_path}")


def validate_lora_matches_base(lora_path: Path, expected_model_type: str) -> None:
    """Inspect .safetensors keys to verify the LoRA matches SDXL vs SD 1.5."""
    resolved = resolve_lora_safetensors(lora_path)
    with safe_open(str(resolved), framework="pt", device="cpu") as f:
        keys = list(f.keys())

    if not keys:
        raise ValueError(f"LoRA file contains no tensors: {resolved}")

    detected = detect_lora_type(keys)
    if detected is None:
        logger.warning(
            "Could not identify the key format of %s; skipping the SDXL/SD 1.5 compatibility check.",
            resolved.name,
        )
        return
    if detected != expected_model_type:
        raise ValueError(
            f"LoRA architecture mismatch for {resolved.name}: detected '{detected}' keys, "
            f"but --base_model is '{expected_model_type}'. Pass matching --base_model or --lora_path."
        )


def build_png_metadata(params: dict[str, object]) -> PngInfo:
    """Create PNG tEXt metadata chunk so every output image is reproducible."""
    info = PngInfo()
    info.add_text("lora_img2img_kit", json.dumps(params, default=str))
    for key in ("prompt", "negative_prompt", "seed", "strength", "steps", "guidance"):
        if key in params and params[key] is not None:
            info.add_text(key, str(params[key]))
    return info


def load_img2img_pipeline(
    base_model: str,
    lora_paths: list[Path] | None = None,
    lora_scales: list[float] | None = None,
    vae_model: str | None = None,
    enable_xformers: bool = False,
) -> AutoPipelineForImage2Image:
    """Load AutoPipelineForImage2Image and attach one or more validated LoRA adapters."""
    expected_type = infer_model_type(base_model)
    if lora_paths:
        for lp in lora_paths:
            validate_lora_matches_base(lp, expected_type)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # T4 (compute capability 7.5) only emulates bf16, which is slow: use fp16 there.
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    kwargs: dict[str, object] = {"torch_dtype": dtype, "use_safetensors": True}
    if vae_model:
        logger.info("Loading custom VAE: %s", vae_model)
        kwargs["vae"] = AutoencoderKL.from_pretrained(vae_model, torch_dtype=dtype)

    logger.info("Loading base pipeline: %s (%s)", base_model, dtype)
    pipe = AutoPipelineForImage2Image.from_pretrained(base_model, **kwargs)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )

    if lora_paths:
        scales = lora_scales or [0.85] * len(lora_paths)
        if len(scales) == 1 and len(lora_paths) > 1:
            scales = scales * len(lora_paths)
        if len(scales) != len(lora_paths):
            raise ValueError(
                f"Number of --lora_scale values ({len(scales)}) must match --lora_path ({len(lora_paths)})."
            )

        adapter_names: list[str] = []
        for idx, (lp, scale) in enumerate(zip(lora_paths, scales)):
            resolved = resolve_lora_safetensors(lp)
            name = f"lora_{idx}"
            logger.info("Loading LoRA %s from %s (scale=%.2f)", name, resolved, scale)
            pipe.load_lora_weights(str(resolved.parent), weight_name=resolved.name, adapter_name=name)
            adapter_names.append(name)
        pipe.set_adapters(adapter_names, adapter_weights=scales)

    if enable_xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception as exc:
            logger.warning("Could not enable xformers (%s); continuing with default SDPA.", exc)

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def prepare_init_image(image_path: Path, target_long_side: int = 1024) -> Image.Image:
    """Load an image, scale so long side matches target_long_side, and round to multiples of 8."""
    with Image.open(image_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    long_side = max(w, h)
    if long_side != target_long_side:
        scale = target_long_side / long_side
        w = round(w * scale)
        h = round(h * scale)
    w = max(64, round(w / 8) * 8)
    h = max(64, round(h / 8) * 8)
    if (w, h) != rgb.size:
        rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
    return rgb


def letterbox_tile(image: Image.Image, tile_size: int) -> Image.Image:
    """Resize image to fit inside tile_size x tile_size preserving aspect ratio."""
    rgb = image.convert("RGB")
    scale = min(tile_size / rgb.width, tile_size / rgb.height)
    new_w = max(1, round(rgb.width * scale))
    new_h = max(1, round(rgb.height * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tile_size, tile_size), color=(32, 32, 36))
    canvas.paste(resized, ((tile_size - new_w) // 2, (tile_size - new_h) // 2))
    return canvas


def generate_img2img(
    pipe: AutoPipelineForImage2Image,
    init_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    seed: int,
    steps: int,
    guidance: float,
    two_pass: bool = False,
    refine_strength: float = 0.25,
) -> Image.Image:
    """Run img2img generation with an optional low-strength second refinement pass."""
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        image=init_image,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
    ).images[0]

    if two_pass:
        ref_gen = torch.Generator(device=pipe.device).manual_seed(seed + 1)
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            image=image,
            strength=refine_strength,
            num_inference_steps=max(15, steps // 2),
            guidance_scale=max(5.0, guidance - 1.0),
            generator=ref_gen,
        ).images[0]
    return image


def run_sweep_grid(
    pipe: AutoPipelineForImage2Image,
    init_image: Image.Image,
    prompt: str,
    negative_prompt: str,
    strengths: list[float],
    scales: list[float],
    seed: int,
    steps: int,
    guidance: float,
    tile_size: int = 384,
) -> Image.Image:
    """Render a 2D labeled matrix of strength (rows) x lora_scale (cols) preserving aspect ratio."""
    padding = 12
    header_h = 34
    cols = len(scales)
    rows = len(strengths)
    canvas_w = cols * tile_size + (cols + 1) * padding
    canvas_h = rows * (tile_size + header_h) + (rows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 27))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    active_adapters = pipe.get_active_adapters()

    for r_idx, strength in enumerate(strengths):
        for c_idx, scale in enumerate(scales):
            if active_adapters:
                pipe.set_adapters(active_adapters, adapter_weights=[scale] * len(active_adapters))
            out_img = generate_img2img(
                pipe=pipe,
                init_image=init_image,
                prompt=prompt,
                negative_prompt=negative_prompt,
                strength=strength,
                seed=seed,
                steps=steps,
                guidance=guidance,
            )
            x = padding + c_idx * (tile_size + padding)
            y = padding + r_idx * (tile_size + header_h + padding)
            tile = letterbox_tile(out_img, tile_size)
            canvas.paste(tile, (x, y + header_h))
            draw.text(
                (x + 6, y + 8),
                f"str={strength:.2f} | lora={scale:.2f}",
                fill=(244, 244, 245),
                font=font,
            )
    return canvas


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for img2img inference."""
    parser = argparse.ArgumentParser(
        description="Run img2img with a base SDXL/SD1.5 model and one or more trained LoRAs."
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="stabilityai/stable-diffusion-xl-base-1.0",
        help="Hugging Face model ID or local path for the base model.",
    )
    parser.add_argument(
        "--model_type",
        choices=["sdxl", "sd15"],
        default=None,
        help="Force the model family. Default: guessed from the --base_model name.",
    )
    parser.add_argument(
        "--vae_model",
        type=str,
        default=None,
        help="Optional VAE model ID (e.g. madebyollin/sdxl-vae-fp16-fix).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to an input image OR a folder of images for batch mode.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Prompt including your trigger word (e.g. 'sks person, studio portrait').",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="blurry, low quality, deformed, distorted face, extra limbs",
        help="Negative prompt.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.55,
        help="Denoising strength in [0.0, 1.0]. Low keeps input face; high lets LoRA dominate.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--steps", type=int, default=30, help="Inference steps (default: 30).")
    parser.add_argument("--guidance", type=float, default=7.0, help="CFG scale (default: 7.0).")
    parser.add_argument(
        "--lora_path",
        type=Path,
        nargs="+",
        default=None,
        help="One or more paths to LoRA .safetensors files or directories.",
    )
    parser.add_argument(
        "--lora_scale",
        type=float,
        nargs="+",
        default=[0.85],
        help="One or more LoRA adapter scales matching --lora_path (default: 0.85).",
    )
    parser.add_argument(
        "--two_pass",
        action="store_true",
        help="Run a low-strength (0.25) second refinement pass for crisper facial detail.",
    )
    parser.add_argument(
        "--sweep_strengths",
        type=float,
        nargs="+",
        default=None,
        help="Generate a 2D sweep grid over these strength values (e.g. 0.4 0.55 0.7).",
    )
    parser.add_argument(
        "--sweep_scales",
        type=float,
        nargs="+",
        default=None,
        help="LoRA scales for the 2D sweep grid columns (e.g. 0.6 0.8 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output image file path (single/sweep mode) or output directory (batch mode).",
    )
    parser.add_argument(
        "--max_side",
        type=int,
        default=None,
        help="Target long-side pixels (default: auto = 1024 for SDXL, 512 for SD 1.5).",
    )
    parser.add_argument(
        "--xformers",
        action="store_true",
        help="Enable xformers memory-efficient attention if installed.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point for single, batch, or sweep img2img inference."""
    args = parse_args()
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError(f"--strength must be between 0.0 and 1.0, got {args.strength}")
    if not args.image.exists():
        raise FileNotFoundError(f"Input path does not exist: {args.image}")

    model_type = args.model_type or infer_model_type(args.base_model)
    target_long_side = args.max_side or (1024 if model_type == "sdxl" else 512)

    vae_model = args.vae_model
    if vae_model is None and model_type == "sdxl":
        vae_model = "madebyollin/sdxl-vae-fp16-fix"

    pipe = load_img2img_pipeline(
        base_model=args.base_model,
        lora_paths=args.lora_path,
        lora_scales=args.lora_scale,
        vae_model=vae_model,
        enable_xformers=args.xformers,
    )

    if args.sweep_strengths or args.sweep_scales:
        if not args.image.is_file():
            raise ValueError("Sweep mode requires --image to be a single image file.")
        strengths = args.sweep_strengths or [0.40, 0.55, 0.70]
        scales = args.sweep_scales or [0.65, 0.85, 1.00]
        init_img = prepare_init_image(args.image, target_long_side=target_long_side)
        grid = run_sweep_grid(
            pipe=pipe,
            init_image=init_img,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            strengths=strengths,
            scales=scales,
            seed=args.seed,
            steps=args.steps,
            guidance=args.guidance,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        grid.save(args.output)
        logger.info("Saved strength x lora_scale sweep grid to %s", args.output)
        return

    meta_base = {
        "base_model": args.base_model,
        "lora_paths": [str(p) for p in (args.lora_path or [])],
        "lora_scales": args.lora_scale,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "strength": args.strength,
        "seed": args.seed,
        "steps": args.steps,
        "guidance": args.guidance,
        "two_pass": args.two_pass,
    }

    if args.image.is_file():
        out_path = args.output
        if out_path.is_dir() or out_path.suffix == "":
            out_path = out_path / f"{args.image.stem}_out.png"
        init_img = prepare_init_image(args.image, target_long_side=target_long_side)
        result = generate_img2img(
            pipe=pipe,
            init_image=init_img,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            strength=args.strength,
            seed=args.seed,
            steps=args.steps,
            guidance=args.guidance,
            two_pass=args.two_pass,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(out_path, pnginfo=build_png_metadata(meta_base))
        logger.info("Saved img2img output (with embedded PNG metadata) to %s", out_path)
    else:
        images = [
            p
            for p in sorted(args.image.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not images:
            raise ValueError(f"No supported images found in folder: {args.image}")
        args.output.mkdir(parents=True, exist_ok=True)
        for img_path in tqdm(images, desc="Batch img2img"):
            init_img = prepare_init_image(img_path, target_long_side=target_long_side)
            result = generate_img2img(
                pipe=pipe,
                init_image=init_img,
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                strength=args.strength,
                seed=args.seed,
                steps=args.steps,
                guidance=args.guidance,
                two_pass=args.two_pass,
            )
            out_path = args.output / f"{img_path.stem}_out.png"
            result.save(out_path, pnginfo=build_png_metadata({**meta_base, "source": img_path.name}))
        logger.info("Batch img2img complete: %d image(s) saved to %s", len(images), args.output)


if __name__ == "__main__":
    main()
