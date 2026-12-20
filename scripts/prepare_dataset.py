"""Prepare, audit, and validate an image-caption dataset for LoRA training.

Features:
- EXIF-safe RGB conversion with selectable --crop_mode {pad, top, center}.
- Sharpness/blur auditing (edge-variance score) to flag blurry photos.
- Perceptual average-hash (aHash) duplicate detection to prevent overfitting.
- Stale-caption cleanup when overwriting or regenerating outputs.
- Image + .txt caption pair validation and JSON quality report export.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CROP_MODES = ("pad", "top", "center")


def iter_image_files(directory: Path) -> list[Path]:
    """Return sorted list of supported image files in a directory."""
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    return [
        p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def compute_sharpness_score(image: Image.Image) -> float:
    """Compute a fast edge-variance sharpness metric (higher = sharper)."""
    gray = image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    arr = np.asarray(edges, dtype=np.float32)
    return float(np.var(arr))


def compute_ahash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual average hash (aHash) for duplicate detection."""
    small = image.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32)
    mean_val = float(pixels.mean())
    bits = (pixels > mean_val).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def resize_and_format(
    image: Image.Image,
    resolution: int,
    crop_mode: str = "pad",
) -> Image.Image:
    """Apply EXIF orientation, convert to RGB, and format to square resolution.

    Args:
        image: Input PIL image.
        resolution: Target square edge length in pixels.
        crop_mode: One of 'pad' (resize long side, fill the rest with a blurred copy of the photo),
            'top' (square crop anchored to top edge), or 'center' (centered square crop).
    """
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {CROP_MODES}, got: {crop_mode}")

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = rgb.size

    if crop_mode == "pad":
        scale = resolution / max(width, height)
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        background = ImageOps.fit(rgb, (resolution, resolution), Image.Resampling.BILINEAR)
        canvas = background.filter(ImageFilter.GaussianBlur(radius=max(4, resolution // 24)))
        offset_x = (resolution - new_w) // 2
        offset_y = (resolution - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    crop_size = min(width, height)
    left = (width - crop_size) // 2
    top = 0 if crop_mode == "top" else (height - crop_size) // 2
    cropped = rgb.crop((left, top, left + crop_size, top + crop_size))
    return cropped.resize((resolution, resolution), Image.Resampling.LANCZOS)


def center_crop_and_resize(image: Image.Image, resolution: int) -> Image.Image:
    """Backward-compatible helper for centered square crop and resize."""
    return resize_and_format(image, resolution=resolution, crop_mode="center")


def _clear_old_dataset_files(output_dir: Path) -> None:
    """Remove old .png and .txt files in output_dir without touching other files."""
    if not output_dir.exists():
        return
    for path in output_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".png", ".txt"}:
            path.unlink()


def prepare_images(
    input_dir: Path,
    output_dir: Path,
    resolution: int,
    crop_mode: str = "top",
    min_size: int = 256,
    min_sharpness: float = 0.0,
    dedupe_threshold: int = 4,
    skip_duplicates: bool = False,
    overwrite: bool = False,
) -> list[Path]:
    """Process raw images into square RGB PNGs, run quality checks, and copy existing captions."""
    if crop_mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {CROP_MODES}, got: {crop_mode}")

    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "--output_dir must be different from --input_dir "
            "(processing in place would overwrite or delete your original photos)."
        )

    raw_files = iter_image_files(input_dir)
    if not raw_files:
        raise ValueError(
            f"No supported images ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {input_dir}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        _clear_old_dataset_files(output_dir)

    processed_paths: list[Path] = []
    seen_hashes: list[tuple[str, int]] = []
    report: list[dict[str, Any]] = []
    skipped = 0
    out_idx = 0

    for src_path in raw_files:
        try:
            with Image.open(src_path) as img:
                img_rgb = ImageOps.exif_transpose(img).convert("RGB")
                orig_w, orig_h = img_rgb.size
                if min(orig_w, orig_h) < min_size:
                    logger.warning(
                        "Skipping %s: resolution %dx%d is below min_size=%d.",
                        src_path.name,
                        orig_w,
                        orig_h,
                        min_size,
                    )
                    skipped += 1
                    continue

                sharpness = compute_sharpness_score(img_rgb)
                if min_sharpness > 0.0 and sharpness < min_sharpness:
                    logger.warning(
                        "Skipping %s: sharpness %.1f is below min_sharpness=%.1f (likely blurry).",
                        src_path.name,
                        sharpness,
                        min_sharpness,
                    )
                    skipped += 1
                    continue
                if sharpness < 120.0:
                    logger.warning(
                        "%s has low sharpness score (%.1f); verify it is not blurry.",
                        src_path.name,
                        sharpness,
                    )

                ahash = compute_ahash(img_rgb)
                duplicate_of = None
                for prev_name, prev_hash in seen_hashes:
                    if hamming_distance(ahash, prev_hash) <= dedupe_threshold:
                        duplicate_of = prev_name
                        break
                if duplicate_of is not None:
                    if skip_duplicates:
                        logger.warning(
                            "Skipping near-duplicate %s (matches %s).",
                            src_path.name,
                            duplicate_of,
                        )
                        skipped += 1
                        continue
                    logger.warning(
                        "%s looks like a near-duplicate of %s (pass --skip_duplicates to drop).",
                        src_path.name,
                        duplicate_of,
                    )
                seen_hashes.append((src_path.name, ahash))

                if min(orig_w, orig_h) < resolution:
                    logger.warning(
                        "%s (%dx%d) is smaller than target resolution %d; upscaling may reduce quality.",
                        src_path.name,
                        orig_w,
                        orig_h,
                        resolution,
                    )

                out_idx += 1
                stem = f"{out_idx:04d}"
                dst_img = output_dir / f"{stem}.png"
                dst_txt = output_dir / f"{stem}.txt"
                src_txt = src_path.with_suffix(".txt")

                wrote_png = not dst_img.exists() or overwrite
                if wrote_png:
                    processed = resize_and_format(img_rgb, resolution=resolution, crop_mode=crop_mode)
                    processed.save(dst_img, format="PNG")
                else:
                    logger.info("Skipping existing file: %s", dst_img.name)

                if src_txt.exists():
                    dst_txt.write_text(src_txt.read_text(encoding="utf-8").strip(), encoding="utf-8")
                elif wrote_png:
                    # New image at this stem and no source caption: drop any stale caption.
                    dst_txt.unlink(missing_ok=True)

                processed_paths.append(dst_img)
                report.append(
                    {
                        "source": src_path.name,
                        "output": dst_img.name,
                        "original_size": [orig_w, orig_h],
                        "crop_mode": crop_mode,
                        "sharpness": round(sharpness, 2),
                        "near_duplicate_of": duplicate_of,
                    }
                )
        except Exception as exc:
            logger.warning("Failed to process %s: %s", src_path.name, exc)
            skipped += 1
            continue

    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info(
        "Prepared %d images into %s (crop_mode=%s, skipped %d). Quality report: %s",
        len(processed_paths),
        output_dir,
        crop_mode,
        skipped,
        output_dir / "dataset_report.json",
    )
    if len(processed_paths) < 10:
        logger.warning(
            "Only %d images prepared. Recommended dataset size for identity LoRA is 15-30 images.",
            len(processed_paths),
        )
    return processed_paths


def validate_dataset_pairs(
    dataset_dir: Path,
    require_captions: bool = True,
    expected_resolution: int | None = None,
) -> tuple[list[Path], list[str]]:
    """Validate images and matching .txt captions in a processed dataset directory.

    Returns:
        A tuple of (valid_image_paths, error_messages).
    """
    errors: list[str] = []
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return [], [f"Dataset directory not found: {dataset_dir}"]

    image_files = iter_image_files(dataset_dir)
    if not image_files:
        return [], [f"No images found in {dataset_dir}"]

    valid_images: list[Path] = []
    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                if expected_resolution is not None and img.size != (
                    expected_resolution,
                    expected_resolution,
                ):
                    errors.append(
                        f"{img_path.name}: expected {expected_resolution}x{expected_resolution}, "
                        f"got {img.size[0]}x{img.size[1]}"
                    )
                    continue
        except Exception as exc:
            errors.append(f"{img_path.name}: corrupt or unreadable image ({exc})")
            continue

        caption_path = img_path.with_suffix(".txt")
        if require_captions:
            if not caption_path.exists():
                errors.append(f"{img_path.name}: missing caption file {caption_path.name}")
                continue
            caption_text = caption_path.read_text(encoding="utf-8").strip()
            if not caption_text:
                errors.append(f"{caption_path.name}: caption file is empty")
                continue

        valid_images.append(img_path)

    return valid_images, errors


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation and validation."""
    parser = argparse.ArgumentParser(
        description="Resize/format raw photos, audit quality/duplicates, and validate image+caption pairs."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing raw input images (default: data/raw).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to write processed PNGs (default: data/processed).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Target square resolution in pixels (1024 for SDXL, 512 for SD 1.5).",
    )
    parser.add_argument(
        "--crop_mode",
        type=str,
        choices=list(CROP_MODES),
        default="top",
        help="Square formatting mode: 'top' (default, keeps heads), 'pad' (keeps full photo, blurred fill), or 'center'.",
    )
    parser.add_argument(
        "--min_size",
        type=int,
        default=256,
        help="Minimum shorter-side pixel size to accept (default: 256).",
    )
    parser.add_argument(
        "--min_sharpness",
        type=float,
        default=0.0,
        help="Optional minimum sharpness score to keep an image (0 = warn only).",
    )
    parser.add_argument(
        "--dedupe_threshold",
        type=int,
        default=4,
        help="Perceptual hash Hamming distance threshold for near-duplicate detection (default: 4).",
    )
    parser.add_argument(
        "--skip_duplicates",
        action="store_true",
        help="Automatically drop detected near-duplicate images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing .png and .txt files in --output_dir and reprocess.",
    )
    parser.add_argument(
        "--validate_only",
        action="store_true",
        help="Only validate image+caption pairs in --output_dir without processing --input_dir.",
    )
    parser.add_argument(
        "--require_captions",
        action="store_true",
        help="Fail validation if any image is missing a non-empty .txt caption.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point for dataset preparation and validation."""
    args = parse_args()

    if not args.validate_only:
        prepare_images(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            resolution=args.resolution,
            crop_mode=args.crop_mode,
            min_size=args.min_size,
            min_sharpness=args.min_sharpness,
            dedupe_threshold=args.dedupe_threshold,
            skip_duplicates=args.skip_duplicates,
            overwrite=args.overwrite,
        )

    valid_images, errors = validate_dataset_pairs(
        dataset_dir=args.output_dir,
        require_captions=args.require_captions or args.validate_only,
        expected_resolution=args.resolution,
    )
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        raise SystemExit(f"Dataset validation failed with {len(errors)} error(s).")

    logger.info("Validation passed: %d valid image(s) in %s.", len(valid_images), args.output_dir)


if __name__ == "__main__":
    main()
