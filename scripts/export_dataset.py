#!/usr/bin/env python3
"""Export a prepared dataset (0001.png + 0001.txt pairs) into other trainers' formats.

Formats:
  imagefolder  images + metadata.jsonl ({"file_name", "text"}), the Hugging Face layout.
               Used by scripts/train.py for the official Flux / SD 3 scripts.
  kohya        <repeats>_<trigger>/ folder with image + .txt pairs, as kohya_ss and sd-scripts expect.

The prepared folder itself (image + same-name .txt) is already what ai-toolkit and OneTrainer read.

    python scripts/export_dataset.py --dataset_dir data/processed --output_dir data/hf --format imagefolder
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def read_pairs(dataset_dir: Path) -> list[tuple[Path, str]]:
    """Return (image path, caption) pairs. Raises if any image has no caption file."""
    images = sorted(p for p in dataset_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No images found in {dataset_dir}")
    pairs: list[tuple[Path, str]] = []
    missing: list[str] = []
    for img in images:
        txt = img.with_suffix(".txt")
        if not txt.is_file():
            missing.append(img.name)
            continue
        pairs.append((img, txt.read_text(encoding="utf-8").strip()))
    if missing:
        raise ValueError(
            f"{len(missing)} image(s) have no caption file, e.g. {missing[0]}. Run scripts/caption.py first."
        )
    return pairs


def _fresh_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def export_imagefolder(dataset_dir: Path, output_dir: Path) -> int:
    """Write images + metadata.jsonl. Returns the number of images."""
    pairs = read_pairs(dataset_dir)
    _fresh_dir(output_dir)
    with (output_dir / "metadata.jsonl").open("w", encoding="utf-8") as meta:
        for img, caption in pairs:
            shutil.copy2(img, output_dir / img.name)
            meta.write(json.dumps({"file_name": img.name, "text": caption}, ensure_ascii=False) + "\n")
    return len(pairs)


def export_kohya(dataset_dir: Path, output_dir: Path, trigger: str, repeats: int) -> int:
    """Write <repeats>_<trigger>/ with image + caption pairs. Returns the number of images."""
    pairs = read_pairs(dataset_dir)
    _fresh_dir(output_dir)
    target = output_dir / f"{repeats}_{trigger.replace(' ', '_')}"
    target.mkdir()
    for img, caption in pairs:
        shutil.copy2(img, target / img.name)
        (target / img.with_suffix(".txt").name).write_text(caption, encoding="utf-8")
    return len(pairs)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description="Export a prepared dataset to another trainer's layout.")
    p.add_argument("--dataset_dir", type=Path, required=True)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--format", choices=["imagefolder", "kohya"], default="imagefolder")
    p.add_argument("--trigger_word", default="sks person", help="kohya only: used in the folder name.")
    p.add_argument("--repeats", type=int, default=10, help="kohya only: repeats per image per epoch.")
    return p.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    if args.format == "imagefolder":
        n = export_imagefolder(args.dataset_dir, args.output_dir)
    else:
        n = export_kohya(args.dataset_dir, args.output_dir, args.trigger_word, args.repeats)
    logger.info("Exported %d images to %s (%s)", n, args.output_dir, args.format)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
