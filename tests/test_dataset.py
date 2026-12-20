"""Tests for dataset preparation, crop modes, sharpness audit, dedupe, stale cleanup, and validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_dataset import (
    compute_ahash,
    compute_sharpness_score,
    hamming_distance,
    prepare_images,
    resize_and_format,
    validate_dataset_pairs,
)


def _create_dummy_image(
    path: Path,
    size: tuple[int, int] = (800, 600),
    pattern: bool = False,
    top_color: tuple[int, int, int] = (120, 150, 180),
) -> None:
    img = Image.new("RGB", size, color=top_color)
    if pattern:
        draw = ImageDraw.Draw(img)
        for i in range(0, size[0], 20):
            draw.line([(i, 0), (i, size[1])], fill=(20, 20, 20), width=4)
    img.save(path)


def test_prepare_images_crops_dedupes_and_writes_report(tmp_path: Path) -> None:
    """prepare_images formats images, drops near-duplicates when requested, and writes dataset_report.json."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _create_dummy_image(raw_dir / "photo_a.jpg", size=(800, 600), pattern=True)
    (raw_dir / "photo_a.txt").write_text("sks person smiling", encoding="utf-8")
    _create_dummy_image(raw_dir / "photo_a_dup.jpg", size=(800, 600), pattern=True)
    _create_dummy_image(raw_dir / "too_small.png", size=(128, 128))

    prepared = prepare_images(
        raw_dir,
        proc_dir,
        resolution=512,
        crop_mode="pad",
        min_size=256,
        skip_duplicates=True,
    )
    assert len(prepared) == 1
    assert prepared[0].name == "0001.png"

    with Image.open(prepared[0]) as out_img:
        assert out_img.size == (512, 512)
        assert out_img.mode == "RGB"

    assert (proc_dir / "0001.txt").read_text(encoding="utf-8") == "sks person smiling"
    report = json.loads((proc_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert len(report) == 1
    assert report[0]["crop_mode"] == "pad"
    assert report[0]["sharpness"] > 0


def test_stale_captions_removed_on_overwrite_rerun(tmp_path: Path) -> None:
    """Rerunning prepare_images with --overwrite removes stale .txt and .png files from prior runs."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    _create_dummy_image(raw_dir / "photo_a.jpg", size=(600, 600), top_color=(200, 50, 50))
    (raw_dir / "photo_a.txt").write_text("stale caption a", encoding="utf-8")
    _create_dummy_image(raw_dir / "photo_b.jpg", size=(600, 600), top_color=(50, 200, 50))
    (raw_dir / "photo_b.txt").write_text("stale caption b", encoding="utf-8")

    prepare_images(raw_dir, proc_dir, resolution=512, overwrite=True)
    assert (proc_dir / "0001.txt").exists()
    assert (proc_dir / "0002.txt").exists()

    # Remove photo_a.txt and photo_b.jpg, then rerun with overwrite=True
    (raw_dir / "photo_a.txt").unlink()
    (raw_dir / "photo_b.jpg").unlink()
    (raw_dir / "photo_b.txt").unlink()

    prepare_images(raw_dir, proc_dir, resolution=512, overwrite=True)
    assert (proc_dir / "0001.png").exists()
    assert not (proc_dir / "0001.txt").exists()
    assert not (proc_dir / "0002.png").exists()
    assert not (proc_dir / "0002.txt").exists()


def test_crop_modes_preserve_expected_regions() -> None:
    """pad, top, and center modes produce square outputs with expected framing."""
    tall = Image.new("RGB", (400, 800), color=(0, 0, 255))
    # Paint top 400x400 red
    for y in range(400):
        for x in range(400):
            tall.putpixel((x, y), (255, 0, 0))

    top_img = resize_and_format(tall, resolution=256, crop_mode="top")
    assert top_img.size == (256, 256)
    assert top_img.getpixel((128, 128))[0] > 200  # Top red square preserved

    pad_img = resize_and_format(tall, resolution=256, crop_mode="pad")
    assert pad_img.size == (256, 256)
    # Side padding is a blurred copy of the photo, not a flat gray bar.
    assert pad_img.getpixel((10, 128)) != (128, 128, 128)
    assert pad_img.getpixel((128, 20))[0] > 200  # Photo content still centered


def test_sharpness_and_ahash_metrics(tmp_path: Path) -> None:
    """Patterned image scores sharper than flat image, and identical images have 0 Hamming distance."""
    flat = Image.new("RGB", (512, 512), color=(100, 100, 100))
    sharp_path = tmp_path / "sharp.png"
    _create_dummy_image(sharp_path, size=(512, 512), pattern=True)
    with Image.open(sharp_path) as sharp:
        assert compute_sharpness_score(sharp) > compute_sharpness_score(flat)
        assert hamming_distance(compute_ahash(sharp), compute_ahash(sharp)) == 0


def test_validate_dataset_pairs_detects_missing_and_empty_captions(tmp_path: Path) -> None:
    """validate_dataset_pairs flags missing captions, empty captions, and wrong sizes."""
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()

    _create_dummy_image(ds_dir / "0001.png", size=(512, 512))
    (ds_dir / "0001.txt").write_text("sks person portrait", encoding="utf-8")

    _create_dummy_image(ds_dir / "0002.png", size=(512, 512))

    _create_dummy_image(ds_dir / "0003.png", size=(512, 512))
    (ds_dir / "0003.txt").write_text("   \n", encoding="utf-8")

    _create_dummy_image(ds_dir / "0004.png", size=(256, 256))
    (ds_dir / "0004.txt").write_text("sks person", encoding="utf-8")

    valid, errors = validate_dataset_pairs(
        ds_dir, require_captions=True, expected_resolution=512
    )
    assert [p.name for p in valid] == ["0001.png"]
    assert len(errors) == 3
    assert any("missing caption" in err for err in errors)
    assert any("empty" in err for err in errors)
    assert any("expected 512x512" in err for err in errors)


def test_plain_rerun_keeps_existing_captions(tmp_path: Path) -> None:
    """Re-running prepare_images without overwrite must not delete captions made by caption.py."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    _create_dummy_image(raw_dir / "a.png", size=(600, 600))

    prepare_images(raw_dir, proc_dir, resolution=256)
    (proc_dir / "0001.txt").write_text("sks person, hand-edited caption", encoding="utf-8")

    prepare_images(raw_dir, proc_dir, resolution=256)
    assert (proc_dir / "0001.txt").read_text(encoding="utf-8") == "sks person, hand-edited caption"


def test_output_dir_must_differ_from_input_dir(tmp_path: Path) -> None:
    """Processing in place with --overwrite would delete the originals, so it must be refused."""
    photos = tmp_path / "photos"
    photos.mkdir()
    _create_dummy_image(photos / "me.png", size=(600, 600))

    with pytest.raises(ValueError):
        prepare_images(photos, photos, resolution=256, overwrite=True)
    assert (photos / "me.png").exists()
