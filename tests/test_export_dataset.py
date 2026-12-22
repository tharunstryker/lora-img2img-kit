"""Tests for dataset export (no GPU needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from export_dataset import export_imagefolder, export_kohya, read_pairs  # noqa: E402


def _make_dataset(folder: Path, n: int = 3, captions: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        Image.new("RGB", (32, 32), (i * 40, 50, 60)).save(folder / f"{i:04d}.png")
        if captions:
            (folder / f"{i:04d}.txt").write_text(f"sks person, caption {i}", encoding="utf-8")


def test_export_imagefolder_writes_metadata(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    _make_dataset(src)
    assert export_imagefolder(src, out) == 3
    rows = [json.loads(line) for line in (out / "metadata.jsonl").read_text().splitlines()]
    assert rows[0] == {"file_name": "0001.png", "text": "sks person, caption 1"}
    assert (out / "0003.png").exists()


def test_export_kohya_folder_name(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    _make_dataset(src)
    export_kohya(src, out, "sks person", repeats=7)
    assert (out / "7_sks_person" / "0001.png").exists()
    assert (out / "7_sks_person" / "0001.txt").read_text() == "sks person, caption 1"


def test_missing_caption_is_an_error(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _make_dataset(src, captions=False)
    with pytest.raises(ValueError, match="caption"):
        read_pairs(src)
