"""Tests for txt2img helpers (skipped when torch/diffusers are not installed)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from txt2img import parse_seeds  # noqa: E402


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("42", [42]), ("1,2,3", [1, 2, 3]), ("1-4", [1, 2, 3, 4]), ("1-3,10", [1, 2, 3, 10])],
)
def test_parse_seeds(spec: str, expected: list[int]) -> None:
    assert parse_seeds(spec) == expected


@pytest.mark.parametrize("bad", ["", "4-1", "abc"])
def test_parse_seeds_rejects_bad_input(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_seeds(bad)
