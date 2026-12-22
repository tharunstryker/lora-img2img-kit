"""Registry of the model families this project knows about.

Two kinds of support exist, and the status field says which one you get:

* trainer "builtin": our own trainer (scripts/train_lora.py). SD 1.5 and SDXL. Tested on a T4.
* trainer "diffusers_example": we do not re-implement training. scripts/train.py prepares the
  dataset and launches the official Hugging Face diffusers example script for that model, pinned
  to your installed diffusers version. Flux and SD 3. EXPERIMENTAL: never run by the author,
  and these models need a 24 GB-class GPU, not a Colab T4.

Adding a family = adding one entry to FAMILIES (and, for a new trainer, one script name).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFamily:
    """Static facts about one model family."""

    key: str
    label: str
    trainer: str                    # "builtin" or "diffusers_example"
    status: str                     # "tested" or "experimental"
    example_script: str | None      # file name in diffusers/examples/dreambooth
    example_base: str               # a typical Hugging Face repo
    min_vram_gb: int | None         # expected GPU memory for training (unverified); None = see config
    gated: bool                     # Hugging Face license must be accepted first
    lora_kwarg: str                 # pipeline kwarg that carries the LoRA scale at inference
    supports_negative_prompt: bool
    default_steps: int
    default_guidance: float
    default_size: int
    name_pattern: str               # regex matched against the lower-cased model name or path
    notes: str


FAMILIES: dict[str, ModelFamily] = {
    "sd15": ModelFamily(
        key="sd15", label="Stable Diffusion 1.5", trainer="builtin", status="tested",
        example_script=None, example_base="stable-diffusion-v1-5/stable-diffusion-v1-5",
        min_vram_gb=None, gated=False, lora_kwarg="cross_attention_kwargs",
        supports_negative_prompt=True, default_steps=30, default_guidance=7.0, default_size=512,
        name_pattern=r"$^", notes="Fast; weaker faces. Tested on a Colab T4.",
    ),
    "sdxl": ModelFamily(
        key="sdxl", label="Stable Diffusion XL", trainer="builtin", status="tested",
        example_script=None, example_base="stabilityai/stable-diffusion-xl-base-1.0",
        min_vram_gb=None, gated=False, lora_kwarg="cross_attention_kwargs",
        supports_negative_prompt=True, default_steps=30, default_guidance=7.0, default_size=1024,
        name_pattern=r"sdxl|xl(?![a-z])", notes="Tested on a Colab T4 at 768px (configs/train_sdxl_t4.yaml).",
    ),
    "flux": ModelFamily(
        key="flux", label="FLUX.1", trainer="diffusers_example", status="experimental",
        example_script="train_dreambooth_lora_flux.py", example_base="black-forest-labs/FLUX.1-dev",
        min_vram_gb=24, gated=True, lora_kwarg="joint_attention_kwargs",
        supports_negative_prompt=False, default_steps=28, default_guidance=3.5, default_size=1024,
        name_pattern=r"flux",
        notes="12B model. FLUX.1-dev needs a Hugging Face login and accepted license. Wraps the official script.",
    ),
    "sd3": ModelFamily(
        key="sd3", label="Stable Diffusion 3 / 3.5", trainer="diffusers_example", status="experimental",
        example_script="train_dreambooth_lora_sd3.py", example_base="stabilityai/stable-diffusion-3.5-medium",
        min_vram_gb=24, gated=True, lora_kwarg="joint_attention_kwargs",
        supports_negative_prompt=True, default_steps=28, default_guidance=7.0, default_size=1024,
        name_pattern=r"stable-diffusion-3|sd3|sd-3",
        notes="Needs a Hugging Face login and accepted license. Wraps the official script.",
    ),
}

# Order matters: the most specific patterns first; SD 1.5 is the fallback.
_DETECTION_ORDER = ("flux", "sd3", "sdxl")


def infer_family(model_name: str) -> str:
    """Guess the family key from a Hugging Face repo id or local folder name."""
    lowered = model_name.lower()
    for key in _DETECTION_ORDER:
        if re.search(FAMILIES[key].name_pattern, lowered):
            return key
    return "sd15"


def get_family(key: str) -> ModelFamily:
    """Return a family or raise a ValueError that lists the valid keys."""
    try:
        return FAMILIES[key]
    except KeyError:
        raise ValueError(f"Unknown model_type '{key}'. Valid values: {', '.join(FAMILIES)}") from None
