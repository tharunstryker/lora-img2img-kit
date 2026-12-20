"""Auto-caption processed dataset images with Florence-2 (BLIP fallback).

Generates descriptive captions for each image in a directory, optionally strips
intrinsic hair/eye/skin-color phrases so the LoRA learns facial appearance
directly, prepends the trigger word, and writes a matching .txt file.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    BlipForConditionalGeneration,
    BlipProcessor,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import iter_image_files

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

FLORENCE_DEFAULT_MODEL = "microsoft/Florence-2-base"
BLIP_DEFAULT_MODEL = "Salesforce/blip-image-captioning-large"

_HAIR_WORDS = (
    r"short|long|curly|wavy|straight|shoulder[- ]length|dark|black|brown|blonde|blond|"
    r"red|ginger|auburn|gray|grey|white|silver|dyed"
)
_EYE_WORDS = r"brown|blue|green|hazel|dark|amber|gray|grey"
_SKIN_WORDS = r"fair|pale|light|tan|tanned|olive|brown|dark|ebony|medium"
_LEAD = r"(?:\b(?:and|with|has|having)\s+)?"  # also eat the connecting word before a phrase
_APPEARANCE_PATTERNS = [
    _LEAD + rf"\b(?:{_HAIR_WORDS})\s+(?:[a-z]+\s+){{0,2}}hair\b",
    _LEAD + rf"\b(?:{_EYE_WORDS})\s+eyes\b",
    _LEAD + rf"\b(?:{_SKIN_WORDS})\s+(?:skin\s+tone|skin|complexion)\b",
]
_APPEARANCE_REGEX = re.compile("|".join(_APPEARANCE_PATTERNS), flags=re.IGNORECASE)


def strip_appearance_phrases(text: str) -> str:
    """Remove common hair, eye, and skin color phrases from a caption."""
    cleaned = _APPEARANCE_REGEX.sub("", text)
    cleaned = re.sub(r"\b(?:and|with)\s*(?=[,.]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    return cleaned.strip(" ,.")


class Captioner:
    """Wrapper that captions images using Florence-2 with automatic BLIP fallback."""

    def __init__(
        self,
        backend: str = "auto",
        caption_style: str = "short",
        florence_model_id: str = FLORENCE_DEFAULT_MODEL,
        blip_model_id: str = BLIP_DEFAULT_MODEL,
    ) -> None:
        if caption_style not in {"short", "detailed"}:
            raise ValueError(f"caption_style must be 'short' or 'detailed', got: {caption_style}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.backend = backend
        self.caption_style = caption_style
        self.florence_model_id = florence_model_id
        self.blip_model_id = blip_model_id
        self.processor = None
        self.model = None
        self._active_backend = ""
        self._load_model()

    def _load_florence(self) -> None:
        logger.info("Loading Florence-2 model: %s", self.florence_model_id)
        self.processor = AutoProcessor.from_pretrained(
            self.florence_model_id,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.florence_model_id,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()
        self._active_backend = "florence2"

    def _load_blip(self) -> None:
        logger.info("Loading BLIP fallback model: %s", self.blip_model_id)
        self.processor = BlipProcessor.from_pretrained(self.blip_model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(
            self.blip_model_id,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        self._active_backend = "blip"

    def _load_model(self) -> None:
        if self.backend == "blip":
            self._load_blip()
            return

        if self.backend in ("auto", "florence2"):
            try:
                self._load_florence()
                return
            except Exception as exc:
                if self.backend == "florence2":
                    raise RuntimeError(f"Failed to load Florence-2: {exc}") from exc
                logger.warning(
                    "Florence-2 unavailable (%s). Falling back to BLIP (%s).",
                    exc,
                    self.blip_model_id,
                )
                self._load_blip()
                return

        raise ValueError(f"Unsupported backend: {self.backend}")

    @torch.inference_mode()
    def caption(self, image: Image.Image) -> str:
        """Generate a clean descriptive caption for a single PIL image."""
        rgb = image.convert("RGB")
        if self._active_backend == "florence2":
            task_prompt = "<CAPTION>" if self.caption_style == "short" else "<MORE_DETAILED_CAPTION>"
            max_tokens = 64 if self.caption_style == "short" else 128
            inputs = self.processor(
                text=task_prompt,
                images=rgb,
                return_tensors="pt",
            ).to(self.device, self.dtype)
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=3,
            )
            generated_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]
            parsed = self.processor.post_process_generation(
                generated_text,
                task=task_prompt,
                image_size=(rgb.width, rgb.height),
            )
            raw_caption = parsed.get(task_prompt, "")
            return " ".join(str(raw_caption).strip().split())

        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device, self.dtype)
        generated_ids = self.model.generate(**inputs, max_new_tokens=60)
        raw_caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return " ".join(raw_caption.strip().split())


def format_caption(
    trigger_word: str,
    caption_text: str,
    strip_appearance: bool = False,
) -> str:
    """Optionally strip appearance phrases and prepend trigger word cleanly."""
    caption_clean = caption_text.strip().lstrip(",").strip()
    if strip_appearance:
        caption_clean = strip_appearance_phrases(caption_clean)
    trigger = trigger_word.strip()
    if not trigger:
        return caption_clean
    if caption_clean.lower().startswith(trigger.lower()):
        return caption_clean
    return f"{trigger}, {caption_clean}" if caption_clean else trigger


def caption_directory(
    dataset_dir: Path,
    trigger_word: str,
    backend: str = "auto",
    caption_style: str = "short",
    strip_appearance: bool = False,
    overwrite: bool = False,
) -> int:
    """Caption all images in dataset_dir and write matching .txt files."""
    images = iter_image_files(dataset_dir)
    if not images:
        raise ValueError(f"No images found in {dataset_dir}")

    to_process = [p for p in images if overwrite or not p.with_suffix(".txt").exists()]
    if not to_process:
        logger.info(
            "All %d images already have .txt captions (use --overwrite to regenerate).",
            len(images),
        )
        return 0

    captioner = Captioner(backend=backend, caption_style=caption_style)
    written = 0
    for img_path in tqdm(to_process, desc="Captioning images"):
        with Image.open(img_path) as img:
            raw_caption = captioner.caption(img)
        full_caption = format_caption(
            trigger_word,
            raw_caption,
            strip_appearance=strip_appearance,
        )
        img_path.with_suffix(".txt").write_text(full_caption + "\n", encoding="utf-8")
        written += 1

    logger.info("Wrote %d caption files in %s.", written, dataset_dir)
    return written


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for auto-captioning."""
    parser = argparse.ArgumentParser(
        description="Auto-caption dataset images using Florence-2 (with BLIP fallback)."
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing processed training images (default: data/processed).",
    )
    parser.add_argument(
        "--trigger_word",
        type=str,
        required=True,
        help="Trigger word/phrase to prepend to every caption (e.g. 'sks person').",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "florence2", "blip"],
        default="auto",
        help="Captioning model backend (default: auto = Florence-2 with BLIP fallback).",
    )
    parser.add_argument(
        "--caption_style",
        type=str,
        choices=["short", "detailed"],
        default="short",
        help="Caption verbosity: 'short' (Florence-2 <CAPTION>, default) or 'detailed' (<MORE_DETAILED_CAPTION>).",
    )
    parser.add_argument(
        "--strip_appearance",
        action="store_true",
        help="Remove common hair, eye, and skin color phrases so the LoRA learns them directly.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .txt caption files.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point for dataset auto-captioning."""
    args = parse_args()
    caption_directory(
        dataset_dir=args.dataset_dir,
        trigger_word=args.trigger_word,
        backend=args.backend,
        caption_style=args.caption_style,
        strip_appearance=args.strip_appearance,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
