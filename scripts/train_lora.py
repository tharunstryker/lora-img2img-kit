"""Train a high-fidelity identity LoRA on SDXL or SD 1.5 using diffusers and peft.

Production training features:
- Min-SNR Gamma loss weighting (snr_gamma) for sharper facial detail & faster convergence.
- Noise offset (noise_offset) for richer contrast, deep shadows, and bright highlights.
- Optional Text Encoder LoRA training (dual CLIP encoders on SDXL, CLIP on SD 1.5).
- VAE latent caching (including flipped latents) to cut VRAM by ~2 GB and speed up training.
- Caption dropout and horizontal flip augmentation to prevent overfitting on 15-30 photos.
- Selectable optimizers: 8-bit AdamW (bitsandbytes), Prodigy adaptive optimizer, or AdamW.
- Automatic GPU VRAM check, bf16/fp16 selection, checkpoint pruning, resume, and fixed-seed samples.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")  # stop transformers from importing TensorFlow (slow, unused)

import argparse
import logging
import math
import random
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn.functional as F
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_snr
from diffusers.utils import convert_state_dict_to_diffusers
from diffusers.utils.import_utils import is_xformers_available
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import validate_dataset_pairs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Validated training configuration loaded from YAML."""

    base_model: str
    vae_model: str | None
    model_type: str
    dataset_dir: Path
    output_dir: Path
    trigger_word: str
    validation_prompt: str
    num_validation_images: int
    resolution: int
    rank: int
    alpha: int
    lora_dropout: float
    train_text_encoder: bool
    text_encoder_rank: int
    text_encoder_lr: float
    optimizer: str
    learning_rate: float
    lr_scheduler: str
    lr_warmup_steps: int
    max_train_steps: int
    batch_size: int
    gradient_accumulation: int
    snr_gamma: float | None
    noise_offset: float
    caption_dropout: float
    random_flip: bool
    cache_latents: bool
    mixed_precision: str
    gradient_checkpointing: bool
    use_8bit_adam: bool
    use_xformers: bool
    use_tensorboard: bool
    seed: int
    checkpoint_every: int
    checkpoints_total_limit: int | None
    resume_from_checkpoint: str | None


def load_config(config_path: Path) -> TrainConfig:
    """Load and validate a YAML training configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    required = ["base_model", "resolution", "max_train_steps", "trigger_word", "output_dir"]
    missing = [key for key in required if key not in raw or raw[key] is None]
    if missing:
        raise ValueError(f"Missing required config keys in {config_path}: {', '.join(missing)}")

    base_model = str(raw["base_model"])
    inferred_type = "sdxl" if "xl" in base_model.lower() else "sd15"
    model_type = str(raw.get("model_type", inferred_type)).lower()
    if model_type not in {"sdxl", "sd15"}:
        raise ValueError(f"model_type must be 'sdxl' or 'sd15', got: {model_type}")

    use_8bit_adam = bool(raw.get("use_8bit_adam", True))
    default_opt = "adamw8bit" if use_8bit_adam else "adamw"
    optimizer = str(raw.get("optimizer", default_opt)).lower()
    if optimizer not in {"adamw8bit", "adamw", "prodigy"}:
        raise ValueError(f"optimizer must be 'adamw8bit', 'adamw', or 'prodigy', got: {optimizer}")

    snr_raw = raw.get("snr_gamma", 5.0)
    snr_gamma = float(snr_raw) if snr_raw is not None else None
    ckpt_limit_raw = raw.get("checkpoints_total_limit", 4)
    ckpt_limit = int(ckpt_limit_raw) if ckpt_limit_raw is not None else None

    return TrainConfig(
        base_model=base_model,
        vae_model=raw.get("vae_model"),
        model_type=model_type,
        dataset_dir=Path(raw.get("dataset_dir", "data/processed")),
        output_dir=Path(raw["output_dir"]),
        trigger_word=str(raw["trigger_word"]),
        validation_prompt=str(
            raw.get("validation_prompt", f"{raw['trigger_word']}, portrait photo, sharp focus")
        ),
        num_validation_images=int(raw.get("num_validation_images", 2)),
        resolution=int(raw["resolution"]),
        rank=int(raw.get("rank", 16)),
        alpha=int(raw.get("alpha", raw.get("rank", 16))),
        lora_dropout=float(raw.get("lora_dropout", 0.05)),
        train_text_encoder=bool(raw.get("train_text_encoder", True)),
        text_encoder_rank=int(raw.get("text_encoder_rank", raw.get("rank", 16))),
        text_encoder_lr=float(raw.get("text_encoder_lr", 2e-5)),
        optimizer=optimizer,
        learning_rate=float(raw.get("learning_rate", 1e-4)),
        lr_scheduler=str(raw.get("lr_scheduler", "cosine")),
        lr_warmup_steps=int(raw.get("lr_warmup_steps", 50)),
        max_train_steps=int(raw["max_train_steps"]),
        batch_size=int(raw.get("batch_size", 1)),
        gradient_accumulation=int(raw.get("gradient_accumulation", 4)),
        snr_gamma=snr_gamma,
        noise_offset=float(raw.get("noise_offset", 0.05)),
        caption_dropout=float(raw.get("caption_dropout", 0.1)),
        random_flip=bool(raw.get("random_flip", True)),
        cache_latents=bool(raw.get("cache_latents", True)),
        mixed_precision=str(raw.get("mixed_precision", "auto")).lower(),
        gradient_checkpointing=bool(raw.get("gradient_checkpointing", True)),
        use_8bit_adam=use_8bit_adam,
        use_xformers=bool(raw.get("use_xformers", False)),
        use_tensorboard=bool(raw.get("use_tensorboard", True)),
        seed=int(raw.get("seed", 42)),
        checkpoint_every=int(raw.get("checkpoint_every", 250)),
        checkpoints_total_limit=ckpt_limit,
        resume_from_checkpoint=raw.get("resume_from_checkpoint"),
    )


def detect_gpu_and_precision(cfg: TrainConfig) -> tuple[str, torch.dtype]:
    """Detect GPU VRAM, warn if insufficient, and resolve mixed precision mode."""
    if not torch.cuda.is_available():
        logger.warning("No CUDA GPU detected. Training on CPU will be extremely slow.")
        return "no", torch.float32

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    logger.info("Detected GPU: %s (%.1f GB VRAM)", props.name, vram_gb)

    min_vram = 20.0 if cfg.model_type == "sdxl" and cfg.resolution >= 1024 else 10.0
    if vram_gb < min_vram:
        logger.warning(
            "GPU VRAM (%.1f GB) is below the recommended %.1f GB for %s at %dpx. "
            "You may hit OOM; consider SD 1.5 (configs/train_sd15.yaml) or enabling cache_latents.",
            vram_gb,
            min_vram,
            cfg.model_type.upper(),
            cfg.resolution,
        )

    if cfg.mixed_precision == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return "bf16", torch.bfloat16
        return "fp16", torch.float16
    if cfg.mixed_precision == "bf16":
        return "bf16", torch.bfloat16
    if cfg.mixed_precision == "fp16":
        return "fp16", torch.float16
    return "no", torch.float32


class IdentityDataset(Dataset):
    """PyTorch Dataset yielding normalized image tensors (or cached latents) and captions."""

    def __init__(
        self,
        image_paths: list[Path],
        resolution: int,
        random_flip: bool = True,
        caption_dropout: float = 0.0,
        cached_latents: list[tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    ) -> None:
        self.image_paths = image_paths
        self.random_flip = random_flip
        self.caption_dropout = caption_dropout
        self.cached_latents = cached_latents
        self.captions = [p.with_suffix(".txt").read_text(encoding="utf-8").strip() for p in image_paths]

        tfms: list[Any] = [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
        ]
        if random_flip and cached_latents is None:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        tfms.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.transform = transforms.Compose(tfms)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        caption = self.captions[idx]
        if self.caption_dropout > 0.0 and random.random() < self.caption_dropout:
            caption = ""

        if self.cached_latents is not None:
            orig_lat, flip_lat = self.cached_latents[idx]
            latent = flip_lat if (flip_lat is not None and random.random() < 0.5) else orig_lat
            return {"latents": latent, "caption": caption}

        with Image.open(self.image_paths[idx]) as img:
            pixel_values = self.transform(img.convert("RGB"))
        return {"pixel_values": pixel_values, "caption": caption}


@torch.inference_mode()
def precompute_latents(
    image_paths: list[Path],
    vae: AutoencoderKL,
    resolution: int,
    random_flip: bool,
    device: torch.device,
    weight_dtype: torch.dtype,
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Encode all training images once with the VAE and store latents in CPU RAM."""
    base_tfm = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    cached: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    for img_path in tqdm(image_paths, desc="Caching VAE latents"):
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            px = base_tfm(rgb).unsqueeze(0).to(device=device, dtype=weight_dtype)
            lat = (vae.encode(px).latent_dist.sample() * vae.config.scaling_factor).squeeze(0).cpu()
            flip_lat = None
            if random_flip:
                px_flip = base_tfm(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)).unsqueeze(0).to(
                    device=device, dtype=weight_dtype
                )
                flip_lat = (
                    (vae.encode(px_flip).latent_dist.sample() * vae.config.scaling_factor)
                    .squeeze(0)
                    .cpu()
                )
            cached.append((lat, flip_lat))
    return cached


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """Return the highest-step checkpoint directory in output_dir, if any."""
    if not output_dir.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if path.is_dir():
            match = re.fullmatch(r"checkpoint-(\d+)", path.name)
            if match and (path / "training_state.pt").exists():
                candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def prune_old_checkpoints(output_dir: Path, limit: int | None) -> None:
    """Delete oldest checkpoint-* directories beyond checkpoints_total_limit."""
    if limit is None or limit <= 0 or not output_dir.exists():
        return
    ckpts: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if path.is_dir():
            match = re.fullmatch(r"checkpoint-(\d+)", path.name)
            if match:
                ckpts.append((int(match.group(1)), path))
    ckpts.sort(key=lambda item: item[0])
    while len(ckpts) > limit:
        _, oldest = ckpts.pop(0)
        logger.info("Pruning old checkpoint: %s", oldest)
        shutil.rmtree(oldest, ignore_errors=True)


def save_lora_weights_only(
    cfg: TrainConfig,
    unet: UNet2DConditionModel,
    text_encoder_1: CLIPTextModel | None,
    text_encoder_2: CLIPTextModelWithProjection | None,
    save_dir: Path,
) -> None:
    """Save diffusers-compatible LoRA .safetensors weights (UNet + optional text encoders)."""
    save_dir.mkdir(parents=True, exist_ok=True)
    unet_layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    te1_layers = (
        convert_state_dict_to_diffusers(get_peft_model_state_dict(text_encoder_1))
        if cfg.train_text_encoder and text_encoder_1 is not None
        else None
    )
    te2_layers = (
        convert_state_dict_to_diffusers(get_peft_model_state_dict(text_encoder_2))
        if cfg.train_text_encoder and cfg.model_type == "sdxl" and text_encoder_2 is not None
        else None
    )

    if cfg.model_type == "sdxl":
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(save_dir),
            unet_lora_layers=unet_layers,
            text_encoder_lora_layers=te1_layers,
            text_encoder_2_lora_layers=te2_layers,
            safe_serialization=True,
        )
    else:
        StableDiffusionPipeline.save_lora_weights(
            save_directory=str(save_dir),
            unet_lora_layers=unet_layers,
            text_encoder_lora_layers=te1_layers,
            safe_serialization=True,
        )


def save_checkpoint(
    cfg: TrainConfig,
    unet: UNet2DConditionModel,
    text_encoder_1: CLIPTextModel | None,
    text_encoder_2: CLIPTextModelWithProjection | None,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    global_step: int,
    save_dir: Path,
) -> Path:
    """Save diffusers-compatible LoRA .safetensors weights and resumable training state."""
    save_lora_weights_only(cfg, unet, text_encoder_1, text_encoder_2, save_dir)

    state: dict[str, Any] = {
        "global_step": global_step,
        "unet_peft": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()},
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
    }
    if cfg.train_text_encoder and text_encoder_1 is not None:
        state["te1_peft"] = {
            k: v.detach().cpu() for k, v in get_peft_model_state_dict(text_encoder_1).items()
        }
    if cfg.train_text_encoder and cfg.model_type == "sdxl" and text_encoder_2 is not None:
        state["te2_peft"] = {
            k: v.detach().cpu() for k, v in get_peft_model_state_dict(text_encoder_2).items()
        }

    torch.save(state, save_dir / "training_state.pt")
    logger.info("Saved checkpoint at step %d to %s", global_step, save_dir)
    return save_dir


@torch.inference_mode()
def generate_validation_samples(
    cfg: TrainConfig,
    unet: UNet2DConditionModel,
    vae: AutoencoderKL,
    text_encoder_1: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection | None,
    weight_dtype: torch.dtype,
    step: int,
    device: torch.device,
) -> None:
    """Generate fixed-seed validation images for visual progress tracking."""
    samples_dir = cfg.output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    unet_was_training = unet.training
    te1_was_training = text_encoder_1.training
    te2_was_training = text_encoder_2.training if text_encoder_2 is not None else False
    vae_orig_device = next(vae.parameters()).device

    unet.eval()
    text_encoder_1.eval()
    if text_encoder_2 is not None:
        text_encoder_2.eval()
    vae.to(device)

    try:
        if cfg.model_type == "sdxl":
            pipe = StableDiffusionXLPipeline.from_pretrained(
                cfg.base_model,
                unet=unet,
                vae=vae,
                text_encoder=text_encoder_1,
                text_encoder_2=text_encoder_2,
                torch_dtype=weight_dtype,
                use_safetensors=True,
            )
        else:
            pipe = StableDiffusionPipeline.from_pretrained(
                cfg.base_model,
                unet=unet,
                vae=vae,
                text_encoder=text_encoder_1,
                torch_dtype=weight_dtype,
                safety_checker=None,
                use_safetensors=True,
            )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
        pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=True)

        generator = torch.Generator(device=device).manual_seed(cfg.seed)
        with torch.autocast(device_type=torch.device(device).type, dtype=weight_dtype):
            images = pipe(
                prompt=cfg.validation_prompt,
                height=cfg.resolution,
                width=cfg.resolution,
                num_inference_steps=25,
                guidance_scale=7.0,
                num_images_per_prompt=cfg.num_validation_images,
                generator=generator,
            ).images

        for idx, img in enumerate(images, start=1):
            out_file = samples_dir / f"step_{step:05d}_{idx}.png"
            img.save(out_file)
        logger.info("Saved %d validation sample(s) to %s", len(images), samples_dir)
        del pipe
    finally:
        vae.to(vae_orig_device)
        if unet_was_training:
            unet.train()
        if te1_was_training:
            text_encoder_1.train()
        if text_encoder_2 is not None and te2_was_training:
            text_encoder_2.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def encode_sd15_prompts(
    captions: list[str],
    tokenizer: AutoTokenizer,
    text_encoder: CLIPTextModel,
    device: torch.device,
) -> torch.Tensor:
    """Tokenize and encode prompts for SD 1.5."""
    inputs = tokenizer(
        captions,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_encoder(inputs.input_ids.to(device))[0]


def encode_sdxl_prompts(
    captions: list[str],
    tokenizer_1: AutoTokenizer,
    tokenizer_2: AutoTokenizer,
    text_encoder_1: CLIPTextModel,
    text_encoder_2: CLIPTextModelWithProjection,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize and encode prompts for SDXL's dual text encoders."""
    tok1 = tokenizer_1(
        captions,
        padding="max_length",
        max_length=tokenizer_1.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    tok2 = tokenizer_2(
        captions,
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    out1 = text_encoder_1(tok1.input_ids.to(device), output_hidden_states=True)
    out2 = text_encoder_2(tok2.input_ids.to(device), output_hidden_states=True)

    prompt_embeds = torch.cat([out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1)
    pooled_prompt_embeds = out2[0]
    return prompt_embeds, pooled_prompt_embeds


def compute_diffusion_loss(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    noise_scheduler: DDPMScheduler,
    timesteps: torch.Tensor,
    snr_gamma: float | None,
) -> torch.Tensor:
    """Compute standard MSE or Min-SNR-Gamma weighted diffusion loss."""
    if snr_gamma is None:
        return F.mse_loss(model_pred.float(), target.float(), reduction="mean")

    snr = compute_snr(noise_scheduler, timesteps)
    base_weight = (
        torch.stack([snr, snr_gamma * torch.ones_like(timesteps)], dim=1).min(dim=1)[0] / snr
    )
    if noise_scheduler.config.prediction_type == "v_prediction":
        mse_loss_weights = base_weight + 1.0
    else:
        mse_loss_weights = base_weight
    mse_loss_weights[snr == 0] = 1.0

    loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
    loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
    return loss.mean()


def _bnb_8bit_works() -> bool:
    """Return True only if bitsandbytes 8-bit optimizers really run on this GPU.

    bitsandbytes can import fine yet ship without a CUDA binary for the installed CUDA
    version (seen on new Colab images); the failure then only appears at the first
    optimizer step. A tiny probe step here lets us fall back to AdamW up front.
    """
    if not torch.cuda.is_available():
        return False
    try:
        import bitsandbytes as bnb

        probe = torch.nn.Parameter(torch.zeros(8192, device="cuda"))
        probe.grad = torch.zeros_like(probe)
        bnb.optim.AdamW8bit([probe], lr=1e-4).step()
        torch.cuda.synchronize()
        return True
    except Exception as exc:
        logger.warning("bitsandbytes 8-bit optimizer probe failed (%s).", exc)
        return False


def build_optimizer(
    cfg: TrainConfig,
    param_groups: list[dict[str, Any]],
) -> torch.optim.Optimizer:
    """Build configured optimizer (adamw8bit, prodigy, or adamw)."""
    if cfg.optimizer == "prodigy":
        try:
            from prodigyopt import Prodigy

            logger.info("Using Prodigy adaptive optimizer (decouple=True, safeguard_warmup=True).")
            return Prodigy(
                param_groups,
                lr=cfg.learning_rate,
                decouple=True,
                use_bias_correction=True,
                safeguard_warmup=True,
                weight_decay=0.01,
                slice_p=11,
            )
        except Exception as exc:
            logger.warning("Prodigy unavailable (%s); falling back to AdamW.", exc)

    if cfg.optimizer == "adamw8bit":
        if _bnb_8bit_works():
            import bitsandbytes as bnb

            logger.info("Using 8-bit AdamW (bitsandbytes).")
            return bnb.optim.AdamW8bit(param_groups, lr=cfg.learning_rate, weight_decay=1e-2)
        logger.warning("8-bit Adam is not usable on this machine; falling back to standard AdamW.")

    logger.info("Using standard PyTorch AdamW.")
    return torch.optim.AdamW(param_groups, lr=cfg.learning_rate, weight_decay=1e-2)


def train(cfg: TrainConfig) -> None:
    """Execute the full LoRA training loop."""
    valid_images, errors = validate_dataset_pairs(
        cfg.dataset_dir,
        require_captions=True,
        expected_resolution=cfg.resolution,
    )
    if errors:
        raise RuntimeError(
            f"Dataset validation failed in {cfg.dataset_dir}:\n" + "\n".join(errors[:10])
        )
    logger.info("Validated %d training image+caption pairs.", len(valid_images))

    mp_flag, weight_dtype = detect_gpu_and_precision(cfg)
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.gradient_accumulation,
        mixed_precision=mp_flag,
    )
    device = accelerator.device

    tb_writer = None
    if cfg.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(cfg.output_dir / "logs"))
        except Exception as exc:
            logger.warning("TensorBoard unavailable (%s); logging to console only.", exc)

    noise_scheduler = DDPMScheduler.from_pretrained(cfg.base_model, subfolder="scheduler")
    vae_source = cfg.vae_model or cfg.base_model
    vae_subfolder = None if cfg.vae_model else "vae"
    vae = AutoencoderKL.from_pretrained(
        vae_source,
        subfolder=vae_subfolder,
        torch_dtype=weight_dtype,
    ).to(device)
    vae.requires_grad_(False)
    vae.eval()

    cached_latents = None
    if cfg.cache_latents:
        cached_latents = precompute_latents(
            valid_images,
            vae=vae,
            resolution=cfg.resolution,
            random_flip=cfg.random_flip,
            device=device,
            weight_dtype=weight_dtype,
        )
        vae.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Cached %d image latents and offloaded VAE to CPU.", len(cached_latents))

    unet = UNet2DConditionModel.from_pretrained(
        cfg.base_model,
        subfolder="unet",
        torch_dtype=weight_dtype,
    )
    unet.requires_grad_(False)
    if cfg.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    if cfg.use_xformers:
        if is_xformers_available():
            unet.enable_xformers_memory_efficient_attention()
        else:
            logger.warning("use_xformers=true but xformers is not installed; using default SDPA.")

    unet_lora_config = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet.add_adapter(unet_lora_config)

    tokenizer_1 = AutoTokenizer.from_pretrained(cfg.base_model, subfolder="tokenizer", use_fast=False)
    text_encoder_1 = CLIPTextModel.from_pretrained(
        cfg.base_model, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device)
    text_encoder_1.requires_grad_(False)

    tokenizer_2 = None
    text_encoder_2 = None
    if cfg.model_type == "sdxl":
        tokenizer_2 = AutoTokenizer.from_pretrained(
            cfg.base_model, subfolder="tokenizer_2", use_fast=False
        )
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            cfg.base_model, subfolder="text_encoder_2", torch_dtype=weight_dtype
        ).to(device)
        text_encoder_2.requires_grad_(False)

    models_to_cast: list[Any] = [unet]
    if cfg.train_text_encoder:
        te_lora_config = LoraConfig(
            r=cfg.text_encoder_rank,
            lora_alpha=cfg.text_encoder_rank,
            lora_dropout=cfg.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
        text_encoder_1.add_adapter(te_lora_config)
        models_to_cast.append(text_encoder_1)
        if text_encoder_2 is not None:
            text_encoder_2.add_adapter(te_lora_config)
            models_to_cast.append(text_encoder_2)
        logger.info(
            "Enabled Text Encoder LoRA training (rank=%d, lr=%.2e).",
            cfg.text_encoder_rank,
            cfg.text_encoder_lr,
        )

    if mp_flag == "fp16":
        cast_training_params(models_to_cast, dtype=torch.float32)

    unet_params = [p for p in unet.parameters() if p.requires_grad]
    param_groups: list[dict[str, Any]] = [{"params": unet_params, "lr": cfg.learning_rate}]
    all_trainable_params = list(unet_params)

    if cfg.train_text_encoder:
        te_params = [p for p in text_encoder_1.parameters() if p.requires_grad]
        if text_encoder_2 is not None:
            te_params.extend(p for p in text_encoder_2.parameters() if p.requires_grad)
        te_lr = cfg.learning_rate if cfg.optimizer == "prodigy" else cfg.text_encoder_lr
        param_groups.append({"params": te_params, "lr": te_lr})
        all_trainable_params.extend(te_params)

    optimizer = build_optimizer(cfg, param_groups)

    dataset = IdentityDataset(
        valid_images,
        resolution=cfg.resolution,
        random_flip=cfg.random_flip,
        caption_dropout=cfg.caption_dropout,
        cached_latents=cached_latents,
    )
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    lr_scheduler = get_scheduler(
        cfg.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=cfg.lr_warmup_steps,
        num_training_steps=cfg.max_train_steps,
    )

    if cfg.train_text_encoder and text_encoder_2 is not None:
        unet, text_encoder_1, text_encoder_2, optimizer, dataloader, lr_scheduler = (
            accelerator.prepare(
                unet, text_encoder_1, text_encoder_2, optimizer, dataloader, lr_scheduler
            )
        )
    elif cfg.train_text_encoder:
        unet, text_encoder_1, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            unet, text_encoder_1, optimizer, dataloader, lr_scheduler
        )
    else:
        unet, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            unet, optimizer, dataloader, lr_scheduler
        )

    global_step = 0
    if cfg.resume_from_checkpoint:
        ckpt_dir = (
            find_latest_checkpoint(cfg.output_dir)
            if cfg.resume_from_checkpoint == "latest"
            else Path(cfg.resume_from_checkpoint)
        )
        if ckpt_dir is not None and (ckpt_dir / "training_state.pt").exists():
            state = torch.load(ckpt_dir / "training_state.pt", map_location="cpu", weights_only=False)
            unet_key = "unet_peft" if "unet_peft" in state else "peft_state_dict"
            set_peft_model_state_dict(accelerator.unwrap_model(unet), state[unet_key])
            if cfg.train_text_encoder and "te1_peft" in state:
                set_peft_model_state_dict(accelerator.unwrap_model(text_encoder_1), state["te1_peft"])
            if cfg.train_text_encoder and text_encoder_2 is not None and "te2_peft" in state:
                set_peft_model_state_dict(accelerator.unwrap_model(text_encoder_2), state["te2_peft"])
            optimizer.load_state_dict(state["optimizer"])
            lr_scheduler.load_state_dict(state["lr_scheduler"])
            global_step = int(state["global_step"])
            logger.info("Resumed training from %s at step %d.", ckpt_dir, global_step)
        else:
            logger.warning(
                "Requested resume_from_checkpoint=%s but no valid checkpoint found; starting at step 0.",
                cfg.resume_from_checkpoint,
            )

    progress_bar = tqdm(
        range(global_step, cfg.max_train_steps),
        desc="Training LoRA",
        disable=not accelerator.is_local_main_process,
    )

    unet.train()
    if cfg.train_text_encoder:
        text_encoder_1.train()
        if text_encoder_2 is not None:
            text_encoder_2.train()

    if global_step >= cfg.max_train_steps:
        logger.info(
            "Resumed step (%d) >= max_train_steps (%d); skipping training loop.",
            global_step,
            cfg.max_train_steps,
        )
        unwrapped_unet = accelerator.unwrap_model(unet)
        unwrapped_te1 = accelerator.unwrap_model(text_encoder_1)
        unwrapped_te2 = (
            accelerator.unwrap_model(text_encoder_2) if text_encoder_2 is not None else None
        )
        final_dir = cfg.output_dir / "final"
        if not (final_dir / "pytorch_lora_weights.safetensors").exists():
            save_checkpoint(
                cfg,
                unwrapped_unet,
                unwrapped_te1,
                unwrapped_te2,
                optimizer,
                lr_scheduler,
                global_step,
                final_dir,
            )
        if not (cfg.output_dir / "pytorch_lora_weights.safetensors").exists():
            save_lora_weights_only(
                cfg, unwrapped_unet, unwrapped_te1, unwrapped_te2, cfg.output_dir
            )
        if tb_writer is not None:
            tb_writer.close()
        logger.info("Final weights verified at %s", cfg.output_dir)
        return

    steps_remaining = cfg.max_train_steps - global_step
    num_epochs = math.ceil(steps_remaining / max(1, len(dataloader))) * cfg.gradient_accumulation

    for _ in range(max(1, num_epochs)):
        for batch in dataloader:
            with accelerator.accumulate(unet):
                if "latents" in batch:
                    latents = batch["latents"].to(device=device, dtype=weight_dtype)
                else:
                    pixel_values = batch["pixel_values"].to(device=device, dtype=weight_dtype)
                    with torch.no_grad():
                        latents = vae.encode(pixel_values).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                if cfg.noise_offset > 0.0:
                    noise = noise + cfg.noise_offset * torch.randn(
                        (latents.shape[0], latents.shape[1], 1, 1),
                        device=latents.device,
                        dtype=latents.dtype,
                    )

                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                if cfg.model_type == "sdxl":
                    if cfg.train_text_encoder:
                        prompt_embeds, pooled_embeds = encode_sdxl_prompts(
                            batch["caption"],
                            tokenizer_1,
                            tokenizer_2,
                            text_encoder_1,
                            text_encoder_2,
                            device,
                        )
                    else:
                        with torch.no_grad():
                            prompt_embeds, pooled_embeds = encode_sdxl_prompts(
                                batch["caption"],
                                tokenizer_1,
                                tokenizer_2,
                                text_encoder_1,
                                text_encoder_2,
                                device,
                            )
                    add_time_ids = torch.tensor(
                        [[cfg.resolution, cfg.resolution, 0, 0, cfg.resolution, cfg.resolution]],
                        device=device,
                        dtype=weight_dtype,
                    ).repeat(bsz, 1)
                    added_cond_kwargs = {
                        "text_embeds": pooled_embeds.to(dtype=weight_dtype),
                        "time_ids": add_time_ids,
                    }
                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds.to(dtype=weight_dtype),
                        added_cond_kwargs=added_cond_kwargs,
                    ).sample
                else:
                    if cfg.train_text_encoder:
                        prompt_embeds = encode_sd15_prompts(
                            batch["caption"], tokenizer_1, text_encoder_1, device
                        )
                    else:
                        with torch.no_grad():
                            prompt_embeds = encode_sd15_prompts(
                                batch["caption"], tokenizer_1, text_encoder_1, device
                            )
                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds.to(dtype=weight_dtype),
                    ).sample

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(
                        f"Unsupported prediction_type: {noise_scheduler.config.prediction_type}"
                    )

                loss = compute_diffusion_loss(
                    model_pred, target, noise_scheduler, timesteps, cfg.snr_gamma
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(all_trainable_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                loss_val = float(loss.detach().item())
                lr_val = float(lr_scheduler.get_last_lr()[0])
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{loss_val:.4f}", lr=f"{lr_val:.2e}")

                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", loss_val, global_step)
                    tb_writer.add_scalar("train/lr", lr_val, global_step)

                if math.isnan(loss_val):
                    raise RuntimeError(
                        "Encountered NaN loss. Try lowering learning_rate or switching to bf16/sdxl-vae-fp16-fix."
                    )

                if cfg.checkpoint_every > 0 and global_step % cfg.checkpoint_every == 0:
                    unwrapped_unet = accelerator.unwrap_model(unet)
                    unwrapped_te1 = accelerator.unwrap_model(text_encoder_1)
                    unwrapped_te2 = (
                        accelerator.unwrap_model(text_encoder_2)
                        if text_encoder_2 is not None
                        else None
                    )
                    save_checkpoint(
                        cfg,
                        unwrapped_unet,
                        unwrapped_te1,
                        unwrapped_te2,
                        optimizer,
                        lr_scheduler,
                        global_step,
                        cfg.output_dir / f"checkpoint-{global_step}",
                    )
                    prune_old_checkpoints(cfg.output_dir, cfg.checkpoints_total_limit)
                    generate_validation_samples(
                        cfg,
                        unwrapped_unet,
                        vae,
                        unwrapped_te1,
                        unwrapped_te2,
                        weight_dtype,
                        global_step,
                        device,
                    )

                if global_step >= cfg.max_train_steps:
                    break
        if global_step >= cfg.max_train_steps:
            break

    unwrapped_unet = accelerator.unwrap_model(unet)
    unwrapped_te1 = accelerator.unwrap_model(text_encoder_1)
    unwrapped_te2 = (
        accelerator.unwrap_model(text_encoder_2) if text_encoder_2 is not None else None
    )
    save_checkpoint(
        cfg,
        unwrapped_unet,
        unwrapped_te1,
        unwrapped_te2,
        optimizer,
        lr_scheduler,
        global_step,
        cfg.output_dir / "final",
    )
    save_lora_weights_only(cfg, unwrapped_unet, unwrapped_te1, unwrapped_te2, cfg.output_dir)
    generate_validation_samples(
        cfg,
        unwrapped_unet,
        vae,
        unwrapped_te1,
        unwrapped_te2,
        weight_dtype,
        global_step,
        device,
    )

    if tb_writer is not None:
        tb_writer.close()
    logger.info("Training complete! Final LoRA saved to %s", cfg.output_dir)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for LoRA training."""
    parser = argparse.ArgumentParser(description="Train an identity LoRA on SDXL or SD 1.5.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to training YAML config (e.g. configs/train_sdxl.yaml).",
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=None,
        help="Optional override for dataset_dir in YAML.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Optional override for output_dir in YAML.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Override resume_from_checkpoint ('latest' or path to checkpoint dir).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> None:
    """Entry point for LoRA training."""
    args = parse_args()
    cfg = load_config(args.config)
    if args.dataset_dir is not None:
        cfg.dataset_dir = args.dataset_dir
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.resume_from_checkpoint is not None:
        cfg.resume_from_checkpoint = args.resume_from_checkpoint
    train(cfg)


if __name__ == "__main__":
    main()
