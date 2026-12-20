# lora-img2img-kit

Train a **character or identity LoRA** for Stable Diffusion XL or SD 1.5, then generate with it
(text-to-image and image-to-image). Built around Hugging Face `diffusers` + `peft`, driven by a
YAML config, and designed to run on a free-tier-sized GPU (Google Colab T4).

## In plain English

- **Base model** (SDXL, SD 1.5): the big network that draws images.
- **LoRA**: a small add-on file (tens to a few hundred MB) that teaches the base model one subject,
  such as your character. It cannot run alone; it plugs into a base model.
- **txt2img**: describe a scene in words; the LoRA supplies the person. This is the main use.
- **img2img**: start from an existing image instead of noise. `strength` controls how far the result
  moves away from it.

## Status: what has and has not been run

Run successfully on a Google Colab **T4** (Python 3.13, one dataset of 16 images of one character):

| What | Result |
|---|---|
| SD 1.5, 512px, 400 steps | about 13 minutes |
| SDXL, 768px, 500 steps (`configs/train_sdxl_t4.yaml`) | about 57 minutes |
| Text-to-image with the trained LoRA, with and without it (4 seeds), run as notebook code | the LoRA gave a consistent subject; SDXL clearly better than SD 1.5 |
| Same, in new scenes (cafe, forest, street) | worked on SDXL |
| `prepare_dataset.py`, `caption.py`, `train_lora.py` | worked; dataset unit tests pass |

**Not run yet** (the code exists, but treat it as untested): the `scripts/txt2img.py` script itself (it wraps
the same calls that worked as notebook code, and the notebook's Cells 7-8 use it), `img2img.py` (including
sweeps and multiple LoRAs), `compare_checkpoints.py`, resuming from a checkpoint, the automatic fallback from
the 8-bit optimizer to AdamW (added after that optimizer failed on Colab; the T4 runs used AdamW directly),
SDXL at 1024px, L4/A100/H100 GPUs, TensorBoard logging. This is a one-person test on one dataset, not a benchmark.

## Quickstart (Google Colab)

1. Open `notebooks/colab_train.ipynb` in Colab and pick a **T4 GPU** runtime.
2. Put 15-20 images of ONE subject in `MyDrive/lora-img2img-kit-workspace/data/raw/`
   (or upload them as a zip in Cell 3).
3. Run the cells top to bottom. Cell 2 chooses the preset: `sd15` (quick, about 15 min) or
   `sdxl_t4` (better quality, about 1 hour).

## Quickstart (command line)

```bash
pip install -r requirements.txt        # install a CUDA build of torch first if you do not have one

# 1) prepare and caption (use the resolution of your preset: 768 for sdxl_t4, 512 for sd15)
python scripts/prepare_dataset.py --input_dir data/raw --output_dir data/processed \
    --resolution 768 --crop_mode top --skip_duplicates
python scripts/caption.py --dataset_dir data/processed --trigger_word "zxchar" \
    --caption_style short --strip_appearance

# 2) train (set trigger_word in the config to match)
python scripts/train_lora.py --config configs/train_sdxl_t4.yaml \
    --dataset_dir data/processed --output_dir outputs/my_char

# 3) generate: same seeds with and without the LoRA
python scripts/txt2img.py --base_model stabilityai/stable-diffusion-xl-base-1.0 \
    --lora_path outputs/my_char --prompt "zxchar, portrait photo of a woman, studio lighting" \
    --seeds 1-4 --width 768 --height 768 --compare_base --output_dir outputs/test
```

| Preset | GPU | Resolution | Steps | Notes |
|---|---|---|---|---|
| `configs/train_sd15.yaml` | any CUDA GPU | 512 | 300 default | fast, weaker faces |
| `configs/train_sdxl_t4.yaml` | 15 GB (T4) | 768 | 500 | no text-encoder training, rank 32, plain AdamW |
| `configs/train_sdxl.yaml` | about 24 GB | 1024 | 500 | the full-size SDXL settings, not run by the author |

## Dataset guide (this decides most of the quality)

- **One subject only, and the same face in every image.** If you generate the dataset with an AI image
  tool, check that the face really stays the same. Drift between images makes the LoRA learn an average
  "type" instead of one face.
- **Mix of shots:** about 6-8 close-ups (face fills the frame), 8-10 half-body, 4-5 full-body. Close-ups
  teach the face best; if identity matters most, include more of them.
- **Vary everything except the subject:** angles, expressions, outfits, hairstyles, backgrounds. A single
  repeated backdrop or outfit leaks into every generated image.
- **Clean images:** sharp, no text or watermarks, no other people. 15-20 images is plenty.
- **Crop modes** (`prepare_dataset.py --crop_mode`):
  - `top` (default): square crop anchored to the top, so heads in portrait photos survive; full-body photos
    lose their lower part.
  - `pad`: keeps the whole photo and fills the rest with a blurred copy; large padded areas can leak into outputs.
  - `center`: plain center crop; it can cut off heads.
  - Cropping by hand so the face is visible is better than any automatic mode.
- **Captions** (`caption.py`): `--caption_style short` is the default; `--strip_appearance` removes hair, eye and
  skin colour words so the trigger word carries them. Every caption starts with your trigger word.

## Training notes

- One step = `batch_size x gradient_accumulation` images (default 4). Passes per photo =
  `steps x 4 / number of photos`. For 16 photos, 400-500 steps is roughly 100-125 passes each, a reasonable start.
- Checkpoints are saved every `checkpoint_every` steps. If the final model looks stiff or just copies your
  photos, an earlier checkpoint is often better.
- The loss number jumps around a lot; that is normal. Judge by generated images, not by the loss.
- If bitsandbytes has no GPU build for your CUDA version (seen on new Colab images), the script is meant to
  skip the 8-bit optimizer and use plain AdamW. That fallback has not been run on a GPU yet; if it fails, set
  `optimizer: "adamw"` and `use_8bit_adam: false` in the config (the T4 presets already do).
- On a T4 the script picks fp16 (a T4 only emulates bf16, which is much slower).

## Generating

- **`txt2img.py`**: the main way to use a character LoRA. `--compare_base` renders the same seeds without the
  LoRA first, so you can see exactly what the LoRA adds. Repeat `--prompt` for several prompts. Always include
  your trigger word.
- **`img2img.py`**: start from an image. Low `--strength` (0.2-0.4) keeps the input mostly intact; high (0.8+)
  lets the LoRA take over. It does not swap faces cleanly; for a fixed pose, look at ControlNet (not included).
- Faces get small in wide shots, so identity is weakest in full-body images. SDXL handles this much better than SD 1.5.

## Troubleshooting

| Problem | Fix |
|---|---|
| Colab shows red "dependency resolver" lines after `pip install` | Harmless warnings about Colab's own packages. |
| `KeyboardInterrupt` while loading TensorFlow | Do not stop the caption step while it starts up; the scripts now skip TensorFlow. |
| `bitsandbytes ... without GPU support` or a crash in the 8-bit optimizer | Set `optimizer: "adamw"` and `use_8bit_adam: false` in the config. |
| `dataset validation failed: missing caption file` | The caption step did not finish; run `caption.py` again. |
| CUDA out of memory | Use `configs/train_sdxl_t4.yaml`, lower `resolution`, or set `train_text_encoder: false`. |
| Black images from SD 1.5 | The safety checker fired by mistake; add `--disable_safety_checker` to `txt2img.py`. |
| Hugging Face 404 for `stable-diffusion-v1-5/stable-diffusion-v1-5` | Use `sd-legacy/stable-diffusion-v1-5` as `base_model`. |
| Colab "L4/A100" greyed out | Those GPUs depend on your Colab plan; the T4 presets are built for that. |

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/
```

`tests/test_dataset.py` needs no GPU. The other tests need torch, diffusers and transformers and are skipped
when those are not installed.

## Before you push to GitHub

- In notebook Cell 1, set `USE_ZIP = False` once the repo is on GitHub (it clones `https://github.com/tharunstryker/lora-img2img-kit`).
- Do not commit datasets, outputs or `.safetensors` files (the `.gitignore` already excludes them). Host trained
  LoRAs on Hugging Face and link them.
- Add before/after example images under `docs/examples/` and link them here if you like.

## Responsible use

Only train on photos of yourself, of people who gave consent, or of your own original characters. Do not use
this to impersonate real people, or to make intimate or misleading images of anyone. Respect the licenses of the
base models and of any copyrighted character you train on.

## License

Code: MIT. Base models have their own licenses (SDXL: CreativeML OpenRAIL++-M; SD 1.5: CreativeML OpenRAIL-M).
Check them before commercial use.
