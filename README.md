# lora-img2img-kit

Train a **character or identity LoRA** for Stable Diffusion XL or SD 1.5, then generate with it
(text-to-image and image-to-image). Built around Hugging Face `diffusers` + `peft`, driven by a
YAML config, and tested on a Google Colab T4.

## In plain English

- **Base model** (SDXL, SD 1.5): the big network that draws images.
- **LoRA**: a small add-on file (tens to a few hundred MB) that teaches the base model one subject,
  such as your character. It cannot run alone; it plugs into a base model.
- **txt2img**: describe a scene in words; the LoRA supplies the person. This is the main use.
- **img2img**: start from an existing image instead of noise. `strength` controls how far the result
  moves away from it.

## Supported models and test status

**How support works.** Models are registered in `scripts/models.py`. There are three levels:

1. **Built-in trainer, tested:** SD 1.5 and SDXL (`scripts/train_lora.py`).
2. **Official-script wrapper, experimental:** Flux and SD 3 / 3.5. We do not re-implement these trainers.
   `scripts/train.py` converts your dataset, downloads the official Hugging Face diffusers script that matches your
   installed diffusers version, checks that every flag we pass exists in it, and launches it.
3. **Dataset export only:** anything else. `scripts/export_dataset.py` writes your images + captions in the Hugging Face
   or kohya layout, so you can train with another tool.

This is a one-person project. Everything marked **Tested** was run once on a Google Colab **T4**
(Python 3.13) with one dataset: 16 AI-generated images of one character. Everything marked **Not tested**
exists in the code but has never been run, for the reason given. If you test one, please update the row
(or open an issue/PR with what you saw).

| Item | Status | Why it is not tested, or how to test it |
|---|---|---|
| SDXL base, 768px, `configs/train_sdxl_t4.yaml` | **Tested** | 500 steps in about 57 min. The LoRA gave one consistent face across 4 seeds. |
| SD 1.5 base, 512px, `configs/train_sd15.yaml` | **Tested** | 400 steps in about 13 min. It learned the look, not the exact face. |
| Text-to-image with the trained LoRA | **Tested** | Run as notebook code: with/without LoRA grid, and cafe/forest/street scenes (SDXL). |
| `prepare_dataset.py`, `caption.py`, `train_lora.py` | **Tested** | Ran on Colab; dataset unit tests pass. |
| `scripts/train.py` (the single entry point; SD 1.5 / SDXL path) | Not tested | Only the printed command was checked (`--dry_run`); it simply launches `train_lora.py`, which is tested. |
| Flux LoRA training via `scripts/train.py --config configs/train_flux.yaml` | Not tested | Needs a 24 GB-class GPU and a gated model; the author only had a 15 GB T4. **Checked without a GPU:** every flag we pass exists in the official v0.32.2 script, and the exported dataset loads through `datasets.load_dataset` exactly as that script does. Test: rent an A100/4090, accept the FLUX license, run the command. |
| SD 3 / 3.5 LoRA training via `scripts/train.py --config configs/train_sd3.yaml` | Not tested | Same reasons as Flux (24 GB-class GPU, gated model). Same no-GPU checks passed. |
| Generating with Flux / SD 3 LoRAs (`txt2img.py`) | Not tested | Family-specific arguments (LoRA scale, no negative prompt for Flux, bf16, `--cpu_offload`) were checked against a fake pipeline only. |
| `scripts/txt2img.py` | Not tested | Written after the notebook tests, wrapping the same calls. Test: notebook Cells 7-8. |
| `scripts/img2img.py` | Not tested | The author's tests were text-to-image only. Test: run it on a reference image at strength 0.4-0.8. |
| `scripts/compare_checkpoints.py` | Not tested | Never run; it needs img2img to work first. |
| Several LoRAs at once / strength sweeps (img2img) | Not tested | Part of the untested `img2img.py`. |
| SDXL at 1024px, `configs/train_sdxl.yaml` | Not tested | Needs about 24 GB of GPU memory; only a 15 GB T4 was available. |
| L4 / A100 / H100 GPUs | Not tested | The author's Colab plan only offered the T4. |
| Fine-tunes of SDXL / SD 1.5 in diffusers format (RealVisXL, Juggernaut XL, Realistic Vision) | Not tested | Same architecture as the base models, so it should work, but no non-base model has been trained yet. Test: set `base_model` and `model_type` in the config. |
| Pony / Illustrious (SDXL-based) | Not tested | Same reason as above. |
| Single-file `.safetensors` checkpoints via `scripts/convert_checkpoint.py` | Not tested | The family detection is unit-tested, but the conversion itself (diffusers `from_single_file`) was written without diffusers or a GPU at hand and has never run. It needs several GB of disk. Test: convert one checkpoint, then train 100 steps on it. |
| Resume from a checkpoint (`--resume_from_checkpoint latest`) | Not tested | The runs finished without a disconnect. |
| Automatic fallback from the 8-bit optimizer to AdamW | Not tested | Added after bitsandbytes crashed on Colab; the T4 runs used AdamW directly. |
| TensorBoard logging | Not tested | Never opened. |
| Running outside Colab: a local PC or a rented GPU server (RunPod, Vast.ai, Lambda...) | Not tested | Plain Python scripts, so it should work anywhere with an NVIDIA GPU and a CUDA build of PyTorch, but the author only ran it on Colab. Test: follow the command-line quickstart. Windows, macOS (Apple GPU), AMD GPUs and CPU-only machines are not supported or tested; training needs an NVIDIA GPU. |
| SD 2.x, Kolors, PixArt, Lumina, HunyuanDiT and other families | **Not supported yet** | No entry in the registry. See "Adding a model family" below. `export_dataset.py` still gives you a dataset any other trainer can read. |

### Using a single-file checkpoint (Civitai and similar)

The scripts read diffusers-format folders, so convert the file once (needs a few GB of free disk):

```bash
python scripts/convert_checkpoint.py --input realvisxl.safetensors --output models/realvisxl
# or just check what it is first:
python scripts/convert_checkpoint.py --input realvisxl.safetensors --dry_run
```

Then set `base_model: "models/realvisxl"` and `model_type: "sdxl"` in your config, and pass
`--base_model models/realvisxl` to the generation scripts (add `--model_type sdxl` if the folder name does not
contain "xl"). In the notebook, put the folder in `CUSTOM_BASE` (Cell 2). Only `.safetensors` files are accepted.
Remember this path is **not tested** yet (see the table).

### Training Flux or SD 3 (experimental)

```bash
pip install -r requirements-extra.txt
huggingface-cli login                      # the models are gated: accept their license on huggingface.co first
python scripts/train.py --config configs/train_flux.yaml --dataset_dir data/processed --output_dir outputs/flux_lora --dry_run
```

Drop `--dry_run` to actually train. The dry run prints the exact command and proves the official script accepts
every flag, without touching a GPU. Expect a 24 GB-class GPU. Afterwards generate with
`scripts/txt2img.py --base_model black-forest-labs/FLUX.1-dev --lora_path outputs/flux_lora --cpu_offload ...`.

### Adding a model family

1. Add a `ModelFamily` entry to `scripts/models.py` (name pattern, trainer, LoRA-scale argument, defaults).
2. If the Hugging Face diffusers repo has `examples/dreambooth/train_dreambooth_lora_<model>.py`, put its file name in
   `example_script` and add a `configs/train_<model>.yaml`. Run `train.py --dry_run` against the real script first.
3. Add the row to the table above and mark it **Not tested** until someone has trained with it.
4. Run `pytest tests/`.

## Quickstart (Google Colab)

1. Open `notebooks/colab_train.ipynb` in Colab and pick a **T4 GPU** runtime.
2. Put 15-20 images of ONE subject in `MyDrive/lora-img2img-kit-workspace/data/raw/`
   (or upload them as a zip in Cell 3).
3. Run the cells top to bottom. Cell 2 chooses the preset: `sd15` (quick, about 15 min) or
   `sdxl_t4` (better quality, about 1 hour).

## Quickstart (command line)

Requirements: Python 3.10+ and an NVIDIA GPU. Only tested on Google Colab so far (see the status table).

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
