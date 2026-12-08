# Visible-evidence-guided Dunhuang mural completion

Code for *Visible-evidence-guided virtual completion of Dunhuang murals using mask-aware multimodal diffusion*, built on [StrDiffusion (CVPR 2024)](https://github.com/htyjers/StrDiffusion).

This repository contains the Prompt Adapter training code for Dunhuang, the Dunhuang and MuralDH test implementations, and the associated prompt records. The instructions below follow the files included in this release.

## Dependencies

The recorded server environment uses Linux, an **NVIDIA GeForce RTX 4090**, **Python 3.9.25**, **PyTorch 2.7.1+cu118**, **TorchVision 0.22.1+cu118**, and **CUDA 11.8** (PyTorch build). The remaining recorded dependencies are listed in [`requirements.txt`](requirements.txt). See [`environment/strdiff_v2_versions.md`](environment/strdiff_v2_versions.md) for additional environment details.

From the repository root, create the environment:

```bash
conda create -n strdiff_v2 python=3.9.25 -y
conda activate strdiff_v2
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

A compatible NVIDIA driver and, where required, CUDA extension build tools are needed. These commands reflect the recorded environment; installation in a new environment has not been independently verified. The shell entry points below are intended for Linux or a compatible Bash environment.

## Data and pretrained models

### Datasets

Obtain the Dunhuang and MuralDH images and their corresponding masks separately, subject to the original dataset access and licensing conditions. The dataset images and masks are not included in this repository.

An example local data layout is:

```text
/path/to/data/
├── dunhuang/
│   ├── train/
│   │   ├── train_GT/
│   │   └── train_mask/
│   └── test/
│       ├── test_GT/
│       └── test_mask/
└── muralDH/
    └── test/
        ├── test_GT/
        └── test_mask/
```

The paths are examples; set the actual paths in the YAML configuration files. Masks use **1 (white) for known regions** and **0 (black) for missing regions**. For the controlled test sets, match each reference image to its designated mask by sample ID.

### Model weights

Download the shared checkpoint archive and extract it outside the repository.

| File | Download | Extraction code |
| --- | --- | --- |
| `pth.zip` | [Baidu Netdisk](https://pan.baidu.com/s/1WZDh9v1xKPIl-iD4x1cJWQ) | `7nvx` |

The original StrDiffusion starting weights may also be obtained from the [upstream repository](https://github.com/htyjers/StrDiffusion). No model checkpoints are bundled with this source package.

The supplied configurations reference the following checkpoint filenames. Replace `/PATH_TO_WEIGHTS/` with the actual extracted locations; do not assume the archive has the same folder layout as the YAML examples.

| Configuration | Main generator (`pretrain_model_G`) | Other checkpoint fields |
| --- | --- | --- |
| Dunhuang training | `t.pth` | `s.pth`, `dis.pth` |
| Dunhuang testing | `20000_G.pth` | `s.pth`, `dis.pth` |
| MuralDH testing | `latest_G.pth` | `s.pth`, `dis.pth` |

The current model loader explicitly loads `pretrain_model_G`. The other checkpoint fields are retained from the supplied configurations; their presence in YAML does not establish that separate checkpoints are loaded by the current model implementation. The contents and hashes of the external `pth.zip` archive have not been verified here.

The Prompt Adapter also uses the CLIP text encoder `openai/clip-vit-large-patch14`. Set `train.clip_model_path` to a valid local pretrained model directory or the model identifier for training. The test scripts use the model identifier directly; make its files available through the Hugging Face cache or network access. Metric backbones may require additional downloads.

### Prompt files

The prompt records are already included. No separate prompt-fetching script is needed.

| File | Records | Purpose |
| --- | ---: | --- |
| [`prompts/DUNHUANG_train_prompts.json`](prompts/DUNHUANG_train_prompts.json) | 500 | Dunhuang training descriptions |
| [`prompts/DUNHUANG_test_prompts.json`](prompts/DUNHUANG_test_prompts.json) | 100 | Non-empty Dunhuang test descriptions |
| [`prompts/MuralDH_test_prompts.json`](prompts/MuralDH_test_prompts.json) | 201 | MuralDH test descriptions |

The runtime copies reside in `code/prompts/`. In particular, [`code/prompts/dunhuang/test.json`](code/prompts/dunhuang/test.json) contains 100 empty strings for IDs 501–600, used by the default Dunhuang test configuration. It is **not** the same file as the non-empty public Dunhuang test descriptions. The MuralDH runtime copy contains the same 201 records as its public prompt file.

The original prompt text and metadata are retained. Absolute image paths recorded inside the prompt metadata refer to the source server; configure your own image and mask paths in YAML.

## Train — Prompt Adapter

Training is provided for Dunhuang. The MuralDH directory contains a test implementation only.

1. Edit [`code/inpainting/dunhuang/options/train/option.yml`](code/inpainting/dunhuang/options/train/option.yml). Set `datasets.train.dataroot_GT`, `degradation.mask_root`, `path.pretrain_model_G`, the other checkpoint path fields, and `train.clip_model_path` to the local resources.

2. Prepare a filename-indexed prompt mapping. The supplied training prompt JSON uses sample IDs and nested records, while `GT_dataset.py` looks up the full image basename (including its extension) and expects prompt strings. After setting `dataroot_GT`, run the following command from the repository root:

   ```bash
   python - <<'PY'
   import json
   from pathlib import Path
   import yaml

   cfg_path = Path("code/inpainting/dunhuang/options/train/option.yml")
   cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
   gt_dir = Path(cfg["datasets"]["train"]["dataroot_GT"]).expanduser()
   assert gt_dir.is_absolute() and gt_dir.is_dir(), "Set an absolute training GT path first"

   source = Path("prompts/DUNHUANG_train_prompts.json")
   records = json.loads(source.read_text(encoding="utf-8"))
   images = sorted(p for p in gt_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in
                   {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
   assert len(images) == len(records), "Unexpected number of training images"
   assert {p.stem for p in images} == set(records), "Training IDs do not match"
   assert len({p.name for p in images}) == len(images), "Duplicate image basenames"

   mapping = {p.name: records[p.stem]["final_prompt"] for p in images}
   out = Path("code/prompts/dunhuang/train_by_filename.json")
   out.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
                  encoding="utf-8")
   print(f"Saved {len(mapping)} prompts to {out}")
   PY
   ```

   Set `datasets.train.prompt_path` in the training YAML to `../../prompts/dunhuang/train_by_filename.json`. The command creates a derived local file without changing the original prompt records. The training mask loader samples masks independently and applies mask augmentation.

3. Start training from the repository root:

   ```bash
   bash scripts/train.sh dunhuang
   ```

The included configuration specifies the following settings:

| Setting | Value |
| --- | --- |
| Training iterations | 20,000 |
| Batch size | 4 |
| Initial generator learning rate | `1e-4` |
| Training crop size | 256 × 256 |
| Random seed | 1234 |
| Diffusion steps | 100 |
| Prompt Adapter variant | `film_attn` |
| Prompt routing | `hole_boundary` |
| Checkpoint interval | 2,000 iterations |

Only parameters named `prompt_adapter` are trainable in the main generator optimizer; the remaining generator parameters are frozen. These values describe the supplied YAML, not a newly verified training run.

## Test — Image Inpainting

### Dunhuang

1. Edit [`code/inpainting/dunhuang/options/test/option.yml`](code/inpainting/dunhuang/options/test/option.yml). Set `datasets.test1.dataroot_GT`, `datasets.test1.mask_root`, and the checkpoint paths to your local resources.
2. Keep `datasets.test1.prompt_path` as `../../prompts/dunhuang/test.json` for the default empty-prompt setting. For a separate test with the included non-empty descriptions, use `../../../prompts/DUNHUANG_test_prompts.json` instead and change `name` to a unique run name so that outputs are not overwritten.
3. Run:

   ```bash
   bash scripts/test.sh dunhuang
   ```

The supplied configuration sets seed 42, 100 diffusion steps, a cosine schedule, `max_sigma: 30`, and `eps: 0.005`. Ensure all 100 reference IDs (501–600) have their exact masks: the test code can otherwise fall back to a randomly selected mask. Missing prompt IDs can also trigger fallback text.

### MuralDH

1. Edit [`code/inpainting/muralDH/options/test/option.yml`](code/inpainting/muralDH/options/test/option.yml). Set `datasets.test.dataroot_GT`, `datasets.test.mask_root`, and the checkpoint paths.
2. Keep `datasets.test.prompt_path` as `../../prompts/muralDH/test.json` for the supplied 201 prompt records. Verify the reference–mask correspondence before inference.
3. Run:

   ```bash
   bash scripts/test.sh muralDH
   ```

The MuralDH test script uses seed 42 and a fixed `ours_final` run label. It is intended for controlled evaluation with real-deterioration masks transferred to intact reference images, not paired before/after observations of the same mural. Both test scripts use the intact reference image in their structure-conditioning code; they should not be described as standalone inference on arbitrary damaged mural photographs.

### Outputs

The test scripts save raw predictions, reference images, hard-blended and soft-blended results, and metric summaries. Default output locations are:

| Dataset | Output directory |
| --- | --- |
| Dunhuang | `results/dunhuang/dunhuang/DUNHUANG_Test_FusionAblation_Results/` |
| MuralDH | `results/muralDH/muralDH/MuralDH_Test_PromptAblation_Results/` |

The `name` field and dataset name in the YAML affect the output paths. Hard blending and soft blending are distinct outputs and should not be treated as interchangeable with the raw prediction. Use a separate run name for each experiment.

## Fixed Dunhuang replay and evaluation

The included helper scripts support a fixed 100-image, empty-prompt Dunhuang replay. This is separate from testing with non-empty prompt descriptions.

1. Prepare a local dataset ZIP containing the official test references with IDs 501–600 and their exact `<ID>_mask.jpg` files. Create a new run directory and prepare the test configuration. Replace all example paths below with your actual absolute paths.

   ```bash
   RUN=/path/to/runs/dunhuang_replay
   mkdir -p "$RUN"

   python scripts/prepare.py \
     --archive /path/to/dunhuang_dataset.zip \
     --data-out /path/to/replay_data \
     --run "$RUN" \
     --texture /path/to/20000_G.pth \
     --structure /path/to/s.pth \
     --discriminator /path/to/dis.pth

   bash scripts/test.sh dunhuang "$RUN/option.yml"
   ```

The preparation script checks the exact image and mask IDs, image readability, empty prompt values and required checkpoint paths. If the ZIP contains several matching folders, specify `--gt-prefix` and `--mask-prefix`. Use `--sha256` with the original checkpoint checksum file if available; otherwise the script does not establish checkpoint identity.

2. Evaluate the saved raw images using the included independent global PSNR check:

   ```bash
   python scripts/evaluate.py \
     --raw "$PWD/results/dunhuang/dunhuang_$(basename "$RUN")/DUNHUANG_Test_FusionAblation_Results/images_raw" \
     --mask-dir "$(cat "$RUN/mask.txt")" \
     --out "$RUN/evaluation"
   ```

Run the command from the repository root. The current `prepare.py` writes a `result.txt` path under `code/results/`, whereas `options.py` resolves the actual output under `results/`; the command above uses the actual output path. Choose a fresh run name and verify that its output directory does not already exist before starting inference.

This script requires 100 saved raw/reference image pairs at 256 × 256, writes `psnr.csv`, and compares the mean 8-bit global PSNR against the historical rounded target of `36.6177`. This value is a comparison target, not a result independently reproduced for this release. The helper is not the full historical evaluation pipeline. The optional `--evaluator` argument requires a separate historical evaluator, which is not included.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── environment/
│   └── strdiff_v2_versions.md
├── prompts/                         # Original public prompt records
├── scripts/
│   ├── train.sh                     # Dunhuang training
│   ├── test.sh                      # Dunhuang / MuralDH testing
│   ├── prepare.py                   # Fixed Dunhuang replay preparation
│   └── evaluate.py                  # Independent raw-image PSNR check
└── code/
    ├── requirements.txt
    ├── prompts/                     # Runtime prompt records
    │   ├── dunhuang/
    │   └── muralDH/
    └── inpainting/
        ├── dunhuang/                # Training, testing, models and options
        └── muralDH/                 # Testing, models and options
```

## Acknowledgement

Based on [StrDiffusion (CVPR 2024)](https://github.com/htyjers/StrDiffusion). The original license files and source notices are retained in the [Dunhuang](code/inpainting/dunhuang/LICENSE) and [MuralDH](code/inpainting/muralDH/LICENSE) implementations and their CUDA operator directories. Follow the applicable third-party code, model and dataset licenses.

**Reproducibility note:** this release includes source code, YAML configurations, recorded environment information and prompt JSON files. It does not include datasets, checkpoints, saved predictions, original training logs, offline prompt-generation code or the complete historical metric pipeline. The training/test commands have not been validated in a fresh GPU environment for this release.
