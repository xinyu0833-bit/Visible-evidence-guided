# Visible-evidence-guided virtual completion of Dunhuang murals using mask-aware multimodal diffusion

This repository provides the training and testing code for the proposed mural completion method.

## 1. Dependencies

The recorded experimental environment is:

- OS: Linux (Ubuntu-compatible)
- GPU: NVIDIA GeForce RTX 4090
- Python: 3.9.25
- PyTorch: 2.7.1+cu118
- Torchvision: 0.22.1+cu118
- CUDA Toolkit: 11.8
- cuDNN: 9.1

Create an environment and install the dependencies:

```bash
conda create -n mural_completion python=3.9.25 -y
conda activate mural_completion

python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install ninja==1.13.0
```

A compatible NVIDIA driver, CUDA compiler (`nvcc`), and C++ compiler are required for the custom CUDA extensions. The full recorded package list is available in `requirements-recorded.txt`.

The text encoder uses `openai/clip-vit-large-patch14`, which must be accessible through Hugging Face or the local Hugging Face cache.

## 2. Dataset and model preparation

### Datasets

Prepare the Dunhuang training and test images, the MuralDH reference images, and the corresponding masks. An example directory structure is:

```text
data/
├── DUNHUANG/
│   ├── train/
│   │   ├── train_GT/
│   │   └── train_mask/
│   └── test/
│       ├── test_GT/
│       └── test_mask/
└── MuralDH/
    ├── test_GT/
    └── test_mask/
```

Use the original dataset identifiers for the images and test masks. For testing, binary masks must use black for missing regions and white for known regions. The evaluation resolution is 256 × 256.

### Text prompts

The prompt JSON files are provided in the `prompts/` directory:

- `DUNHUANG_train_prompts.json`
- `DUNHUANG_train_prompts_for_loader.json`
- `DUNHUANG_test_prompts.json`
- `MuralDH_test_prompts.json`

The filename-indexed training JSON is used by the dataset loader. No additional prompt generation is required to use the provided prompts.

### Pre-trained models

Download the released model weights:

- **Model weights (`pth.zip`):** [Baidu Netdisk](https://pan.baidu.com/s/113nThaxCpMGW2wWnu2UJcw)
- **Extraction code:** `mgi2`

The supporting PSV initialization weights (`T = 100`) are also available at [Baidu Netdisk](https://pan.baidu.com/s/16OIfDYN1z1lQFD5OzZi9_A?pwd=uw6n) (code: `uw6n`) or [Google Drive](https://drive.google.com/drive/folders/1btmHQfbWa0oirFhaIuzVblaLZenMS9Xz?usp=sharing).

Extract the archives into a local weights directory. Set the actual checkpoint paths in the YAML configuration files before running the code. The initialization checkpoint and the final trained checkpoint serve different purposes; use the corresponding file for training or testing.

## 3. Training

Open the training configuration:

```text
code/inpainting/options/train/release_train.yml
```

Set the following entries to the actual local paths:

| Configuration entry | Description |
| --- | --- |
| `datasets.train.dataroot_GT` | Dunhuang training images |
| `degradation.mask_root` | Training masks |
| `datasets.train.prompt_path` | Filename-indexed training prompt JSON |
| `path.pretrain_model_G` | Texture-model initialization checkpoint |
| `path.pretrain_model_Gs` | Structure-model checkpoint |

The provided configuration uses 20,000 training iterations, a batch size of 8, an initial learning rate of 1e-5, and a training resolution of 256 × 256.

Run the following command from the repository root:

```bash
bash scripts/run_train.sh
```

## 4. Testing

### Dunhuang

Open the test configuration:

```text
code/inpainting/options/test/release_test.yml
```

Set the image, mask, prompt and checkpoint paths:

| Configuration entry | Description |
| --- | --- |
| `datasets.test1.dataroot_GT` | Dunhuang test images |
| `datasets.test1.mask_root` | Paired test masks |
| `datasets.test1.prompt_path` | Dunhuang test prompt JSON |
| `path.pretrain_model_G` | Final trained model checkpoint |
| `path.pretrain_model_Gs` | Structure-model checkpoint |
| `path.pretrain_model_D` | Discriminator checkpoint path |

Run:

```bash
bash scripts/run_test.sh
```

For a single-image smoke test:

```bash
bash scripts/run_test.sh --max_images 1
```

### MuralDH

Open `code/inpainting/options/test/release_test_muraldh.yml` and set the paths under `datasets.test` and `path` to the MuralDH reference images, fixed real-deterioration masks, provided MuralDH prompts and model checkpoints.

Run:

```bash
bash scripts/run_test_muraldh.sh
```

The test configurations use `T = 100`. Restored images and evaluation logs are saved in the result directory created by the test program. Check the log for missing masks or skipped images.
