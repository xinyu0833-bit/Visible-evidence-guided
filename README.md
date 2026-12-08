# Visible-evidence-guided Dunhuang mural completion

## Dependencies

- Python 3.9.25
- PyTorch 2.7.1
- TorchVision 0.22.1
- CUDA 11.8
- Linux with an NVIDIA GPU

```bash
conda create -n strdiff_v2 python=3.9.25 -y
conda activate strdiff_v2
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Data and pretrained models

Prepare the Dunhuang and MuralDH datasets and their corresponding masks. Set the local dataset paths in the configuration files below.

Download and extract the model weights:

| File | Download | Extraction code |
| --- | --- | --- |
| `pth.zip` | [Baidu Netdisk](https://pan.baidu.com/s/1WZDh9v1xKPIl-iD4x1cJWQ) | `7nvx` |

Set `pretrain_model_G` to the corresponding checkpoint and configure the remaining checkpoint paths (`s.pth`, `dis.pth`) in the YAML files.

| Stage | Generator checkpoint |
| --- | --- |
| Dunhuang training | `t.pth` |
| Dunhuang testing | `20000_G.pth` |
| MuralDH testing | `latest_G.pth` |

The CLIP text encoder is `openai/clip-vit-large-patch14`. Set `train.clip_model_path` for training and make the pretrained CLIP model available for testing.

## Train

Edit [the Dunhuang training configuration](code/inpainting/dunhuang/options/train/option.yml) and set the dataset, mask, prompt and checkpoint paths. The training prompt file must map full image filenames to prompt strings from the supplied [training prompts](prompts/DUNHUANG_train_prompts.json).

Run from the repository root:

```bash
bash scripts/train.sh dunhuang
```

## Test

Set the reference image, mask and checkpoint paths in the corresponding configuration file.

### Dunhuang

Configuration: [`option.yml`](code/inpainting/dunhuang/options/test/option.yml)

```bash
bash scripts/test.sh dunhuang
```

The default configuration uses the empty-prompt test file. To test with non-empty prompts, set `datasets.test1.prompt_path` to `../../../prompts/DUNHUANG_test_prompts.json` and use a distinct run name.

### MuralDH

Configuration: [`option.yml`](code/inpainting/muralDH/options/test/option.yml)

```bash
bash scripts/test.sh muralDH
```

The test scripts save predictions and evaluation summaries under `results/`.

**Note:** The test scripts perform controlled evaluation using reference images and corresponding masks. Datasets and model weights must be obtained separately. The environment and commands have not been independently validated in a fresh GPU environment.

