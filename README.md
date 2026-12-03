# Visible-evidence-guided Dunhuang mural completion

Code for *Visible-evidence-guided virtual completion of Dunhuang murals using mask-aware multimodal diffusion*, built on [StrDiffusion](https://github.com/htyjers/StrDiffusion). The README follows the upstream structure: dependencies, training, and testing.

## Dependencies

The recorded working server environment is Ubuntu/Linux with **NVIDIA RTX 4090**, **Python 3.9.25**, **PyTorch 2.7.1+cu118**, and **CUDA 11.8** (PyTorch build). Other package versions are recorded in `requirements-recorded.txt`.

```bash
conda create -n strdiff_v2 python=3.9.25 -y
conda activate strdiff_v2
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

These are the recorded versions; a new environment installation must still be tested with its GPU driver and CUDA extensions.

## Train — Prompt Adapter

1. Download the official Dunhuang training images and their paired masks. Prepare the fixed training prompts from the three public JSON files:

```bash
python scripts/fetch_and_prepare_prompts.py
```

The script retrieves `DUNHUANG_train_prompts.json` (500), `DUNHUANG_test_prompts.json` (100) and `MuralDH_test_prompts.json` (201) from [the project GitHub repository](https://github.com/xinyu0833-bit/Visible-evidence-guided) and creates an additional **filename-indexed copy** of the training prompts for the existing dataset loader, without changing the prompt text. If the network blocks GitHub, download the three original files manually and run `python scripts/fetch_and_prepare_prompts.py --local-dir /path/to/downloads`.

2. Download the pretrained StrDiffusion starting weights and the released Ours checkpoints. **The checkpoint download location is unchanged:** [pth.zip — Baidu Pan](https://pan.baidu.com/s/113nThaxCpMGW2wWnu2UJcw), access code **`mgi2`**. The StrDiffusion official PSV initial weights are available from [its original repository](https://github.com/htyjers/StrDiffusion). Model files are not included in this source repository.

3. Set the training image/mask and starting-weight paths in `code/inpainting/options/train/release_train.yml`; ensure the prompt index exists. Run:

```bash
bash scripts/run_train.sh
```

The source training configuration retains the recorded **20,000 iterations**, batch size **8**, and initial learning rate **1e-5**. Only Prompt Adapter parameters enter the main generator optimiser.

## Test — Image Inpainting

1. Set the Dunhuang test image, mask and model-weight paths in `code/inpainting/options/test/release_test.yml`. The test prompt file is downloaded by the command above. The mask and image must share the official sample ID.

2. Run:

```bash
bash scripts/run_test.sh
```

For the fixed 201-record controlled MuralDH reference–mask evaluation, configure `code/inpainting/options/test/release_test_muraldh.yml` and run `bash scripts/run_test_muraldh.sh`. These are transferred real-deterioration masks on intact reference images, not before/after observations of the same mural.

**Note:** offline prompt generation, external datasets, model checkpoints and a separate saved-output metric-evaluation pipeline are not bundled. This code was collected from an author-reported working server directory; an independent fresh-clone test must be verified before claiming complete public reproducibility. This source package contains **no `.pth`, `.pt`, dataset images, experiment CSVs or saved predictions**.

## Acknowledgement

Based on [StrDiffusion (CVPR 2024)](https://github.com/htyjers/StrDiffusion); retain upstream copyright notices and follow third-party model/data licenses. See `THIRD_PARTY_NOTICE.md`.
