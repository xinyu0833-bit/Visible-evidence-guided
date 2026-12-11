# Visible-evidence-guided mural completion

## Environment

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu118 \
  conda env create -f environment.yml
conda activate strdiff_v2
```

Set the dataset, official `t.pth`, `s.pth`, `dis.pth` and CLIP cache paths in `paths.env`.

## Training

```bash
# Final training (500 images, 20,000 steps)
bash train.sh final

# Training with augmentation (450 images, 2,000 steps)
bash train.sh aug2000
```

Use `SEED=2024` or `SEED=3407` to select another training seed.

## Testing and evaluation

```bash
bash test.sh dunhuang
bash test.sh muraldh
bash test.sh val50
```

To test a different checkpoint:

```bash
bash test.sh dunhuang /path/to/adapter_latest.pth
```
