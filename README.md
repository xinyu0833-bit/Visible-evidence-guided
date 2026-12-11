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
# Final training 
bash train.sh final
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


## Model weights

Download the released weights from Baidu Netdisk:

- Share link: https://pan.baidu.com/s/1WqkAvZXnLt2ktoMBFZZTJQ
- Extraction code: `necj`
- Archive: `Model_Release.zip`

After downloading and extracting the archive, keep the original `weights` directory structure. The released files are:

| Component | File |
|---|---|
| Official texture network (G) | `weights/texture_official_t.pth` |
| Official structure network (Gs) | `weights/structure_official_s.pth` |
| Official discriminator (D) | `weights/discriminator_official_dis.pth` |
| Seed 1234 Prompt Adapter, 20,000 steps | `weights/prompt_adapter_seed1234_step20000.pth` |
| Exported full G checkpoint | `weights/texture_G_seed1234_step20000.pth` |
| Local CLIP model | `weights/clip-vit-large-patch14/` |

For the released Seed 1234, 20,000-step reproduction, use the official G, Gs and D checkpoints together with the separate Prompt Adapter checkpoint. Set the corresponding existing entries in `paths.env` to these files; retain the variable names and all other settings already defined in `paths.env`.

Example weight directory:

```text
Model_Release/
└── weights/
    ├── texture_official_t.pth
    ├── structure_official_s.pth
    ├── discriminator_official_dis.pth
    ├── prompt_adapter_seed1234_step20000.pth
    ├── texture_G_seed1234_step20000.pth
    └── clip-vit-large-patch14/
```

`texture_G_seed1234_step20000.pth` is the exported full G checkpoint. When using the separate Prompt Adapter loading route, use `texture_official_t.pth` as the G backbone and load `prompt_adapter_seed1234_step20000.pth` through the Adapter checkpoint setting; do not load the full G export as the backbone at the same time.
