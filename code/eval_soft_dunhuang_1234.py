import argparse
import json
import math
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import pandas as pd
import lpips

import dual_strdiff_revision as revision

ROOT = Path(__file__).resolve().parent.parent

TRAIN = ROOT / "Train_Dual_1234"

KERNEL = 5
SIGMA = 0

# Find the latest completed evaluation
candidates = [
    p for p in ROOT.glob(
        "Eval_Dunhuang_Dual_TrainSeed1234_*"
    )
    if (p / "summary.csv").is_file()
    and (p / "raw").is_dir()
]

if not candidates:
    raise RuntimeError(
        "No completed seed-1234 evaluation found."
    )

SRC = max(candidates, key=lambda p: p.stat().st_mtime)

print("Source evaluation:", SRC)

# Verify final training step
ckpt = torch.load(
    TRAIN / "optimizer_latest.pth",
    map_location="cpu",
    weights_only=True
)

assert ckpt["step"] == 20000, "Training incomplete"
del ckpt

# Verify that evaluation used the final adapter
provenance = json.loads(
    (SRC / "provenance.json").read_text()
)

final_hash = revision.sha256(
    TRAIN / "adapter_latest.pth"
)

assert provenance.get("adapter") == final_hash, \
    "Evaluation does not match final adapter"

# Restore the exact evaluation configuration
a = argparse.Namespace(
    **json.loads((SRC / "args.json").read_text())
)

dataset = revision.PairedDataset(a)

assert len(dataset) == 100

OUT = ROOT / (
    "Eval_Dunhuang_Soft_1234_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

SOFT = OUT / "soft"
SOFT.mkdir()

# LPIPS evaluation model
assert torch.cuda.is_available()

lpips_model = lpips.LPIPS(
    net="alex"
).cuda().eval()

rows = []

print("\n========== SOFTBLEND ==========")

for i in range(len(dataset)):

    gt, mask, prompt, rid, mid = dataset[i]

    gt8 = revision.rgb_u8(gt.unsqueeze(0))

    m = mask[0].numpy().astype(np.float32)

    hole = m == 0

    ratio = float(hole.mean())

    assert ratio > 0, f"Empty mask: {rid}"

    # Load saved raw prediction
    raw_path = SRC / "raw" / f"{rid}.png"

    raw = cv2.imread(str(raw_path))

    if raw is None:
        raise FileNotFoundError(raw_path)

    raw = cv2.cvtColor(
        raw, cv2.COLOR_BGR2RGB
    )

    assert raw.shape == gt8.shape

    # Safe soft mask:
    # alpha is strictly zero inside missing regions
    alpha = cv2.GaussianBlur(
        m,
        (KERNEL, KERNEL),
        sigmaX=SIGMA
    )

    alpha = np.clip(alpha * m, 0, 1)

    assert np.all(alpha[hole] == 0)

    alpha = alpha[:, :, None]

    # Use only visible reference pixels
    visible = gt8.astype(np.float32) * m[:, :, None]

    soft = (
        alpha * visible
        + (1.0 - alpha) * raw.astype(np.float32)
    )

    soft = np.clip(
        np.rint(soft), 0, 255
    ).astype(np.uint8)

    # Hidden reference pixels must not change output
    assert np.array_equal(
        soft[hole],
        raw[hole]
    ), f"Hole modification detected: {rid}"

    # Save image
    revision.save_rgb(
        SOFT / f"{rid}.png",
        soft
    )

    # Same evaluation metrics as Raw/Hard
    values = revision.metrics(
        soft,
        gt8,
        m,
        lpips_model
    )

    if ratio < 0.2:
        group = "0-20%"
    elif ratio < 0.4:
        group = "20-40%"
    else:
        group = "40%+"

    row = {
        "reference_id": rid,
        "mask_id": mid,
        "ratio": ratio,
        "group": group,
        "output": "soft",
        **values
    }

    rows.append(row)

    print(
        f"[{i+1:03d}/100] ID={rid} | "
        f"G-PSNR={values['G-PSNR']:.4f} | "
        f"H-PSNR={values['H-PSNR']:.4f} | "
        f"KB-F1={values['KB-F1']:.4f}",
        flush=True
    )

assert len(rows) == 100

# Save per-image scores
df = pd.DataFrame(rows)

df.to_csv(
    OUT / "per_image.csv",
    index=False
)

# Overall and grouped results
metrics = [
    "G-PSNR",
    "G-SSIM",
    "LPIPS",
    "H-PSNR",
    "H-SSIM",
    "KB-F1",
    "K-RMSE"
]

summary = []

for group in ["all", "0-20%", "20-40%", "40%+"]:

    sub = df if group == "all" else df[
        df["group"] == group
    ]

    if len(sub) == 0:
        continue

    row = {
        "output": "soft",
        "group": group,
        "N": len(sub)
    }

    for metric in metrics:

        vals = sub[metric].to_numpy()

        vals = vals[np.isfinite(vals)]

        row[metric] = (
            float(vals.mean())
            if len(vals)
            else float("nan")
        )

        row[metric + "_valid"] = len(vals)

    summary.append(row)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "summary.csv",
    index=False
)

# Compare Raw / Hard / Soft
previous = pd.read_csv(
    SRC / "summary.csv"
)

comparison = pd.concat(
    [previous, summary_df],
    ignore_index=True
)

comparison.to_csv(
    OUT / "raw_hard_soft_comparison.csv",
    index=False
)

config = {
    "training_seed": 1234,
    "training_step": 20000,
    "adapter_sha256": final_hash,
    "source_evaluation": str(SRC),
    "kernel": [KERNEL, KERNEL],
    "sigmaX": SIGMA,
    "formula": "alpha = M * GaussianBlur(M)",
    "hidden_region_unchanged": True,
    "source_provenance": provenance
}

(OUT / "soft_config.json").write_text(
    json.dumps(config, indent=2)
)

# Print overall and group scores
cols = [
    "output", "group", "N",
    *metrics
]

print("\n========== SOFT SUMMARY ==========")

print(
    summary_df[cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========== RAW / HARD / SOFT ==========")

print(
    comparison[
        comparison["group"] == "all"
    ][cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved to:", OUT)

