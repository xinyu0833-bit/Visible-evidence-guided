#!/usr/bin/env python3
"""
Augmented-training wrapper for dual_strdiff_revision.py.

Applies the manuscript's training-only mask augmentation:
- if the ORIGINAL missing ratio is < 0.15, add 1-4 zero-valued line segments
  with probability 0.5; widths are sampled from 15-45 pixels;
- horizontal and vertical flips are synchronized between image and mask;
- configured right-angle rotations are synchronized between image and mask.

The three-field prompt schema is retained. Because the mask changes during
augmentation, the Mask morphology field is refreshed from the augmented mask.
Visible-content and style fields are retained from the corresponding base
record. For a final paper run, regenerate prompts for augmented views with
Qwen2-VL or explicitly document this mask-derived morphology update.
"""
import os
import sys
import re
import json
import random
import builtins
from pathlib import Path

import cv2
import numpy as np
import torch

import dual_strdiff_revision as core


if len(sys.argv) < 2 or sys.argv[1] != "train":
    raise SystemExit(
        "This wrapper is for training only. Run: "
        "python dual_strdiff_aug_runner.py train ..."
    )

ORIGINAL_GETITEM = core.PairedDataset.__getitem__
ORIGINAL_TRAIN = core.train

CFG = {
    "enabled": True,
    "mask_augmentation_probability": float(os.getenv("AUG_LINE_P", "0.5")),
    "initial_missing_ratio_threshold": float(os.getenv("AUG_MAX_MISSING", "0.15")),
    "line_count_min": int(os.getenv("AUG_LINE_COUNT_MIN", "1")),
    "line_count_max": int(os.getenv("AUG_LINE_COUNT_MAX", "4")),
    "line_width_min": int(os.getenv("AUG_LINE_WIDTH_MIN", "15")),
    "line_width_max": int(os.getenv("AUG_LINE_WIDTH_MAX", "45")),
    "horizontal_flip_probability": float(os.getenv("AUG_HFLIP_P", "0.5")),
    "vertical_flip_probability": float(os.getenv("AUG_VFLIP_P", "0.5")),
    "rotation_degrees": [
        int(x) for x in os.getenv(
            "AUG_ROTATIONS", "0,90,180,270"
        ).split(",") if x.strip()
    ],
    "prompt_policy": (
        "retain Visible content and Painted style and palette; "
        "refresh Mask morphology from the transformed binary mask"
    )
}

if not CFG["rotation_degrees"]:
    raise ValueError("AUG_ROTATIONS must contain at least one angle")

if any(x % 90 != 0 for x in CFG["rotation_degrees"]):
    raise ValueError(
        "This wrapper uses np.rot90; rotations must be multiples of 90 degrees"
    )


def update_mask_morphology(prompt, mask01, added_lines):
    if "Visible content:" not in prompt:
        raise ValueError("Prompt lacks 'Visible content:' field")
    if "Painted style and palette:" not in prompt:
        raise ValueError("Prompt lacks 'Painted style and palette:' field")

    matches = list(re.finditer(
        r"(?m)^Mask morphology:\s*",
        prompt
    ))
    if len(matches) != 1:
        raise ValueError(
            "Prompt must contain exactly one 'Mask morphology:' field"
        )

    missing = (mask01 == 0).astype(np.uint8)
    n_labels, _ = cv2.connectedComponents(
        missing, connectivity=8
    )
    n_components = max(0, n_labels - 1)
    ratio = float(missing.mean())

    if added_lines:
        line_text = (
            f"{added_lines} additional synthetic zero-valued line "
            f"segment(s) were added during training augmentation."
        )
    else:
        line_text = (
            "No additional synthetic line segment was added in this view."
        )

    morphology = (
        "Mask morphology: The transformed binary mask contains "
        f"{n_components} connected missing component(s), with a "
        f"missing-area ratio of {ratio:.4f}. {line_text} "
        "The exact pixel-level missing region is specified by the binary mask."
    )

    return prompt[:matches[0].start()] + morphology


def augmented_getitem(self, index):
    gt, mask, prompt, rid, mid = ORIGINAL_GETITEM(self, index)

    # Dataset tensors: RGB image in [0,1], mask 1=known and 0=missing.
    image = np.clip(
        np.rint(
            gt.detach().cpu().numpy().transpose(1, 2, 0) * 255.0
        ),
        0, 255
    ).astype(np.uint8)

    mask01 = (
        mask.detach().cpu().numpy()[0] > 0.5
    ).astype(np.uint8)

    # Measure the base-mask ratio BEFORE adding synthetic damage.
    initial_missing_ratio = float((mask01 == 0).mean())
    added_lines = 0

    if (
        initial_missing_ratio < CFG["initial_missing_ratio_threshold"]
        and random.random() < CFG["mask_augmentation_probability"]
    ):
        added_lines = random.randint(
            CFG["line_count_min"], CFG["line_count_max"]
        )

        h, w = mask01.shape

        for _ in range(added_lines):
            p1 = (random.randint(0, w - 1), random.randint(0, h - 1))
            p2 = (random.randint(0, w - 1), random.randint(0, h - 1))
            thickness = random.randint(
                CFG["line_width_min"], CFG["line_width_max"]
            )

            # Preserve all existing missing pixels; add new zero-valued lines.
            cv2.line(mask01, p1, p2, color=0,
                     thickness=thickness, lineType=cv2.LINE_8)

    # Synchronized geometric transformations.
    if random.random() < CFG["horizontal_flip_probability"]:
        image = cv2.flip(image, 1)
        mask01 = cv2.flip(mask01, 1)

    if random.random() < CFG["vertical_flip_probability"]:
        image = cv2.flip(image, 0)
        mask01 = cv2.flip(mask01, 0)

    angle = random.choice(CFG["rotation_degrees"])
    k = (angle // 90) % 4

    if k:
        image = np.rot90(image, k)
        mask01 = np.rot90(mask01, k)

    image = np.ascontiguousarray(image)
    mask01 = np.ascontiguousarray((mask01 > 0).astype(np.float32))

    # Keep the exact three-field structure and refresh the geometry field
    # because the training mask may have changed.
    prompt = update_mask_morphology(
        prompt, mask01, added_lines
    )

    image_tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    ).float() / 255.0

    mask_tensor = torch.from_numpy(
        mask01[None].copy()
    ).float()

    return image_tensor, mask_tensor, prompt, rid, mid


core.PairedDataset.__getitem__ = augmented_getitem


def train_with_initial_snapshot(a, ds, out, models):
    out = Path(out)
    G = models[0]

    initial_adapter = {
        k: v.detach().cpu()
        for k, v in G.state_dict().items()
        if core.adapter_name(k)
    }

    if not initial_adapter:
        raise RuntimeError("No Prompt Adapter tensors found")

    torch.save(
        initial_adapter,
        out / "adapter_init.pth"
    )

    (out / "augmentation_config.json").write_text(
        json.dumps(CFG, indent=2),
        encoding="utf-8"
    )

    print(
        "Saved initial adapter for step-0 validation:",
        out / "adapter_init.pth"
    )
    print(
        "Training augmentation ACTIVE:",
        json.dumps(CFG, ensure_ascii=False)
    )

    return ORIGINAL_TRAIN(a, ds, out, models)


core.train = train_with_initial_snapshot


# Replace the old misleading "No random augmentation" log line.
_original_print = builtins.print


def _patched_print(*args, **kwargs):
    if args and isinstance(args[0], str) and (
        "No random mask or image augmentation" in args[0]
    ):
        _original_print(
            "Synchronized image-mask augmentation ACTIVE; "
            "only Prompt Adapter parameters are trainable."
        )
    else:
        _original_print(*args, **kwargs)


builtins.print = _patched_print

core.main()
