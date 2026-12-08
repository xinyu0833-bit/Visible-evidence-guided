#!/usr/bin/env python3
"""Prepare original flat evaluation layout and independently verify saved Raw G-PSNR."""
import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-dir", required=True)
    ap.add_argument("--evaluator", help="Unmodified historical eval_samepairs_plus_known.py")
    a = ap.parse_args()
    raw, out, masks = (Path(x).resolve() for x in (a.raw, a.out, a.mask_dir))
    ids = {str(i) for i in range(501, 601)}
    assert raw.is_dir(), raw
    groups = {"raw": {}, "r": {}}
    for p in raw.rglob("*.png"):
        if ".ipynb_checkpoints" in p.parts:
            continue
        m = re.fullmatch(r"(\d+)_(raw|r)\.png", p.name)
        if not m:
            continue
        iid, kind = m.groups()
        assert iid in ids and iid not in groups[kind], ("Unexpected/duplicate", p)
        groups[kind][iid] = p.resolve()
    assert all(set(g) == ids for g in groups.values()), "Expected 100 actual Raw and 100 saved GT images"
    flat = out / "flat"
    flat.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in sorted(ids, key=int):
        p, g = groups["raw"][i], groups["r"][i]
        assert p != g and (masks / f"{i}_mask.jpg").is_file()
        x, y = cv2.imread(str(p)), cv2.imread(str(g))
        assert x is not None and y is not None and x.shape == y.shape == (256, 256, 3)
        value = float(peak_signal_noise_ratio(y, x, data_range=255))
        assert math.isfinite(value), ("Nonfinite PSNR", i)
        rows.append((i, value))
        (flat / f"{i}_f.png").symlink_to(p)
        (flat / f"{i}_r.png").symlink_to(g)
    with (out / "psnr.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Global_PSNR"])
        w.writerows(rows)
    v = float(np.mean([x[1] for x in rows]))
    print("Raw independent 8-bit PSNR:", format(v, ".12f"))
    print("N:", len(rows), "Rounded:", format(v, ".4f"))
    print("Historical comparison target: 36.6177")
    print("Numerical rounded match:", format(v, ".4f") == "36.6177")
    print("This is an independent G-PSNR check, not the full historical evaluator.")
    if a.evaluator:
        ev = Path(a.evaluator).resolve()
        assert ev.is_file(), ev
        subprocess.run([sys.executable, str(ev), "--name", "dunhuang",
                        "--result_dir", str(flat), "--mask_dir", str(masks),
                        "--output_dir", str(out)], check=True)

if __name__ == "__main__":
    main()
