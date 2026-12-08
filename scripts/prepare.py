#!/usr/bin/env python3
"""Prepare the fixed Dunhuang replay from a local dataset ZIP and original weights."""
import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml

IDS = {str(i) for i in range(501, 601)}
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "code/inpainting/dunhuang/options/test/option.yml"
PROMPT = ROOT / "code/prompts/dunhuang/test.json"

def require(ok, msg):
    if not ok:
        raise SystemExit(str(msg))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def weight(root, basename, explicit):
    if explicit:
        p = Path(explicit).expanduser().resolve()
        require(p.is_file() and p.stat().st_size > 0, ("Missing checkpoint", p))
        return p
    candidates = set()
    skip = {".git", "__pycache__", ".cache", "hf_cache", "torch_cache",
            "env_mural_completion", "cuda121_min", "site-packages", "data",
            "results", "outputs", ".ipynb_checkpoints"}
    for folder, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        if basename in names:
            p = Path(folder, basename)
            if p.is_file() and p.stat().st_size:
                candidates.add(p.resolve())
    require(len(candidates) == 1, f"Cannot uniquely select {basename}: {sorted(map(str,candidates))}. "
            "Provide --texture, --structure or --discriminator explicitly.")
    return candidates.pop()

def select(groups, prefix, role):
    groups = {k: v for k, v in groups.items()
              if set(v) == IDS and all(len(x) == 1 for x in v.values())}
    if prefix is not None:
        prefix = prefix.rstrip("/")
        groups = {k: v for k, v in groups.items() if k == prefix}
    require(len(groups) == 1,
            f"{role}: expected one complete folder; candidates={list(groups)}. "
            "Inspect unzip -Z1 and use --gt-prefix/--mask-prefix if necessary.")
    k, v = next(iter(groups.items()))
    print(role, "archive folder:", k, flush=True)
    return {i: v[i][0] for i in IDS}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--data-out", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights-root", default="/root/autodl-tmp/ours")
    ap.add_argument("--texture")
    ap.add_argument("--structure")
    ap.add_argument("--discriminator")
    ap.add_argument("--sha256", help="Original SHA256 file, with 20000_G.pth, s.pth, dis.pth entries")
    ap.add_argument("--gt-prefix")
    ap.add_argument("--mask-prefix")
    ap.add_argument("--prompt", help="Exact historical test_null.json, if recovered")
    args = ap.parse_args()
    archive = Path(args.archive).resolve()
    data = Path(args.data_out).resolve()
    run = Path(args.run).resolve()
    require(archive.is_file(), ("Missing dataset ZIP", archive))
    require(run.is_dir(), ("Create run directory first", run))
    require(not (run / "option.yml").exists(), "Run configuration already exists")
    weights = {
        "pretrain_model_G": weight(Path(args.weights_root), "20000_G.pth", args.texture),
        "pretrain_model_Gs": weight(Path(args.weights_root), "s.pth", args.structure),
        "pretrain_model_D": weight(Path(args.weights_root), "dis.pth", args.discriminator),
    }
    require(len(set(weights.values())) == 3, "Checkpoint paths must be distinct")
    if args.sha256:
        expected = {}
        for line in Path(args.sha256).read_text().splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) == 2 and re.fullmatch(r"[a-fA-F0-9]{64}", fields[0]):
                bn = Path(fields[1].lstrip("*")).name
                expected.setdefault(bn, set()).add(fields[0].lower())
        for k, bn in zip(weights, ("20000_G.pth", "s.pth", "dis.pth")):
            require(len(expected.get(bn, set())) == 1, ("Missing/ambiguous original checksum", bn))
            require(sha(weights[k]) in expected[bn], ("Checkpoint hash mismatch", weights[k]))
        print("PASS: three checkpoint hashes match supplied reference")
    else:
        print("WARNING: checkpoint names/paths located; original SHA256 not verified.")
    for k, p in weights.items():
        print(k, p, p.stat().st_size, flush=True)

    prompt = Path(args.prompt).resolve() if args.prompt else PROMPT
    db = json.loads(prompt.read_text(encoding="utf-8-sig"))
    require(isinstance(db, dict), "Prompt JSON must be a dictionary")
    for i in IDS:
        require(i in db, ("Missing prompt ID; inference would use fallback text", i))
        v = db[i]
        text = v.get("final_prompt") if isinstance(v, dict) else v
        require(text == "", ("Expected exact empty prompt", i, text))
    print("PASS: all 100 effective prompts are empty")
    if not args.prompt:
        print("NOTE: using reconstructed empty mapping, not the original JSON bytes.")

    g, m = {}, {}
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or any(t.startswith(".") or t == "__MACOSX" for t in p.parts):
                continue
            # Only extract selected data members, using their validated basenames.
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"} and p.stem in IDS:
                g.setdefault(str(p.parent), {}).setdefault(p.stem, []).append(info)
            match = re.fullmatch(r"(\d+)_mask\.jpg", p.name)
            if match and match.group(1) in IDS:
                m.setdefault(str(p.parent), {}).setdefault(match.group(1), []).append(info)
        gt = select(g, args.gt_prefix, "GT")
        mask = select(m, args.mask_prefix, "Mask")
        gt_dir, mask_dir = data / "test_GT", data / "test_mask"
        plans = []
        for selected, dst in ((gt, gt_dir), (mask, mask_dir)):
            for i in sorted(IDS, key=int):
                info = selected[i]
                require(0 < info.file_size <= 200 * 1024**2, ("Unexpected image size", info.filename))
                plans.append((info, dst / PurePosixPath(info.filename).name))
        data.mkdir(parents=True, exist_ok=True)
        required = sum(info.file_size for info, p in plans if not p.exists())
        require(shutil.disk_usage(data).free > required + 100 * 1024**2,
                "Not enough disk space for selected test images")
        for info, p in plans:
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.exists():
                require(p.is_file() and not p.is_symlink(), ("Unexpected existing path", p))
                with z.open(info) as f:
                    h = hashlib.sha256()
                    for block in iter(lambda: f.read(1024**2), b""):
                        h.update(block)
                require(sha(p) == h.hexdigest(), ("Existing file differs; not overwritten", p))
                continue
            tmp = p.with_name(p.name + ".part")
            require(not tmp.exists(), ("Partial file already exists", tmp))
            with z.open(info) as f, tmp.open("xb") as out:
                shutil.copyfileobj(f, out, 1024**2)
            tmp.rename(p)
    for folder, selected in ((gt_dir, gt), (mask_dir, mask)):
        expected_names = {PurePosixPath(v.filename).name for v in selected.values()}
        actual = {p.name for p in folder.iterdir()}
        require(actual == expected_names, ("Unexpected files in test directory", folder, actual - expected_names))
    # Verify actual image readability before any inference.
    from PIL import Image
    for _, p in plans:
        with Image.open(p) as im:
            im.verify()
    cfg = yaml.safe_load(BASE.read_text())
    require(cfg["manual_seed"] == 42 and cfg["sde"] == {
        "max_sigma": 30, "T": 100, "schedule": "cosine", "eps": 0.005
    }, "Unexpected published baseline settings")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", run.name), "Run folder name contains unsafe characters")
    cfg["name"] = "dunhuang_" + run.name
    d = cfg["datasets"]["test1"]
    d["dataroot_GT"], d["mask_root"], d["prompt_path"] = map(str, (gt_dir, mask_dir, prompt))
    cfg["path"].update({k: str(v) for k, v in weights.items()})
    result = ROOT / "code/results/dunhuang" / cfg["name"] / "DUNHUANG_Test_FusionAblation_Results" / "images_raw"
    require(not result.parent.exists(), ("Output exists; choose a new run", result.parent))
    (run / "option.yml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    (run / "result.txt").write_text(str(result) + "\n")
    (run / "mask.txt").write_text(str(mask_dir) + "\n")
    print("PASS: 100 GT + 100 exact-ID masks, Seed 42, T=100, empty prompt")
    print("Configuration:", run / "option.yml")
    print("Raw output:", result)

if __name__ == "__main__":
    main()
