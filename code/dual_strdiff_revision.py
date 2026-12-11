#!/usr/bin/env python3
"""Independent Scheme-1 driver; run beside the two cloned repositories.

Uses the existing Prompt Adapter / G implementation, official Gs, official D
and official coupled reverse SDE. Training uses the official analytical
structure teacher (training only). Inference accepts visible RGB + mask only.
No original repository files or data are overwritten.
"""
import argparse
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.feature import canny
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def case_id(name):
    s = Path(str(name).replace("\\", "/")).stem.lower()
    s = re.sub(r"_(?:masked|mask|gt|image|img)$", "", s)
    return str(int(s)) if s.isdigit() else s


def index_unique(paths, what):
    result = {}
    for path in sorted(paths):
        k = case_id(path)
        if k in result:
            raise ValueError(f"Duplicate {what} ID {k}: {result[k]}, {path}")
        result[k] = path
    if not result:
        raise ValueError(f"No {what} files found")
    return result


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                          encoding="utf-8")


class PairedDataset(Dataset):
    """Read directly from ZIP, or paired folders; no random mask reassignment."""
    def __init__(self, args):
        self.archive = args.archive
        self.zf = None
        if self.archive:
            with zipfile.ZipFile(self.archive) as z:
                members = [n for n in z.namelist() if
                           Path(n).suffix.lower() in IMAGE_EXT
                           and "__MACOSX" not in n.split("/")]
            images = [n for n in members if args.zip_gt in n.split("/")[:-1]]
            masks = [n for n in members if args.zip_mask in n.split("/")[:-1]]
        else:
            if not args.gt or not args.mask:
                raise ValueError("Specify --archive or both --gt and --mask")
            images = [str(p) for p in Path(args.gt).rglob("*")
                      if p.is_file() and p.suffix.lower() in IMAGE_EXT]
            masks = [str(p) for p in Path(args.mask).rglob("*")
                     if p.is_file() and p.suffix.lower() in IMAGE_EXT]
        images = index_unique(images, "reference")
        masks = index_unique(masks, "mask")
        prompts_raw = json.loads(Path(args.prompt).read_text(encoding="utf-8-sig"))
        if not isinstance(prompts_raw, dict):
            raise ValueError("Expected prompt JSON dictionary keyed by sample ID")
        prompts = {}
        for k, val in prompts_raw.items():
            k = case_id(k)
            if k in prompts:
                raise ValueError(f"Duplicate normalized prompt ID {k}")
            prompts[k] = val

        if args.pair_csv:
            with open(args.pair_csv, newline="", encoding="utf-8-sig") as f:
                pairs = list(csv.DictReader(f))
            pairs = [(case_id(r["reference_id"]), case_id(r["mask_id"])) for r in pairs]
            if len({x[0] for x in pairs}) != len(pairs) or len({x[1] for x in pairs}) != len(pairs):
                raise ValueError("Pair CSV must contain one-to-one reference_id,mask_id")
        else:
            if set(images) != set(masks):
                raise ValueError("Image and mask IDs differ. Supply the original pair CSV; no sorting/fallback.")
            pairs = [(k, k) for k in images]
        if args.expect is not None and len(pairs) != args.expect:
            raise ValueError(f"Expected {args.expect} pairs; found {len(pairs)}")

        self.records = []
        for rid, mid in pairs:
            if rid not in images or mid not in masks:
                raise ValueError(f"Pair missing on disk: {rid}, {mid}")
            pk = rid if args.prompt_key == "reference" else mid
            if pk not in prompts:
                raise ValueError(f"No prompt for {pk} ({rid}/{mid}); no generic fallback allowed")
            val = prompts[pk]
            prompt = val.get("final_prompt") if isinstance(val, dict) else val
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Empty/invalid prompt for {pk}")
            if isinstance(val, dict) and isinstance(val.get("mask"), str):
                declared = case_id(val["mask"])
                if declared != mid:
                    raise ValueError(f"Prompt {pk} declares mask {declared}, expected {mid}")
            self.records.append(dict(reference_id=rid, mask_id=mid,
                                     image=images[rid], mask=masks[mid], prompt=prompt))
        print(f"Paired records: {len(self.records)}; prompt keys: {args.prompt_key}")

    def __len__(self):
        return len(self.records)

    def read(self, path, flag):
        if self.archive:
            if self.zf is None:
                self.zf = zipfile.ZipFile(self.archive)
            data = self.zf.read(path)
            arr = cv2.imdecode(np.frombuffer(data, np.uint8), flag)
        else:
            arr = cv2.imread(path, flag)
        if arr is None:
            raise ValueError(f"Unreadable image: {path}")
        return arr

    def __getitem__(self, i):
        r = self.records[i]
        gt = self.read(r["image"], cv2.IMREAD_COLOR)
        gt = cv2.cvtColor(cv2.resize(gt, (256, 256), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2RGB)
        m = self.read(r["mask"], cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST)
        m = (m > (0 if m.max() <= 1 else 127)).astype(np.float32)
        return (torch.from_numpy(gt.transpose(2, 0, 1).copy()).float() / 255,
                torch.from_numpy(m[None]), r["prompt"], r["reference_id"], r["mask_id"])


def load_source(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def adapter_name(k):
    return "prompt_adapter" in k


def read_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "params_ema", "params", "model", "netG"):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]
            break
    if not isinstance(obj, dict) or not all(torch.is_tensor(v) for v in obj.values()):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    result = {}
    for k, v in obj.items():
        while k.startswith("module."):
            k = k[7:]
        if k in result:
            raise ValueError(f"Duplicate checkpoint key: {k}")
        result[k] = v
    return result


def strict_weights(model, path, allow_new_adapter=False):
    state = read_state(path)
    if allow_new_adapter:
        result = model.load_state_dict(state, strict=False)
        if (result.unexpected_keys or not result.missing_keys or
                not all(adapter_name(k) for k in result.missing_keys)):
            raise RuntimeError(f"Incompatible official G: {result}")
        print(f"G loaded: {len(state)} tensors; new adapter tensors: {len(result.missing_keys)}")
    else:
        model.load_state_dict(state, strict=True)
        print(f"Strict load OK: {path}")
    del state


def count(model):
    return sum(p.numel() for p in model.parameters())


def make_models(a):
    ours = Path(a.ours)
    official = Path(a.official)
    sys.path.insert(0, str(ours))
    from models.modules.DenoisingUNet_arch import ConditionalUNet
    import models.modules.prompt_adapter as pa

    # Eq. (7)-(9): exact zero outside binary support, nearest resize.
    # Override in this separate entry point; don't edit original source.
    def binary_route(mask, target_size, route_mode="hole_boundary",
                     boundary_weight=1.0, temperature=1.0, kernel_size=5):
        hole = 1.0 - mask.float()
        boundary = (F.max_pool2d(hole, kernel_size, 1, kernel_size//2) - hole).clamp(0, 1)
        h = F.interpolate(hole, target_size, mode="nearest")
        b = F.interpolate(boundary, target_size, mode="nearest")
        if route_mode in ("none", "global"):
            return torch.ones_like(h)
        if route_mode == "hole_only":
            return h
        if route_mode == "boundary_only":
            return b
        if route_mode == "hole_boundary":
            return (h + b).clamp(0, 1)
        raise ValueError(route_mode)

    pa.build_prompt_route = binary_route

    # Load the official packages under a separate namespace, so relative
    # imports work without replacing the authors' G/adapter implementation.
    for name, folder in (("official_models", official / "models"),
                         ("official_models.modules", official / "models/modules")):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(folder)]
        sys.modules[name] = pkg
    oarch = importlib.import_module("official_models.modules.DenoisingUNet_arch")
    onet = importlib.import_module("official_models.networks")
    texture = load_source("official_texture_sde", official / "utils/sde_utils.py")
    structure = load_source("official_structure_sde", official / "str_utils/sde_utils.py")

    G = ConditionalUNet(in_nc=3, out_nc=3, nf=64, depth=4,
                         prompt_scale=2.0, route_boundary_weight=1.0,
                         route_temperature=1.0, route_mode=a.route,
                         route_kernel_size=a.kernel,
                         use_prompt_adapter=True, prompt_injection="full",
                         adapter_variant="film_attn")
    Gs = oarch.ConditionalUNets(in_nc=1, out_nc=1, nf=64, depth=4)
    D = onet.Discriminator(nc=4, ngf=64, t_emb_dim=256, act=nn.LeakyReLU(0.2))
    strict_weights(G, a.g, allow_new_adapter=True)
    strict_weights(Gs, a.gs)
    strict_weights(D, a.dis)
    if a.adapter:
        state = read_state(a.adapter)
        expected = {k for k in G.state_dict() if adapter_name(k)}
        if set(state) != expected:
            raise ValueError("Adapter checkpoint does not contain exactly the expected adapter tensors")
        missing, unexpected = G.load_state_dict(state, strict=False)
        if unexpected or any(adapter_name(k) for k in missing):
            raise RuntimeError("Adapter checkpoint did not load cleanly")

    G.requires_grad_(False).eval()
    Gs.requires_grad_(False).eval()
    D.requires_grad_(False).eval()
    if a.mode == "train":
        for n, p in G.named_parameters():
            p.requires_grad_(adapter_name(n))
    G, Gs, D = G.cuda(), Gs.cuda(), D.cuda()
    from transformers import CLIPTokenizer, CLIPTextModel
    tokenizer = CLIPTokenizer.from_pretrained(a.clip, local_files_only=a.local_clip)
    clip = CLIPTextModel.from_pretrained(a.clip, local_files_only=a.local_clip)
    clip = clip.cuda().eval().requires_grad_(False)

    stats = dict(G=count(G), Gs=count(Gs), D=count(D), CLIP=count(clip),
                 adapter=sum(p.numel() for n, p in G.named_parameters() if adapter_name(n)),
                 trainable=sum(p.numel() for m in (G, Gs, D, clip)
                               for p in m.parameters() if p.requires_grad))
    stats["total"] = sum(stats[k] for k in ("G", "Gs", "D", "CLIP"))
    print("Parameter counts:", stats)
    return G, Gs, D, clip, tokenizer, texture, structure, stats


@torch.no_grad()
def encode(clip, tokenizer, prompts):
    t = tokenizer(list(prompts), padding="max_length", truncation=True,
                  max_length=77, return_tensors="pt").to("cuda")
    # Preserve the authors' adapter's fixed-length CLIP token interface.
    return clip(t.input_ids, attention_mask=t.attention_mask).last_hidden_state


def visible_structure(visible, mask):
    gray = (visible[:, :1] * 0.299 + visible[:, 1:2] * 0.587
            + visible[:, 2:3] * 0.114) * mask
    edge = np.stack([canny(x[0], sigma=2.0) for x in gray.detach().cpu().numpy()])
    edge = torch.from_numpy(edge[:, None].astype(np.float32)).to(visible.device) * mask
    return gray, edge


def make_sde(cls):
    return cls(max_sigma=30, T=100, schedule="cosine", eps=0.005, device="cuda")


def save_adapter(G, out, step, optimizer=None):
    state = {k: v.detach().cpu() for k, v in G.state_dict().items() if adapter_name(k)}
    tmp = out / "adapter.tmp"
    torch.save(state, tmp)
    os.replace(tmp, out / "adapter_latest.pth")
    if optimizer is not None:
        tmp = out / "optimizer.tmp"
        torch.save({"step": step, "optimizer": optimizer.state_dict()}, tmp)
        os.replace(tmp, out / "optimizer_latest.pth")


def train(a, ds, out, models):
    G, Gs, D, clip, tok, texture, structure, _ = models
    sde, ssde = make_sde(texture.IRSDE), make_sde(structure.IRSDE)
    opt = torch.optim.Adam([p for p in G.parameters() if p.requires_grad],
                           lr=a.lr, betas=(0.9, 0.999))
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0,
                        generator=torch.Generator().manual_seed(a.seed))
    step = 0
    print("Training: only adapter parameters; analytical structure teacher is training-only.")
    print("Frozen G backbone, Gs, D and CLIP. No random mask or image augmentation.")
    with open(out / "train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "lr", "peak_MiB"])
        while step < a.steps:
            for gt, mask, prompts, _, _ in loader:
                step += 1
                lr = a.lr * (0.5 ** (int(step > 10000) + int(step > 16000)))
                for group in opt.param_groups:
                    group["lr"] = lr
                gt, mask = gt.cuda(non_blocking=True), mask.cuda(non_blocking=True)
                hole = 1-mask
                boundary = (F.max_pool2d(hole, 5, 1, 2) - hole).clamp(0, 1)
                denom_h = hole.sum().clamp_min(1)
                denom_b = boundary.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for start in range(0, len(gt), a.micro_batch):
                    sl = slice(start, start+a.micro_batch)
                    x, m = gt[sl], mask[sl]
                    mu = x*m
                    with torch.no_grad():
                        _, edge = visible_structure(mu, m)
                        # GT is used only to sample supervised training states
                        # and the analytical structure teacher, as in the official
                        # texture-training procedure. Never used in inference.
                        gray = x[:, :1]*0.299 + x[:, 1:2]*0.587 + x[:, 2:3]*0.114
                        t, xt = sde.generate_random_states(x0=x, mu=mu)
                        t = t.to(x.device)
                        ssde.set_mu(edge)
                        st = ssde.mu_bar(gray, t) + torch.randn_like(gray)*ssde.sigma_bar(t)
                        guide = ssde.reverse_optimum_step(st, gray, t)
                        target = sde.reverse_optimum_step(xt, x, t)
                        context = encode(clip, tok, prompts[sl])
                    noise = G(xt, mu, t.reshape(-1), guide, prompt_context=context, mask=m)
                    if isinstance(noise, tuple):
                        noise = noise[0]
                    pred = sde.reverse_sde_step_mean(xt, sde.get_score_from_noise(noise, t), t)
                    error = (pred-target).abs()
                    loss = ((error*hole[sl]).sum()/denom_h +
                            a.boundary_weight*(error*boundary[sl]).sum()/denom_b)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss at step {step}")
                    loss.backward()
                    total += float(loss.detach())
                if step == 1:
                    if not any(p.grad is not None for p in G.parameters() if p.requires_grad):
                        raise RuntimeError("No adapter gradients")
                    if any(p.grad is not None for n,p in G.named_parameters() if not adapter_name(n)):
                        raise RuntimeError("Frozen G backbone received gradients")
                opt.step()
                if step == 1 or step % 50 == 0 or step == a.steps:
                    mem = torch.cuda.max_memory_allocated()/2**20
                    print(f"step {step}/{a.steps} loss={total:.6f} lr={lr:.2g} peak={mem:.1f} MiB", flush=True)
                    w.writerow([step, total, lr, mem])
                    f.flush()
                if step % a.save_every == 0 or step == a.steps:
                    save_adapter(G, out, step, opt)
                if step >= a.steps:
                    break
    if a.export_full:
        torch.save({k:v.detach().cpu() for k,v in G.state_dict().items()},
                   out / f"{a.steps}_G.pth")
    print("Training complete. Adapter:", out / "adapter_latest.pth")


class TextureWrapper(nn.Module):
    def __init__(self, G, counters, prompt, mask):
        super().__init__()
        self.G, self.counters, self.prompt, self.mask = G, counters, prompt, mask

    def forward(self, xt, cond, t, S, **kwargs):
        self.counters["G"] += 1
        result = self.G(xt, cond, t, S, prompt_context=self.prompt, mask=self.mask)
        return result[0] if isinstance(result, tuple) else result


class StructureWrapper(nn.Module):
    def __init__(self, Gs, counters):
        super().__init__()
        self.Gs, self.counters = Gs, counters

    def forward(self, xt, cond, t, **kwargs):
        self.counters["Gs"] += 1
        return self.Gs(xt, cond, t)


class DisWrapper(nn.Module):
    def __init__(self, D, counters):
        super().__init__()
        self.D, self.counters = D, counters

    def forward(self, t, x, s):
        self.counters["D"] += 1
        return self.D(t.to(x.device), x, s)


@torch.no_grad()
def infer(models, visible, mask, prompt, seed):
    """Only masked RGB enters this function. GT is not an argument."""
    G, Gs, D, clip, tok, texture, structure, _ = models
    seed_all(seed)
    if torch.any(visible*(1-mask) != 0):
        raise ValueError("Hidden RGB supplied to inference")
    context = encode(clip, tok, [prompt])
    gray, edge = visible_structure(visible, mask)
    counts = {"G": 0, "Gs": 0, "D": 0}

    class CaptureRaw(texture.IRSDE):
        def reverse_sde_step(self, x, score, t):
            result = super().reverse_sde_step(x, score, t)
            if int(t) == 1:
                self.raw = result.detach().clone()
            return result

    sde, ssde = make_sde(CaptureRaw), make_sde(structure.IRSDE)
    sde.set_model(TextureWrapper(G, counts, context, mask))
    ssde.set_model(StructureWrapper(Gs, counts))
    sde.set_mu(visible)
    ssde.set_mu(edge)
    xt = sde.noise_state(visible)
    st = ssde.noise_state(edge)
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Official parameter is called GT but the sampler uses it only for
    # known-region compositing. Pass the visible RGB instead of the GT.
    hard = sde.reverse_sde(xt, GT=visible, mask=mask, S_sde=ssde,
                           S_GT=gray, S_LQ=st, S_LQs=edge,
                           dis=DisWrapper(D, counts))
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    if not hasattr(sde, "raw") or min(counts.values()) <= 0:
        raise RuntimeError(f"Full coupled sampling not verified: {counts}")
    raw = sde.raw.clamp(0, 1)
    hard = hard.clamp(0, 1)
    if not torch.allclose(hard*mask, visible, atol=1e-6, rtol=0):
        raise RuntimeError("Official hard compositing check failed")
    return raw, hard, counts, seconds


def rgb_u8(x):
    return (x.detach().squeeze(0).clamp(0,1).permute(1,2,0).cpu().numpy()*255).round().astype(np.uint8)


def save_rgb(path, img):
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Cannot save {path}")


def psnr(mse):
    return float(-10*math.log10(mse)) if mse > 0 else float("inf")


def metrics(pred, gt, mask, lp):
    from skimage.metrics import structural_similarity
    x, y = gt.astype(np.float64)/255, pred.astype(np.float64)/255
    h = mask == 0
    err = (x-y)**2
    gssim, maps = [], []
    for c in range(3):
        s, sm = structural_similarity(x[:,:,c], y[:,:,c], data_range=1,
                                      win_size=7, gaussian_weights=False,
                                      use_sample_covariance=True, full=True)
        gssim.append(s)
        maps.append(sm)
    band = (cv2.dilate(h.astype(np.uint8), np.ones((5,5), np.uint8)) > 0) & ~h
    a = (cv2.Canny(cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY),100,200)>0) & band
    b = (cv2.Canny(cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY),100,200)>0) & band
    if not a.any() and not b.any():
        kb = 1.
    elif not a.any() or not b.any():
        kb = 0.
    else:
        da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2,5)
        db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2,5)
        pr, re = (da[b]<=1).mean(), (db[a]<=1).mean()
        kb = 2*pr*re/(pr+re) if pr+re else 0.
    lpv = float("nan")
    if lp is not None:
        with torch.no_grad():
            xx = torch.from_numpy(x.transpose(2,0,1).copy()).float()[None].cuda()*2-1
            yy = torch.from_numpy(y.transpose(2,0,1).copy()).float()[None].cuda()*2-1
            lpv = float(lp(xx, yy).item())
    return {"G-PSNR":psnr(err.mean()), "G-SSIM":float(np.mean(gssim)), "LPIPS":lpv,
            "H-PSNR":psnr(err[h].mean()), "H-SSIM":float(np.mean(maps,0)[h].mean()),
            "KB-F1":float(kb), "K-RMSE":float(np.sqrt(err[~h].mean())) if (~h).any() else float("nan")}


def test(a, ds, out, models):
    if not a.adapter and not a.baseline:
        raise ValueError("Use --adapter or explicitly --baseline for the official-G control")
    if a.baseline:
        models[0].use_prompt_adapter = False
    lp = None
    if not a.no_lpips:
        import lpips
        lp = lpips.LPIPS(net="alex").cuda().eval()
    rawdir, harddir = out/"raw", out/"hard"
    rawdir.mkdir(exist_ok=True)
    harddir.mkdir(exist_ok=True)
    rows = []
    excluded = []
    keys = ["G-PSNR","G-SSIM","LPIPS","H-PSNR","H-SSIM","KB-F1","K-RMSE"]
    for i in range(len(ds)):
        gt, m, prompt, rid, mid = ds[i]
        ratio = float((1-m).mean())
        if ratio == 0:
            excluded.append({"reference_id":rid,"mask_id":mid})
            continue
        if a.limit and len(rows)//2 >= a.limit:
            break
        gt, m = gt[None].cuda(), m[None].cuda()
        visible = gt*m
        torch.cuda.reset_peak_memory_stats()
        raw, hard, counts, seconds = infer(models, visible, m, prompt, a.seed+i)
        peak = torch.cuda.max_memory_allocated()/2**20
        if a.leak_check and not rows:
            # Perturb ONLY hidden reference pixels before constructing the
            # visible input. Restore the same RNG and fixed prompt.
            alternative_gt = gt*m + (1-gt)*(1-m)
            raw2, hard2, _, _ = infer(models, alternative_gt*m, m, prompt, a.seed+i)
            diff = float((raw-raw2).abs().max())
            print("Hidden-target perturbation max abs diff:", diff)
            if not torch.allclose(raw, raw2, atol=1e-6, rtol=0):
                raise RuntimeError("Hidden-target invariance check failed (or nondeterministic kernel)")
        gt8, mask8 = rgb_u8(gt), m[0,0].cpu().numpy()
        group = "0-20%" if ratio < .2 else "20-40%" if ratio < .4 else "40%+"
        for kind, image, folder in (("raw",raw,rawdir), ("hard",hard,harddir)):
            u8 = rgb_u8(image)
            save_rgb(folder/(rid+".png"),u8)
            vals = metrics(u8,gt8,mask8,lp)
            rows.append(dict(reference_id=rid,mask_id=mid,ratio=ratio,group=group,
                             output=kind,G_calls=counts["G"],Gs_calls=counts["Gs"],
                             D_calls=counts["D"],seconds=seconds,peak_MiB=peak,**vals))
        csv_write(out/"per_image.csv",rows)
        print(f"{rid}/{mid}: ratio={ratio:.5f}, NFE={counts}, seconds={seconds:.3f}",flush=True)
    csv_write(out/"excluded_empty.csv",excluded)
    if not rows:
        raise RuntimeError("No valid results")
    if a.expect_valid is not None and not a.limit and len(rows)//2 != a.expect_valid:
        raise RuntimeError(f"Expected {a.expect_valid} nonempty pairs; got {len(rows)//2}")
    summary = []
    for kind in ("raw","hard"):
        for group in ("all","0-20%","20-40%","40%+"):
            rr = [r for r in rows if r["output"]==kind and (group=="all" or r["group"]==group)]
            if not rr:
                continue
            row = dict(output=kind,group=group,N=len(rr))
            for k in keys:
                values = [r[k] for r in rr if math.isfinite(r[k])]
                row[k] = float(np.mean(values)) if values else float("nan")
                row[k+"_valid"] = len(values)
            summary.append(row)
    csv_write(out/"summary.csv",summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("Saved:",out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["audit","train","test"])
    p.add_argument("--ours",default=str(ROOT/'texture'))
    p.add_argument("--official",default=str(ROOT/'backbone'))
    p.add_argument("--archive")
    p.add_argument("--zip-gt",default="train_GT")
    p.add_argument("--zip-mask",default="train_mask")
    p.add_argument("--gt")
    p.add_argument("--mask")
    p.add_argument("--pair-csv",help="CSV with reference_id,mask_id")
    p.add_argument("--prompt",required=True)
    p.add_argument("--prompt-key",choices=["reference","mask"],default="reference")
    p.add_argument("--expect",type=int)
    p.add_argument("--expect-valid",type=int)
    p.add_argument("--g")
    p.add_argument("--gs")
    p.add_argument("--dis")
    p.add_argument("--clip",default="openai/clip-vit-large-patch14")
    p.add_argument("--local-clip",action="store_true")
    p.add_argument("--adapter",help="Adapter-only state dict, not merged G")
    p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=1234)
    p.add_argument("--steps",type=int,default=20000)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--micro-batch",type=int,default=2)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--save-every",type=int,default=2000)
    p.add_argument("--export-full",action="store_true")
    p.add_argument("--route",choices=["global","hole_only","hole_boundary","boundary_only"],default="hole_boundary")
    p.add_argument("--kernel",type=int,default=5)
    p.add_argument("--boundary-weight",type=float,default=2.)
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--no-lpips",action="store_true")
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--leak-check",action="store_true")
    a = p.parse_args()
    if a.kernel < 1 or a.kernel % 2 != 1 or a.micro_batch < 1 or a.batch < 1:
        p.error("Positive batch sizes and positive odd kernel required")
    out = Path(a.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    ds = PairedDataset(a)
    csv_write(out/"pairs.csv",[{k:v for k,v in r.items() if k!="prompt"} for r in ds.records])
    json_write(out/"args.json",vars(a))
    print("Prompt SHA256:",sha256(a.prompt))
    if a.mode=="audit":
        rows = []
        for i in range(len(ds)):
            _,m,_,rid,mid=ds[i]
            rows.append(dict(reference_id=rid,mask_id=mid,ratio=float((1-m).mean())))
        csv_write(out/"mask_audit.csv",rows)
        print("Valid masks:",sum(r["ratio"]>0 for r in rows))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    for path in (a.g,a.gs,a.dis):
        if not path or not Path(path).is_file():
            raise ValueError("All three original checkpoint paths must be supplied")
    seed_all(a.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    provenance = {k:sha256(v) for k,v in
                  {"G":a.g,"Gs":a.gs,"D":a.dis,"prompts":a.prompt}.items()}
    if a.adapter:
        provenance["adapter"]=sha256(a.adapter)
    if a.pair_csv:
        provenance["pair_csv"]=sha256(a.pair_csv)
    for k,r in (("ours_commit",a.ours),("official_commit",a.official)):
        provenance[k]=json.loads((Path(r) / "source_revision.json").read_text(encoding="utf-8"))["commit"]
    json_write(out/"provenance.json",provenance)
    models = make_models(a)
    json_write(out/"parameter_counts.json",models[-1])
    if a.mode=="train":
        train(a,ds,out,models)
    else:
        test(a,ds,out,models)


if __name__=="__main__":
    main()
