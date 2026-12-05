#!/usr/bin/env python
"""Amendment 11 (a)+(b) supplementary, post-hoc evaluations (2026-12-04).

(a) --mode heads_test : test-78, FT backbone (ft_R600_s1/last.pt) alone and + each head at step 3000 (resume.pt,
    asserted step == 3000), one harness (train_heads.evaluate: full image, pad16, fp16 autocast). POST HOC, outside the
    frozen test list; no decision depends on it.
(b) --mode bn_diag    : val-94, K0 and FT evaluated with BatchNorm in eval mode (reference) and with per-image batch
    statistics (BN train mode, momentum 0 so running stats are untouched, no grad).
Outputs: <out>/<mode>.json and <mode>_per_image.npz (per-image 4x4 confusions, rows = GT, cols = pred).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_heads as TH  # noqa: E402
import train_patches as TP  # noqa: E402

RUNS = Path("/scratch/users/pavijain/cs230_final/runs")
BB = RUNS / "ft_R600_s1" / "last.pt"
HEADS = [("a3", 1), ("k3_a3", 1), ("a3", 2), ("k3_a3", 2), ("k2", 1)]


def pooled(per_img):
    conf = per_img.sum(0).astype(np.float64)
    tp = np.diag(conf)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    return float(iou.mean()), iou.tolist()


@torch.no_grad()
def eval_unet(net, data, device, bn_mode, bias=None):
    net.eval()
    if bn_mode == "per_image":
        for m in net.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.train()
                m.momentum = 0.0
    per_img = np.zeros((len(data), 4, 4), np.int64)
    for k, (img, m) in enumerate(data):
        x = TH.to_x(img, device)
        xp, h, w = TH.pad16(x)
        with TH.autocast(device):
            out = net(xp)
        z = out[..., :h, :w].float()
        if bias is not None:
            z = torch.log_softmax(z, 1) + torch.tensor(bias, device=z.device).view(1, 4, 1, 1)
        pred = z.argmax(1)[0].cpu().numpy()
        per_img[k] = np.bincount(m.astype(np.int64).ravel() * 4 + pred.ravel(), minlength=16).reshape(4, 4)
    net.eval()
    return per_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["heads_test", "bn_diag", "bn_m1"], required=True)
    ap.add_argument("--out", default="/scratch/users/pavijain/cs230_final/results/supp_a11")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    ap.add_argument("--limit", type=int, default=0, help="smoke only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = TP.read_split()
    res, arrs = {"mode": a.mode, "device": str(device), "slurm_job": os.environ.get("SLURM_JOB_ID")}, {}
    t0 = time.time()
    if a.mode == "heads_test":
        fns = split["test"][: a.limit or None]
        res["n_images"] = len(fns); res["post_hoc"] = True; res["outside_frozen_list"] = True
        data = TP.load_many(fns, a.workers)
        TH.register_controls()
        bb = TH.FrozenUNet(str(BB)).to(device)
        res["backbone"] = str(BB); res["backbone_md5"] = TP.md5(str(BB))
        # backbone alone = an untrained identity head (exact identity at init, verified on val)
        ident, needs, _, _ = TH.build_head("a3", bb)
        ident = ident.to(device)
        m0, pi, _ = TH.evaluate(ident, needs, bb, data, device)
        res["ft_backbone"] = {"miou": m0["miou"], "iou": m0["iou"]}; arrs["ft_backbone"] = pi
        print("ft_backbone", m0, flush=True)
        for name, seed in HEADS:
            rdir = RUNS / "heads_ft" / f"{name}_s{seed}" / f"F_{name}_s{seed}"
            ck = torch.load(rdir / "resume.pt", map_location="cpu", weights_only=False)
            step = int(ck.get("state", {}).get("step", -1))
            head, needs, _, _ = TH.build_head(name, bb)
            head.load_state_dict(ck["head"], strict=True)
            head = head.to(device)
            met, pi, diag = TH.evaluate(head, needs, bb, data, device)
            key = f"{name}_s{seed}"
            res[key] = {"miou": met["miou"], "iou": met["iou"], "resume_step": step, **diag}
            arrs[key] = pi
            print(key, step, met, diag, flush=True)
        res["filenames"] = list(fns)
    elif a.mode == "bn_m1":
        # Amendment 12(c): train-fitted M1 bias (calib, fitted on train-379 with running statistics), not refitted
        B = [-0.8, 0.0, 1.7, 0.3]
        fns = split["val"][: a.limit or None]
        res["n_images"] = len(fns); res["bias"] = B
        data = TP.load_many(fns, a.workers)
        from train_unet import UNet
        net = UNet(n_classes=4, base=32); TP.load_init(net, str(TP.INIT)); net = net.to(device)
        for mode, bias in (("eval", None), ("eval", B), ("per_image", None), ("per_image", B)):
            pi = eval_unet(net, data, device, mode, bias)
            mi, iou = pooled(pi)
            key = f"K0_{mode}" + ("_M1train" if bias else "")
            res[key] = {"miou": mi, "iou": iou}; arrs[key] = pi
            print(key, mi, iou, flush=True)
        res["filenames"] = list(fns)
    else:
        fns = split["val"][: a.limit or None]
        res["n_images"] = len(fns)
        data = TP.load_many(fns, a.workers)
        for tag, path in (("K0", TP.INIT), ("FT_R600_s1", BB)):
            net = TP.UNet(n_classes=4, base=32) if hasattr(TP, "UNet") else None
            if net is None:
                from train_unet import UNet
                net = UNet(n_classes=4, base=32)
            TP.load_init(net, str(path))
            net = net.to(device)
            for mode in ("eval", "per_image"):
                pi = eval_unet(net, data, device, mode)
                mi, iou = pooled(pi)
                res[f"{tag}_{mode}"] = {"miou": mi, "iou": iou}
                arrs[f"{tag}_{mode}"] = pi
                print(tag, mode, mi, iou, flush=True)
            del net
        res["filenames"] = list(fns)
    res["elapsed_s"] = time.time() - t0
    (out / f"{a.mode}.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / f"{a.mode}_per_image.npz", **arrs)
    print("DONE", out / f"{a.mode}.json", flush=True)


if __name__ == "__main__":
    main()
