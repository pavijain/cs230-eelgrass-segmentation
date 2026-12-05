"""Paired A-vs-B comparison per EVAL_PROTOCOL (+Amendment 3): pooled delta, site-stratified paired shoot bootstrap
(10,000, percentile 95% CI, seed 20261204), mean-per-image mIoU delta (M10), per-image win/loss/ties (M8).
python compare.py <results dir A> <results dir B> [--n-boot 10000]      (delta = A - B)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--n-boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=M.BOOT_SEED)
args = ap.parse_args()
A = pd.read_csv(Path(args.a) / "per_image.csv"); B = pd.read_csv(Path(args.b) / "per_image.csv")
assert set(A["filename"]) == set(B["filename"]), "A and B must cover the same images"
B = B.set_index("filename").loc[A["filename"]].reset_index()
assert (A["shoot"].values == B["shoot"].values).all()
sites = A["shoot"].astype(str).str[0].values
out = {"A": args.a, "B": args.b, "n_images": len(A), "delta": "A - B",
       "caveat": "24 shoot clusters: percentile CI under-covers (M9)"}
grids = [("native", "cn_"), ("grid512", "c5_")]
for grid, pre in grids:
    ca, cb = M.conf_from_rows(A, pre), M.conf_from_rows(B, pre)
    g = {"pooled_miou": M.cluster_bootstrap_delta(ca, cb, A["shoot"], args.n_boot, args.seed, sites=sites)}
    for c in range(4):
        g[f"pooled_iou_{M.CLASS_NAMES[c]}"] = M.cluster_bootstrap_delta(ca, cb, A["shoot"], args.n_boot, args.seed,
                                                                         stat="iou", cls=c, sites=sites)
    g["mean_per_image_miou"] = M.bootstrap_delta_image_mean(M.image_miou_present(ca), M.image_miou_present(cb),
                                                            A["shoot"].values, args.n_boot, args.seed, sites=sites)
    g["sign_disagreement_pooled_vs_mean"] = bool(np.sign(g["pooled_miou"]["delta"]) != np.sign(g["mean_per_image_miou"]["delta"]))
    g["win_loss_image_miou"] = M.paired_win_loss(ca, cb)
    out[grid] = g
print(json.dumps(out, indent=2))
