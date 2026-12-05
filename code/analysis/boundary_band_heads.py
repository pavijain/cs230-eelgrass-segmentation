"""Amendment 11(d): boundary-band (3 px) vs interior error decomposition, native val-94: K0, FT (ft_R600_s1, step 600 = last),
heads on FT (A3 s1/s2, K3-in s1/s2) at their cached checkpoint (step 3000; verified from summary.json, else evals.csv max).
Extends code/analysis/boundary_band.py (reuses its conf/pred_of and the M7 band definition; that file is not modified).
CPU, one image at a time. Seeds never pooled. Outputs results/boundary_heads.{md,json}.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as M  # noqa: E402
from boundary_band import conf, pred_of, EEL, SCR, OUT  # noqa: E402

HEADS = {"A3_s1": "a3_s1", "A3_s2": "a3_s2", "K3in_s1": "k3_a3_s1", "K3in_s2": "k3_a3_s2"}
CLS = ["healthy", "bg", "algae", "epi"]


def selected_step(h):
    d = SCR / "runs" / "heads_ft" / h / f"F_{h}"
    try:
        s = json.loads((d / "summary.json").read_text())
        return int(s["best_step"]), "summary.json"
    except Exception:
        rows = list(csv.DictReader(open(d / "evals.csv")))
        r = max(rows, key=lambda r: float(r["miou"]))
        return int(r["step"]), "evals.csv max mIoU (summary.json empty/unreadable)"


def main():
    rows = [r for r in csv.DictReader(l.replace("\r", "") for l in open(EEL / "unet_higher_resolution_model" / "split.csv"))]
    sk = [k for k in rows[0] if k.strip().lower() == "split"][0]
    fk = [k for k in rows[0] if k != sk][0]
    stems = [Path(r[fk].strip()).stem for r in rows if r[sk].strip().lower() == "val"]
    sel = {m: selected_step(h) for m, h in HEADS.items()}
    flags = {m: s for m, (s, _) in sel.items() if s != 3000}
    src = {"K0": lambda st: SCR / "cache" / "hires_native" / f"{st}_logits.npy",
           "FT_R600_s1": lambda st: SCR / "cache" / "patch_ft_R600_s1" / f"{st}.npz"}
    for m, h in HEADS.items():
        src[m] = (lambda hh: lambda st: SCR / "runs" / "heads_ft" / hh / "cache" / f"head_F_{hh}" / f"{st}_logits.npy")(h)
    models = list(src)
    C = {m: {"band": np.zeros((4, 4), np.int64), "interior": np.zeros((4, 4), np.int64)} for m in models}
    npx = 0
    for i, st in enumerate(stems):
        with Image.open(EEL / "masks" / f"{st}_mask.tif") as im:
            gt = np.asarray(im).astype(np.int64)
        band = np.zeros(gt.shape, bool)
        for c in range(4):
            band |= M._edge(gt == c, M.BOUNDARY_WIDTH)[0]
        inter = ~band
        npx += gt.size
        for m in models:
            p = pred_of(src[m](st))
            C[m]["band"] += conf(gt, p, band); C[m]["interior"] += conf(gt, p, inter)
            del p
        if i % 20 == 0:
            print(f"{i}/{len(stems)} {st}", flush=True)
    res = {"n_images": len(stems), "n_pixels": npx, "selected_step": {m: list(v) for m, v in sel.items()},
           "flag_selected_not_3000": flags, "definition": "union over GT classes of 3-px inner band (metrics._edge, M7)",
           "models": {}}
    for m in models:
        res["models"][m] = {}
        for reg in ("band", "interior"):
            c = C[m][reg]; met = M.from_confusion(c)
            res["models"][m][reg] = {"iou": [float(v) for v in met["iou"]], "miou": float(met["miou"]),
                                     "err_rate": float(1 - np.trace(c) / c.sum()), "n_px": int(c.sum()),
                                     "errors": int(c.sum() - np.trace(c)), "conf": c.tolist()}
        tot = C[m]["band"] + C[m]["interior"]; met = M.from_confusion(tot)
        res["models"][m]["full_miou"] = float(met["miou"])
    (OUT / "boundary_heads.json").write_text(json.dumps(res, indent=2))
    R = res["models"]
    L = ["# Boundary band (3 px) vs interior — K0 → FT → heads, native val-94 (Amendment 11d, post-hoc, val only)",
         "code/analysis/boundary_band_heads.py", "",
         f"{len(stems)} val images. Band = {100 * R['K0']['band']['n_px'] / npx:.1f}% of val pixels. IoU within region (%). "
         "Per run; seeds not pooled. Head checkpoints: " + ", ".join(f"{m}=step {s} ({w})" for m, (s, w) in sel.items())
         + (f". FLAG selected != 3000: {flags}" if flags else "") + ".", "",
         "| model | full mIoU | region | mIoU | " + " | ".join(CLS) + " | errors (px) | err rate | share of errors |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        tot = R[m]["band"]["errors"] + R[m]["interior"]["errors"]
        for reg in ("band", "interior"):
            x = R[m][reg]
            L.append(f"| {m} | {100 * R[m]['full_miou']:.2f} | {reg} | {100 * x['miou']:.2f} | "
                     + " | ".join(f"{100 * v:.2f}" for v in x["iou"])
                     + f" | {x['errors']} | {100 * x['err_rate']:.3f}% | {100 * x['errors'] / tot:.1f}% |")
    L += ["", "## Incremental error reduction by region (px removed; % of previous stage's errors in that region)", "",
          "| step | band Δerr | interior Δerr | share of total reduction in band |", "|---|---|---|---|"]
    res["increments"] = {}
    for a, b in [("K0", "FT_R600_s1")] + [("FT_R600_s1", m) for m in HEADS]:
        db = R[a]["band"]["errors"] - R[b]["band"]["errors"]; di = R[a]["interior"]["errors"] - R[b]["interior"]["errors"]
        sh = db / (db + di) if (db + di) else float("nan")
        res["increments"][f"{a}->{b}"] = {"band_removed": db, "interior_removed": di, "band_share": sh}
        L.append(f"| {a} → {b} | {db} ({100 * db / R[a]['band']['errors']:+.1f}%) | {di} ({100 * di / R[a]['interior']['errors']:+.1f}%) | {100 * sh:.1f}% |")
    (OUT / "boundary_heads.json").write_text(json.dumps(res, indent=2))
    (OUT / "boundary_heads.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
