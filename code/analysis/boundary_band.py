"""Boundary-band vs interior breakdown, K0 vs fine-tuned runs (native val-94). CPU, one image at a time.

python code/analysis/boundary_band.py [runs ...]   (default: all ft_* runs whose patch_<run> cache is complete and
                                                    whose best_step == last_step, i.e. cache == primary checkpoint)
Band (EVAL_PROTOCOL M7 definition, metrics._edge): for each GT class c, band_c = (GT==c) & ~erode(GT==c, 3x3, 3 iter,
border_value=1); band = union over c (image frame is not boundary). Interior = all other pixels.
Per region: pooled confusion -> per-class IoU (within the region), pixel error rate; per run separately (seeds never
pooled). K0 = cache/hires_native (fp16 GPU logits, argmax). FT = cache/patch_<run> (uint8 softmax, argmax).
Sanity: the summed band+interior confusion is compared with the stored per-image eval confusions.
Outputs: results/boundary_band.{md,json}.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import metrics as M  # noqa: E402

EEL = Path.home() / "eelgrass-unet"
SCR = Path("/scratch/users/pavijain/cs230_final")
OUT = CODE.parent / "results"


def conf(gt, pred, sel):
    return np.bincount(4 * gt[sel] + pred[sel], minlength=16).reshape(4, 4)


def pred_of(path):
    if path.suffix == ".npy":
        return np.load(path).argmax(0).astype(np.int64)
    return np.load(path)["q"].argmax(0).astype(np.int64)


def main():
    runs = sys.argv[1:]
    if not runs:
        for d in sorted((SCR / "runs").glob("ft_*")):
            sj = d / "summary.json"
            if not sj.exists():
                continue
            s = json.loads(sj.read_text())
            if s.get("best_step") == s.get("last_step") and len(list((SCR / "cache" / f"patch_{d.name}").glob("*.npz"))) == 94:
                runs.append(d.name)
    z0 = np.load(SCR / "runs" / runs[0] / "val_per_image_confusion.npz")
    fns = [str(f) for f in z0["filenames"]]
    stored = {r: np.load(SCR / "runs" / r / "val_per_image_confusion.npz") for r in runs}
    last = {r: json.loads((SCR / "runs" / r / "summary.json").read_text())["last_step"] for r in runs}
    models = ["K0"] + runs
    C = {m: {"band": np.zeros((4, 4), np.int64), "interior": np.zeros((4, 4), np.int64)} for m in models}
    mism = {m: 0 for m in models}
    npx = 0
    for i, fn in enumerate(fns):
        stem = Path(fn).stem
        with Image.open(EEL / "masks" / f"{stem}_mask.tif") as im:
            gt = np.asarray(im).astype(np.int64)
        band = np.zeros(gt.shape, bool)
        for c in range(4):
            band |= M._edge(gt == c, M.BOUNDARY_WIDTH)[0]
        inter = ~band
        npx += gt.size
        for m in models:
            p = pred_of(SCR / "cache" / "hires_native" / f"{stem}_logits.npy") if m == "K0" else \
                pred_of(SCR / "cache" / f"patch_{m}" / f"{stem}.npz")
            cb, ci = conf(gt, p, band), conf(gt, p, inter)
            C[m]["band"] += cb; C[m]["interior"] += ci
            ref = stored[runs[0]]["step0"][i] if m == "K0" else stored[m][f"step{last[m]}"][i]
            mism[m] += int(np.abs(cb + ci - ref).sum())
            del p
        del gt, band, inter
        if i % 20 == 0:
            print(f"{i}/{len(fns)} {stem}", flush=True)

    res = {"runs": runs, "definition": "union over GT classes of the 3-px inner band (metrics._edge, M7)",
           "n_pixels": npx, "sanity_abs_conf_diff_vs_stored_eval": mism, "models": {}}
    for m in models:
        res["models"][m] = {}
        for reg in ("band", "interior"):
            c = C[m][reg]
            met = M.from_confusion(c)
            res["models"][m][reg] = {"iou": [float(v) for v in met["iou"]], "miou": float(met["miou"]),
                                     "err_rate": float(1 - np.trace(c) / c.sum()), "n_px": int(c.sum()),
                                     "gt_px": c.sum(1).tolist(), "errors": int(c.sum() - np.trace(c)), "conf": c.tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "boundary_band.json").write_text(json.dumps(res, indent=2))
    k0 = res["models"]["K0"]
    L = ["# Boundary band (3 px, all GT class edges) vs interior — native val-94. code/analysis/boundary_band.py", "",
         f"Band = {100 * k0['band']['n_px'] / npx:.1f}% of val pixels. IoU within the region (%); err = pixel error rate (%); "
         "'share of errors' = fraction of that model's misclassified pixels lying in the band. Per run; seeds not pooled.", "",
         "| model | region | mIoU | healthy | bg | algae | epi | err rate | share of errors |", "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        tot = sum(res["models"][m][r]["errors"] for r in ("band", "interior"))
        for reg in ("band", "interior"):
            x = res["models"][m][reg]
            L.append(f"| {m} | {reg} | {100 * x['miou']:.2f} | " + " | ".join(f"{100 * v:.2f}" for v in x["iou"])
                     + f" | {100 * x['err_rate']:.3f} | {100 * x['errors'] / tot:.1f}% |")
    L += ["", "Error reduction vs K0 (fraction of K0's errors removed), by region:", ""]
    for m in runs:
        s = []
        for reg in ("band", "interior"):
            e0, e1 = k0[reg]["errors"], res["models"][m][reg]["errors"]
            s.append(f"{reg} {100 * (e0 - e1) / e0:+.1f}% ({e0} → {e1} px)")
        L.append(f"- {m}: " + "; ".join(s))
    L += ["", f"Sanity (sum |band+interior confusion − stored eval confusion|, px; argmax of cached probs vs GPU eval): {mism}"]
    (OUT / "boundary_band.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
