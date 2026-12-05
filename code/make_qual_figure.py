"""Qualitative figure: image / GT / reference (high-res) / method / error map, plus zoomed crops of small components.

python make_qual_figure.py --ref-cache hires_native --method-cache <cache name> --method-label "Method X" \
    [--stems A10_blade01_2026-07-02 ...  |  --select gain|loss|median --ref-results <dir> --method-results <dir> --n 2] \
    [--crop-class 3] [--n-crops 3] [--crop 96] --out figures/qual_methodX.png

- Predictions are argmax of the cached probabilities (cache_io.load_probs; 512 caches are upsampled exactly as in the
  harness). Reads val caches only.
- Strips are shown ROTATED 90 degrees (blade axis horizontal) so that five panels fit a page width.
- Error map vs GT, comparing the method with the reference: both correct (light grey), both wrong (dark grey),
  fixed by method (blue), broken by method (red). If --method-cache == --ref-cache, it is a single-model map:
  correct (light grey) / wrong (red).
- Crop selection (deterministic, stated in the caption file): windows centred on GT components of --crop-class with
  5-100 px, ranked by --crop-rule: 'density' (most such components in the window, default; method-agnostic) or
  'diff' (most pixels where method and reference disagree; illustrative, i.e. selected FOR differences).
- Image selection with --select uses per-image mIoU delta (method - ref) from per_image.csv: largest gain, largest
  loss, or median. The rule is written to <out>.caption.txt; qualitative examples are illustrations, not evidence.
Colours (validated with the dataviz validator, all-pairs CVD dE >= 11.3 for the three hues; background is a neutral
grey by design): healthy #2e8b3a, background #d9d9d9, algae #8a3324, other epiphyte #f59a23.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cache_io  # noqa: E402
import metrics as M  # noqa: E402
from models_registry import EEL  # noqa: E402

CLASS_COLORS = ["#2e8b3a", "#d9d9d9", "#8a3324", "#f59a23"]   # 0 healthy, 1 background, 2 algae, 3 other epiphyte
CLASS_LABELS = ["Healthy blade", "Background", "Algae", "Other epiphyte"]
ERR_COLORS = ["#f0f0f0", "#6b6b6b", "#257de0", "#ec4647"]      # both ok, both wrong, fixed, broken
ERR_LABELS = ["Both correct", "Both wrong", "Fixed by method", "Broken by method"]
CMAP_CLS = ListedColormap(CLASS_COLORS)
CMAP_ERR = ListedColormap(ERR_COLORS)
TEXT = "#191919"


def load_case(stem, ref_cache, method_cache):
    with Image.open(EEL / "images" / f"{stem}.png") as im:
        img = np.asarray(im.convert("RGB"))
    with Image.open(EEL / "masks" / f"{stem}_mask.tif") as im:
        gt = np.asarray(im, dtype=np.int64)
    H, W = gt.shape
    ref = cache_io.load_probs(ref_cache, stem, H, W).argmax(0)
    met = ref if method_cache == ref_cache else cache_io.load_probs(method_cache, stem, H, W).argmax(0)
    return img, gt, ref, met


def error_map(gt, ref, met, single):
    rc, mc = ref == gt, met == gt
    if single:
        return np.where(mc, 0, 3)
    e = np.zeros(gt.shape, np.int64)
    e[~rc & ~mc] = 1
    e[~rc & mc] = 2
    e[rc & ~mc] = 3
    return e


def pick_crops(gt, ref, met, cls, n, size, rule):
    lab, k = ndi.label(gt == cls, structure=np.ones((3, 3), bool))
    if k == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    small = np.flatnonzero((sizes >= 5) & (sizes <= 100)) + 1
    if len(small) == 0:
        return []
    cents = np.array(ndi.center_of_mass(np.ones_like(lab), lab, small)).astype(int)
    H, W = gt.shape
    score_map = (np.isin(lab, small)).astype(np.float32) if rule == "density" else (ref != met).astype(np.float32)
    integ = score_map.cumsum(0).cumsum(1)
    half = size // 2
    cands = []
    for cy, cx in cents:
        y0 = int(np.clip(cy - half, 0, max(H - size, 0))); x0 = int(np.clip(cx - half, 0, max(W - size, 0)))
        y1, x1 = min(y0 + size, H) - 1, min(x0 + size, W) - 1
        s = integ[y1, x1] - (integ[y0 - 1, x1] if y0 else 0) - (integ[y1, x0 - 1] if x0 else 0) \
            + (integ[y0 - 1, x0 - 1] if y0 and x0 else 0)
        cands.append((s, y0, x0))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen = []
    for s, y0, x0 in cands:      # non-overlapping, greedy
        if all(abs(y0 - b) >= size or abs(x0 - c) >= size for _, b, c in chosen):
            chosen.append((s, y0, x0))
        if len(chosen) == n:
            break
    return [(y0, x0) for _, y0, x0 in chosen]


def select_stems(a):
    ref = pd.read_csv(Path(a.ref_results) / "per_image.csv")
    met = pd.read_csv(Path(a.method_results) / "per_image.csv").set_index("filename").loc[ref["filename"]].reset_index()
    d = M.image_miou_present(M.conf_from_rows(met, "cn_")) - M.image_miou_present(M.conf_from_rows(ref, "cn_"))
    order = np.argsort(d)
    if a.select == "gain":
        idx = order[::-1][:a.n]
    elif a.select == "loss":
        idx = order[:a.n]
    else:
        mid = len(order) // 2
        idx = order[max(mid - a.n // 2, 0): max(mid - a.n // 2, 0) + a.n]
    return [Path(ref["filename"][i]).stem for i in idx], {Path(ref["filename"][i]).stem: float(d[i]) for i in idx}


def draw(stem, a, single, fig_path):
    img, gt, ref, met = load_case(stem, a.ref_cache, a.method_cache)
    err = error_map(gt, ref, met, single)
    crops = pick_crops(gt, ref, met, a.crop_class, a.n_crops, a.crop, a.crop_rule)
    rot = lambda x: np.rot90(x)   # noqa: E731  (blade axis horizontal)
    cols = [("Image", rot(img), None), ("Ground truth", rot(gt), CMAP_CLS), (a.ref_label, rot(ref), CMAP_CLS)]
    if not single:
        cols.append((a.method_label, rot(met), CMAP_CLS))
    cols.append(("Errors" if single else f"Errors: {a.method_label} vs {a.ref_label}", rot(err), CMAP_ERR))
    H, W = gt.shape
    nrow_crop = len(crops)
    fw, lm, rm = 7.0, 0.03, 0.99
    aw = fw * (rm - lm)                       # axes width (in)
    strip_h = aw * W / H                      # rotated strip height at full axes width
    title_h = 0.22
    crop_h = nrow_crop * (aw / len(cols)) * 1.05 + (title_h if nrow_crop else 0)
    legend_h, sup_h = 0.45, 0.25
    fh = len(cols) * (strip_h + title_h) + crop_h + legend_h + sup_h
    fig = plt.figure(figsize=(fw, fh), dpi=300)
    fig.subplots_adjust(left=lm, right=rm, top=1 - sup_h / fh, bottom=legend_h / fh)
    gs = fig.add_gridspec(len(cols) + (1 if nrow_crop else 0), 1,
                          height_ratios=[strip_h + title_h] * len(cols) + ([crop_h] if nrow_crop else []), hspace=0.0)
    for i, (title, arr, cmap) in enumerate(cols):
        ax = fig.add_subplot(gs[i])
        if cmap is None:
            ax.imshow(arr, interpolation="lanczos")
        else:
            ax.imshow(arr, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
        ax.set_title(title, fontsize=7, loc="left", color=TEXT, pad=2)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            for j, (y0, x0) in enumerate(crops):   # crop boxes in rotated coordinates: (row, col) -> (W-1-col, row)
                ax.add_patch(Rectangle((y0, W - x0 - a.crop), a.crop, a.crop, fill=False, lw=0.8, ec=TEXT))
                ax.text(y0 + a.crop + 8, W - x0 - a.crop, str(j + 1), fontsize=6, color=TEXT, va="top")
    if nrow_crop:
        sub = gs[len(cols)].subgridspec(nrow_crop, len(cols), wspace=0.06, hspace=0.08)
        for r, (y0, x0) in enumerate(crops):
            for c, (title, _, cmap) in enumerate(cols):
                full = [img, gt, ref] + ([] if single else [met]) + [err]
                arr = np.rot90(full[c][y0:y0 + a.crop, x0:x0 + a.crop])   # same orientation as the strips
                ax = fig.add_subplot(sub[r, c])
                if cmap is None:
                    ax.imshow(arr, interpolation="nearest")
                else:
                    ax.imshow(arr, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4); s.set_color("#999999")
                if c == 0:
                    ax.set_ylabel(f"Crop {r + 1}", fontsize=6, color=TEXT)
                if r == 0:
                    ax.set_title(title if c < len(cols) - 1 else "Errors", fontsize=6, color=TEXT, pad=2)
    handles = [Patch(fc=CLASS_COLORS[i], ec="#999999", lw=0.4, label=CLASS_LABELS[i]) for i in range(4)]
    eidx = [0, 3] if single else [0, 1, 2, 3]
    handles += [Patch(fc=ERR_COLORS[i], ec="#999999", lw=0.4, label=("Correct" if single and i == 0 else
                                                                       "Wrong" if single else ERR_LABELS[i])) for i in eidx]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"{stem} ({W}×{H} px, shown rotated 90°)", fontsize=7, color=TEXT, x=lm, ha="left", y=1 - 0.05 / fh)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return crops, (H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-cache", default="hires_native")
    ap.add_argument("--ref-label", default="High-res")
    ap.add_argument("--method-cache", required=True)
    ap.add_argument("--method-label", default="Method")
    ap.add_argument("--stems", nargs="*")
    ap.add_argument("--select", choices=["gain", "loss", "median"])
    ap.add_argument("--ref-results"); ap.add_argument("--method-results")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--crop-class", type=int, default=3, choices=[2, 3])
    ap.add_argument("--crop-rule", default="density", choices=["density", "diff"])
    ap.add_argument("--n-crops", type=int, default=3)
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--cache-root", default=str(cache_io.CACHE))
    ap.add_argument("--out", required=True, help="output path stem (.png/.pdf); one file per image: <out>_<stem>.png")
    a = ap.parse_args()
    cache_io.CACHE = Path(a.cache_root)
    single = a.method_cache == a.ref_cache
    deltas = {}
    if a.select:
        stems, deltas = select_stems(a)
    else:
        stems = a.stems
    assert stems, "give --stems or --select"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cap = [f"Qualitative examples (illustrations, not evidence). Reference: {a.ref_label} [{a.ref_cache}]; "
           f"method: {a.method_label} [{a.method_cache}].",
           f"Image selection: {('--select ' + a.select + ' by per-image mIoU delta (method - ref) on val') if a.select else 'given stems'}.",
           f"Crops: {a.n_crops} non-overlapping {a.crop}x{a.crop} native-px windows centred on GT "
           f"{CLASS_LABELS[a.crop_class].lower()} components of 5-100 px, ranked by '{a.crop_rule}'"
           + (" (selected FOR method/reference disagreement)" if a.crop_rule == "diff" else " (method-agnostic)") + "."]
    for stem in stems:
        p = out.with_name(f"{out.stem}_{stem}{out.suffix or '.png'}")
        crops, hw = draw(stem, a, single, p)
        cap.append(f"{p.name}: {stem} {hw[1]}x{hw[0]} px" + (f", image mIoU delta {100 * deltas[stem]:+.2f} pp" if stem in deltas else "")
                   + f"; crops (y0,x0) {crops}")
        print("wrote", p)
    out.with_suffix(".caption.txt").write_text("\n".join(cap) + "\n")


if __name__ == "__main__":
    main()
