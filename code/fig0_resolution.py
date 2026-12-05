"""Figure 0: resolution diagnosis (masks + image only, no model).

Panels: (a) one val strip at TRUE aspect ratio (image, GT); (b) the same strip after the conventional 512x512 resize
(image PIL BILINEAR, mask NEAREST, exactly as train_unet.EelgrassDataset); (c) zoomed native crop: GT vs the
"perfect 512 prediction" round trip = GT -> NEAREST 512 (the 512 model's training target) -> one-hot bilinear
upsample to native (align_corners=False, the harness rule) -> argmax, and the pixels that change.
Annotations (computed, this image): round-trip mIoU vs native GT, epi 5-25 px component recall, compression factors.

python fig0_resolution.py --stem A15_blade03_2026-07-02 --out /scratch/users/pavijain/cs230_final/figures/fig0_resolution
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from models_registry import EEL  # noqa: E402
from make_qual_figure import CLASS_COLORS, CLASS_LABELS, TEXT, pick_crops  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
CMAP = ListedColormap(CLASS_COLORS)
CHANGE = ListedColormap(["#f0f0f0", "#ec4647"])


def round_trip(gt):
    H, W = gt.shape
    g512 = M.nearest512(gt)
    oh = F.one_hot(torch.from_numpy(g512), 4).permute(2, 0, 1).float()[None]
    up = F.interpolate(oh, size=(H, W), mode="bilinear", align_corners=False)[0]
    return g512, up.argmax(0).numpy()


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color("#999999")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="A15_blade03_2026-07-02")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--out", default="/scratch/users/pavijain/cs230_final/figures/fig0_resolution")
    a = ap.parse_args()
    with Image.open(EEL / "images" / f"{a.stem}.png") as im:
        rgb = im.convert("RGB")
        img = np.asarray(rgb)
        img512 = np.asarray(rgb.resize((512, 512), Image.Resampling.BILINEAR))
    with Image.open(EEL / "masks" / f"{a.stem}_mask.tif") as im:
        gt = np.asarray(im, dtype=np.int64)
    H, W = gt.shape
    g512, rt = round_trip(gt)
    m = M.from_confusion(M.confusion(rt, gt))
    lab, k = ndi.label(gt == 3, structure=np.ones((3, 3), bool))
    sz = np.bincount(lab.ravel(), minlength=k + 1)[1:]
    cor = np.bincount(lab.ravel(), weights=(rt == 3).ravel(), minlength=k + 1)[1:]
    sel = (sz >= 5) & (sz <= 25)
    rec_small = float((cor[sel] / sz[sel]).mean()) if sel.any() else float("nan")
    det_small = float(((cor[sel] / sz[sel]) >= 0.5).mean()) if sel.any() else float("nan")
    (y0, x0), = pick_crops(gt, gt, gt, 3, 1, a.crop, "density")
    print(f"{a.stem} {W}x{H}: round-trip mIoU {m['miou']:.4f} IoU {np.round(m['iou'], 4)}; epi 5-25px comps n={sel.sum()} "
          f"recall {rec_small:.3f} det {det_small:.3f}; crop y0={y0} x0={x0}")

    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.55, 3.2], wspace=0.12, left=0.01, right=0.99, top=0.83, bottom=0.1)
    # (a) true-aspect strips
    ga = gs[0].subgridspec(1, 2, wspace=0.15)
    heads = {}
    for j, (arr, cm, t) in enumerate([(img, None, "Image"), (gt, CMAP, "Labels")]):
        ax = fig.add_subplot(ga[j])
        heads.setdefault("a", ax)
        ax.imshow(arr, cmap=cm, vmin=-0.5 if cm else None, vmax=3.5 if cm else None,
                  interpolation="nearest" if cm else "lanczos", aspect="equal")
        ax.add_patch(Rectangle((x0, y0), a.crop, a.crop, fill=False, ec=TEXT, lw=0.7))
        ax.set_title(t, fontsize=6.5, color=TEXT, pad=2)
        clean(ax)

    # (b) 512 squash
    gb = gs[1].subgridspec(2, 1, hspace=0.18)
    for j, (arr, cm, t) in enumerate([(img512, None, "Image, 512×512 (bilinear)"), (g512, CMAP, "Labels, 512×512 (nearest)")]):
        ax = fig.add_subplot(gb[j])
        heads.setdefault("b", ax)
        ax.imshow(arr, cmap=cm, vmin=-0.5 if cm else None, vmax=3.5 if cm else None, interpolation="nearest")
        ax.set_title(t, fontsize=6.5, color=TEXT, pad=2)
        clean(ax)

    # (c) crops
    gc = gs[2].subgridspec(2, 2, hspace=0.18, wspace=0.08)
    sl = (slice(y0, y0 + a.crop), slice(x0, x0 + a.crop))
    panels = [(img[sl], None, f"Image crop ({a.crop}×{a.crop} native px)"), (gt[sl], CMAP, "Native labels"),
              (rt[sl], CMAP, "Best possible 512 output, upsampled"), ((rt != gt)[sl].astype(int), CHANGE,
                                                                   "Pixels changed by the round trip")]
    for j, (arr, cm, t) in enumerate(panels):
        ax = fig.add_subplot(gc[j // 2, j % 2])
        heads.setdefault("c", ax)
        if cm is CHANGE:
            ax.imshow(arr, cmap=cm, vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(arr, cmap=cm, vmin=-0.5 if cm else None, vmax=3.5 if cm else None, interpolation="nearest")
        ax.set_title(t, fontsize=6.5, color=TEXT, pad=2)
        clean(ax)
    hdr = {"a": f"(a) Native, true aspect\n{W}×{H} px",
           "b": f"(b) 512×512 resize\nrows ÷{H / 512:.1f}, columns ÷{W / 512:.1f}",
           "c": f"(c) Round trip native → 512 → native, no model\nthis image: mIoU {100 * m['miou']:.1f}%, "
                f"epi 5–25 px component recall {100 * rec_small:.0f}% (n={int(sel.sum())})"}
    for k_, t in hdr.items():
        fig.text(heads[k_].get_position().x0, 0.975, t, fontsize=7.5, color=TEXT, va="top", ha="left", weight="bold"
                 if False else "normal")
    handles = [Patch(fc=CLASS_COLORS[i], ec="#999999", lw=0.4, label=CLASS_LABELS[i]) for i in range(4)]
    handles.append(Patch(fc="#ec4647", ec="#999999", lw=0.4, label="Changed by round trip"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.5, frameon=False, bbox_to_anchor=(0.6, 0.01))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    cap = (f"Figure 0. Resolution diagnosis on val image {a.stem} ({W}×{H} px). (a) The strip at its true aspect ratio. "
           f"(b) The conventional 512×512 resize used by the 512 pipeline compresses rows {H / 512:.1f}× and columns "
           f"{W / 512:.1f}× (median vertical compression over all 551 images: 12.8×). (c) Even a PERFECT 512 model (its "
           f"output equal to the NEAREST-downsampled training labels), upsampled back to native resolution with the "
           f"harness' bilinear rule, scores only {100 * m['miou']:.1f}% mIoU on this image and recovers "
           f"{100 * rec_small:.0f}% of pixels of 5–25 px epiphyte components (n={int(sel.sum())}); red = pixels whose "
           f"label changes. Masks only, no model. The crop is the {a.crop}×{a.crop} window with the most 5–100 px "
           f"epiphyte components (box in a). Single image: illustrative; the val-wide ceiling is adversary-a's analysis.")
    out.with_suffix(".caption.txt").write_text(cap + "\n")
    print("wrote", out.with_suffix(".pdf"), out.with_suffix(".png"))


if __name__ == "__main__":
    main()
