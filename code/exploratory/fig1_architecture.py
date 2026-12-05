"""Figure 1 (FIG1_SPEC.md): frozen native U-Net + refinement-head insertion points. Schematic; tensor sizes are labels,
not to scale, except the input strip (true aspect ratio) and its 512x512 resize (same pixel scale).

python fig1_architecture.py [--stem A15_blade03_2026-07-02] [--pred-cache hires_native] --out <path stem>
If the prediction cache is missing, the output overlay shows the GROUND-TRUTH labels and the caption says so.
Head colours (validated all-pairs with the dataviz validator, CVD dE >= 8.4, normal >= 19.6; A2' orange is
distinct from the epiphyte class orange, CVD dE 11.5): A1 teal #00a08a, A2' orange #d9480f, A3 purple #b5409f,
A5 blue #2a6fdb. Frozen backbone grey.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle, Arc, Patch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cache_io  # noqa: E402
from models_registry import EEL  # noqa: E402
from make_qual_figure import CLASS_COLORS, CLASS_LABELS  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42, "svg.fonttype": "none"})
HEAD = {"A1": "#00a08a", "A2": "#d9480f", "A3": "#b5409f", "A5": "#2a6fdb"}
GREY, GREY_D, TEXT, TEXT2 = "#bdbdbd", "#7a7a7a", "#191919", "#555555"
W_U, H_U = 148.0, 80.0     # canvas units (20 units / inch)


def box(ax, x, y, w, h, fc, ec, lw=0.6, alpha=1.0, z=2, r=0.6, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, alpha=alpha,
                       zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=GREY_D, lw=0.6, ls="-", rad=0.0, z=1, head=4):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={head * 0.12},head_width={head * 0.07}",
                        connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, ls=ls, zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def padlock(ax, x, y, s=2.2):
    ax.add_patch(Rectangle((x, y), s, s * 0.8, fc=GREY_D, ec="none", zorder=5))
    ax.add_patch(Arc((x + s / 2, y + s * 0.8), s * 0.7, s * 1.1, theta1=0, theta2=180, ec=GREY_D, lw=0.9, zorder=5))


def badge(ax, x, y, color):
    ax.add_patch(Circle((x, y), 1.15, fc="white", ec=color, lw=0.8, zorder=6))
    ax.text(x, y, "0", ha="center", va="center", fontsize=5.5, color=color, zorder=7, weight="bold")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="A15_blade03_2026-07-02")
    ap.add_argument("--pred-cache", default="hires_native")
    ap.add_argument("--native-miou", default="0.8242")
    ap.add_argument("--out", default="/scratch/users/pavijain/cs230_final/figures/fig1_architecture")
    a = ap.parse_args()

    with Image.open(EEL / "images" / f"{a.stem}.png") as im:
        rgb = im.convert("RGB"); img = np.asarray(rgb)
        img512 = np.asarray(rgb.resize((512, 512), Image.Resampling.BILINEAR))
    with Image.open(EEL / "masks" / f"{a.stem}_mask.tif") as im:
        gt = np.asarray(im, dtype=np.int64)
    H, W = gt.shape
    try:
        pred = cache_io.load_probs(a.pred_cache, a.stem, H, W).argmax(0); pred_src = f"prediction ({a.pred_cache})"
    except Exception:
        pred = gt; pred_src = "PLACEHOLDER: ground-truth labels (high-res cache not yet available)"

    fig = plt.figure(figsize=(W_U / 20, H_U / 20))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_U); ax.set_ylim(0, H_U); ax.axis("off")

    # ---------------- (a) input strip, true aspect + 512 square at the same pixel scale
    sy0, sy1 = 9.0, 71.0
    sh = sy1 - sy0; sw = sh * W / H; sx0 = 6.0
    ax.imshow(img, extent=(sx0, sx0 + sw, sy0, sy1), interpolation="lanczos", zorder=2)
    ax.add_patch(Rectangle((sx0, sy0), sw, sh, fill=False, ec=GREY_D, lw=0.4, zorder=3))
    q = sh * 512 / H
    qx, qy = sx0 + sw + 2.0, sy0
    ax.imshow(img512, extent=(qx, qx + q, qy, qy + q), alpha=0.55, zorder=2)
    ax.add_patch(Rectangle((qx, qy), q, q, fill=False, ec=GREY_D, lw=0.4, ls=(0, (2, 1)), zorder=3))
    ax.text(qx, qy + q + 1.0, "conventional\nresize 512×512:\n12.8× vertical\ncompression\n(median)", fontsize=5.5,
            color=TEXT2, va="bottom", ha="left")
    ax.text(sx0 + sw / 2, sy0 - 1.2, f"x: native\n{W}×{H} px", fontsize=6, ha="center", va="top", color=TEXT)
    # A5 full-image pooling bracket
    bx = sx0 - 1.6
    ax.plot([bx + 0.8, bx, bx, bx + 0.8], [sy0, sy0, sy1, sy1], color=HEAD["A5"], lw=0.9, zorder=3)
    ax.text(bx - 0.8, (sy0 + sy1) / 2, "A5: global average pool over the FULL image", rotation=90, fontsize=5.5,
            color=HEAD["A5"], ha="center", va="center")
    ax.text(1.0, H_U - 2.0, "(a)", fontsize=8, weight="bold", color=TEXT, va="top")

    # ---------------- (b) frozen U-Net
    ax.text(24.0, H_U - 2.0, "(b)", fontsize=8, weight="bold", color=TEXT, va="top")
    padlock(ax, 29.0, H_U - 4.6)
    ax.text(32.5, H_U - 3.6, f"FROZEN backbone f$_\\theta$ (native model, val mIoU {a.native_miou})", fontsize=7.5,
            color=TEXT, va="center")
    bw = 5.2
    enc = [("e1", "32, H", 28, 58, 13), ("e2", "64, H/2", 35, 47, 10.5), ("e3", "128, H/4", 42, 37, 8.5),
           ("e4", "256, H/8", 49, 28, 6.5), ("b", "512, H/16", 57, 19.5, 5.5)]
    dec = [("d4", "256, H/8", 65, 28, 6.5), ("d3", "128, H/4", 72, 37, 8.5), ("d2", "64, H/2", 79, 47, 10.5),
           ("d1", "32, H", 86, 58, 13)]
    X = lambda x: 26.0 + (x - 28.0) * 0.82   # noqa: E731  (horizontal compression of the U)
    enc = [(n, sz, X(x), y, h) for n, sz, x, y, h in enc]
    dec = [(n, sz, X(x), y, h) for n, sz, x, y, h in dec]
    ZX = X(93.0)
    pos = {}

    def draw_unet(dx, dy, alpha, label=None, color=None):
        for name, size, x, y, h in enc + dec:
            box(ax, x + dx, y + dy, bw, h, fc=GREY if alpha == 1 else "white", ec=GREY_D if alpha == 1 else color,
                lw=0.5, alpha=alpha, z=1 if alpha < 1 else 3)
        box(ax, ZX + dx, 58 + dy, 3.2, 13, fc=GREY if alpha == 1 else "white", ec=GREY_D if alpha == 1 else color,
            lw=0.5, alpha=alpha, z=1 if alpha < 1 else 3)
        if label:
            ax.text(pos_e1x + dx - 0.3, 71.2 + dy, label, fontsize=5.5, color=color, ha="right", va="bottom", alpha=0.9)

    pos_e1x = enc[0][2]
    draw_unet(3.0, 3.0, 0.45, "×1.25", HEAD["A2"])
    draw_unet(1.5, 1.5, 0.6, "×0.75", HEAD["A2"])
    draw_unet(0, 0, 1)
    for name, size, x, y, h in enc + dec:
        pos[name] = (x, y, h)
        ax.text(x + bw / 2, y + h / 2, name, ha="center", va="center", fontsize=6.5, color=TEXT, zorder=4)
        ax.text(x + bw / 2, y - 0.8, size, ha="center", va="top", fontsize=5, color=TEXT2, zorder=4)
    pos["z"] = (ZX, 58, 13)
    ax.text(ZX + 1.6, 64.5, "z", ha="center", va="center", fontsize=6.5, color=TEXT, zorder=4)
    ax.text(ZX + 1.6, 57.2, "4, H", ha="center", va="top", fontsize=5, color=TEXT2, zorder=4)
    seq = [n for n, *_ in enc + dec]
    for n0, n1 in zip(seq[:-1], seq[1:]):
        x0, y0, h0 = pos[n0]; x1, y1, h1 = pos[n1]
        arrow(ax, (x0 + bw, y0 + h0 / 2), (x1, y1 + h1 / 2), color=GREY_D, lw=0.5, z=4, head=3)
    arrow(ax, (pos["d1"][0] + bw, 64.5), (ZX, 64.5), color=GREY_D, lw=0.5, z=4, head=3)
    ax.text(ZX + 1.6, 72.6, "1×1 conv", fontsize=4.8, color=TEXT2, ha="center")
    for e, d in (("e1", "d1"), ("e2", "d2"), ("e3", "d3"), ("e4", "d4")):
        x0, y0, h0 = pos[e]; x1, y1, h1 = pos[d]
        ax.plot([x0 + bw, x1], [y0 + h0 * 0.8, y1 + h1 * 0.8], color=GREY_D, lw=0.4, ls=(0, (2, 1.5)), zorder=2)
    arrow(ax, (sx0 + sw + 0.4, 64.5), (pos_e1x, 64.5), color=GREY_D, lw=0.6, z=4)

    # ---------------- (c) heads
    ax.text(90.0, H_U - 2.0, "(c)", fontsize=8, weight="bold", color=TEXT, va="top")
    hx, hw = 90.0, 52.0
    heads = [
        ("A1", "A1  colour residual  [config PENDING]", 62.0,
         ["reads x, d1, z", "local colour/texture stats → conv stack → Δ", "+Δ to all 4 logits"]),
        ("A2", "A2′  input-scale attention", 45.5,
         ["z$_s$, d1$_s$ at ×0.75, ×1, ×1.25 → resample to H×W", "shared scorer 3×3, 36→16→1 → softmax α$_s$",
          "z′ = z$_1$ + λ(Σ$_s$ α$_s$ z$_s$ − z$_1$)", "5,220 params; 3 backbone passes"]),
        ("A3", "A3  thin-structure branch", 30.5,
         ["reads x, e1, d1 (+ z into the gate)", "1×1 stem → 4 residual dilated 3×3 blocks (d=1,2,4,8),",
          "32 ch, no downsampling, RF 31 px → Δ (2 ch), γ = σ(·)", "edits ONLY classes 2, 3 · 39,271 params"]),
        ("A5", "A5  global context  [gate PENDING]", 15.0,
         ["GAP(b) (512) ⊕ mean softmax(z) (4) → g (516)", "→ train-set standardise → MLP → 64",
          "β (4) → z;  FiLM (γ, δ) → d̃1 = d1⊙(1+γ)+δ", "local conv on [d̃1, z] → Δ · 48,040 params"]),
    ]
    hbox = {}
    for key, title, y, lines in heads:
        hh = 3.2 + 2.55 * len(lines)
        box(ax, hx, y, hw, hh, fc="white", ec=HEAD[key], lw=1.0, z=3)
        ax.add_patch(Rectangle((hx, y), 0.9, hh, fc=HEAD[key], ec="none", zorder=4))
        ax.text(hx + 1.8, y + hh - 1.1, title, fontsize=6.3, color=HEAD[key], va="top", weight="bold", zorder=5)
        for i, t in enumerate(lines):
            ax.text(hx + 1.8, y + hh - 3.6 - 2.55 * i, t, fontsize=5.2, color=TEXT, va="top", zorder=5)
        hbox[key] = (y, hh)
        badge(ax, hx + hw, y + hh / 2, HEAD[key])
    # A3 class swatches (classes 2 and 3 only)
    y3, h3 = hbox["A3"]
    for i, c in enumerate((2, 3)):
        ax.add_patch(Rectangle((hx + hw - 7.5 + i * 2.6, y3 + 0.6), 2.2, 1.6, fc=CLASS_COLORS[c], ec="none", zorder=5))
    # dashed taps from backbone tensors to heads
    def tap(src, key, rad=0.0, end_dy=0.0):
        x, y, h = pos[src]
        yk, hk = hbox[key]
        arrow(ax, (x + bw / 2, y + h if src not in ("b",) else y), (hx, yk + hk / 2 + end_dy), color=HEAD[key],
              lw=0.7, ls=(0, (3, 2)), rad=rad, z=2, head=3.5)
    tap("d1", "A1", rad=-0.25, end_dy=1.5); tap("z", "A1", rad=-0.1, end_dy=-1.0)
    tap("z", "A2", rad=0.15)
    tap("e1", "A3", rad=-0.22, end_dy=1.5); tap("d1", "A3", rad=0.25, end_dy=-1.0)
    tap("b", "A5", rad=0.25, end_dy=1.0); tap("z", "A5", rad=0.35, end_dy=-1.5)

    # ---------------- output box with prediction overlay (rotated strip)
    oy, oh = 1.0, 11.5
    box(ax, hx, oy, hw, oh, fc="white", ec=TEXT, lw=0.8, z=3)
    ax.text(hx + 1.5, oy + oh - 1.0, "z′ = z + Δ   (frozen z, trainable Δ)", fontsize=6.5, color=TEXT, va="top", zorder=5)
    rot = np.rot90(pred)
    ow = hw - 3.0; oh_img = ow * W / H
    ax.imshow(rot, cmap=ListedColormap(CLASS_COLORS), vmin=-0.5, vmax=3.5, interpolation="nearest",
              extent=(hx + 1.5, hx + 1.5 + ow, oy + 1.0, oy + 1.0 + oh_img), zorder=4)
    busx = hx + hw + 2.6           # residual bus: every head's Δ is added to z
    for key in HEAD:
        y, hh = hbox[key]
        ax.plot([hx + hw + 1.15, busx], [y + hh / 2] * 2, color=HEAD[key], lw=0.8, zorder=2)
    ax.plot([busx, busx], [hbox["A1"][0] + hbox["A1"][1] / 2, oy + oh / 2], color=GREY_D, lw=0.6, zorder=1)
    arrow(ax, (busx, oy + oh / 2), (hx + hw + 0.1, oy + oh / 2), color=GREY_D, lw=0.6, z=4, head=3)
    ax.text(busx + 0.4, oy + oh / 2 + 1.2, "+Δ", fontsize=5.5, color=TEXT2, ha="left")
    # zero-init note
    ax.text(hx + hw / 2, 13.6, "(0) = zero-initialised output: z′ = z exactly at step 0", fontsize=5.3, color=TEXT2,
            ha="center", va="center")

    # ---------------- inset: matched controls
    ix, iy, iw, ih = 24.0, 1.0, 42.0, 13.0
    box(ax, ix, iy, iw, ih, fc="#f7f7f7", ec=GREY_D, lw=0.5, z=3)
    ctrl = ["Matched controls", "K1  logit bias (3 params)", "K2  retrain final 1×1 conv (132 params)",
            "K3-in(X)  plain head with X's inputs, ±10% params", "K$_{EM}$  per-image EM prior adjustment",
            "uniform scale average (for A2′)"]
    for i, t in enumerate(ctrl):
        ax.text(ix + 1.2, iy + ih - 1.0 - 2.0 * i, t, fontsize=5.6 if i else 6.2, color=TEXT, va="top",
                weight="bold" if i == 0 else "normal", zorder=5)
    # class legend
    lx = 69.0
    for i in range(4):
        ax.add_patch(Rectangle((lx, 10.5 - 2.4 * i), 2.0, 1.6, fc=CLASS_COLORS[i], ec="#999999", lw=0.3, zorder=5))
        ax.text(lx + 2.8, 11.3 - 2.4 * i, f"{i}  {CLASS_LABELS[i]}", fontsize=5.5, color=TEXT, va="center")
    ax.text(lx, 13.6, "Classes", fontsize=6, color=TEXT, weight="bold", va="center")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf")); fig.savefig(out.with_suffix(".png"), dpi=300)
    cap = ("Figure 1. Frozen native-resolution U-Net (grey) and the four trainable refinement heads (colour), each reading a "
           "different part of the backbone: native colour (A1), predictions at three input scales (A2′), a full-resolution "
           "dilated branch editing only the rare-class logits (A3), and an image-level descriptor pooled over the whole "
           "blade (A5). All heads add a zero-initialised residual to the frozen logits, so training starts exactly at the "
           "native model. Each head is compared against matched controls (inset). Input shown at its true aspect ratio; a "
           "512×512 resize would compress it 12.8× vertically (median over all 551 images). "
           f"[Render notes: input {a.stem} ({W}×{H}); output overlay = {pred_src}; A1 configuration PENDING; "
           "A5 trained only if its gate passes. Tensor sizes are labels, not to scale.]")
    out.with_suffix(".caption.txt").write_text(cap + "\n")
    print("wrote", out.with_suffix(".pdf"), "| overlay:", pred_src)


if __name__ == "__main__":
    main()
