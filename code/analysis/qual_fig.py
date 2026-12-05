"""Qualitative figure K0 vs fine-tuned (Amendment 8 primary = LAST checkpoint). CPU, one image at a time.

python code/analysis/qual_fig.py --run ft_R600_s1 [--label "Fine-tuned (R, 600 steps, seed 1)"]

PRE-STATED SELECTION RULES (method-agnostic; written into the caption):
  Images: among val-94 images with GT algae > 0 px (GT counts from the K0 step-0 confusions = mask pixel counts),
    sorted by (GT algae pixel count, filename); take the nearest-rank 25th, 50th, 75th percentile images.
  Region: full-width window of R = round(1.25 * W) rows maximising the number of GT algae+epi pixels lying in GT
    8-connected components of 5-100 px (thin/small structures); ties -> topmost.
  Zoom: 128x128 window inside the region maximising the same GT count; ties -> topmost/leftmost.
Predictions = argmax of softmax. Sources, in order of preference:
  K0: cache/hires_native (evaluate.py P0 cache, fp16 GPU logits); else CPU fp32 tiled inference of high-res best.pt.
  FT: cache/patch_<run> ONLY if summary best_step == last_step (cache holds best.pt); else CPU fp32 tiled inference of
      runs/<run>/last.pt (primary checkpoint).
  CPU tiled inference: full-width tiles of 1024 rows + 192-row context margins, padded to /16. The source used is
  recorded in the caption (CPU fp32 vs GPU fp16 argmax can differ on a few near-tie pixels).
"""
import argparse
import json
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

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import cache_io  # noqa: E402

EEL = Path.home() / "eelgrass-unet"
sys.path.insert(0, str(EEL))
SCR = Path("/scratch/users/pavijain/cs230_final")
K0_CKPT = EEL / "unet_higher_resolution_model" / "best.pt"
FIG = CODE.parent / "figures"
CLASS_COLORS = ["#2e8b3a", "#d9d9d9", "#8a3324", "#f59a23"]
CLASS_LABELS = ["Healthy blade", "Background", "Algae", "Other epiphyte"]
ERR_COLORS = ["#f0f0f0", "#6b6b6b", "#257de0", "#ec4647"]
ERR_LABELS = ["Both correct", "Both wrong", "Fixed by fine-tuning", "Broken by fine-tuning"]
CM_CLS, CM_ERR = ListedColormap(CLASS_COLORS), ListedColormap(ERR_COLORS)
TEXT = "#191919"
ZOOM = 128


def load_img_gt(stem):
    with Image.open(EEL / "images" / f"{stem}.png") as im:
        img = np.asarray(im.convert("RGB"))
    with Image.open(EEL / "masks" / f"{stem}_mask.tif") as im:
        gt = np.asarray(im).astype(np.int64)
    return img, gt


_models = {}


def get_model(ckpt):
    if ckpt not in _models:
        from train_unet import UNet
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        m = UNet(4, 32)
        m.load_state_dict(sd, strict=True)
        _models.clear()
        _models[ckpt] = m.eval()
    return _models[ckpt]


@torch.no_grad()
def cpu_pred(ckpt, img, tile=1024, ctx=192):
    model = get_model(ckpt)
    torch.set_num_threads(4)
    H, W = img.shape[:2]
    out = np.zeros((H, W), np.uint8)
    for y0 in range(0, H, tile):
        y1 = min(y0 + tile, H)
        a, b = max(0, y0 - ctx), min(H, y1 + ctx)
        x = torch.from_numpy(np.ascontiguousarray(img[a:b])).permute(2, 0, 1)[None].float().div_(255.0)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
        lg = model(x)[0, :, :h, :w]
        out[y0:y1] = lg.argmax(0)[y0 - a:y1 - a].numpy().astype(np.uint8)
        del lg, x
    return out


def pred_from_cache(tag, stem, H, W):
    d = SCR / "cache" / tag
    if not any((d / f"{stem}{s}").exists() for s in ("_logits.npy", ".npy", ".npz")):
        return None
    return cache_io.load_probs(tag, stem, H, W).argmax(0).astype(np.uint8)


def small_struct_map(gt):
    m = np.zeros(gt.shape, np.float64)
    for c in (2, 3):
        lab, k = ndi.label(gt == c, structure=np.ones((3, 3), bool))
        if k:
            sz = np.bincount(lab.ravel())
            ok = (sz >= 5) & (sz <= 100); ok[0] = False
            m += ok[lab]
    return m


def best_window(score, h, w):
    """Top-left (y, x) of the h x w window with max sum; ties -> smallest y then x."""
    I = np.pad(score.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = score.shape
    h, w = min(h, H), min(w, W)
    s = I[h:, w:] - I[:-h, w:] - I[h:, :-w] + I[:-h, :-w]
    y, x = np.unravel_index(np.argmax(s), s.shape)     # argmax returns first max in C order
    return int(y), int(x)


def select_images(conf_k0, fns):
    algae = conf_k0[:, 2, :].sum(1)
    idx = [i for i in np.lexsort((np.array(fns), algae)) if algae[i] > 0]
    n = len(idx)
    picks = []
    for q in (25, 50, 75):
        r = int(np.ceil(q / 100 * n)) - 1                       # nearest-rank percentile
        picks.append((q, Path(fns[idx[r]]).stem, int(algae[idx[r]])))
    return picks, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ft_R600_s1")
    ap.add_argument("--label", default=None)
    ap.add_argument("--k0-cache", default="hires_native")
    ap.add_argument("--force-cpu", action="store_true", help="ignore caches; CPU inference for both models")
    ap.add_argument("--out", default=str(FIG / "fig_qual"))
    a = ap.parse_args()
    rdir = SCR / "runs" / a.run
    summ = json.loads((rdir / "summary.json").read_text())
    z = np.load(rdir / "val_per_image_confusion.npz")
    fns = [str(f) for f in z["filenames"]]
    picks, n_alg = select_images(z["step0"], fns)
    label = a.label or f"Fine-tuned ({a.run}, step {summ['last_step']})"
    ft_cache_ok = summ.get("best_step") == summ.get("last_step") and not a.force_cpu
    ft_ckpt = rdir / "last.pt"

    cases, src = [], {}
    for q, stem, npx in picks:
        img, gt = load_img_gt(stem)
        H, W = gt.shape
        k0 = None if a.force_cpu else pred_from_cache(a.k0_cache, stem, H, W)
        src.setdefault("K0", set()).add(f"cache/{a.k0_cache}" if k0 is not None else "CPU fp32 tiled, best.pt")
        if k0 is None:
            k0 = cpu_pred(K0_CKPT, img)
        ft = pred_from_cache(f"patch_{a.run}", stem, H, W) if ft_cache_ok else None
        src.setdefault("FT", set()).add(f"cache/patch_{a.run} (best_step == last_step == {summ['last_step']})"
                                        if ft is not None else f"CPU fp32 tiled, runs/{a.run}/last.pt")
        if ft is None:
            ft = cpu_pred(ft_ckpt, img)
        # sanity: per-image confusion of the shown predictions vs the stored ones (cache/CPU vs GPU eval)
        def conf(p):
            return np.bincount(4 * gt.ravel() + p.ravel().astype(np.int64), minlength=16).reshape(4, 4)
        i = fns.index(f"{stem}.png")
        k0_agree = 1 - np.abs(conf(k0) - z["step0"][i]).sum() / 2 / gt.size
        ft_agree = 1 - np.abs(conf(ft) - z[f"step{summ['last_step']}"][i]).sum() / 2 / gt.size
        R = min(H, int(round(1.25 * W)))
        score = small_struct_map(gt)
        ry, _ = best_window(score, R, W)
        zy, zx = best_window(score[ry:ry + R], ZOOM, ZOOM)
        sl = (slice(ry, ry + R), slice(0, W))
        cases.append(dict(q=q, stem=stem, npx=npx, H=H, W=W, ry=ry, R=R, zy=zy, zx=zx,
                          img=img[sl].copy(), gt=gt[sl].copy(), k0=k0[sl].copy(), ft=ft[sl].copy(),
                          k0_agree=k0_agree, ft_agree=ft_agree))
        del img, gt, k0, ft, score
        print(f"{stem}: q{q} algae {npx} px, region rows {ry}-{ry + R}, zoom ({zy},{zx}); confusion agreement with "
              f"stored eval K0 {k0_agree:.6f} FT {ft_agree:.6f}", flush=True)

    titles = ["Image", "Ground truth", "K0 (high-res)", label.split(" (")[0], "Errors: FT vs K0"]
    fw = 7.0
    pw = fw / 5
    heights = []
    for c in cases:
        heights += [pw * c["R"] / c["W"], pw]
    fig = plt.figure(figsize=(fw, sum(heights) + 0.35 * len(cases) + 0.6), dpi=300)
    gs = fig.add_gridspec(2 * len(cases), 5, height_ratios=heights, hspace=0.12, wspace=0.04,
                          left=0.06, right=0.99, top=0.97, bottom=0.06)
    for k, c in enumerate(cases):
        err = np.zeros(c["gt"].shape, np.uint8)
        rc, mc = c["k0"] == c["gt"], c["ft"] == c["gt"]
        err[~rc & ~mc] = 1; err[~rc & mc] = 2; err[rc & ~mc] = 3
        panels = [c["img"], c["gt"], c["k0"], c["ft"], err]
        for row in range(2):
            for j, p in enumerate(panels):
                ax = fig.add_subplot(gs[2 * k + row, j])
                if row == 1:
                    p = p[c["zy"]:c["zy"] + ZOOM, c["zx"]:c["zx"] + ZOOM]
                if j == 0:
                    ax.imshow(p, interpolation="nearest" if row else "lanczos", aspect="auto")
                else:
                    ax.imshow(p, cmap=CM_ERR if j == 4 else CM_CLS, vmin=-0.5, vmax=3.5, interpolation="nearest",
                              aspect="auto")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4); s.set_color("#999999")
                if row == 0 and k == 0:
                    ax.set_title(titles[j], fontsize=7, color=TEXT, pad=3)
                if row == 0 and j == 0:
                    ax.add_patch(Rectangle((c["zx"], c["zy"]), ZOOM, ZOOM, fill=False, lw=0.8, ec="#ffffff"))
                    ax.set_ylabel(f"{c['stem'].replace('_2026-07-02', '')}\nalgae q{c['q']}", fontsize=5.5, color=TEXT)
                if row == 1 and j == 0:
                    ax.set_ylabel(f"zoom {ZOOM}×{ZOOM}", fontsize=5.5, color=TEXT)
    handles = [Patch(fc=CLASS_COLORS[i], ec="#999999", lw=0.4, label=CLASS_LABELS[i]) for i in range(4)]
    handles += [Patch(fc=ERR_COLORS[i], ec="#999999", lw=0.4, label=ERR_LABELS[i]) for i in range(4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    cap = [f"Qualitative comparison, val (illustration, not evidence). K0 = high-res model; FT = {label}, run {a.run}, "
           f"PRIMARY (last) checkpoint step {summ['last_step']}.",
           f"Image rule (pre-stated, method-agnostic): among the {n_alg} val images with GT algae > 0, sorted by GT algae "
           f"pixel count, the nearest-rank 25th/50th/75th percentile images: "
           + "; ".join(f"q{c['q']} {c['stem']} ({c['npx']} algae px, {c['W']}x{c['H']})" for c in cases) + ".",
           f"Region rule: full-width window of 1.25*W rows maximising GT algae+epi pixels in 5-100 px components; zoom = "
           f"{ZOOM}x{ZOOM} window inside it maximising the same GT count (white box). Both use GT only.",
           "Error map: light = both correct, dark grey = both wrong, blue = fixed by FT (K0 wrong, FT right), "
           "red = broken by FT.",
           "Prediction sources: K0 " + ", ".join(sorted(src["K0"])) + "; FT " + ", ".join(sorted(src["FT"])) + ".",
           "Agreement of the shown predictions' per-image confusions with the stored GPU eval confusions "
           "(fraction of pixels): " + "; ".join(f"{c['stem']} K0 {c['k0_agree']:.5f}, FT {c['ft_agree']:.5f}" for c in cases),
           "Regions (rows): " + "; ".join(f"{c['stem']} {c['ry']}-{c['ry'] + c['R']}, zoom y{c['ry'] + c['zy']} x{c['zx']}" for c in cases)]
    out.with_suffix(".caption.txt").write_text("\n".join(cap) + "\n")
    print("\n".join(cap))
    print("wrote", out.with_suffix(".png"), out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
