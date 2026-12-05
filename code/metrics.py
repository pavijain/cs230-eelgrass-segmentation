"""Metrics implementing methods/EVAL_PROTOCOL.md v1 + Amendments 1-3 (2026-12-04).

CLASS MAPPING (Amendment 2): 0 healthy blade, 1 background (lightbox), 2 algae, 3 other epiphytes. Blade = {0,2,3}.

Entry points (API kept stable for worker2/worker3):
  confusion(pred, gt)                  -> 4x4 int64, rows = GT, cols = pred
  from_confusion(conf)                 -> dict(iou, dice, miou, mdice, pixel_accuracy); same formulas as train_unet
  image_miou_present(conf)             -> per-image mIoU over classes present in GT or prediction (M8)
  image_metrics(pred_or_prob, gt)      -> (dict of per-image RAW COUNTS, components array [class,size,correct])
  grid512_confusion(pred_native, ...)  -> 4x4 confusion on the 512x512 NEAREST grid (secondary metric, M6)
  aggregate(df, comps)                 -> pooled + mean-per-image summary
  cluster_bootstrap_delta(...)         -> site-stratified paired shoot bootstrap of pooled-metric deltas (M9)
  bootstrap_delta_image_mean(...)      -> same resampling, for the mean-per-image mIoU delta (M10)
  paired_win_loss(...)                 -> per-image paired wins/losses/ties (M8)

Definitions:
- Boundary band (M7): region & ~binary_erosion(region, 3x3 square, iterations=3, border_value=1), so the image frame
  is NOT boundary.  Classes 2,3 primary, class 0 (healthy) secondary.
- BF (M7): 1-px contours (same erosion, 1 iteration). Tolerance: Euclidean distance <= 3 px, implemented as dilation
  with the radius-3 Euclidean disk. This is exactly equivalent to thresholding the EDT at <= 3. Reported pooled and as
  the per-image mean over images where the class appears in GT or prediction.
- Components: GT 8-connected components for classes 2,3. Size bins as in the protocol; <5 px reported as sub-resolvable.
- "hist" extras (reconciliation with milestone 46.4% / 19.5% / 35.4% only): boundary with scipy default cross structure +
  border_value=0 (hist_gtb_*), components with 4-connectivity (components_hist_4conn).
"""
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

N_CLASSES = 4
CLASS_NAMES = ["healthy", "background", "algae", "other_epiphyte"]
BACKGROUND = 1
BLADE_CLASSES = (0, 2, 3)
SIZE_BINS = [(5, 25, "5-25"), (26, 100, "26-100"), (101, 500, "101-500"),
             (501, 2000, "501-2000"), (2001, np.inf, ">2000")]
BOUNDARY_WIDTH = 3   # px, native
BF_TOL = 3           # px, native
BOUNDARY_CLASSES = (0, 2, 3)   # 2,3 primary; 0 secondary
COMPONENT_CLASSES = (2, 3)
BF_CLASSES = (2, 3)
EIGHT = np.ones((3, 3), dtype=bool)
SQUARE = np.ones((3, 3), dtype=bool)
BOOT_SEED = 20261204


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


DISK_BF = _disk(BF_TOL)


def to_pred(pred_or_prob):
    """Accepts int label map [H,W] or prob/logit array [C,H,W] (numpy or torch)."""
    a = pred_or_prob
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu()
        a = a.argmax(0).numpy() if a.ndim == 3 else a.numpy()
    elif a.ndim == 3:
        a = a.argmax(0)
    return a.astype(np.int64)


def confusion(pred, gt, n=N_CLASSES):
    pred = np.asarray(pred); gt = np.asarray(gt)
    valid = (gt >= 0) & (gt < n)
    idx = n * gt[valid].astype(np.int64) + pred[valid].astype(np.int64)
    return np.bincount(idx, minlength=n * n).reshape(n, n)


def from_confusion(conf):
    """Same formulas as train_unet.metrics_from_confusion. conf: [...,4,4] (GT rows, pred cols)."""
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    t = conf.sum(-1)
    p = conf.sum(-2)
    iou = tp / np.maximum(t + p - tp, 1)
    dice = 2 * tp / np.maximum(t + p, 1)
    return {"iou": iou, "dice": dice, "miou": iou.mean(-1), "mdice": dice.mean(-1),
            "pixel_accuracy": tp.sum(-1) / np.maximum(conf.sum((-2, -1)), 1)}


metrics_from_confusion = from_confusion   # alias


def image_miou_present(conf):
    """M8: per-image mIoU over the classes present in GT or prediction. conf: [4,4] or [n,4,4]."""
    c = np.asarray(conf, np.float64)
    tp = np.diagonal(c, axis1=-2, axis2=-1); t = c.sum(-1); p = c.sum(-2)
    u = t + p - tp
    iou = np.where(u > 0, tp / np.maximum(u, 1), np.nan)
    return np.nanmean(iou, -1)


def nearest512(label_map):
    """Downsample a native label map exactly like train_unet.EelgrassDataset does for masks (PIL NEAREST)."""
    return np.asarray(Image.fromarray(np.asarray(label_map).astype(np.uint8)).resize((512, 512), Image.Resampling.NEAREST),
                      dtype=np.int64)


def grid512_confusion(pred_native, gt_native=None, gt512=None, pred512=None):
    """Secondary metric. Default (M6): NEAREST-downsample the native argmax. If pred512 (argmax of a 512 model's own
    logits) is given it is used instead (historical 512-pipeline definition, reproduces 0.793667)."""
    if gt512 is None:
        gt512 = nearest512(gt_native)
    if pred512 is None:
        pred512 = nearest512(pred_native)
    return confusion(pred512, gt512)


def _edge(region, width):
    """Returns (band, interior); band = region & ~erode(region, 3x3 square, `width` iterations, border_value=1)."""
    if not region.any():
        return region, region
    interior = ndi.binary_erosion(region, structure=SQUARE, iterations=width, border_value=1)
    return region & ~interior, interior


boundary_mask = lambda region, width=BOUNDARY_WIDTH: _edge(region, width)[0]  # noqa: E731


def coverage_pp(label_map, classes):
    """Blade-relative coverage (pp) of `classes`: pixels(classes) / pixels(blade={0,2,3}); NaN if no blade."""
    blade = np.count_nonzero(label_map != BACKGROUND)
    return 100.0 * np.count_nonzero(np.isin(label_map, classes)) / blade if blade else np.nan


def image_metrics(pred_or_prob, gt, with_components=True, hist=False):
    """hist=False keeps the 3-column component array [class,size,correct] (8-conn) for existing callers;
    hist=True adds historical 4-conn rows and a 4th column conn."""
    pred = to_pred(pred_or_prob)
    gt = np.asarray(gt).astype(np.int64)
    assert pred.shape == gt.shape, (pred.shape, gt.shape)
    out = {"H": gt.shape[0], "W": gt.shape[1]}
    out["conf"] = confusion(pred, gt)

    # ---- boundary / interior recall and boundary precision (3 px band) ----
    for c in BOUNDARY_CLASSES:
        g = gt == c
        p = pred == c
        gb, gi = _edge(g, BOUNDARY_WIDTH)
        pb, _ = _edge(p, BOUNDARY_WIDTH)
        out[f"gtb_n_{c}"] = int(gb.sum()); out[f"gtb_tp_{c}"] = int((gb & p).sum())
        out[f"gti_n_{c}"] = int(gi.sum()); out[f"gti_tp_{c}"] = int((gi & p).sum())
        out[f"prb_n_{c}"] = int(pb.sum()); out[f"prb_tp_{c}"] = int((pb & g).sum())

    # ---- HISTORICAL boundary variant (diagnose_baseline.py: default cross structure, border_value=0) ----
    # reconciliation with the milestone numbers only ("hist" columns); NOT the protocol metric
    for c in COMPONENT_CLASSES:
        g = gt == c
        if g.any():
            gb = g & ~ndi.binary_erosion(g, iterations=BOUNDARY_WIDTH)
        else:
            gb = g
        out[f"hist_gtb_n_{c}"] = int(gb.sum()); out[f"hist_gtb_tp_{c}"] = int((gb & (pred == c)).sum())

    # ---- boundary F-score (tolerance 3 px, Euclidean) ----
    for c in BF_CLASSES:
        g = gt == c
        p = pred == c
        gc, _ = _edge(g, 1)
        pc, _ = _edge(p, 1)
        gd = ndi.binary_dilation(gc, structure=DISK_BF) if gc.any() else gc
        pd_ = ndi.binary_dilation(pc, structure=DISK_BF) if pc.any() else pc
        out[f"bf_gt_n_{c}"] = int(gc.sum()); out[f"bf_gt_hit_{c}"] = int((gc & pd_).sum())
        out[f"bf_pr_n_{c}"] = int(pc.sum()); out[f"bf_pr_hit_{c}"] = int((pc & gd).sum())

    # ---- coverage (pp): blade-relative (blade = {0,2,3}) and over all pixels ----
    n_all = gt.size
    for tag, sel in (("2", (2,)), ("3", (3,)), ("epi", (2, 3))):
        out[f"cov_gt_blade_{tag}"] = coverage_pp(gt, sel)
        out[f"cov_pr_blade_{tag}"] = coverage_pp(pred, sel)
        out[f"cov_gt_all_{tag}"] = 100 * np.count_nonzero(np.isin(gt, sel)) / n_all
        out[f"cov_pr_all_{tag}"] = 100 * np.count_nonzero(np.isin(pred, sel)) / n_all

    # components: columns [class, size, correct, conn]; conn=8 protocol, conn=4 HISTORICAL (diagnose_baseline.py)
    comps = []
    if with_components:
        for c in COMPONENT_CLASSES:
            for conn, st in (((8, EIGHT), (4, None)) if hist else ((8, EIGHT),)):
                lab, k = ndi.label(gt == c, structure=st)
                if k == 0:
                    continue
                sizes = np.bincount(lab.ravel(), minlength=k + 1)[1:]
                correct = np.bincount(lab.ravel(), weights=(pred == c).ravel(), minlength=k + 1)[1:]
                cols = [np.full(k, c), sizes, correct.astype(np.int64)] + ([np.full(k, conn)] if hist else [])
                comps.append(np.stack(cols, 1))
    comps = np.concatenate(comps, 0) if comps else np.zeros((0, 4 if hist else 3), np.int64)
    return out, comps


def conf_columns(prefix, conf):
    return {f"{prefix}{i}{j}": int(conf[i, j]) for i in range(N_CLASSES) for j in range(N_CLASSES)}


def conf_from_rows(df, prefix):
    cols = [f"{prefix}{i}{j}" for i in range(N_CLASSES) for j in range(N_CLASSES)]
    return df[cols].to_numpy(np.int64).reshape(-1, N_CLASSES, N_CLASSES)


def _tolist(m):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m.items()}


def aggregate(df, comps=None):
    """df: per-image DataFrame written by evaluate.py; comps: DataFrame(filename,class,size,correct)."""
    s = {"n_images": int(len(df)), "class_names": CLASS_NAMES}
    cn = conf_from_rows(df, "cn_")
    s["native"] = _tolist(from_confusion(cn.sum(0)))
    s["native"]["mean_per_image_miou"] = float(np.nanmean(image_miou_present(cn)))
    s["native"]["confusion"] = cn.sum(0).tolist()
    if "c5_00" in df:
        c5 = conf_from_rows(df, "c5_")
        s["grid512"] = _tolist(from_confusion(c5.sum(0)))
        s["grid512"]["mean_per_image_miou"] = float(np.nanmean(image_miou_present(c5)))
    if "gtb_n_2" not in df:      # confusion-only run (e.g. train-set caching)
        return s
    b = {}
    for c in BOUNDARY_CLASSES:
        r = lambda tp, n: float(df[tp].sum() / df[n].sum()) if df[n].sum() > 0 else None  # noqa: E731
        b[CLASS_NAMES[c]] = {"boundary_recall": r(f"gtb_tp_{c}", f"gtb_n_{c}"),
                             "interior_recall": r(f"gti_tp_{c}", f"gti_n_{c}"),
                             "boundary_precision": r(f"prb_tp_{c}", f"prb_n_{c}"),
                             "role": "secondary" if c == 0 else "primary"}
    for c in BF_CLASSES:
        P = df[f"bf_pr_hit_{c}"].sum() / max(df[f"bf_pr_n_{c}"].sum(), 1)
        R = df[f"bf_gt_hit_{c}"].sum() / max(df[f"bf_gt_n_{c}"].sum(), 1)
        pi = df[f"bf_pr_hit_{c}"] / df[f"bf_pr_n_{c}"].clip(lower=1)
        ri = df[f"bf_gt_hit_{c}"] / df[f"bf_gt_n_{c}"].clip(lower=1)
        present = (df[f"bf_pr_n_{c}"] + df[f"bf_gt_n_{c}"]) > 0
        fi = (2 * pi * ri / (pi + ri).where(pi + ri > 0, 1)).where(present)
        b[CLASS_NAMES[c]].update({"BF_pooled_P": float(P), "BF_pooled_R": float(R),
                                  "BF_pooled_F": float(2 * P * R / max(P + R, 1e-12)),
                                  "BF_mean_per_image": float(fi.mean()), "BF_n_images": int(present.sum())})
    for c in COMPONENT_CLASSES:
        if f"hist_gtb_n_{c}" in df:
            n = df[f"hist_gtb_n_{c}"].sum()
            b[CLASS_NAMES[c]]["hist_boundary_recall_cross_border0"] = float(df[f"hist_gtb_tp_{c}"].sum() / n) if n else None
    s["boundary"] = b
    cov = {}
    for base in ("blade", "all"):
        for tag in ("2", "3", "epi"):
            e = (df[f"cov_pr_{base}_{tag}"] - df[f"cov_gt_{base}_{tag}"]).dropna()
            cov[f"{base}_{tag}"] = {"MAE_pp": float(e.abs().mean()), "bias_pp": float(e.mean()), "n": int(len(e))}
    s["coverage"] = cov
    if comps is not None and len(comps):
        s["components"] = _component_summary(comps[comps["conn"] == 8] if "conn" in comps else comps)
        if "conn" in comps:
            s["components_hist_4conn"] = _component_summary(comps[comps["conn"] == 4])
    return s


def _component_summary(comps):
    cs = {}
    if True:
        for c in COMPONENT_CLASSES:
            d = comps[comps["class"] == c]
            rec = d["correct"] / d["size"]
            small = d["size"] < 5
            cs[CLASS_NAMES[c]] = {"sub_resolvable_lt5": {"count": int(small.sum()),
                                                         "mean_recall": float(rec[small].mean()) if small.any() else None}}
            for lo, hi, name in SIZE_BINS:
                sel = (d["size"] >= lo) & (d["size"] <= hi)
                cs[CLASS_NAMES[c]][name] = {"count": int(sel.sum()),
                                            "mean_recall": float(rec[sel].mean()) if sel.any() else None,
                                            "detection_rate": float((rec[sel] >= 0.5).mean()) if sel.any() else None}
    return cs


# ---------------------------------------------------------------- statistics
def _site_of(shoot):
    return str(shoot)[0]     # train_unet.site_id: 'A10' -> 'A'


def _shoot_weights(shoots, sites, n_boot, seed):
    """Site-stratified shoot resampling (M9). Returns (inv [n_images] -> shoot index, W [n_boot, n_shoots])."""
    shoots = np.asarray(shoots).astype(str)
    uniq, inv = np.unique(shoots, return_inverse=True)
    if sites is None:
        usites = np.array([_site_of(u) for u in uniq])
    else:
        m = dict(zip(shoots, np.asarray(sites).astype(str)))
        usites = np.array([m[u] for u in uniq])
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(uniq)))
    for st in np.unique(usites):
        idx = np.flatnonzero(usites == st)
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for j in range(len(idx)):
            np.add.at(W, (np.arange(n_boot), idx[draws[:, j]]), 1.0)
    return inv, W, len(uniq), len(np.unique(usites))


def cluster_bootstrap_delta(conf_a, conf_b, shoots, n_boot=10000, seed=BOOT_SEED, stat="miou", cls=None, sites=None):
    """Paired, site-stratified shoot bootstrap of pooled(A) - pooled(B) (percentile 95% CI).
    conf_a, conf_b: [n_images,4,4] per-image confusions in the SAME image order; shoots: [n_images] shoot ids;
    sites: optional [n_images] site ids (default: first character of the shoot id).
    stat: 'miou' or 'iou' (with cls). Caveat (M9): 24 clusters, so the percentile CI under-covers."""
    inv, W, S, nsites = _shoot_weights(shoots, sites, n_boot, seed)
    A = np.zeros((S, 16)); B = np.zeros((S, 16))
    np.add.at(A, inv, np.asarray(conf_a).reshape(-1, 16)); np.add.at(B, inv, np.asarray(conf_b).reshape(-1, 16))

    def f(c):
        m = from_confusion(c.reshape(-1, 4, 4))
        return m["miou"] if stat == "miou" else m["iou"][..., cls]
    point = float(np.squeeze(f(A.sum(0)) - f(B.sum(0))))
    boots = f(W @ A) - f(W @ B)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": point, "ci95_low": float(lo), "ci95_high": float(hi), "n_shoots": int(S), "n_sites": nsites,
            "n_boot": int(n_boot), "seed": seed, "stratified": "site", "frac_boot_le_0": float((boots <= 0).mean())}


def bootstrap_delta_image_mean(vals_a, vals_b, shoots, n_boot=10000, seed=BOOT_SEED, sites=None):
    """Same resampling for the delta of mean-per-image values (e.g. image_miou_present). NaNs are dropped pairwise."""
    va, vb = np.asarray(vals_a, float), np.asarray(vals_b, float)
    ok = ~(np.isnan(va) | np.isnan(vb))
    inv, W, S, nsites = _shoot_weights(np.asarray(shoots)[ok], None if sites is None else np.asarray(sites)[ok],
                                       n_boot, seed)
    d = (va - vb)[ok]
    sums = np.bincount(inv, weights=d, minlength=S); cnt = np.bincount(inv, minlength=S).astype(float)
    boots = (W @ sums) / np.maximum(W @ cnt, 1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi), "n_images": int(ok.sum()),
            "n_shoots": int(S), "n_boot": int(n_boot), "seed": seed, "stratified": "site"}


def paired_win_loss(conf_a, conf_b, tol=1e-9):
    """M8: per-image paired comparison of image mIoU over classes present in GT or prediction."""
    d = image_miou_present(conf_a) - image_miou_present(conf_b)
    return {"wins": int((d > tol).sum()), "losses": int((d < -tol).sum()), "ties": int((np.abs(d) <= tol).sum()),
            "unit": "image (shoot-clustered)"}
