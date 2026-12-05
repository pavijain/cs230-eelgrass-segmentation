#!/usr/bin/env python
"""Global-local prediction fusion over cached val-94 softmax probabilities (worker3).

CPU only, one image in memory at a time. Never reads test-78 (hard check on split.csv).

Amendment 1 (user, 2026-12-04): the REFERENCE / comparator is the high-res native model (B). Every
fusion variant is compared to B alone. The AUXILIARY source (A) is pluggable: 512 baseline upsampled,
high-res TTA flips (F; pass several cache dirs, they are averaged), or high-res at 0.5x scale (G).
Internally pg = auxiliary probs, pl = reference (high-res) probs; weights w_c are on the AUXILIARY.
Class mapping (Amendment 2): 0 healthy blade, 1 background (lightbox), 2 algae, 3 other epiphytes.

Methods
  A  auxiliary alone
  B  reference (high-res native) alone  <- comparator
  C  probability average, w = 0.5
  D  class-specific weights: s_c = w_c * pg_c + (1 - w_c) * pl_c, w_c in {0,.25,.5,.75,1}
     (625 combos). Renormalisation does not change the argmax, so it is skipped.
     Selection: shoot-grouped K-fold CROSS-FITTING inside val-94 (honest estimate), repeated
     over R random fold assignments; the in-sample optimum is reported as OPTIMISTIC.
  E  spatially adaptive fusion (only with --spatial, intended only if D shows complementarity):
     E1 entropy gate:  w_g(x) = a * H(pl(x)) / log 4, a in {0.5, 1.0}
     E2 edge gate:     within d px of a local-prediction class edge use local (w_g=0),
                       elsewhere w_g=0.5, d in {3, 9}
     The 4 E options are selected by the same cross-fitting.

ARGMAX TIE RULE (guide note 2): ties are broken by np.argmax, i.e. the LOWEST CLASS INDEX wins
(0 healthy < 1 background < 2 algae < 3 epiphyte), for every method including A and B scored from the
uint8 cache (prob = q/255). The number of tied pixels (top-2 scores exactly equal) is reported for A, B, C.

Exact fast path for the 625-combo grid: if both models argmax to k and
min(pg_k, pl_k) > max_{j!=k} max(pg_j, pl_j), every convex combination with per-class weights
in [0,1] also argmaxes to k. Those "safe" pixels are folded into one fixed confusion; only the
remaining pixels are evaluated per combo. --selftest checks this against brute force.

Cache interface (agreed/proposed with worker1):
  <cache_root>/<model>_<mode>/<image_stem>.npy  float16 (4,H,W) native-res softmax probs
  (.npz with key 'probs' and (H,W,4) layouts are also accepted).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
NC = 4
CLASS_NAMES = ["healthy", "background", "algae", "epiphyte"]  # Amendment 2 mapping
CODE_DIR = Path(__file__).resolve().parent
PROJ = Path.home() / "eelgrass-unet"
SPLIT_CSV = PROJ / "runs" / "unet_40ep_anygpu" / "split.csv"
MASK_DIR = PROJ / "masks"
CACHE_ROOT = Path("/scratch/users/pavijain/cs230_final/cache")
REPORT_DIR = Path.home() / "research_lab" / "cs230_final" / "agent_reports" / "worker3"
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SIZE_BINS = [(1, 4), (5, 25), (26, 100), (101, 500), (501, 2000), (2001, 10**12)]  # (1,4) = sub-resolvable

# --------------------------------------------------------------------------------------------
# Metrics adapter: worker1's code/metrics.py is authoritative. Fallbacks are PROVISIONAL and
# only exist so the pipeline can be validated before metrics.py lands; results produced with
# them are flagged in the output JSON ("metrics_source").
# --------------------------------------------------------------------------------------------
sys.path.insert(0, str(CODE_DIR))
try:
    import metrics as _w1  # type: ignore
    METRICS_SOURCE = f"worker1:{Path(_w1.__file__).resolve()}"
except Exception as exc:  # noqa: BLE001
    _w1 = None
    METRICS_SOURCE = f"FALLBACK-PROVISIONAL (metrics.py not importable: {exc!r})"


def _get(name):
    return getattr(_w1, name, None) if _w1 is not None else None


def confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    f = _get("confusion")
    if f is not None:
        return np.asarray(f(pred, gt, NC), dtype=np.int64)  # worker1 signature: confusion(pred, gt, n)
    idx = gt.astype(np.int64).ravel() * NC + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=NC * NC).reshape(NC, NC)


def metrics_from_confusion(conf: np.ndarray) -> dict:
    f = _get("from_confusion")
    if f is not None:
        out = f(conf)
        return {k: (np.asarray(v).tolist() if not np.isscalar(v) else float(v)) for k, v in out.items()}
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    t, p = conf.sum(1), conf.sum(0)
    iou = tp / np.maximum(t + p - tp, 1)
    dice = 2 * tp / np.maximum(t + p, 1)
    return {"iou": iou.tolist(), "dice": dice.tolist(), "miou": float(iou.mean()),
            "mdice": float(dice.mean()), "pixel_accuracy": float(tp.sum() / max(conf.sum(), 1))}


def miou_batch(conf: np.ndarray) -> np.ndarray:
    """Vectorised pooled mIoU for (..., 4, 4) confusions; identical formula to metrics_from_confusion."""
    conf = conf.astype(np.float64)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    union = conf.sum(-1) + conf.sum(-2) - tp
    return (tp / np.maximum(union, 1)).mean(-1)


def boundary_mask(region: np.ndarray, width: int = 3) -> np.ndarray:
    f = _get("_edge")
    if f is not None:
        return np.asarray(f(region, width)[0], dtype=bool)  # worker1: _edge -> (band, interior)
    # PROVISIONAL copy of worker1 definition: default cross element, `width` iterations, border_value=0.
    er = ndimage.binary_erosion(region, iterations=width)
    return region & ~er


def component_sizes_per_pixel(region: np.ndarray):
    """Returns (labels, sizes) with 8-connectivity; sizes[0] = 0."""
    labels, n = ndimage.label(region, structure=np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    return labels, sizes


BOOT_SEED = 20261204  # EVAL_PROTOCOL Amendment 3


def _pim_batch(conf):
    """Per-image mIoU (M8): mean over classes present in GT or prediction. conf (n,4,4) -> (n,)."""
    c = np.asarray(conf, np.float64)
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    u = c.sum(-1) + c.sum(-2) - tp
    iou = np.where(u > 0, tp / np.maximum(u, 1), np.nan)
    return np.nanmean(iou, -1)


def cluster_bootstrap_delta(conf_a, conf_b, shoots, n_boot=10000, seed=BOOT_SEED):
    """Amendment 3 (M9/M10): site-stratified paired shoot bootstrap (shoots resampled with replacement WITHIN
    each site), percentile 95% CI, for BOTH pooled mIoU(B)-mIoU(A) and mean-per-image mIoU(B)-mIoU(A).
    Site = first letter of the shoot id (asserted against split.csv in val_items).
    Uses worker1's metrics.cluster_bootstrap_delta only if it supports stratification (a `sites` kwarg)."""
    shoots = np.asarray(shoots)
    sites = np.array([str(x)[0] for x in shoots])
    f = _get("cluster_bootstrap_delta")
    import inspect
    w1 = None
    if f is not None and "sites" in inspect.signature(f).parameters:
        r = f(conf_b, conf_a, shoots, sites=sites, n_boot=n_boot, seed=seed)  # worker1: first - second
        w1 = {"delta": r["delta"], "ci95": [r["ci95_low"], r["ci95_high"]]}
    us, inv = np.unique(shoots, return_inverse=True)
    S = len(us)
    A = np.zeros((S, NC * NC)); B = np.zeros((S, NC * NC))
    np.add.at(A, inv, np.asarray(conf_a).reshape(-1, NC * NC)); np.add.at(B, inv, np.asarray(conf_b).reshape(-1, NC * NC))
    d_img = _pim_batch(conf_b) - _pim_batch(conf_a)
    D_sum = np.bincount(inv, weights=d_img, minlength=S); N_img = np.bincount(inv, minlength=S).astype(np.float64)
    shoot_site = np.array([sites[inv == j][0] for j in range(S)])
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, S))
    for st in np.unique(shoot_site):
        idx = np.where(shoot_site == st)[0]
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    pooled = miou_batch((W @ B).reshape(-1, NC, NC)) - miou_batch((W @ A).reshape(-1, NC, NC))
    mean_pi = (W @ D_sum) / (W @ N_img)
    out = {"delta": float(miou_batch(B.sum(0).reshape(NC, NC)) - miou_batch(A.sum(0).reshape(NC, NC))),
           "ci95": np.percentile(pooled, [2.5, 97.5]).tolist(), "frac_boot_le_0": float((pooled <= 0).mean()),
           "delta_mean_per_image": float(d_img.mean()),
           "ci95_mean_per_image": np.percentile(mean_pi, [2.5, 97.5]).tolist(),
           "n_shoots": int(S), "n_sites": int(len(np.unique(shoot_site))), "n_boot": int(n_boot), "seed": seed,
           "bootstrap": "site-stratified paired shoot resampling (Amendment 3)"}
    out["SIGN_DISAGREEMENT_pooled_vs_mean_per_image"] = bool(np.sign(out["delta"]) * np.sign(out["delta_mean_per_image"]) < 0)
    if w1 is not None:
        out["worker1_check"] = w1
    return out


def per_image_miou(conf: np.ndarray) -> float:
    """Per-image mIoU over classes with nonzero union (used only for paired win/loss and image oracle)."""
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - tp
    ok = union > 0
    return float((tp[ok] / union[ok]).mean()) if ok.any() else 1.0


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def val_items():
    import csv
    items = []
    with open(SPLIT_CSV) as fh:
        for row in csv.DictReader(fh):
            if row["split"] == "val":
                assert row["site"] == row["shoot"][0], row  # site = shoot prefix (used for stratification)
                items.append((Path(row["filename"]).stem, row["shoot"]))
    assert len(items) == 94, len(items)
    return items


def test_stems():
    import csv
    with open(SPLIT_CSV) as fh:
        return {Path(r["filename"]).stem for r in csv.DictReader(fh) if r["split"] == "test"}


try:
    import cache_io as _cio  # type: ignore  (worker1)
except Exception:  # noqa: BLE001
    _cio = None


def _mask_hw(stem):
    with Image.open(MASK_DIR / f"{stem}_mask.tif") as im:
        return im.size[1], im.size[0]


def load_mask(stem: str) -> np.ndarray:
    return np.asarray(Image.open(MASK_DIR / f"{stem}_mask.tif")).astype(np.uint8)


def load_probs(cache_dir, stem: str) -> np.ndarray:
    """cache_dir may be a list of dirs (e.g. high-res native + hflip + vflip views): their probs are averaged."""
    if isinstance(cache_dir, (list, tuple)):
        acc = load_probs(cache_dir[0], stem)
        for d in cache_dir[1:]:
            acc += load_probs(d, stem)
        return acc / len(cache_dir)
    p = cache_dir / f"{stem}.npy"
    if not p.exists() and _cio is not None and (
            (cache_dir / f"{stem}_logits.npy").exists() or (cache_dir / f"{stem}.npz").exists()
            or (cache_dir / "logits512.npz").exists()):
        # worker1 format via cache_io: native fp16 logits -> softmax; uint8 q -> (q+0.5)/256 renormalised;
        # 512 logits -> exact harness upsample + softmax
        if cache_dir.parent != _cio.CACHE:
            _cio.CACHE = cache_dir.parent  # selftest / non-default roots
        H, W = _mask_hw(stem)
        a = _cio.load_probs(cache_dir.name, stem, H, W)
        assert a.shape == (NC, H, W), (a.shape, H, W)
        return a.astype(np.float32)
    if p.exists():
        a = np.load(p)
    else:
        z = np.load(cache_dir / f"{stem}.npz")
        a = z["probs"] if "probs" in z else z[z.files[0]]
    if a.ndim == 3 and a.shape[0] != NC and a.shape[-1] == NC:
        a = np.moveaxis(a, -1, 0)
    assert a.shape[0] == NC, a.shape
    return a.astype(np.float32)


# --------------------------------------------------------------------------------------------
# Core per-image computations
# --------------------------------------------------------------------------------------------
COMBOS = np.array(list(itertools.product(W_GRID, repeat=NC)), dtype=np.float32)  # (625,4) w on GLOBAL
IDX_ALL_LOCAL = int(np.where((COMBOS == 0).all(1))[0][0])
IDX_ALL_GLOBAL = int(np.where((COMBOS == 1).all(1))[0][0])
IDX_HALF = int(np.where((COMBOS == 0.5).all(1))[0][0])


def grid_confusions(gt, pg, pl, combos=COMBOS, budget=4_000_000):
    """(n_combo,4,4) confusions for class-weighted fusion; exact via safe-pixel shortcut."""
    g2, l2 = pg.reshape(NC, -1), pl.reshape(NC, -1)
    y = gt.ravel().astype(np.int64)
    kg, kl = g2.argmax(0), l2.argmax(0)
    lo = np.minimum(g2, l2)
    hi = np.maximum(g2, l2)
    agree = kg == kl
    k = kg
    lo_k = np.take_along_axis(lo, k[None], 0)[0]
    hi_masked = hi.copy()
    np.put_along_axis(hi_masked, k[None], -np.inf, 0)
    safe = agree & (lo_k > hi_masked.max(0))
    del lo, hi, hi_masked
    base = np.bincount(y[safe] * NC + k[safe], minlength=NC * NC).reshape(NC, NC)
    u = ~safe
    yu, gu, lu = y[u], g2[:, u], l2[:, u]
    out = np.empty((len(combos), NC, NC), np.int64)
    chunk = max(1, budget // max(len(yu), 1))  # keeps temporaries ~ <100 MB
    for i0 in range(0, len(combos), chunk):
        w = combos[i0:i0 + chunk][:, :, None]  # (c,4,1)
        pred = (w * gu[None] + (1 - w) * lu[None]).argmax(1)  # (c,n_u)
        for j in range(pred.shape[0]):
            out[i0 + j] = base + np.bincount(yu * NC + pred[j], minlength=NC * NC).reshape(NC, NC)
    return out, float(u.mean())


def spatial_options():
    return [("E1_entropy_a0.5", 0.5), ("E1_entropy_a1.0", 1.0), ("E2_edge_d3", 3), ("E2_edge_d9", 9)]


def spatial_confusions(gt, pg, pl):
    out = []
    ent = -(pl * np.log(np.clip(pl, 1e-8, 1))).sum(0) / np.log(NC)
    kl = pl.argmax(0)
    edge = np.zeros(gt.shape, bool)
    edge[:-1] |= kl[:-1] != kl[1:]
    edge[1:] |= kl[:-1] != kl[1:]
    edge[:, :-1] |= kl[:, :-1] != kl[:, 1:]
    edge[:, 1:] |= kl[:, :-1] != kl[:, 1:]
    dist = ndimage.distance_transform_cdt(~edge, metric="chessboard")
    for name, par in spatial_options():
        if name.startswith("E1"):
            wg = par * ent
        else:
            wg = np.where(dist <= par, 0.0, 0.5).astype(np.float32)
        pred = (wg * pg + (1 - wg) * pl).argmax(0)
        out.append(confusion(gt, pred))
    return np.stack(out)


def complementarity(gt, pred_g, pred_l):
    """Per GT class c: pixel counts for (g ok, l ok) in {both, g_only, l_only, neither},
    broken down by boundary/interior and GT component-size bin; plus component detection."""
    res = {}
    for c in range(NC):
        reg = gt == c
        if not reg.any():
            res[c] = None
            continue
        gok, lok = pred_g == c, pred_l == c
        cat = (gok.astype(np.int8) * 2 + lok.astype(np.int8))  # 3 both, 2 g_only, 1 l_only, 0 neither
        bnd = boundary_mask(reg, 3)
        labels, sizes = component_sizes_per_pixel(reg)
        size_px = sizes[labels]
        d = {}
        for zone, zm in (("all", reg), ("boundary", reg & bnd), ("interior", reg & ~bnd)):
            d[zone] = np.bincount(cat[zm], minlength=4).tolist()
        for lo, hi in SIZE_BINS:
            zm = reg & (size_px >= lo) & (size_px <= hi)
            d[f"size_{lo}_{hi}"] = np.bincount(cat[zm], minlength=4).tolist()
        # component detection (>=50% pixels correct) for each model, per size bin
        ncomp = len(sizes) - 1
        if ncomp:
            hit_g = np.bincount(labels[reg], weights=gok[reg], minlength=ncomp + 1)[1:]
            hit_l = np.bincount(labels[reg], weights=lok[reg], minlength=ncomp + 1)[1:]
            sz = sizes[1:]
            det = {}
            for lo, hi in SIZE_BINS:
                m = (sz >= lo) & (sz <= hi)
                dg, dl = hit_g[m] / sz[m] >= 0.5, hit_l[m] / sz[m] >= 0.5
                det[f"size_{lo}_{hi}"] = [int(m.sum()), int((dg & dl).sum()), int((dg & ~dl).sum()),
                                          int((~dg & dl).sum())]  # n, both, g_only, l_only
            d["detection"] = det
        res[c] = d
    return res


def _acc(dst, src):
    """Accumulate nested dict of count lists."""
    for k, v in src.items():
        if v is None:
            continue
        if isinstance(v, dict):
            _acc(dst.setdefault(k, {}), v)
        else:
            if k in dst:
                dst[k] = [a + b for a, b in zip(dst[k], v)]
            else:
                dst[k] = list(v)


# --------------------------------------------------------------------------------------------
# Selection / cross-fitting
# --------------------------------------------------------------------------------------------
def shoot_folds(shoots, k, seed):
    """Shoot-grouped, SITE-STRATIFIED folds: within each site (shoot prefix) shoots are shuffled and dealt
    round-robin into k folds, continuing the deal across sites so fold sizes stay balanced."""
    us = np.unique(shoots)
    rng = np.random.default_rng(seed)
    fold_of, nxt = {}, 0
    for site in sorted({str(s)[0] for s in us}):
        for s in rng.permutation([u for u in us if str(u)[0] == site]):
            fold_of[s] = nxt % k
            nxt += 1
    return np.array([fold_of[s] for s in shoots])


def crossfit(per_img_conf, shoots, k=5, repeats=50, seed=0):
    """per_img_conf: (n_img, n_opt, 4, 4). Returns honest cross-fitted results."""
    shoots = np.asarray(shoots)
    n_img, n_opt = per_img_conf.shape[:2]
    if len(np.unique(shoots)) < k:
        raise ValueError(f"cross-fitting needs >= k={k} shoots, got {len(np.unique(shoots))}")
    scores, scores_pi, chosen_all, heldout_conf_first = [], [], [], None
    for r in range(repeats):
        folds = shoot_folds(shoots, k, seed + r)
        held = np.zeros((n_img, NC, NC), np.int64)
        chosen = []
        for f in range(k):
            tr = folds != f
            sel = int(np.argmax(miou_batch(per_img_conf[tr].sum(0))))  # ties -> lowest index
            chosen.append(sel)
            held[folds == f] = per_img_conf[folds == f, sel]
        scores.append(float(miou_batch(held.sum(0))))
        scores_pi.append(float(np.mean(_pim_batch(held))))
        chosen_all.extend(chosen)
        if r == 0:
            heldout_conf_first = held
    vals, cnts = np.unique(chosen_all, return_counts=True)
    return {"k": k, "repeats": repeats, "miou_mean": float(np.mean(scores)), "miou_sd": float(np.std(scores)),
            "miou_min": float(np.min(scores)), "miou_max": float(np.max(scores)),
            "mean_per_image_miou_mean": float(np.mean(scores_pi)), "mean_per_image_miou_sd": float(np.std(scores_pi)),
            "selection_criterion": "pooled mIoU on training folds",
            "chosen_counts": {int(v): int(c) for v, c in zip(vals, cnts)}}, heldout_conf_first


# --------------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------------
def run(global_dir: Path, local_dir: Path, out_dir: Path, items, spatial=False, k=5, repeats=50,
        n_boot=10000, tag="fusion"):
    forbidden = test_stems()
    bad = [s for s, _ in items if s in forbidden]
    if bad:
        raise SystemExit(f"REFUSING: {len(bad)} test-78 images in input list")
    out_dir.mkdir(parents=True, exist_ok=True)
    stems = [s for s, _ in items]
    shoots = [sh for _, sh in items]
    n = len(items)
    grid = np.zeros((n, len(COMBOS), NC, NC), np.int64)
    spat = np.zeros((n, len(spatial_options()), NC, NC), np.int64) if spatial else None
    pix_oracle = np.zeros((NC, NC), np.int64)  # "either correct" loose bound, as confusion on GT row
    comp = {}
    frac_unsafe = []
    ties = {"A": 0, "B": 0, "C": 0, "n_pixels": 0}
    t0 = time.time()
    for i, stem in enumerate(stems):
        gt = load_mask(stem)
        pg = load_probs(global_dir, stem)
        pl = load_probs(local_dir, stem)
        if pg.shape[1:] != gt.shape or pl.shape[1:] != gt.shape:
            raise SystemExit(f"{stem}: shape mismatch gt {gt.shape} g {pg.shape} l {pl.shape} (cache must be native)")
        grid[i], fu = grid_confusions(gt, pg, pl)
        frac_unsafe.append(fu)
        pred_g, pred_l = pg.argmax(0), pl.argmax(0)
        # self-check: grid corners reproduce single models
        assert np.array_equal(grid[i, IDX_ALL_GLOBAL], confusion(gt, pred_g)), stem
        assert np.array_equal(grid[i, IDX_ALL_LOCAL], confusion(gt, pred_l)), stem
        for nm, sc in (("A", pg), ("B", pl), ("C", 0.5 * pg + 0.5 * pl)):
            top2 = np.partition(sc.reshape(NC, -1), NC - 2, axis=0)[NC - 2:]
            ties[nm] += int((top2[0] == top2[1]).sum())
        ties["n_pixels"] += int(gt.size)
        orc = np.where(pred_g == gt, pred_g, pred_l)
        pix_oracle += confusion(gt, orc)
        _acc(comp, {str(c): v for c, v in complementarity(gt, pred_g, pred_l).items()})
        if spatial:
            spat[i] = spatial_confusions(gt, pg, pl)
        del pg, pl, gt, pred_g, pred_l, orc
        print(f"[{i + 1}/{n}] {stem} unsafe={fu:.4f} t={time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(out_dir / f"{tag}_per_image_conf.npz", grid=grid, combos=COMBOS, stems=np.array(stems),
                        shoots=np.array(shoots), **({"spatial": spat} if spatial else {}))

    def summ(conf, per_img=None):
        """conf: pooled (4,4); per_img: optional (n,4,4) to add mean per-image mIoU (Amendment 3 / M10)."""
        m = metrics_from_confusion(conf)
        d = {"miou": m["miou"], "iou": m["iou"], "dice": m.get("dice")}
        if per_img is not None:
            d["mean_per_image_miou"] = float(np.mean(_pim_batch(per_img)))
        return d

    cA, cB, cC = grid[:, IDX_ALL_GLOBAL], grid[:, IDX_ALL_LOCAL], grid[:, IDX_HALF]
    res = {"metrics_source": METRICS_SOURCE, "aux_dirs": str(global_dir), "ref_dirs": str(local_dir),
           "n_images": n, "n_shoots": int(len(set(shoots))), "mean_frac_unsafe_pixels": float(np.mean(frac_unsafe)),
           "A_aux": summ(cA.sum(0), cA), "B_ref_hires": summ(cB.sum(0), cB), "C_avg_0.5": summ(cC.sum(0), cC),
           "argmax_ties": {**ties, "rule": "lowest class index (np.argmax)"},
           "fold_scheme": "shoot-grouped, site-stratified round-robin; k-fold and 2-fold, R random draws",
           "selection_ledger": {"D_options": len(COMBOS), "E_options": len(spatial_options()) if spatial else 0,
                                "val_looks_note": "all options scored on val-94; honest numbers are cross-fitted"},
           "note": "w_c = weight on AUX (A); 1-w_c on REFERENCE high-res (B). Comparator = B (Amendment 1)."}

    # D in-sample (OPTIMISTIC)
    pooled = miou_batch(grid.sum(0))
    best = int(np.argmax(pooled))
    top = np.argsort(-pooled)[:10]
    res["D_insample_OPTIMISTIC"] = {"w_aux_per_class": COMBOS[best].tolist(), **summ(grid[:, best].sum(0), grid[:, best]),
                                    "top10": [[COMBOS[j].tolist(), float(pooled[j])] for j in top]}
    # D cross-fitted (HONEST)
    cf, held = crossfit(grid, shoots, k=k, repeats=repeats)
    cf["chosen_weights"] = {str(COMBOS[j].tolist()): c for j, c in cf.pop("chosen_counts").items()}
    res[f"D_crossfit_{k}fold_HONEST"] = cf
    cf2, _ = crossfit(grid, shoots, k=2, repeats=repeats)
    cf2["chosen_weights"] = {str(COMBOS[j].tolist()): c for j, c in cf2.pop("chosen_counts").items()}
    res["D_crossfit_2fold_HONEST"] = cf2

    # Oracles (upper bounds, NOT achievable methods)
    pim_A = np.array([per_image_miou(c) for c in cA])
    pim_B = np.array([per_image_miou(c) for c in cB])
    sel_img = np.where(pim_A >= pim_B, 0, 1)
    or_img = np.where(sel_img[:, None, None] == 0, cA, cB).sum(0)
    or_img_grid = grid[np.arange(n), np.array([np.argmax([per_image_miou(c) for c in g]) for g in grid])].sum(0)
    res["oracle_UPPER_BOUNDS"] = {
        "per_image_select_A_or_B": {**summ(or_img), "n_pick_aux": int((sel_img == 0).sum()),
                                    "mean_per_image_miou": float(np.maximum(pim_A, pim_B).mean())},
        "per_image_best_of_625_grid": summ(or_img_grid),
        "per_pixel_either_correct": summ(pix_oracle),
    }

    # Statistics vs A and vs B (pooled delta, shoot-cluster bootstrap, paired win/loss)
    def compare(ca, cb, name):
        """delta = pooled mIoU(cb) - pooled mIoU(ca); wins = images where cb beats ca."""
        bs = cluster_bootstrap_delta(ca, cb, shoots, n_boot=n_boot)
        f = _get("paired_win_loss")
        if f is not None:
            bs.update(f(cb, ca))
        else:
            pa = np.array([per_image_miou(c) for c in ca])
            pb = np.array([per_image_miou(c) for c in cb])
            bs.update({"wins": int((pb > pa + 1e-9).sum()), "losses": int((pb < pa - 1e-9).sum()),
                       "ties": int((np.abs(pb - pa) <= 1e-9).sum())})
        bs["name"] = name
        for c in range(NC):  # per-class IoU delta (point), healthy guard = class 0
            bs[f"dIoU_{CLASS_NAMES[c]}"] = float(np.asarray(metrics_from_confusion(cb.sum(0))["iou"])[c]
                                                 - np.asarray(metrics_from_confusion(ca.sum(0))["iou"])[c])
        return bs

    res["stats"] = [compare(cB, cA, "A_aux - B_ref"), compare(cB, cC, "C_avg - B_ref"),
                    compare(cB, held, f"D_crossfit{k}(rep0) - B_ref [selection not re-run inside bootstrap]"),
                    compare(cB, grid[:, best], "D_insample_OPTIMISTIC - B_ref")]

    if spatial:
        names = [nm for nm, _ in spatial_options()]
        res["E_insample_OPTIMISTIC"] = {nm: summ(spat[:, j].sum(0), spat[:, j]) for j, nm in enumerate(names)}
        cfe, held_e = crossfit(spat, shoots, k=k, repeats=repeats)
        cfe["chosen_options"] = {names[j]: c for j, c in cfe.pop("chosen_counts").items()}
        res[f"E_crossfit_{k}fold_HONEST"] = cfe
        res["stats"].append(compare(cB, held_e, f"E_crossfit{k}(rep0) - B_ref"))

    res["complementarity_counts"] = {
        "legend": "per GT class -> zone -> [neither, ref_only_correct, aux_only_correct, both]; "
                  "detection -> size bin -> [n_components, both_detect, aux_only, ref_only]; "
                  "classes 0 healthy, 1 background, 2 algae, 3 epiphyte",
        **comp}
    (out_dir / f"{tag}_results.json").write_text(json.dumps(res, indent=1))
    print_summary(res)
    return res


def print_summary(res):
    print(f"\nmetrics_source: {res['metrics_source']}")
    for key in ("A_aux", "B_ref_hires", "C_avg_0.5", "D_insample_OPTIMISTIC"):
        r = res[key]
        print(f"{key:24s} mIoU={r['miou']:.4f} meanPI={r.get('mean_per_image_miou', float('nan')):.4f} "
              f"IoU={np.round(r['iou'], 4).tolist()}")
    for key in [k for k in res if k.startswith(("D_crossfit", "E_crossfit"))]:
        r = res[key]
        print(f"{key:24s} mIoU={r['miou_mean']:.4f} +- {r['miou_sd']:.4f} meanPI={r['mean_per_image_miou_mean']:.4f} "
              f"(over {r['repeats']} fold draws)")
    for key, r in res["oracle_UPPER_BOUNDS"].items():
        print(f"oracle {key:30s} mIoU={r['miou']:.4f}")
    for s in res["stats"]:
        print(f"{s['name']}: delta={s['delta']:+.4f} CI95=[{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}] "
              f"| meanPI delta={s['delta_mean_per_image']:+.4f} CI95=[{s['ci95_mean_per_image'][0]:+.4f},"
              f"{s['ci95_mean_per_image'][1]:+.4f}] W/L/T={s['wins']}/{s['losses']}/{s['ties']} "
              f"dIoU_healthy={s['dIoU_healthy']:+.4f}" + ("  ** SIGN DISAGREEMENT **" if
                                                         s["SIGN_DISAGREEMENT_pooled_vs_mean_per_image"] else ""))
    print("complementarity (GT class: aux_only vs ref_only correct px; boundary / interior):")
    for c in map(str, range(NC)):
        if c not in res["complementarity_counts"]:
            continue
        d = res["complementarity_counts"][c]
        b, it = d["boundary"], d["interior"]
        print(f"  {CLASS_NAMES[int(c)]:10s} boundary aux_only={b[2]} ref_only={b[1]} | interior aux_only={it[2]} ref_only={it[1]}")


def write_fused(global_dir, local_dir, out_cache, items, w_per_image):
    """Write fused probabilities (renormalised, float16) so worker1's evaluate.py can score all
    secondary metrics with identical code. w_per_image: dict stem -> (4,) weights on global."""
    out_cache.mkdir(parents=True, exist_ok=True)
    for stem, _ in items:
        pg, pl = load_probs(global_dir, stem), load_probs(local_dir, stem)
        w = np.asarray(w_per_image[stem], np.float32)[:, None, None]
        s = w * pg + (1 - w) * pl
        s /= s.sum(0, keepdims=True)
        np.save(out_cache / f"{stem}.npy", s.astype(np.float16))


# --------------------------------------------------------------------------------------------
# Self-test on synthetic data (no models, no real cache needed)
# --------------------------------------------------------------------------------------------
def selftest(tmp: Path):
    rng = np.random.default_rng(0)
    gdir, ldir = tmp / "g", tmp / "l"
    gdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(6):
        H, W = 300, 40
        gt = np.zeros((H, W), np.uint8)
        gt[:, 5:35] = 1
        for _ in range(8):
            y, x, s = rng.integers(0, H - 20), rng.integers(5, 30), rng.integers(2, 15)
            gt[y:y + s, x:x + max(1, s // 2)] = rng.integers(2, 4)
        onehot = np.eye(NC, dtype=np.float32)[gt].transpose(2, 0, 1)
        # global: blurry (good interior, bad small things); local: sharp but noisy
        lg = ndimage.uniform_filter(onehot, size=(1, 7, 7)) * 6 + rng.normal(0, .8, onehot.shape)
        ll = onehot * 4 + rng.normal(0, 1.6, onehot.shape)
        for lgt, d in ((lg, gdir), (ll, ldir)):
            p = np.exp(lgt - lgt.max(0))
            p /= p.sum(0)
            np.save(d / f"syn{i}.npy", p.astype(np.float16))
        np.save(tmp / f"syn{i}_gt.npy", gt)
        items.append((f"syn{i}", f"S{i // 2}"))
    global load_mask
    orig = load_mask
    load_mask = lambda stem: np.load(tmp / f"{stem}_gt.npy")  # noqa: E731
    try:
        # brute-force check of the safe-pixel shortcut on one image
        gt = load_mask("syn0")
        pg, pl = load_probs(gdir, "syn0"), load_probs(ldir, "syn0")
        fast, fu = grid_confusions(gt, pg, pl)
        for j in range(len(COMBOS)):
            w = COMBOS[j][:, None, None]
            s = w * pg + (1 - w) * pl
            s = s / s.sum(0, keepdims=True)  # with renormalisation, to prove it is argmax-irrelevant
            assert np.array_equal(fast[j], confusion(gt, s.argmax(0))), j
        print(f"selftest: safe-pixel shortcut == brute force for all 625 combos (unsafe frac {fu:.3f})")
        res = run(gdir, ldir, tmp / "out", items, spatial=True, k=3, repeats=5, n_boot=500, tag="selftest")
        assert res["D_insample_OPTIMISTIC"]["miou"] >= max(res["A_aux"]["miou"], res["B_ref_hires"]["miou"])
        # multi-dir averaging path (TTA-style) must run
        run([gdir, gdir], ldir, tmp / "out", items[:4], k=2, repeats=2, n_boot=100, tag="selftest_multi")
        print("selftest: PASS")
    finally:
        load_mask = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aux-cache", required=False,
                    help="AUX source: comma-separated dir names under cache root or abs paths; several are averaged "
                         "(worker1 tags: baseline512_512squash | unet40any_512squash | highres_native_tta | highres_scale0.5)")
    ap.add_argument("--ref-cache", default="highres_native", help="REFERENCE = high-res native (comparator B); "
                    "comma-separated dirs are averaged")
    ap.add_argument("--out", default=str(REPORT_DIR))
    ap.add_argument("--tag", default="fusion")
    ap.add_argument("--spatial", action="store_true", help="also evaluate pre-declared E options")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--limit", type=int, default=0, help="first N val images only (smoke test)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        import tempfile
        with tempfile.TemporaryDirectory(dir=os.environ.get("L_SCRATCH_JOB") or None) as d:
            selftest(Path(d))
        return
    def dirs(spec):
        ds = [Path(x) if os.path.isabs(x) else CACHE_ROOT / x for x in spec.split(",") if x]
        for d in ds:
            if not d.is_dir():
                raise SystemExit(f"missing cache dir {d}")
        return ds[0] if len(ds) == 1 else ds
    gd, ld = dirs(a.aux_cache), dirs(a.ref_cache)
    items = val_items()
    if a.limit:
        items = items[:a.limit]
    run(gd, ld, Path(a.out), items, spatial=a.spatial, k=a.k, repeats=a.repeats, n_boot=a.n_boot, tag=a.tag)


if __name__ == "__main__":
    main()
