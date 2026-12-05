"""Common evaluation harness (EVAL_PROTOCOL.md v1 + Amendments 1-3). Class mapping: 0 healthy, 1 background,
2 algae, 3 other epiphytes (Amendment 2).

Usage examples
  python evaluate.py --models highres --modes native --cache --check-tiled 1024x2048x128 512x512x64 \
                     --accept 0.82421 1e-4 native                                   # acceptance + cache (GPU)
  python evaluate.py --models baseline512 --modes 512squash --cache --accept 0.793667 2e-3 grid512
  python evaluate.py --models highres --modes tiled --files C22_blade03_2026-07-02.png --device cpu   # smoke test

Modes (inference reproduces diagnose_baseline.py / evaluate_finetuned.py: float /255, F.pad right/bottom to /16,
torch.autocast fp16 on CUDA, argmax of logits)
  512squash        : PIL BILINEAR resize to 512x512 exactly as train_unet.EelgrassDataset; logits bilinearly upsampled
                     (align_corners=False) to native HxW, softmax.  grid512 (c5_) = the model's own 512 argmax vs the
                     NEAREST-512 mask (historical, reproduces 0.793667); c5n_ = NEAREST-sampled native argmax (M6).
  native           : whole image (identity view).  native_hflip / native_vflip / native_hvflip: the SAME model on the
                     flipped image, output flipped back (single views, NOT averaged; for TTA built downstream).
  tiled            : overlapping native tiles (--tile-h/--tile-w/--overlap), linear-ramp blending of softmax.
  --check-tiled HxWxO ... (native mode): additionally runs tiled inference per image and records pixel agreement with
                     the full-image argmax and the tiled confusion (summary["tiled_check"]).
  For 512-trained models, native/tiled are a SCALE MISMATCH (blades ~13.7x vertically compressed in training); only
  with --allow-scale-mismatch, tag suffix "_SCALEMISMATCH_DIAG".
TTA (--tta): mean of softmax over {id, hflip, vflip} (convenience; flip views are also cacheable separately).
--accept VALUE TOL {native,grid512}: exit code 3 (and ACCEPT_FAIL file) if pooled mIoU deviates by more than TOL.
--metrics conf: confusion matrices only (fast; used for the train-set cache).

Outputs: <out>/<tag>/{per_image.csv, components.csv.gz, summary.json}; tag = <model>_<mode>[_tta][_<split>]
Cache (--cache; val, or train for the high-res correction-head inputs; never test):
  <cache>/<cache_name>/manifest.json, plus
  512squash    -> logits512.npz  {stem: float32 [4,512,512]}; native probs = cache_io.native_probs_from_logits512
                  (bilinear-logits upsample, align_corners=False, then softmax; exact)
  native views -> <stem>_logits.npy float16 [4,H,W] logits (default; exact on CUDA AMP); tiled/TTA -> <stem>.npy
                  float16 softmax; --cache-dtype u8 -> <stem>.npz uint8 q
  cache_name follows CACHE_NAMES (names requested by PI/worker3) and a symlink with the plain tag is created.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models_registry import MODELS, EEL, load_model, normalise  # noqa: E402
import metrics as M  # noqa: E402

SPLIT = EEL / "runs/unet_40ep_anygpu/split.csv"
VIEWS = {"native": (), "native_hflip": (3,), "native_vflip": (2,), "native_hvflip": (2, 3)}
MODES = ["512squash", "tiled"] + list(VIEWS)
# cache directory names agreed with PI / worker3 (val); train caches get a _train suffix
CACHE_NAMES = {"highres_native": "hires_native", "highres_native_hflip": "hires_hflip",
               "highres_native_vflip": "hires_vflip", "highres_native_hvflip": "hires_hvflip",
               "baseline512_512squash": "baseline512_up", "unet40any_512squash": "unet_40ep_anygpu",
               "highres_native_train": "hires_native_train", "highres_last_native": "hires_last"}


# ------------------------------------------------------------------ data
def load_rows(split):
    with open(SPLIT, newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"].strip().lower() == split]


class ValSet(torch.utils.data.Dataset):
    def __init__(self, rows, root=EEL):
        self.rows = rows
        self.root = Path(root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        fn = r["filename"]
        with Image.open(self.root / "images" / fn) as im:
            rgb = im.convert("RGB")
            img512 = np.asarray(rgb.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
            img = np.asarray(rgb, dtype=np.uint8)
        with Image.open(self.root / "masks" / f"{Path(fn).stem}_mask.tif") as im:
            gt_im = im.copy()
        gt = np.asarray(gt_im, dtype=np.int64)
        gt512 = np.asarray(gt_im.resize((512, 512), Image.Resampling.NEAREST), dtype=np.int64)
        return {"filename": fn, "shoot": r["shoot"], "img": img, "img512": img512, "gt": gt, "gt512": gt512}


def identity(x):
    return x


def to_tensor(img_u8, device):
    return torch.from_numpy(np.ascontiguousarray(img_u8.transpose(2, 0, 1))).float().div_(255.0).unsqueeze(0).to(device)


# ------------------------------------------------------------------ inference
class Runner:
    def __init__(self, model, norm, device, amp):
        self.model, self.norm, self.device, self.amp = model, norm, device, amp

    @torch.inference_mode()
    def logits(self, x):
        x = normalise(x, self.norm)
        if self.amp and self.device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                y = self.model(x)
        else:
            y = self.model(x)
        if isinstance(y, (tuple, list)):
            y = y[0]
        elif isinstance(y, dict):
            y = y["logits"]
        return y.float()

    def _flips(self, tta):
        return [(), (3,), (2,)] if tta else [()]

    def squash512(self, img512, H, W, tta):
        x = to_tensor(img512, self.device)
        probs, l512 = 0, 0
        for d in self._flips(tta):
            xi = torch.flip(x, d) if d else x
            l = self.logits(xi)
            l = torch.flip(l, d) if d else l
            l512 = l512 + l
            up = F.interpolate(l, size=(H, W), mode="bilinear", align_corners=False)
            probs = probs + torch.softmax(up, 1)
        n = len(self._flips(tta))
        return (probs / n)[0], (l512 / n)[0]

    def _pad_forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, (-w) % 16, 0, (-h) % 16))
        return self.logits(xp)[..., :h, :w]

    def native(self, img, tta):
        x = to_tensor(img, self.device)
        probs = 0
        for d in self._flips(tta):
            xi = torch.flip(x, d) if d else x
            l = self._pad_forward(xi)
            l = torch.flip(l, d) if d else l
            probs = probs + torch.softmax(l, 1)
        return (probs / len(self._flips(tta)))[0]

    def native_view(self, img, dims, return_logits=False):
        """Single flipped view: model(flip(x)) flipped back. dims=() identity, (3,) hflip, (2,) vflip, (2,3) both."""
        x = to_tensor(img, self.device)
        xi = torch.flip(x, dims) if dims else x
        l = self._pad_forward(xi)
        l = torch.flip(l, dims) if dims else l
        p = torch.softmax(l, 1)[0]
        return (p, l[0]) if return_logits else p

    def tiled(self, img, tta, tile_h, tile_w, overlap):
        H, W, _ = img.shape
        th = min(tile_h, H)
        tw = W if W <= tile_w else tile_w
        tw = min(tw, W)

        def starts(L, t):
            if L <= t:
                return [0]
            step = t - overlap
            s = list(range(0, L - t, step)) + [L - t]
            return sorted(set(s))

        def ramp(L, t, s):
            w = np.ones(t, np.float32)
            r = np.linspace(1.0 / (overlap + 1), 1.0, overlap, dtype=np.float32)
            if s > 0:
                w[:overlap] = np.minimum(w[:overlap], r)
            if s + t < L:
                w[-overlap:] = np.minimum(w[-overlap:], r[::-1])
            return w

        acc = torch.zeros((4, H, W), dtype=torch.float32, device=self.device)
        wsum = torch.zeros((1, H, W), dtype=torch.float32, device=self.device)
        x_full = to_tensor(img, self.device)
        for y0 in starts(H, th):
            for x0 in starts(W, tw):
                xt = x_full[..., y0:y0 + th, x0:x0 + tw]
                p = 0
                for d in self._flips(tta):
                    xi = torch.flip(xt, d) if d else xt
                    l = self._pad_forward(xi)
                    l = torch.flip(l, d) if d else l
                    p = p + torch.softmax(l, 1)
                p = (p / len(self._flips(tta)))[0]
                wy = torch.from_numpy(ramp(H, th, y0)).to(self.device)
                wx = torch.from_numpy(ramp(W, tw, x0)).to(self.device)
                w = wy[:, None] * wx[None, :]
                acc[:, y0:y0 + th, x0:x0 + tw] += p * w
                wsum[:, y0:y0 + th, x0:x0 + tw] += w
        return acc / wsum


# ------------------------------------------------------------------ main
def parse_tile(spec):
    h, w, o = (int(v) for v in spec.lower().split("x"))
    assert o >= 64, "overlap must be >= 64"
    return h, w, o


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def write_manifest(cdir, info):
    with open(cdir / "manifest.json", "w") as f:
        json.dump(info, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["512squash"], choices=MODES)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--split", default="val", choices=["val", "train", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="test-78 is evaluated ONCE at the end on the frozen final set (EVAL_PROTOCOL).")
    ap.add_argument("--allow-scale-mismatch", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--files", nargs="*", default=None, help="restrict to these filenames (smoke tests)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tile-h", type=int, default=1024)
    ap.add_argument("--tile-w", type=int, default=2048)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--check-tiled", nargs="*", default=[], help="tile specs HxWxO compared against full-image native")
    ap.add_argument("--metrics", default="full", choices=["full", "conf"])
    ap.add_argument("--accept", nargs=3, default=None, metavar=("MIOU", "TOL", "GRID"))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default="/scratch/users/pavijain/cs230_final/results/p0_eval")
    ap.add_argument("--data-root", default=str(EEL), help="dir with images/ and masks/ (stage to $L_SCRATCH_JOB in jobs)")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--cache-dir", default="/scratch/users/pavijain/cs230_final/cache")
    ap.add_argument("--cache-dtype", default="f16", choices=["f16", "u8"],
                    help="native-type caches: f16 -> <stem>.npy float16 softmax (default; no argmax ties, log p finite "
                         "except true underflow); u8 -> <stem>.npz q=round(255p)")
    ap.add_argument("--tag-suffix", default="")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        sys.exit("Refusing to touch test-78 without --allow-test (EVAL_PROTOCOL: once, at the end).")
    if args.cache and args.split == "test":
        sys.exit("No probability cache for test.")
    assert args.overlap >= 64
    tile_checks = [parse_tile(t) for t in args.check_tiled]
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    amp = (not args.no_amp) and device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"device={device} gpu={gpu_name} amp={amp} torch={torch.__version__}", flush=True)

    rows = load_rows(args.split)
    if args.files:
        rows = [r for r in rows if r["filename"] in set(args.files)]
    if args.limit:
        rows = rows[:args.limit]
    print(f"split={args.split} images={len(rows)}", flush=True)
    loader = torch.utils.data.DataLoader(ValSet(rows, args.data_root), batch_size=None, shuffle=False,
                                         collate_fn=identity, num_workers=args.workers, persistent_workers=False)
    accept_fail = []

    for name in args.models:
        model, norm, train_res = load_model(name, device)   # strict=True
        runner = Runner(model, norm, device, amp)
        for mode in args.modes:
            mismatch = (train_res == "512" and mode != "512squash") or (train_res == "native" and mode == "512squash")
            if mismatch and not args.allow_scale_mismatch:
                print(f"SKIP {name}/{mode}: scale mismatch (train_res={train_res}); use --allow-scale-mismatch", flush=True)
                continue
            if args.tta and mode in VIEWS and mode != "native":
                sys.exit("--tta only with native / 512squash / tiled")
            tag = f"{name}_{mode}" + ("_tta" if args.tta else "") + ("_SCALEMISMATCH_DIAG" if mismatch else "") \
                + (f"_{args.split}" if args.split != "val" else "") + args.tag_suffix
            odir = Path(args.out) / tag
            odir.mkdir(parents=True, exist_ok=True)
            partial = bool(args.files or args.limit)
            cname = CACHE_NAMES.get(tag, tag) if not partial else tag + "_partial"
            cdir = Path(args.cache_dir) / cname
            if args.cache:
                cdir.mkdir(parents=True, exist_ok=True)
                if not partial and cname != tag and not (Path(args.cache_dir) / tag).exists():
                    os.symlink(cname, Path(args.cache_dir) / tag)
            print(f"=== {tag} (train_res={train_res}, ckpt={MODELS[name][1]}, cache={cdir if args.cache else None})",
                  flush=True)
            recs, comps_all, l512_cache = [], [], {}
            t_start = time.time()
            warmed = False
            for k, s in enumerate(loader):
                H, W = s["gt"].shape
                oom = 0

                def infer():
                    if mode == "512squash":
                        return (*runner.squash512(s["img512"], H, W, args.tta), None)
                    if mode == "tiled":
                        return runner.tiled(s["img"], args.tta, args.tile_h, args.tile_w, args.overlap), None, None
                    if mode == "native" and args.tta:
                        return runner.native(s["img"], True), None, None
                    p, lg = runner.native_view(s["img"], VIEWS[mode], return_logits=True)
                    return p, None, lg

                if not warmed and args.warmup:   # S13: warm-ups on the first image, not timed
                    for _ in range(args.warmup):
                        try:
                            infer()
                        except torch.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            break
                    warmed = True
                sync(device)
                t0 = time.perf_counter()
                try:
                    prob, l512, lnat = infer()
                except torch.OutOfMemoryError:
                    if mode == "512squash":
                        raise
                    torch.cuda.empty_cache()
                    oom = 1
                    prob, l512, lnat = runner.tiled(s["img"], args.tta, args.tile_h, args.tile_w, args.overlap), None, None
                pred_t = prob.argmax(0)
                sync(device)
                t_inf = time.perf_counter() - t0
                pred = pred_t.cpu().numpy()
                pred512 = l512.argmax(0).cpu().numpy() if l512 is not None else None
                rec = {"filename": s["filename"], "shoot": s["shoot"], "site": s["shoot"][0], "H": H, "W": W,
                       "infer_s": t_inf, "oom_fallback": oom}
                for (th, tw, ov) in tile_checks:   # tiled vs full-image agreement (native identity view only)
                    ptile = runner.tiled(s["img"], False, th, tw, ov).argmax(0)
                    key = f"t{th}x{tw}x{ov}"
                    rec[f"{key}_agree"] = int((ptile == pred_t).sum().item())
                    rec.update(M.conf_columns(f"{key}_", M.confusion(ptile.cpu().numpy(), s["gt"])))
                    del ptile
                if args.cache:
                    if mode == "512squash":
                        l512_cache[Path(s["filename"]).stem] = l512.cpu().numpy().astype(np.float32)
                    elif args.cache_dtype == "f16" and lnat is not None:
                        # fp16 LOGITS: lossless w.r.t. the fp16-autocast model output on CUDA; softmax/argmax identical
                        np.save(cdir / f"{Path(s['filename']).stem}_logits.npy", lnat.to(torch.float16).cpu().numpy())
                    elif args.cache_dtype == "f16":
                        np.save(cdir / f"{Path(s['filename']).stem}.npy", prob.to(torch.float16).cpu().numpy())
                    else:
                        q = torch.round(prob.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                        np.savez_compressed(cdir / f"{Path(s['filename']).stem}.npz", q=q)
                del prob
                t1 = time.perf_counter()
                rec.update(M.conf_columns("cn_", M.confusion(pred, s["gt"])))
                rec.update(M.conf_columns("c5_", M.grid512_confusion(pred, gt512=s["gt512"], pred512=pred512)))
                if pred512 is not None:
                    rec.update(M.conf_columns("c5n_", M.grid512_confusion(pred, gt512=s["gt512"])))
                if args.metrics == "full":
                    m, comps = M.image_metrics(pred, s["gt"], hist=True)
                    m.pop("conf"); m.pop("H"); m.pop("W")
                    rec.update(m)
                    if len(comps):
                        cdf = pd.DataFrame(comps, columns=["class", "size", "correct", "conn"])
                        cdf.insert(0, "filename", s["filename"])
                        comps_all.append(cdf)
                rec["metric_s"] = time.perf_counter() - t1
                recs.append(rec)
                cn = np.array([[rec[f"cn_{i}{j}"] for j in range(4)] for i in range(4)])
                print(f"[{tag}] {k + 1}/{len(rows)} {s['filename']} {W}x{H} infer={t_inf:.2f}s "
                      f"metrics={rec['metric_s']:.2f}s img_mIoU(present)={M.image_miou_present(cn):.4f}"
                      + (" OOM->tiled" if oom else ""), flush=True)
            df = pd.DataFrame(recs)
            df.to_csv(odir / "per_image.csv", index=False)
            comps_df = pd.concat(comps_all) if comps_all else pd.DataFrame(columns=["filename", "class", "size", "correct", "conn"])
            if args.metrics == "full":
                comps_df.to_csv(odir / "components.csv.gz", index=False)
            summ = M.aggregate(df, comps_df if args.metrics == "full" else None)
            if "c5n_00" in df:
                summ["grid512_nearest_from_native"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in
                                                       M.from_confusion(M.conf_from_rows(df, "c5n_").sum(0)).items()}
            if tile_checks:
                tc = {}
                npx = int((df["H"] * df["W"]).sum())
                for (th, tw, ov) in tile_checks:
                    key = f"t{th}x{tw}x{ov}"
                    mt = M.from_confusion(M.conf_from_rows(df, f"{key}_").sum(0))
                    tc[key] = {"pixel_agreement": float(df[f"{key}_agree"].sum() / npx),
                               "min_image_agreement": float((df[f"{key}_agree"] / (df["H"] * df["W"])).min()),
                               "miou_tiled": float(mt["miou"]), "iou_tiled": mt["iou"].tolist(),
                               "delta_miou_tiled_minus_full": float(mt["miou"] - summ["native"]["miou"])}
                summ["tiled_check"] = tc
            summ.update({"tag": tag, "model": name, "checkpoint": MODELS[name][1], "train_res": train_res,
                         "mode": mode, "tta": args.tta, "scale_mismatch": mismatch, "split": args.split,
                         "device": str(device), "gpu": gpu_name, "amp": amp,
                         "tile": [args.tile_h, args.tile_w, args.overlap] if mode == "tiled" else None,
                         "n_oom_fallback": int(df["oom_fallback"].sum()),
                         "infer_s_median": float(df["infer_s"].median()), "infer_s_mean": float(df["infer_s"].mean()),
                         "infer_s_median_excl_first3": float(df["infer_s"].iloc[3:].median()) if len(df) > 3 else None,
                         "timing": f"batch 1, {args.warmup} warm-ups on image 1, cuda.synchronize, median over images",
                         "wall_s": time.time() - t_start, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                         "data_root": args.data_root, "metrics_level": args.metrics,
                         "cache": str(cdir) if args.cache else None})
            if args.accept:
                target, tol, grid = float(args.accept[0]), float(args.accept[1]), args.accept[2]
                got = summ["native"]["miou"] if grid == "native" else summ["grid512"]["miou"]
                ok = abs(got - target) <= tol
                summ["acceptance"] = {"target": target, "tol": tol, "grid": grid, "got": got, "pass": ok}
                print(f"ACCEPTANCE {tag}: {grid} mIoU={got:.6f} target={target} tol={tol} -> "
                      f"{'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    accept_fail.append(tag)
                    (odir / "ACCEPT_FAIL").write_text(json.dumps(summ["acceptance"]))
            with open(odir / "summary.json", "w") as f:
                json.dump(summ, f, indent=2)
            if args.cache:
                if l512_cache:
                    np.savez(cdir / "logits512.npz", **l512_cache)
                write_manifest(cdir, {
                    "model": name, "ckpt": MODELS[name][1], "mode": mode, "tta": args.tta, "split": args.split,
                    "n_images": len(df), "class_names": M.CLASS_NAMES,
                    "format": ("logits512.npz {stem: float32 [4,512,512]}" if mode == "512squash"
                               else ("<stem>_logits.npy float16 [4,H,W] LOGITS (exact fp16 autocast output); "
                                     "probs = softmax(float32(logits))" if mode in VIEWS and not args.tta else
                                     "<stem>.npy float16 [4,H,W] softmax")
                               if args.cache_dtype == "f16" else
                               "<stem>.npz key q: uint8 [4,H,W] = round(255*softmax); dequantise (q+0.5)/256 renormalised"),
                    "upsample": "bilinear-logits (align_corners=False) then softmax" if mode == "512squash" else None,
                    "flip_view": list(VIEWS.get(mode, ())) if mode in VIEWS else None,
                    "reader": "code/cache_io.py load_probs(<dir name>, stem, H, W)", "amp": amp, "gpu": gpu_name,
                    "slurm_job": os.environ.get("SLURM_JOB_ID"), "results": str(odir)})
            g5 = summ.get("grid512", {}).get("miou", float("nan"))
            print(f"RESULT {tag}: native mIoU={summ['native']['miou']:.6f} "
                  f"(mean/img {summ['native']['mean_per_image_miou']:.4f}) "
                  f"IoU[h,bg,alg,epi]={np.round(summ['native']['iou'], 4).tolist()} | grid512 mIoU={g5:.6f} "
                  f"| infer median {summ['infer_s_median']:.3f}s | wall={summ['wall_s']:.0f}s", flush=True)
        del model, runner
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if accept_fail:
        print(f"ACCEPTANCE FAILED: {accept_fail}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
