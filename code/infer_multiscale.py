#!/usr/bin/env python
"""High-res model at a reduced input scale (candidate G, worker3). VAL-94 ONLY.

For scale s: image -> PIL BILINEAR resize to (round(W*s), round(H*s)) -> zero-pad to /16 -> logits ->
crop -> bilinear upsample (align_corners=False) to native HxW -> softmax.
Optional --tta: mean softmax over {id, hflip, vflip} (same as evaluate.py).
Reuses worker1's evaluate.py (ValSet, Runner, to_tensor), models_registry and metrics, so per-image rows
and the cache format are identical to evaluate.py:
  results: <out>/highres_scale<s>[_tta]/{per_image.csv, components.csv.gz, summary.json}
  cache  : <cache-dir>/highres_scale<s>[_tta]/<stem>.npz with uint8 q[4,H,W] = round(255*prob)  (read by cache_io)
"""
import argparse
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
import evaluate as E  # noqa: E402  (worker1 harness; main() is guarded)
import metrics as M  # noqa: E402
from models_registry import MODELS, load_model  # noqa: E402


def scaled_probs(runner, img, s, tta):
    H, W, _ = img.shape
    h, w = max(16, round(H * s)), max(16, round(W * s))
    small = np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
    try:
        return _scaled_whole(runner, small, H, W, tta), 0
    except torch.OutOfMemoryError:
        # fallback: worker1's tiled inference (default tile 1024x2048, overlap 128) at the scaled resolution,
        # softmax probs blended, then probs bilinearly upsampled to native. Flagged per image (oom_fallback=1).
        torch.cuda.empty_cache()
        p = runner.tiled(small, tta, 1024, 2048, 128)
        p = F.interpolate(p[None].float(), size=(H, W), mode="bilinear", align_corners=False)[0]
        return p / p.sum(0, keepdim=True), 1


def _scaled_whole(runner, small, H, W, tta):
    x = E.to_tensor(small, runner.device)
    probs = 0
    for d in runner._flips(tta):
        xi = torch.flip(x, d) if d else x
        l = runner._pad_forward(xi)
        l = torch.flip(l, d) if d else l
        up = F.interpolate(l, size=(H, W), mode="bilinear", align_corners=False)
        probs = probs + torch.softmax(up, 1)
    return (probs / len(runner._flips(tta)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="highres")
    ap.add_argument("--scales", nargs="+", type=float, default=[0.5])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-root", default=str(E.EEL), help="dir with images/ and masks/ (staged copy in jobs)")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--cache-dir", default="/scratch/users/pavijain/cs230_final/cache")
    ap.add_argument("--out", default="/scratch/users/pavijain/cs230_final/results_worker3")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    amp = not a.no_amp
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    rows = E.load_rows("val")  # hard-coded: never test
    assert len(rows) == 94 and all(r["split"].strip().lower() == "val" for r in rows)
    if a.limit:
        rows = rows[:a.limit]
    print(f"device={device} gpu={gpu} amp={amp} images={len(rows)}", flush=True)
    loader = torch.utils.data.DataLoader(E.ValSet(rows, a.data_root), batch_size=None, shuffle=False, collate_fn=E.identity,
                                         num_workers=a.workers)
    model, norm, train_res = load_model(a.model, device)
    runner = E.Runner(model, norm, device, amp)
    for s in a.scales:
        tag = f"{a.model}_scale{s:g}" + ("_tta" if a.tta else "") + (f"_limit{a.limit}" if a.limit else "")
        odir, cdir = Path(a.out) / tag, Path(a.cache_dir) / tag
        odir.mkdir(parents=True, exist_ok=True)
        if a.cache:
            cdir.mkdir(parents=True, exist_ok=True)
        recs, comps_all, t_start = [], [], time.time()
        for k, smp in enumerate(loader):
            H, W = smp["gt"].shape
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            prob, oom = scaled_probs(runner, smp["img"], s, a.tta)
            pred = prob.argmax(0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_inf = time.perf_counter() - t0
            pred = pred.cpu().numpy()
            if a.cache:
                q = torch.round(prob.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                np.savez_compressed(cdir / f"{Path(smp['filename']).stem}.npz", q=q)
            del prob
            m, comps = M.image_metrics(pred, smp["gt"])
            rec = {"filename": smp["filename"], "shoot": smp["shoot"], "H": H, "W": W, "infer_s": t_inf, "oom_fallback": oom}
            rec.update(M.conf_columns("cn_", m.pop("conf")))
            rec.update(M.conf_columns("c5_", M.grid512_confusion(pred, gt512=smp["gt512"])))
            m.pop("H"); m.pop("W")
            rec.update(m)
            recs.append(rec)
            if len(comps):
                cdf = pd.DataFrame(comps, columns=["class", "size", "correct"])
                cdf.insert(0, "filename", smp["filename"])
                comps_all.append(cdf)
            print(f"[{tag}] {k + 1}/{len(rows)} {smp['filename']} {W}x{H} infer={t_inf:.2f}s", flush=True)
        df = pd.DataFrame(recs)
        cdf = pd.concat(comps_all) if comps_all else pd.DataFrame(columns=["filename", "class", "size", "correct"])
        df.to_csv(odir / "per_image.csv", index=False)
        cdf.to_csv(odir / "components.csv.gz", index=False)
        summ = M.aggregate(df, cdf)
        summ.update({"tag": tag, "model": a.model, "checkpoint": MODELS[a.model][1], "scale": s, "tta": a.tta,
                     "split": "val", "gpu": gpu, "data_root": a.data_root, "amp": amp and device.type == "cuda",
                     "wall_s": time.time() - t_start,
                     "timing_S13": {"median_infer_s_excl_first3": float(df["infer_s"].iloc[3:].median()) if len(df) > 3
                                    else None, "n_timed": int(max(len(df) - 3, 0)), "batch": 1, "gpu": gpu,
                                    "amp": amp and device.type == "cuda",
                                    "includes": "resize + forward + logit upsample + softmax + argmax (cuda-synchronised); "
                                                "excludes uint8 cache write and metrics"}, "n_oom_fallback": int(df["oom_fallback"].sum()),
                     "upsampling": "logits bilinear (align_corners=False) to native then softmax; OOM fallback: tiled probs", "slurm_job": os.environ.get("SLURM_JOB_ID")})
        (odir / "summary.json").write_text(json.dumps(summ, indent=2))
        print(f"RESULT {tag}: native mIoU={summ['native']['miou']:.6f} "
              f"IoU={np.round(summ['native']['iou'], 4).tolist()} wall={summ['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
