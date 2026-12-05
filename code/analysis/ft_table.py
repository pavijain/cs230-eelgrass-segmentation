"""Fine-tune results table (EVAL_PROTOCOL Amendment 8). CPU only, reads small files only.

For every run dir in $SCRATCH/cs230_final/runs/ with summary.json + val_per_image_confusion.npz (smoke_* excluded):
  - PRIMARY checkpoint = LAST eval step (summary["last_step"]); confusions = npz["step<last_step>"].
  - K0 = the step-0 eval stored in every run's npz (the unchanged init high-res best.pt). Checked identical across runs
    and against 0.824214 pooled.
  - pooled mIoU, per-class IoU, mean per-image mIoU (classes present in GT or pred), deltas vs K0,
    per-seed site-stratified paired shoot bootstrap (metrics.cluster_bootstrap_delta, 10k, seed 20261204) for
    dmIoU and d algae IoU vs K0; mean-per-image dmIoU bootstrap.
  - coverage bias: pooled predicted/GT area ratio per class.
  - groups (e.g. R600 = ft_R600_s*): per-seed values, seed mean and range. Seed = unit; pixels never pooled across seeds.
  - paired comparisons by seed: R600 - U600, R2400 - R600 (with per-seed bootstrap of the paired pooled delta).
  - Amendment-8 claim rules evaluated mechanically.
Outputs: results/ft_table.{md,csv,json}.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import metrics as M  # noqa: E402

RUNS = Path("/scratch/users/pavijain/cs230_final/runs")
SPLIT = Path.home() / "eelgrass-unet" / "unet_higher_resolution_model" / "split.csv"
OUT = CODE.parent / "results"
K0_REF = 0.824214
CN = ["healthy", "background", "algae", "epi"]
NB = 10000
SEED = 20261204


def read_split():
    rows = [l.rstrip("\r\n").split(",") for l in SPLIT.read_text().splitlines()]   # CRLF: strip \r
    hdr = [h.strip() for h in rows[0]]
    out = {}
    for r in rows[1:]:
        d = dict(zip(hdr, [x.strip() for x in r]))
        out[d["filename"]] = (d["shoot"], d["site"], d["split"])
    return out


def group_of(name):
    m = re.match(r"ft_([A-Z]+)(\d+)_s(\d+)$", name)
    if m:
        return f"{m.group(1)}{m.group(2)}", int(m.group(3)), "confirmatory"
    m = re.match(r"pilot_([A-Z]+)_s(\d+)$", name)
    if m:
        return f"pilot_{m.group(1)}600", int(m.group(2)), "pilot (observed before Amendment 8; NOT confirmatory)"
    return name, None, "other"


def summarize(conf):
    met = M.from_confusion(conf.sum(0))
    cov = conf.sum(0).sum(0) / np.maximum(conf.sum(0).sum(1), 1)          # pred area / GT area per class
    return {"miou": float(met["miou"]), "iou": [float(v) for v in met["iou"]],
            "img_miou": float(np.nanmean(M.image_miou_present(conf))), "coverage": [float(v) for v in cov]}


def load_runs(split):
    runs, notes = {}, []
    for d in sorted(RUNS.iterdir()):
        if d.name.startswith("smoke") or not (d / "summary.json").exists() or not (d / "val_per_image_confusion.npz").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        z = np.load(d / "val_per_image_confusion.npz")
        fns = [str(f) for f in z["filenames"]]
        key = f"step{s['last_step']}"
        if key not in z.files:
            notes.append(f"FLAG {d.name}: {key} missing from npz ({z.files}); skipped")
            continue
        conf, k0 = z[key].astype(np.int64), z["step0"].astype(np.int64)
        r = {"name": d.name, "summary": s, "fns": fns, "conf": conf, "k0": k0, "steps": sorted(z.files)}
        g, seed, kind = group_of(d.name)
        r.update(group=g, seed=seed, kind=kind)
        # consistency checks
        pm = M.from_confusion(conf.sum(0))["miou"]
        if abs(pm - s["last_miou"]) > 1e-6:
            notes.append(f"FLAG {d.name}: npz last-step pooled mIoU {pm:.6f} != summary last_miou {s['last_miou']:.6f}")
        if abs(M.from_confusion(k0.sum(0))["miou"] - s["step0_miou"]) > 1e-6:
            notes.append(f"FLAG {d.name}: npz step0 != summary step0_miou")
        if s.get("best_step") != s.get("last_step"):
            notes.append(f"NOTE {d.name}: best_step {s.get('best_step')} != last_step {s['last_step']} -> "
                         f"best.pt and the softmax cache are NOT the primary (last) checkpoint; use last.pt for figures")
        if "cache_recheck_miou" in s and abs(s["cache_recheck_miou"] - s["best_val_miou"]) > 1e-6:
            notes.append(f"FLAG {d.name}: cache recheck {s['cache_recheck_miou']:.6f} != best_val_miou {s['best_val_miou']:.6f}")
        missing = [f for f in fns if f not in split or split[f][2].lower() != "val"]
        if missing or len(fns) != 94:
            notes.append(f"FLAG {d.name}: {len(fns)} images, {len(missing)} not val in split.csv")
        runs[d.name] = r
    return runs, notes


def boot(a, b, shoots, sites, **kw):
    return M.cluster_bootstrap_delta(a, b, shoots, n_boot=NB, seed=SEED, sites=sites, **kw)


def fmt_ci(b, s=100):
    return f"{s * b['delta']:+.2f} [{s * b['ci95_low']:+.2f}, {s * b['ci95_high']:+.2f}]"


def main():
    split = read_split()
    runs, notes = load_runs(split)
    assert runs, "no finished runs"
    names = list(runs)
    fns = runs[names[0]]["fns"]
    for n in names:
        if runs[n]["fns"] != fns:
            raise SystemExit(f"image order differs in {n}")
    K0 = runs[names[0]]["k0"]
    for n in names:
        if not np.array_equal(runs[n]["k0"], K0):
            diff = np.abs(runs[n]["k0"] - K0).sum()
            notes.append(f"FLAG {n}: step-0 (K0) confusions differ from {names[0]} by {diff} px total "
                         f"(pooled mIoU {M.from_confusion(runs[n]['k0'].sum(0))['miou']:.6f}); each run is compared "
                         f"with its OWN step 0")
    shoots = np.array([split[f][0] for f in fns]); sites = np.array([split[f][1] for f in fns])
    k0s = summarize(K0)
    if abs(k0s["miou"] - K0_REF) > 1e-5:
        notes.append(f"FLAG K0 pooled {k0s['miou']:.6f} != reference {K0_REF}")
    k0_img = M.image_miou_present(K0)

    rows = [{"run": "K0 (high-res best.pt)", "group": "K0", "seed": "", "kind": "reference", "step": 0, **k0s}]
    per = {}
    for n in names:
        r = runs[n]
        k0 = r["k0"]
        s = summarize(r["conf"])
        bm = boot(r["conf"], k0, shoots, sites, stat="miou")
        ba = boot(r["conf"], k0, shoots, sites, stat="iou", cls=2)
        bi = M.bootstrap_delta_image_mean(M.image_miou_present(r["conf"]), M.image_miou_present(k0), shoots, n_boot=NB,
                                          seed=SEED, sites=sites)
        wl = M.paired_win_loss(r["conf"], k0)
        k0r = summarize(k0)
        row = {"run": n, "group": r["group"], "seed": r["seed"], "kind": r["kind"], "step": r["summary"]["last_step"],
               **s, "d_miou": s["miou"] - k0r["miou"], "d_algae": s["iou"][2] - k0r["iou"][2],
               "d_img_miou": s["img_miou"] - k0r["img_miou"], "boot_miou": bm, "boot_algae": ba, "boot_img_miou": bi,
               "win_loss_images": wl, "best_step": r["summary"].get("best_step"),
               "evals_in_npz": r["steps"]}
        rows.append(row)
        per[n] = row

    # groups: seed mean/range
    groups = {}
    for row in rows[1:]:
        groups.setdefault(row["group"], []).append(row)
    gsum = {}
    for g, rs in groups.items():
        def agg(v):
            v = np.array(v, float)
            return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_seeds": len(v)}
        gsum[g] = {"seeds": [r["seed"] for r in rs], "miou": agg([r["miou"] for r in rs]),
                   "d_miou": agg([r["d_miou"] for r in rs]), "algae": agg([r["iou"][2] for r in rs]),
                   "d_algae": agg([r["d_algae"] for r in rs]), "epi": agg([r["iou"][3] for r in rs]),
                   "img_miou": agg([r["img_miou"] for r in rs])}

    # paired comparisons by seed
    def by_seed(g):
        return {r["seed"]: r for r in groups.get(g, [])}
    pairs = []
    for ga, gb in [("R600", "U600"), ("R2400", "R600")]:
        A, B = by_seed(ga), by_seed(gb)
        common = sorted(set(A) & set(B))
        per_seed = []
        for sd in common:
            ca, cb = runs[A[sd]["run"]]["conf"], runs[B[sd]["run"]]["conf"]
            per_seed.append({"seed": sd, "d_miou": A[sd]["miou"] - B[sd]["miou"],
                             "d_algae": A[sd]["iou"][2] - B[sd]["iou"][2],
                             "boot_miou": boot(ca, cb, shoots, sites, stat="miou"),
                             "boot_algae": boot(ca, cb, shoots, sites, stat="iou", cls=2)})
        pairs.append({"a": ga, "b": gb, "seeds": common, "per_seed": per_seed,
                      "mean_d_miou": float(np.mean([p["d_miou"] for p in per_seed])) if per_seed else None,
                      "mean_d_algae": float(np.mean([p["d_algae"] for p in per_seed])) if per_seed else None})

    # Amendment-8 claim rules (mechanical)
    claims = {}
    r600 = by_seed("R600")
    fresh = [s for s in (1, 2) if s in r600]
    if fresh:
        ok = len(fresh) == 2 and all(r600[s]["d_miou"] >= 0.01 for s in fresh)
        claims["ft_improves_over_K0"] = {"rule": "R600 - K0 >= +1.0 pp mIoU on BOTH fresh seeds (1, 2)",
                                         "per_seed_pp": {s: 100 * r600[s]["d_miou"] for s in fresh},
                                         "met": bool(ok), "complete": len(fresh) == 2}
    p = pairs[0]
    if p["per_seed"]:
        ok = len(p["seeds"]) == 2 and all(x["d_miou"] > 0 for x in p["per_seed"]) and p["mean_d_miou"] > 0.005
        claims["sampler_matters"] = {"rule": "R600 - U600 > 0 on both paired seeds (1, 2) AND mean > 0.5 pp",
                                     "per_seed_pp": {x["seed"]: 100 * x["d_miou"] for x in p["per_seed"]},
                                     "mean_pp": 100 * p["mean_d_miou"], "met": bool(ok),
                                     "complete": len(p["seeds"]) == 2}

    OUT.mkdir(parents=True, exist_ok=True)
    js = {"k0": k0s, "runs": rows[1:], "groups": gsum, "pairs": pairs, "claims": claims, "notes": notes,
          "bootstrap": {"n": NB, "seed": SEED, "unit": "shoot, resampled within site (A/C/E)", "ci": "percentile 95%",
                        "caveat": "24 shoots; percentile CI likely under-covers (M9). Per seed only; seeds never pooled."},
          "primary_checkpoint": "last eval step (Amendment 8)", "n_val_images": len(fns),
          "n_shoots": int(len(np.unique(shoots)))}
    (OUT / "ft_table.json").write_text(json.dumps(js, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    with open(OUT / "ft_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "group", "seed", "kind", "step", "miou", "iou_healthy", "iou_background", "iou_algae", "iou_epi",
                    "img_miou", "cov_healthy", "cov_background", "cov_algae", "cov_epi", "d_miou", "d_miou_lo", "d_miou_hi",
                    "d_algae", "d_algae_lo", "d_algae_hi", "d_img_miou", "d_img_miou_lo", "d_img_miou_hi",
                    "img_wins", "img_losses", "best_step"])
        for r in rows:
            b = lambda k: [r[k]["delta"], r[k]["ci95_low"], r[k]["ci95_high"]] if k in r else ["", "", ""]  # noqa: E731
            w.writerow([r["run"], r["group"], r["seed"], r["kind"], r["step"], r["miou"], *r["iou"], r["img_miou"],
                        *r["coverage"], *b("boot_miou"), *b("boot_algae"), *b("boot_img_miou"),
                        r.get("win_loss_images", {}).get("wins", ""), r.get("win_loss_images", {}).get("losses", ""),
                        r.get("best_step", "")])

    L = ["# Fine-tuning results (native val-94; Amendment 8). Generated by code/analysis/ft_table.py", "",
         f"K0 = high-res best.pt, taken from the step-0 eval stored in each run (pooled mIoU {k0s['miou']:.6f}). "
         "Primary checkpoint = LAST step. Values in %. Δ CIs: per-seed paired shoot bootstrap within site "
         f"({NB} resamples, seed {SEED}; 24 shoots, percentile CI, likely under-covers). Seeds are never pooled.", "",
         "## Per run", "",
         "| run | kind | step | mIoU | healthy | bg | algae | epi | img-mean mIoU | ΔmIoU vs K0 [95% CI] | Δalgae vs K0 [95% CI] | Δimg-mean mIoU [CI] | img W/L |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        iou = " | ".join(f"{100 * v:.2f}" for v in r["iou"])
        if r["group"] == "K0":
            L.append(f"| K0 | reference | 0 | {100 * r['miou']:.2f} | {iou} | {100 * r['img_miou']:.2f} | – | – | – | – |")
        else:
            wl = r["win_loss_images"]
            L.append(f"| {r['run']} | {'pilot' if 'pilot' in r['kind'] else r['kind']} | {r['step']} | {100 * r['miou']:.2f} | {iou} | "
                     f"{100 * r['img_miou']:.2f} | {fmt_ci(r['boot_miou'])} | {fmt_ci(r['boot_algae'])} | "
                     f"{fmt_ci(r['boot_img_miou'])} | {wl['wins']}/{wl['losses']} |")
    L += ["", "## Seed summary (mean [min, max] over seeds; pp for Δ)", "",
          "| group | seeds | mIoU | ΔmIoU vs K0 | algae IoU | Δalgae vs K0 | epi IoU |", "|---|---|---|---|---|---|---|"]
    for g, s in gsum.items():
        f3 = lambda a: f"{100 * a['mean']:.2f} [{100 * a['min']:.2f}, {100 * a['max']:.2f}]"  # noqa: E731
        f3d = lambda a: f"{100 * a['mean']:+.2f} [{100 * a['min']:+.2f}, {100 * a['max']:+.2f}]"  # noqa: E731
        L.append(f"| {g} | {s['seeds']} | {f3(s['miou'])} | {f3d(s['d_miou'])} | {f3(s['algae'])} | "
                 f"{f3d(s['d_algae'])} | {f3(s['epi'])} |")
    L += ["", "## Paired by seed", ""]
    for p in pairs:
        if not p["per_seed"]:
            L.append(f"- {p['a']} − {p['b']}: not available yet (no common seeds among finished runs).")
            continue
        for x in p["per_seed"]:
            L.append(f"- {p['a']} − {p['b']}, seed {x['seed']}: ΔmIoU {fmt_ci(x['boot_miou'])} pp; "
                     f"Δalgae {fmt_ci(x['boot_algae'])} pp")
        L.append(f"- {p['a']} − {p['b']} seed mean: ΔmIoU {100 * p['mean_d_miou']:+.2f} pp, "
                 f"Δalgae {100 * p['mean_d_algae']:+.2f} pp (seeds {p['seeds']})")
    L += ["", "## Coverage bias: pooled predicted / GT area per class", "",
          "| run | healthy | background | algae | epi |", "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['run'] if r['group'] != 'K0' else 'K0'} | " + " | ".join(f"{v:.3f}" for v in r["coverage"]) + " |")
    L += ["", "## Amendment-8 claim rules (mechanical)", ""]
    if not claims:
        L.append("- No confirmatory R600 runs finished yet.")
    for k, c in claims.items():
        L.append(f"- {k}: rule '{c['rule']}' → {'MET' if c['met'] else 'NOT MET'}"
                 f"{'' if c['complete'] else ' (INCOMPLETE: not all seeds finished)'}; per-seed pp "
                 + ", ".join(f"s{s}: {v:+.2f}" for s, v in c["per_seed_pp"].items())
                 + (f"; mean {c['mean_pp']:+.2f}" if "mean_pp" in c else ""))
    L += ["", "## Checks / flags", ""] + ([f"- {n}" for n in notes] or ["- none"])
    (OUT / "ft_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
