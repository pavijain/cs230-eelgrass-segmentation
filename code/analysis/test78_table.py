"""Test-78 table (frozen list methods/TEST78_FROZEN_LIST.md; scored ONCE; no decisions depend on it). CPU, small files.

Reads evaluate.py outputs <root>/<model>_native_test/per_image.csv (cn_ij = per-image native confusion, rows GT).
root = $SCRATCH/cs230_final/results/test78 (fallback: cs230_final/results/test78 home copy).
Per model: pooled mIoU, per-class IoU, mean per-image mIoU, coverage; per fine-tuned model (one seed each): Δ vs K0
(highres) with paired site-stratified shoot bootstrap (10k, seed 20261204) for mIoU and algae IoU; group seed
mean/range; paired R600 - U600 and R2400 - R600 by seed. Shoot/site from split.csv (CRLF stripped), checked against
the csv columns; all 78 images must be split == test and identical across models.
Outputs: results/test78_table.{md,csv,json}. Run only after the test78 job has finished.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_table as T  # noqa: E402
import metrics as M  # noqa: E402

SUFFIX = "_native_test"
ROOTS = [Path("/scratch/users/pavijain/cs230_final/results/test78"), T.CODE.parent / "results" / "test78"]
MODELS = ["highres", "ft_R600_s1", "ft_R600_s2", "ft_U600_s0", "ft_U600_s1", "ft_U600_s2", "ft_R2400_s1", "ft_R2400_s2"]


def main():
    split = T.read_split()
    data, notes = {}, []
    for m in MODELS:
        f = next((r / f"{m}{SUFFIX}" / "per_image.csv" for r in ROOTS
                  if (r / f"{m}{SUFFIX}" / "per_image.csv").exists()), None)
        if f is None:
            notes.append(f"MISSING {m}: no per_image.csv")
            continue
        df = pd.read_csv(f).sort_values("filename").reset_index(drop=True)
        data[m] = (df, M.conf_from_rows(df, "cn_"), f)
    assert "highres" in data, "K0 (highres) test results missing"
    df0 = data["highres"][0]
    fns = list(df0["filename"])
    if len(fns) != 78:
        notes.append(f"FLAG K0 has {len(fns)} test images, expected 78")
    bad = [f for f in fns if f not in split or split[f][2].lower() != "test"]
    if bad:
        notes.append(f"FLAG {len(bad)} images not split==test: {bad[:3]}")
    shoots = np.array([split[f][0] for f in fns]); sites = np.array([split[f][1] for f in fns])
    if "shoot" in df0 and list(df0["shoot"].astype(str)) != list(shoots):
        notes.append("FLAG per_image.csv shoot column disagrees with split.csv")
    for m, (df, _, _) in data.items():
        if list(df["filename"]) != fns:
            raise SystemExit(f"image set differs for {m}")
        sj = data[m][2].parent / "summary.json"
        if sj.exists():
            s = json.loads(sj.read_text())
            pm = M.from_confusion(data[m][1].sum(0))["miou"]
            sm = s.get("native", {}).get("miou")
            if sm is not None and abs(sm - pm) > 1e-6:
                notes.append(f"FLAG {m}: recomputed pooled mIoU {pm:.6f} != summary.json {sm:.6f}")
    K0 = data["highres"][1]
    k0s = T.summarize(K0)
    rows = [{"run": "K0 (highres)", "group": "K0", "seed": "", **k0s}]
    for m in MODELS[1:]:
        if m not in data:
            continue
        c = data[m][1]
        s = T.summarize(c)
        g, sd, _ = T.group_of(m)
        rows.append({"run": m, "group": g, "seed": sd, **s, "d_miou": s["miou"] - k0s["miou"],
                     "d_algae": s["iou"][2] - k0s["iou"][2], "d_img_miou": s["img_miou"] - k0s["img_miou"],
                     "boot_miou": T.boot(c, K0, shoots, sites, stat="miou"),
                     "boot_algae": T.boot(c, K0, shoots, sites, stat="iou", cls=2),
                     "win_loss_images": M.paired_win_loss(c, K0)})
    groups = {}
    for r in rows[1:]:
        groups.setdefault(r["group"], []).append(r)
    pairs = []
    for ga, gb in [("R600", "U600"), ("R2400", "R600")]:
        A = {r["seed"]: r for r in groups.get(ga, [])}; B = {r["seed"]: r for r in groups.get(gb, [])}
        for sd in sorted(set(A) & set(B)):
            ca, cb = data[A[sd]["run"]][1], data[B[sd]["run"]][1]
            pairs.append({"a": ga, "b": gb, "seed": sd, "boot_miou": T.boot(ca, cb, shoots, sites, stat="miou"),
                          "boot_algae": T.boot(ca, cb, shoots, sites, stat="iou", cls=2)})
    n_shoots = int(len(np.unique(shoots)))
    res = {"k0": k0s, "runs": rows[1:], "pairs": pairs, "notes": notes, "n_images": len(fns), "n_shoots": n_shoots,
           "sources": {m: str(v[2]) for m, v in data.items()}}
    T.OUT.mkdir(parents=True, exist_ok=True)
    (T.OUT / "test78_table.json").write_text(json.dumps(res, indent=2, default=str))
    with open(T.OUT / "test78_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "group", "seed", "miou", "iou_healthy", "iou_background", "iou_algae", "iou_epi", "img_miou",
                    "cov_healthy", "cov_background", "cov_algae", "cov_epi", "d_miou", "d_miou_lo", "d_miou_hi",
                    "d_algae", "d_algae_lo", "d_algae_hi"])
        for r in rows:
            b = lambda k: [r[k]["delta"], r[k]["ci95_low"], r[k]["ci95_high"]] if k in r else ["", "", ""]  # noqa: E731
            w.writerow([r["run"], r["group"], r["seed"], r["miou"], *r["iou"], r["img_miou"], *r["coverage"],
                        *b("boot_miou"), *b("boot_algae")])
    L = ["# Test-78 results (frozen list; scored ONCE; reporting only, no decision depends on these). code/analysis/test78_table.py", "",
         f"{len(fns)} test images, {n_shoots} shoots. Native full image, fp16 AMP, no TTA, last.pt of each run. Values in %. "
         "Δ CIs: per-seed paired site-stratified shoot bootstrap (10k, seed 20261204); few shoots → percentile CI may under-cover. "
         "Disclosure: test-78 is NOT pristine (evaluated Aug 2026 on 5 earlier models; partly used by an older MLP).", "",
         "| model | mIoU | healthy | bg | algae | epi | img-mean mIoU | ΔmIoU vs K0 [95% CI] | Δalgae vs K0 [95% CI] | img W/L |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        iou = " | ".join(f"{100 * v:.2f}" for v in r["iou"])
        if r["group"] == "K0":
            L.append(f"| K0 (high-res) | {100 * r['miou']:.2f} | {iou} | {100 * r['img_miou']:.2f} | – | – | – |")
        else:
            wl = r["win_loss_images"]
            L.append(f"| {r['run']} | {100 * r['miou']:.2f} | {iou} | {100 * r['img_miou']:.2f} | {T.fmt_ci(r['boot_miou'])} | "
                     f"{T.fmt_ci(r['boot_algae'])} | {wl['wins']}/{wl['losses']} |")
    L += ["", "## Seed summary (mean [min, max])", "", "| group | seeds | mIoU | ΔmIoU vs K0 | algae | Δalgae vs K0 |", "|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        def a3(v, sg=""):
            v = 100 * np.array(v)
            return f"{v.mean():{sg}.2f} [{v.min():{sg}.2f}, {v.max():{sg}.2f}]"
        L.append(f"| {g} | {[r['seed'] for r in rs]} | {a3([r['miou'] for r in rs])} | {a3([r['d_miou'] for r in rs], '+')} | "
                 f"{a3([r['iou'][2] for r in rs])} | {a3([r['d_algae'] for r in rs], '+')} |")
    L += ["", "## Paired by seed", ""] + [f"- {p['a']} − {p['b']}, seed {p['seed']}: ΔmIoU {T.fmt_ci(p['boot_miou'])} pp; "
                                         f"Δalgae {T.fmt_ci(p['boot_algae'])} pp" for p in pairs]
    L += ["", "## Coverage (pooled predicted / GT area: healthy, bg, algae, epi)", ""]
    L += [f"- {r['run']}: " + ", ".join(f"{v:.3f}" for v in r["coverage"]) for r in rows]
    L += ["", "## Checks / flags", ""] + ([f"- {n}" for n in notes] or ["- none"])
    (T.OUT / "test78_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _walk(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                yield k, v
            else:
                yield from _walk(v)


if __name__ == "__main__":
    main()
