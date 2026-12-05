"""Main results tables for the report, from evaluate.py output dirs (per_image.csv + components.csv.gz + summary.json).

python report_tables.py --ref "High-res=<dir>" --runs "512 baseline=<dir>" "Method X=<dir>" ... \
       --out <dir> [--n-boot 10000]

Writes into --out (markdown + CSV for each table):
  T1_main        pooled mIoU, delta vs REF [95% site-stratified shoot-bootstrap CI], mean-per-image mIoU (+delta, CI),
                 per-image W/L/T, per-class IoU and Dice, mean Dice, inference median (GPU)
  T2_boundary    3-px band recall/precision, BF(3px) pooled F and per-image mean, for algae / other epiphyte
                 (healthy reported as secondary)
  T3_components  small-component mean recall and detection rate (>=50% px) per size bin, algae / other epiphyte (8-conn)
  T4_coverage    blade-relative coverage MAE / signed bias (pp) for algae, other epiphyte, total epiphyte (blade={0,2,3})
All deltas are A - REF. Statistics follow EVAL_PROTOCOL Amendment 3 (seed 20261204). Class mapping: 0 healthy,
1 background, 2 algae, 3 other epiphytes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

SHORT = {"healthy": "Healthy", "background": "Bkg", "algae": "Algae", "other_epiphyte": "Epi"}


def parse_run(s):
    label, d = s.split("=", 1)
    return label.strip(), Path(d.strip())


def load(d):
    df = pd.read_csv(d / "per_image.csv")
    comps = d / "components.csv.gz"
    comps = pd.read_csv(comps) if comps.exists() else None
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    agg = M.aggregate(df, comps)
    return df, comps, agg, summ


def fmt_ci(r, scale=100, nd=2):
    return f"{scale * r['delta']:+.{nd}f} [{scale * r['ci95_low']:+.{nd}f}, {scale * r['ci95_high']:+.{nd}f}]"


def pct(x, nd=1):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}"


def to_md(df):
    """Minimal GitHub-markdown table (no tabulate dependency in the venv)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def write(df, out, name, title, notes):
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    md = f"### {title}\n\n" + to_md(df) + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (out / f"{name}.md").write_text(md)
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help='"label=dir" of the reference (high-res model)')
    ap.add_argument("--runs", nargs="+", default=[], help='"label=dir" ...')
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=M.BOOT_SEED)
    a = ap.parse_args()
    out = Path(a.out)
    ref_label, ref_dir = parse_run(a.ref)
    runs = [(ref_label, ref_dir)] + [parse_run(r) for r in a.runs]
    data = {lab: load(d) for lab, d in runs}
    ref_df = data[ref_label][0]
    n_img = len(ref_df)

    # ---------------- T1 main
    rows = []
    for lab, d in runs:
        df, comps, agg, summ = data[lab]
        nat = agg["native"]
        row = {"Method": lab + (" (ref)" if lab == ref_label else ""),
               "mIoU pooled": f"{100 * nat['miou']:.2f}",
               "Δ pooled vs ref [95% CI]": "–",
               "mIoU mean/img": f"{100 * nat['mean_per_image_miou']:.2f}",
               "Δ mean/img [95% CI]": "–", "W/L/T": "–"}
        if lab != ref_label:
            assert set(df["filename"]) == set(ref_df["filename"]), f"{lab}: image set differs from ref"
            df_al = df.set_index("filename").loc[ref_df["filename"]].reset_index()
            ca, cb = M.conf_from_rows(df_al, "cn_"), M.conf_from_rows(ref_df, "cn_")
            sites = ref_df["shoot"].astype(str).str[0].values
            r1 = M.cluster_bootstrap_delta(ca, cb, ref_df["shoot"].values, a.n_boot, a.seed, sites=sites)
            r2 = M.bootstrap_delta_image_mean(M.image_miou_present(ca), M.image_miou_present(cb),
                                              ref_df["shoot"].values, a.n_boot, a.seed, sites=sites)
            wl = M.paired_win_loss(ca, cb)
            row.update({"Δ pooled vs ref [95% CI]": fmt_ci(r1), "Δ mean/img [95% CI]": fmt_ci(r2),
                        "W/L/T": f"{wl['wins']}/{wl['losses']}/{wl['ties']}"})
            if np.sign(r1["delta"]) != np.sign(r2["delta"]):
                row["Method"] += " †"
        for c, name in enumerate(M.CLASS_NAMES):
            row[f"IoU {SHORT[name]}"] = f"{100 * nat['iou'][c]:.2f}"
        for c, name in enumerate(M.CLASS_NAMES):
            row[f"Dice {SHORT[name]}"] = f"{100 * nat['dice'][c]:.2f}"
        row["mDice"] = f"{100 * nat['mdice']:.2f}"
        t = summ.get("infer_s_median")
        row["Time/img (s)"] = f"{t:.3f}" if t is not None else "–"
        rows.append(row)
    gpus = sorted({str(data[l][3].get("gpu")) for l, _ in runs})
    md = [write(pd.DataFrame(rows), out, "T1_main",
                f"Main results, val-{n_img}, native resolution (IoU/Dice in %, deltas in pp)",
                ["Pooled = one confusion matrix over all val pixels; mean/img = mean over images of the mIoU over classes "
                 "present in GT or prediction (M8/M10).",
                 f"CI: {a.n_boot} paired, site-stratified shoot resamples, percentile 95%, seed {a.seed}; 24 shoot clusters, "
                 "so the CI under-covers (M9). Delta = method minus reference.",
                 "W/L/T: per-image wins/losses/ties of image mIoU against the reference (images are shoot-clustered).",
                 "† pooled and mean-per-image deltas disagree in sign.",
                 f"Time: median s/image, batch 1, 3 warm-ups, cuda.synchronize; GPU(s): {', '.join(gpus)}.",
                 "Val was used for checkpoint selection of every reference model (selection-optimistic; see M2)."])]

    # ---------------- T2 boundary
    rows = []
    for lab, _ in runs:
        b = data[lab][2].get("boundary", {})
        row = {"Method": lab}
        for name in ("algae", "other_epiphyte", "healthy"):
            x = b.get(name, {})
            tag = SHORT[name]
            row[f"{tag} bnd R"] = pct(x.get("boundary_recall"))
            row[f"{tag} bnd P"] = pct(x.get("boundary_precision"))
            row[f"{tag} int R"] = pct(x.get("interior_recall"))
            if name != "healthy":
                none = not x.get("BF_n_images")   # class absent in GT and prediction everywhere
                row[f"{tag} BF pooled"] = "–" if none else pct(x.get("BF_pooled_F"))
                row[f"{tag} BF mean/img"] = "–" if none else pct(x.get("BF_mean_per_image"))
        rows.append(row)
    md.append(write(pd.DataFrame(rows), out, "T2_boundary", "Boundary accuracy (%), 3-px native band",
                    ["bnd R = recall of GT class-c pixels in the band region & ~erode(region, 3x3 square, 3 iter, border_value=1); "
                     "int R = recall of the interior; bnd P = precision of predicted-c band pixels.",
                     "BF = boundary F-score of 1-px contours, tolerance 3 px Euclidean; pooled over pixels and mean over "
                     "images where the class appears. Healthy columns are secondary (Amendment 3)."]))

    # ---------------- T3 components
    rows = []
    for lab, _ in runs:
        cs = data[lab][2].get("components", {})
        for name in ("algae", "other_epiphyte"):
            x = cs.get(name, {})
            row = {"Method": lab, "Class": SHORT[name]}
            for _, _, bn in M.SIZE_BINS:
                v = x.get(bn, {})
                row[f"{bn} R/Det (n)"] = (f"{pct(v.get('mean_recall'))}/{pct(v.get('detection_rate'))} ({v.get('count', 0)})"
                                          if v else "–")
            v = x.get("sub_resolvable_lt5", {})
            row["<5 R (n)"] = f"{pct(v.get('mean_recall'))} ({v.get('count', 0)})" if v else "–"
            rows.append(row)
    md.append(write(pd.DataFrame(rows), out, "T3_components", "Small-component recall / detection (%) by GT size (native px)",
                    ["GT connected components, 8-connectivity. R = mean per-component pixel recall; Det = fraction of "
                     "components with >=50% of pixels correct; n = number of GT components (pooled over images).",
                     "Historical 4-connectivity values (milestone reconciliation) are in summary.json components_hist_4conn."]))

    # ---------------- T4 coverage
    rows = []
    for lab, _ in runs:
        cov = data[lab][2].get("coverage", {})
        row = {"Method": lab}
        for tag, nm in (("2", "Algae"), ("3", "Epi"), ("epi", "Total epiphyte")):
            x = cov.get(f"blade_{tag}", {})
            row[f"{nm} MAE"] = f"{x['MAE_pp']:.2f}" if x else "–"
            row[f"{nm} bias"] = f"{x['bias_pp']:+.2f}" if x else "–"
        rows.append(row)
    md.append(write(pd.DataFrame(rows), out, "T4_coverage", "Coverage error (percentage points, blade-relative)",
                    ["Coverage = class pixels / blade pixels (classes {0,2,3}); per-image error = predicted − GT; "
                     "MAE and signed bias averaged over images (Amendment 2 denominator)."]))
    (out / "ALL_TABLES.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
