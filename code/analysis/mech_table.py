"""Mechanism-probe table (EVAL_PROTOCOL Amendments 10 / 10b; EXPLORATORY, grade C). CPU, small files only.

Runs: mech_U600_bntrain_s{1,2} (M-b: arm U, 600 steps, BN train) and mech_C214_bnfrozen_s{1,2} (M-a: arm C whole-image
batch-1, BN frozen, 214 steps). Primary = last step. Each is compared with K0 (its own step-0 eval) and with the
BN-frozen ft_U600 run of the SAME seed (paired shoot bootstrap, same settings as ft_table.py).
10b claim rules, applied literally:
  R1 "frozen BN is necessary for the gain": M-b - K0 < +1 pp on BOTH seeds {1,2} AND U600 - K0 >= +3.7 pp on the same seeds
     ("is +3.7 pp" read as >= 3.7; the values are printed so either reading can be checked).
  R2 "whole-image batch-1 with frozen BN suffices": M-a - K0 >= +3 pp on BOTH seeds {1,2}.
Outputs: results/mech_table.{md,json}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ft_table as T  # noqa: E402
import metrics as M  # noqa: E402

PROBES = {"M-b (U600, BN train)": "mech_U600_bntrain_s{}", "M-a (C214 whole-image b1, BN frozen)": "mech_C214_bnfrozen_s{}"}
CTRL = "ft_U600_s{}"
SEEDS = (1, 2)


def main():
    split = T.read_split()
    runs, notes = T.load_runs(split)
    fns = runs[CTRL.format(1)]["fns"]
    shoots = np.array([split[f][0] for f in fns]); sites = np.array([split[f][1] for f in fns])
    res, L = {"probes": {}, "notes": notes}, []
    L += ["# Mechanism probes (Amendments 10/10b) — EXPLORATORY, native val-94, last step. code/analysis/mech_table.py", "",
          "Δ in pp; CIs = per-seed paired site-stratified shoot bootstrap (10k, seed 20261204; 24 shoots, may under-cover).", "",
          "| probe | seed | run | last step | mIoU | healthy | bg | algae | epi | Δ vs K0 [CI] | Δalgae vs K0 | Δ vs U600 same seed [CI] | Δalgae vs U600 [CI] | algae cov |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ctrl_d = {}
    for sd in SEEDS:
        c = runs.get(CTRL.format(sd))
        if c:
            k0m = M.from_confusion(c["k0"].sum(0))
            ctrl_d[sd] = M.from_confusion(c["conf"].sum(0))["miou"] - k0m["miou"]
            s = T.summarize(c["conf"])
            L.append(f"| control U600 (BN frozen) | {sd} | {c['name']} | {c['summary']['last_step']} | {100 * s['miou']:.2f} | "
                     + " | ".join(f"{100 * v:.2f}" for v in s["iou"]) + f" | {100 * ctrl_d[sd]:+.2f} | "
                     f"{100 * (s['iou'][2] - k0m['iou'][2]):+.2f} | – | – | {s['coverage'][2]:.3f} |")
    for label, pat in PROBES.items():
        res["probes"][label] = {}
        for sd in SEEDS:
            name = pat.format(sd)
            if name not in runs:
                L.append(f"| {label} | {sd} | {name} | MISSING | | | | | | | | | | |")
                continue
            r, c = runs[name], runs[CTRL.format(sd)]
            if r["fns"] != fns:
                raise SystemExit(f"image order differs: {name}")
            s = T.summarize(r["conf"]); k0m = M.from_confusion(r["k0"].sum(0))
            bk = T.boot(r["conf"], r["k0"], shoots, sites, stat="miou")
            bc = T.boot(r["conf"], c["conf"], shoots, sites, stat="miou")
            bca = T.boot(r["conf"], c["conf"], shoots, sites, stat="iou", cls=2)
            d = {"run": name, "last_step": r["summary"]["last_step"], "best_step": r["summary"].get("best_step"),
                 "evals": r["steps"], **s, "d_k0": s["miou"] - k0m["miou"], "d_algae_k0": s["iou"][2] - k0m["iou"][2],
                 "boot_k0": bk, "boot_vs_u600": bc, "boot_algae_vs_u600": bca}
            res["probes"][label][sd] = d
            L.append(f"| {label} | {sd} | {name} | {d['last_step']} | {100 * s['miou']:.2f} | "
                     + " | ".join(f"{100 * v:.2f}" for v in s["iou"])
                     + f" | {T.fmt_ci(bk)} | {100 * d['d_algae_k0']:+.2f} | {T.fmt_ci(bc)} | {T.fmt_ci(bca)} | {s['coverage'][2]:.3f} |")
    mb = res["probes"]["M-b (U600, BN train)"]; ma = res["probes"]["M-a (C214 whole-image b1, BN frozen)"]
    r1_complete = all(sd in mb and sd in ctrl_d for sd in SEEDS)
    r1 = r1_complete and all(mb[sd]["d_k0"] < 0.01 and ctrl_d[sd] >= 0.037 for sd in SEEDS)
    r2_complete = all(sd in ma for sd in SEEDS)
    r2 = r2_complete and all(ma[sd]["d_k0"] >= 0.03 for sd in SEEDS)
    res["claims"] = {"R1_frozen_BN_necessary": {"met": bool(r1), "complete": r1_complete,
                                                "Mb_minus_K0_pp": {s: 100 * mb[s]["d_k0"] for s in mb},
                                                "U600_minus_K0_pp": {s: 100 * v for s, v in ctrl_d.items()}},
                     "R2_wholeimage_b1_frozenBN_suffices": {"met": bool(r2), "complete": r2_complete,
                                                            "Ma_minus_K0_pp": {s: 100 * ma[s]["d_k0"] for s in ma}}}
    fmt = lambda dct: ", ".join(f"s{k}: {v:+.2f}" for k, v in dct.items())  # noqa: E731
    L += ["", "## Amendment-10b claim rules (mechanical)", "",
          f"- R1 'frozen BN is necessary for the gain' (M-b − K0 < +1 pp on both seeds AND U600 − K0 ≥ +3.7 pp on both): "
          f"{('MET' if r1 else 'NOT MET') if r1_complete else 'PENDING (not all seeds finished)'}; M-b − K0 {fmt(res['claims']['R1_frozen_BN_necessary']['Mb_minus_K0_pp'])}; "
          f"U600 − K0 {fmt(res['claims']['R1_frozen_BN_necessary']['U600_minus_K0_pp'])}",
          f"- R2 'whole-image batch-1 with frozen BN suffices' (M-a − K0 ≥ +3 pp on both seeds): "
          f"{('MET' if r2 else 'NOT MET') if r2_complete else 'PENDING (not all seeds finished)'}; M-a − K0 {fmt(res['claims']['R2_wholeimage_b1_frozenBN_suffices']['Ma_minus_K0_pp'])}",
          "- Amendment-10 fixed interpretation: M-a ≈ +3.8 and M-b ≪ +3.8 → BN regime is the main driver; M-a ≪ +3.8 → "
          "crops/batch matter; otherwise inconclusive ('≈' has no numeric tolerance in the protocol).",
          "- Status: EXPLORATORY (Amendment 10), 2 seeds; no test-78 scoring for these runs.", "", "## Checks / flags", ""]
    mech_notes = [n for n in notes if "mech_" in n and "step-0" not in n]
    L += [f"- {n}" for n in mech_notes] or ["- none"]
    L.append("- best_step differs from last_step for some probes (see above) — irrelevant to the table (last step used).")
    T.OUT.mkdir(parents=True, exist_ok=True)
    (T.OUT / "mech_table.json").write_text(json.dumps(res, indent=2, default=str))
    (T.OUT / "mech_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
