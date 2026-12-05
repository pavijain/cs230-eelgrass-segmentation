#!/usr/bin/env python
"""Aggregate fusion.py result JSONs according to agent_reports/worker3/FUSION_PREREG.md (Amendment 1).

PRIMARY : tag 'g05'   (highres_native + highres_scale0.5), D cross-fitted (5-fold, draw 0) vs B.
SECONDARY (Holm, 5): 'b512', 'u40', 'tta', 'g075', 'g125'.
Test statistic: one-sided bootstrap p = P_boot(Δ ≤ 0) from fusion.py's site-stratified shoot bootstrap.

Usage: python fusion_report.py --dir agent_reports/worker3 [--alpha 0.05]
Expects <dir>/<tag>_results.json produced by:  fusion.py --tag <tag> --aux-cache <...>
Commands (cache names per worker1, 2026-12-04):
  g05 : --aux-cache highres_scale0.5          g075: --aux-cache highres_scale0.75     g125: --aux-cache highres_scale1.25
  b512: --aux-cache baseline512_512squash     u40 : --aux-cache unet40any_512squash
  tta : --aux-cache hires_native,hires_hflip,hires_vflip   (TTA = mean over {id,h,v} views, as evaluate.py --tta)
"""
import argparse
import json
from pathlib import Path

PRIMARY = "g05"
SECONDARY = ["b512", "u40", "tta", "g075", "g125"]
AUX_OF = {"g05": "highres_scale0.5", "b512": "baseline512_512squash", "u40": "unet40any_512squash",
          "tta": "hires_hflip", "g075": "highres_scale0.75", "g125": "highres_scale1.25"}


def d_stat(res):
    s = [x for x in res["stats"] if x["name"].startswith("D_crossfit5(rep0) - B_ref")]
    assert len(s) == 1, [x["name"] for x in res["stats"]]
    return s[0]


def aux_stat(res):
    return [x for x in res["stats"] if x["name"] == "A_aux - B_ref"][0]


def holm(pvals, alpha):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m, reject, adj, running = len(pvals), [False] * len(pvals), [None] * len(pvals), 0.0
    stop = False
    for rank, i in enumerate(order):
        a = min(1.0, (m - rank) * pvals[i])
        running = max(running, a)
        adj[i] = running
        if not stop and pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            stop = True
    return reject, adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "research_lab/cs230_final/agent_reports/worker3"))
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    d = Path(a.dir)
    rows = {}
    for tag in [PRIMARY] + SECONDARY:
        f = d / f"{tag}_results.json"
        if not f.exists():
            print(f"[missing] {tag} ({AUX_OF[tag]})")
            continue
        r = json.loads(f.read_text())
        assert AUX_OF[tag] in r["aux_dirs"], (tag, r["aux_dirs"])
        s, sa = d_stat(r), aux_stat(r)
        rows[tag] = {"aux": AUX_OF[tag], "B_miou": r["B_ref_hires"]["miou"], "aux_alone_delta": sa["delta"],
                     "aux_alone_ci": sa["ci95"], "D_xfit_delta": s["delta"], "D_xfit_ci": s["ci95"],
                     "p_one_sided": s["frac_boot_le_0"], "D_xfit_meanPI_delta": s["delta_mean_per_image"],
                     "sign_disagree": s["SIGN_DISAGREEMENT_pooled_vs_mean_per_image"],
                     "dIoU_algae": s["dIoU_algae"], "dIoU_healthy": s["dIoU_healthy"],
                     "xfit_draws_mean": r["D_crossfit_5fold_HONEST"]["miou_mean"],
                     "xfit_draws_sd": r["D_crossfit_5fold_HONEST"]["miou_sd"],
                     "oracle_img": r["oracle_UPPER_BOUNDS"]["per_image_select_A_or_B"]["miou"],
                     "oracle_px": r["oracle_UPPER_BOUNDS"]["per_pixel_either_correct"]["miou"],
                     "ties": r.get("argmax_ties")}
    out = {"prereg": "agent_reports/worker3/FUSION_PREREG.md (Amendment 1)", "alpha": a.alpha}
    if PRIMARY in rows:
        p = rows[PRIMARY]
        out["primary"] = {**p, "significant_one_sided": p["p_one_sided"] <= a.alpha}
    sec = [t for t in SECONDARY if t in rows]
    if sec:
        rej, adj = holm([rows[t]["p_one_sided"] for t in sec], a.alpha)
        out["secondary_holm"] = {t: {**rows[t], "p_holm": adj[i], "reject_holm": rej[i]} for i, t in enumerate(sec)}
        if len(sec) < len(SECONDARY):
            out["WARNING"] = f"Holm over {len(sec)} of {len(SECONDARY)} declared secondaries (missing ones = not run yet)"
    (d / "fusion_report.json").write_text(json.dumps(out, indent=1))
    for t in ([PRIMARY] if PRIMARY in rows else []) + sec:
        r = rows[t]
        tag = "PRIMARY" if t == PRIMARY else f"sec p_holm={out['secondary_holm'][t]['p_holm']:.4f}"
        print(f"{t:5s} {r['aux']:24s} aux-B={r['aux_alone_delta']:+.4f} D_xfit-B={r['D_xfit_delta']:+.4f} "
              f"CI=[{r['D_xfit_ci'][0]:+.4f},{r['D_xfit_ci'][1]:+.4f}] p1={r['p_one_sided']:.4f} {tag} "
              f"meanPI={r['D_xfit_meanPI_delta']:+.4f}{' SIGN!' if r['sign_disagree'] else ''} "
              f"oracle_img={r['oracle_img']:.4f} oracle_px={r['oracle_px']:.4f}")


if __name__ == "__main__":
    main()
