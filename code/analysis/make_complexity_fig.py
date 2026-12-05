"""Accuracy vs adaptation complexity (val-94, last step). Numbers from results/complexity.md and appendix (c).
Filled markers: incremental trainable parameters; hollow markers: total adaptation cost (FT 7.76M + head)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
FT = 7_760_000
K0 = 0.8242
pts = [  # label, incremental params, val mIoU list, on_ft
    ("+recal. (train-fit)", 3, [0.8457], False),
    ("FT (R600 s1)", FT, [0.8618], False),
    ("FT+K2", 132, [0.8628], True),
    ("FT+K3-in", 39428, [0.8785, 0.8782], True),
    ("FT+A3", 39271, [0.8820, 0.8844], True),
    ("K0+K3-in (direct, 1 seed)", 39428, [0.8662], False),
    ("K0+A3 (direct, 1 seed)", 39271, [0.8679], False),
]
col = {"+recal. (train-fit)": "#1b9e77", "FT (R600 s1)": "#7570b3", "FT+K2": "#666666",
       "FT+K3-in": "#d95f02", "FT+A3": "#e7298a", "K0+K3-in (direct, 1 seed)": "#d95f02", "K0+A3 (direct, 1 seed)": "#e7298a"}
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.axhline(K0, color="0.5", ls="--", lw=0.8)
ax.text(2.2, K0 + 0.0012, "K0 (0 new params)", fontsize=6.5, color="0.35")
for lab, n, ys, on_ft in pts:
    for k, y in enumerate(ys):
        ax.scatter(n, y, s=22, color=col[lab], marker="D" if "direct" in lab else "o", zorder=3, label=lab if k == 0 else None)
        if on_ft:
            ax.scatter(FT + n, y, s=22, facecolors="none", edgecolors=col[lab], zorder=3)
            ax.plot([n, FT + n], [y, y], color=col[lab], lw=0.5, ls=":", zorder=1)
ax.set_xscale("log")
ax.set_xlim(1.5, 3e7)
ax.set_xlabel("trainable parameters (log)", fontsize=7)
ax.set_ylabel("val mIoU (last step)", fontsize=7)
ax.tick_params(labelsize=6.5)
ax.legend(fontsize=6, loc="lower right", frameon=False)
ax.set_title("filled: incremental params; hollow: total incl. FT backbone (7.76M)", fontsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(__file__.replace("make_complexity_fig.py", "fig_complexity.pdf"))
print("ok")
