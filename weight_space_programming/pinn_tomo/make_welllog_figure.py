"""Figure for the well-log blind test: per geology, % change vs unedited (mean of 3 seeds) in velocity error away
from the well (PRIMARY) and in held-out traveltime error through the velocity (GUARD)."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C

R = [json.loads(line) for line in open(C.LOG / "final_welllog.jsonl")]
ARMS = [("edited", "Edited (frozen L3)", "#257de0"), ("retrain_log", "Retrain with the log", "#00b894"),
        ("baseline_1d", "Log extended sideways (no network)", "#f47230"),
        ("placebo", "Placebo (another geology's log)", "#f2a600")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GEO = ("C", "M4", "M5")
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
for ax, key, clip, title in ((axs[0], "v_away", 60, "(a) PRIMARY: velocity error away from the well"),
                             (axs[1], "tt_fmm", 60, "(b) GUARD: held-out traveltime error through the velocity")):
    w = 0.19
    for i, (k, lab, col) in enumerate(ARMS):
        vals = []
        for g in GEO:
            rr = [r for r in R if r["model"] == g]
            u = np.mean([r["unedited"][key] for r in rr])
            vals.append(100 * (np.mean([r[k][key] for r in rr]) - u) / u)
        xs = np.arange(3) + (i - 1.5) * (w + 0.02)
        ax.bar(xs, np.clip(vals, -clip, clip), w, color=col, label=lab, zorder=3)
        for x, v in zip(xs, vals):
            if abs(v) > clip:
                ax.text(x, np.sign(v) * clip * 0.97, f"{v:+.0f}%", ha="center", va="top" if v > 0 else "bottom",
                        fontsize=8, color="white", weight="bold", zorder=4)
            elif k == "edited":
                ax.text(x, v + (1.5 if v >= 0 else -1.5), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=9, color=INK)
    names = {"C": "geology C\n(synthetic)", "M4": "Marmousi M4\n(x 8-10 km)", "M5": "Marmousi M5\n(x 10-12 km)"}
    ax.set_xticks(range(3), [names[g] for g in GEO], color=INK2)
    ax.axhline(0, color=INK2, lw=1, zorder=2)
    ax.set_ylim(-clip, clip)
    ax.set_ylabel("change vs unedited (%), mean of 3 seeds\nnegative = better", color=INK2)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[1].legend(frameon=False, fontsize=9, loc="lower right")
u = np.mean([r["unedited"]["v_away"] for r in R])
e = np.mean([r["edited"]["v_away"] for r in R])
fig.suptitle(f"Well-log blind test: PRIMARY FAIL.  Mean velocity error away from the well {u:.3f} -> {e:.3f} km/s; "
             f"edit better on {sum(r['edited']['v_away'] < r['unedited']['v_away'] for r in R)}/9 runs",
             x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(C.ROOT / "figures" / "fig_welllog.png", dpi=150)
print("saved")
