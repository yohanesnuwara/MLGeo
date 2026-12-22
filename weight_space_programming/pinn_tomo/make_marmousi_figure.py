"""Figure for the Marmousi test: the model with the three windows, and the change in held-out traveltime RMSE per
window for each arm (mean of 3 seeds, % vs the unedited network)."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import core as C

R = [json.loads(line) for line in open(C.LOG / "final_marmousi.jsonl")]
d = np.load(C.MARM_FILE)
ARMS = [("edited", "Edited (frozen reciprocity edit)", "#257de0"),
        ("more_adam_500", "500 more Adam steps", "#f47230"),
        ("retrain_recip_loss", "Retrain with reciprocity loss", "#00b894"),
        ("placebo", "Placebo (source smoothing)", "#f2a600")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
CLIP = 15.0

fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 8.2), gridspec_kw={"height_ratios": [1, 1.25]})
im = a0.imshow(d["v"], extent=[d["x"][0], d["x"][-1], d["z"][-1], d["z"][0]], cmap="Blues", aspect="auto")
cb = fig.colorbar(im, ax=a0, pad=0.01)
cb.set_label("P velocity (km/s)", color=INK2)
for m, (x0, z0) in C.MARM.items():
    a0.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec=INK, lw=2))
    a0.text(x0 + 1, z0 - 0.08, m, ha="center", va="bottom", color=INK, fontsize=11, weight="bold")
a0.set_xlabel("x (km)", color=INK2)
a0.set_ylabel("z (km)", color=INK2)
a0.set_title("Marmousi (Devito copy): three 2 x 1 km windows, fixed before the model was read", color=INK,
             loc="left", fontsize=11)

wins = list(C.MARM)
w = 0.19
for i, (k, lab, col) in enumerate(ARMS):
    vals = []
    for m in wins:
        rr = [r for r in R if r["window"] == m]
        u = np.mean([r["unedited"]["tt_rmse_ms"] for r in rr])
        vals.append(100 * (np.mean([r[k]["tt_rmse_ms"] for r in rr]) - u) / u)
    xs = np.arange(len(wins)) + (i - 1.5) * (w + 0.02)
    a1.bar(xs, np.clip(vals, -CLIP, CLIP), w, color=col, label=lab, zorder=3)
    for x, v in zip(xs, vals):
        if v > CLIP:
            a1.text(x, CLIP - 0.4, f"+{v:.0f}%\n(off scale)", ha="center", va="top", fontsize=8, color=INK)
        elif k == "edited":
            a1.text(x, v - 0.4, f"{v:.1f}%", ha="center", va="top", fontsize=9, color=INK)
labels = []
for m in wins:
    rr = [r for r in R if r["window"] == m]
    labels.append(f"{m}\nunedited {np.mean([r['unedited']['tt_rmse_ms'] for r in rr]):.2f} ms")
a1.set_xticks(range(len(wins)), labels, color=INK2)
a1.axhline(0, color=INK2, lw=1, zorder=2)
a1.set_ylim(-CLIP, CLIP)
a1.set_ylabel("Change in held-out traveltime RMSE (%)\nvs unedited, mean of 3 seeds", color=INK2)
a1.grid(axis="y", color=GRID, zorder=0)
for s in ("top", "right"):
    a1.spines[s].set_visible(False)
u = np.mean([r["unedited"]["tt_rmse_ms"] for r in R])
e = np.mean([r["edited"]["tt_rmse_ms"] for r in R])
n = sum(r["edited"]["tt_rmse_ms"] < r["unedited"]["tt_rmse_ms"] for r in R)
a1.set_title(f"PRIMARY PASS: mean over 9 runs {u:.3f} -> {e:.3f} ms ({100 * (e - u) / u:.1f}%), "
             f"edit better on {n}/9 runs", color=INK, loc="left", fontsize=11)
a1.legend(frameon=False, ncol=2, loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig(C.ROOT / "figures" / "fig_marmousi.png", dpi=150)
print("saved")
