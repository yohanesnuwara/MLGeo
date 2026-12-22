"""Figure for the conventional comparison: per blind geology, velocity error away from the well vs held-out
traveltime error (mean of 3 PINN seeds; conventional methods are deterministic).  Lower-left is better."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C

R = [json.loads(line) for line in open(C.LOG / "final_conventional.jsonl")]
ARMS = [("P0", "PINN, unedited", "#9aa0a6", "o"), ("P1", "PINN + frozen edit (H3)", "#257de0", "o"),
        ("C1", "Log along horizons", "#f2a600", "s"), ("C2", "Grid tomography", "#00b894", "s"),
        ("C3", "Grid tomography + structural prior", "#f47230", "s"), ("C4", "Kriging onto tomography", "#9b8ce8", "s")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GEO = (("E", "Geology E (synthetic)"), ("M8", "Marmousi M8 (x 0-2, z 1.5-2.5 km)"), ("M9", "Marmousi M9 (x 9.5-11.5, z 1.5-2.5 km)"))
fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
for ax, (g, title) in zip(axs, GEO):
    rr = [r for r in R if r["model"] == g and r["blind"]]
    for k, lab, col, mk in ARMS:
        tt = np.mean([r[k]["tt_fmm"] for r in rr])
        va = np.mean([r[k]["v_away"] for r in rr])
        ax.scatter(tt, va, s=110, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=3, label=lab)
        if k in ("P0", "P1"):
            for r in rr:
                ax.scatter(r[k]["tt_fmm"], r[k]["v_away"], s=18, color=col, alpha=0.5, zorder=2)
    a, b = (np.array([[np.mean([r[k]["tt_fmm"] for r in rr]), np.mean([r[k]["v_away"] for r in rr])]]) for k in ("P0", "P1"))
    ax.annotate("", xy=b[0], xytext=a[0], arrowprops=dict(arrowstyle="->", color="#257de0", lw=1.3), zorder=2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("held-out traveltime error (ms)", color=INK2)
    ax.set_ylabel("velocity error away from the well (km/s)", color=INK2)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(color=GRID, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[2].legend(frameon=False, fontsize=9, loc="lower right")
pv = np.mean([r["P1"]["v_away"] for r in R if r["blind"]])
cv = np.mean([r["C3"]["v_away"] for r in R if r["blind"]])
pt = np.mean([r["P1"]["tt_fmm"] for r in R if r["blind"]])
ct = np.mean([r["C3"]["tt_fmm"] for r in R if r["blind"]])
fig.suptitle(f"PINN + edit vs conventional methods (blind; lower-left is better): FAIL.  Edited PINN {pv:.3f} km/s, "
             f"{pt:.1f} ms; tomography + structural prior {cv:.3f} km/s, {ct:.1f} ms", x=0.01, ha="left", color=INK, fontsize=12)
fig.savefig(C.ROOT / "figures" / "fig_conventional.png", dpi=150)
print("saved")
