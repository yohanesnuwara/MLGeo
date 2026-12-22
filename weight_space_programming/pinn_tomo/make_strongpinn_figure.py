"""Figure for the stronger-PINN blind test: per blind geology, velocity error away from the well vs held-out
traveltime error (means; PINN arms over 3 seeds).  Arrows: baseline PINN -> stronger recipe -> + frozen edit."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C

R = [json.loads(line) for line in open(C.LOG / "final_strongpinn.jsonl")]
ARMS = [("P0", "Baseline PINN", "#9aa0a6", "o"), ("P1", "Baseline PINN + edit", "#a8c7f0", "o"),
        ("S0", "Stronger PINN", "#5f6368", "o"), ("S1", "Stronger PINN + edit", "#257de0", "o"),
        ("C1", "Log along horizons", "#f2a600", "s"), ("C2", "Grid tomography", "#00b894", "s"),
        ("C3", "Grid tomography + structural prior", "#f47230", "s"), ("C4", "Kriging onto tomography", "#9b8ce8", "s")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
GEO = (("F", "Geology F (synthetic)"), ("G", "Geology G (synthetic, faulted)"), ("M10", "Marmousi M10 (x 5-7, z 1.5-2.5 km)"))
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
for ax, (g, title) in zip(axs, GEO):
    rr = [r for r in R if r["model"] == g]
    pt = {k: (np.mean([r[k]["tt_fmm"] for r in rr]), np.mean([r[k]["v_away"] for r in rr])) for k, *_ in ARMS}
    for a, b in (("P0", "S0"), ("S0", "S1")):
        ax.annotate("", xy=pt[b], xytext=pt[a], arrowprops=dict(arrowstyle="->", color="#257de0", lw=1.3), zorder=2)
    for k, lab, col, mk in ARMS:
        ax.scatter(*pt[k], s=110, color=col, marker=mk, edgecolor="white", linewidth=1.2, zorder=3, label=lab)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("held-out traveltime error (ms)", color=INK2)
    ax.set_ylabel("velocity error away from the well (km/s)", color=INK2)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(color=GRID, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[2].legend(frameon=False, fontsize=8.5, loc="lower right")
m = lambda k, q: np.mean([r[k][q] for r in R])
fig.suptitle(f"Stronger PINN, blind (lower-left is better).  Edit on the stronger PINN: PASS ({m('S0', 'v_away'):.3f} -> "
             f"{m('S1', 'v_away'):.3f} km/s, 9/9).  Beat best conventional: FAIL ({m('S1', 'v_away'):.3f} / {m('S1', 'tt_fmm'):.1f} ms"
             f" vs {m('C3', 'v_away'):.3f} / {m('C3', 'tt_fmm'):.1f} ms)", x=0.01, ha="left", color=INK, fontsize=11.5)
fig.savefig(C.ROOT / "figures" / "fig_strongpinn.png", dpi=150)
print("saved")
