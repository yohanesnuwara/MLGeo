"""Figure for the velocity-edit study: what the best in-tensor edit (V5) does, and every design pass.
    python make_velocity_figure.py  ->  figures/fig_velocity_edits.png   (reads nets/ and log/vpasses.jsonl)"""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C
import vtools as T

INK, MUTED, GRID, BLUE, RED, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#ec4647", "#9c9c9c"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2"})
passes = [json.loads(l) for l in (C.LOG / "vpasses.jsonl").read_text().splitlines()]
fig = plt.figure(figsize=(14, 7.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.45, wspace=0.28)
Vt = C.velocity("A", T.CX, T.CZ)
net = C.load("A_s1")
cov = T.coverage(net)
ctx = {"coverage": cov, "CX": T.CX, "CZ": T.CZ, "DXC": T.DXC}
ed, _ = C.apply_edits(net, [C.ROOT / "edits" / "V5_gated_trend_merge_free.py"], ctx)
V0, V1 = T.vgrid(net), T.vgrid(ed)
kw = dict(extent=[0, 2, 1, 0], aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
for k, (M, title) in enumerate([(V0 - Vt, "Velocity error, unedited (design geology A, seed 1)"),
                                (V1 - Vt, "Velocity error after edit V5"), (V1 - V0, "Change written by the edit (km/s)")]):
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(M, **kw)
    ax.contour(T.CX, T.CZ, cov, levels=[2.5], colors=INK, linewidths=0.8)
    ax.set_title(title, loc="left", fontsize=9.5, weight="bold")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("depth (km)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
fig.text(0.125, 0.468, "Black line: edge of the ray coverage computed from the network's own velocity (>= 3 training rays).",
         fontsize=8, color=MUTED)
names = {1: "V1 cut unsupported units", 2: "V2 deep-trend channel", 3: "V3 + minimal-damage units",
         4: "V4 gated to uncovered arms", 5: "V5 + units freed by merging"}
for k, (metric, title) in enumerate([("v_rmse_all", "Whole-model velocity RMSE (PRIMARY)"), ("v_rmse_cover", "Covered-region velocity RMSE (guard)"),
                                     ("tt_fmm_rmse_ms", "Held-out traveltimes through the velocity (ms)")]):
    ax = fig.add_subplot(gs[1, k])
    for p in passes:
        u = np.array([r["unedited"][metric] for r in p["runs"]])
        e = np.array([r["edited"][metric] for r in p["runs"]])
        ch = 100 * (e - u) / u
        y = p["pass"]
        ax.plot(ch, [y] * 3, "o", color=INK, ms=4, zorder=3)
        ax.barh(y, ch.mean(), color=BLUE if ch.mean() < 0 else RED, height=0.55, zorder=2)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(list(names))
    ax.set_yticklabels([names[i] for i in names] if k == 0 else [])
    ax.invert_yaxis()
    ax.set_xlabel("% change vs unedited (bar = mean, dots = seeds 0-2)")
    ax.set_title(title, loc="left", fontsize=9.5, weight="bold")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
fig.savefig(C.ROOT / "figures" / "fig_velocity_edits.png", dpi=200, bbox_inches="tight")
print(C.ROOT / "figures" / "fig_velocity_edits.png")
