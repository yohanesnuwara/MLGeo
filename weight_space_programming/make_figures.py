"""Figures for the weight-space programming experiment.

  figures/fig1_dt_prediction.png      predicted vs measured DT logs (practice well 1B, training well 11A)
  figures/fig2_iterations.png         how the hand-written network changed over the 6 writing iterations
  figures/fig3_trackB_edits.png       what the edits changed in the Adam-pretrained network

Runs networks on 11A and 1B only (visualisation, not editing: no pass budget is spent).
The blind test well 1A is not touched.  TabPFN needs HF_TOKEN / TABPFN_TOKEN (see README).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import harness as H

ROOT = H.ROOT
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
E = ROOT / "edits"

# reference palette (dataviz skill), validated: blue / orange / aqua, all-pairs CVD-safe
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]  # sequential blue, ordinal (kept iterations)
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f08a8b", "#b3282a"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})

W = H.load_wells()
PR, TR = W[H.PRACTICE_WELL], W[H.TRAIN_WELL]

# ------------------------------------------------------------------ the 6 Track A iterations
WRONG_SIGN_A2 = "W1[3, 3] = 4.77\nb1[3] = 3.04\nW2[3, 3] = 0.1\nW3[3, 0] = -20.0\n"  # as run in pass 3
A = [E / "A0_physics.txt", E / "A1_knee_shale.txt", E / "A2_resistivity.txt", E / "A3_clean_sand.txt"]


def build_text(files, extra=None):
    net = H.zeros()
    for f in files:
        net, _ = H.apply_edits(net, f.read_text())
    if extra:
        net, _ = H.apply_edits(net, extra)
    return net


ITER = [  # (label, network, kept?)
    ("1  A0 physics only", build_text(A[:1]), True),
    ("2  + knee & hot shale", build_text(A[:2]), True),
    ("3  + resistivity (wrong sign)", build_text(A[:2], WRONG_SIGN_A2), False),
    ("4  resistivity fixed", build_text(A[:3]), True),
    ("5  + clean sand (final)", build_text(A[:4]), True),
    ("6  + crossover (rejected)", build_text(A + [E / "A4_crossover.txt"]), False),
]
FINAL = ITER[4][1]

# check the rebuilt iterations against the logged pass results
logged = [json.loads(l) for l in (ROOT / "log/passes.jsonl").read_text().splitlines()]
logA = [r[H.PRACTICE_WELL]["rmse"] for r in logged if r["track"] == "A"]
for (lab, net, _), lr in zip(ITER, logA):
    got = H.metrics(PR["y"], H.forward(net, PR["Z"]))["rmse"]
    assert abs(got - lr) < 1e-6, (lab, got, lr)

# ------------------------------------------------------------------ other models on 1B
B0 = H.load(ROOT / "networks/pretrained_11A.npz")
B1, _ = H.build([E / "B1_cut_caliper.txt"], ROOT / "networks/pretrained_11A.npz")
B2, _ = H.build([E / "B1_cut_caliper.txt", E / "B2_hot_shale_unit.txt"], ROOT / "networks/pretrained_11A.npz")

tabpfn_cache = ROOT / "log/tabpfn_1B_pred.npy"
if not tabpfn_cache.exists():
    os.environ.setdefault("HF_TOKEN", "proxy-injected")
    os.environ.setdefault("TABPFN_TOKEN", "proxy-injected")
    from tabpfn import TabPFNRegressor
    idx = np.arange(0, len(TR["y"]), 4)
    m = TabPFNRegressor(device="cpu", random_state=0).fit(TR["Z"][idx], TR["y"][idx])
    np.save(tabpfn_cache, m.predict(PR["Z"]))
p_tab = np.load(tabpfn_cache)


def rm(y, p):
    m = H.metrics(y, p)
    return f"RMSE {m['rmse']:.2f}  R² {m['r2']:.3f}"


# ================================================================== FIGURE 1: DT logs
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(2, 5, height_ratios=[1, 1], width_ratios=[1, 1, 1, 1, 1.25], hspace=0.35, wspace=0.3)
models = [("Hand-written (no gradients)", H.forward(FINAL, PR["Z"]), BLUE),
          ("TabPFN v3.5 (no fine-tuning)", p_tab, ORANGE),
          ("Adam-trained on 11A", H.forward(B0, PR["Z"]), AQUA)]
d = PR["depth"]
for i, (name, p, c) in enumerate(models):
    ax = fig.add_subplot(gs[:, i])
    ax.plot(PR["y"], d, color=INK, lw=0.7, label="Measured DT")
    ax.plot(p, d, color=c, lw=1.0, label=name)
    ax.set_ylim(d.max(), d.min())
    ax.set_xlim(55, 135)
    ax.set_title(f"{name}\n{rm(PR['y'], p)}", fontsize=9, loc="left")
    ax.set_xlabel("DT (µs/ft)")
    if i == 0:
        ax.set_ylabel("Depth (m MD)")
    else:
        ax.tick_params(labelleft=False)
# residual track for the hand-written net
ax = fig.add_subplot(gs[:, 3])
r = H.forward(FINAL, PR["Z"]) - PR["y"]
ax.axvline(0, color=INK2, lw=0.8)
ax.plot(r, d, color=BLUE, lw=0.6)
ax.set_ylim(d.max(), d.min())
ax.set_xlim(-25, 25)
ax.tick_params(labelleft=False)
ax.set_xlabel("Predicted − measured (µs/ft)")
ax.set_title("Hand-written: residual", fontsize=9, loc="left")
# crossplots
for k, (dd, wname, lab) in enumerate([(PR, "1B", "practice"), (TR, "11A", "training")]):
    ax = fig.add_subplot(gs[k, 4])
    p = H.forward(FINAL, dd["Z"])
    ax.plot([50, 135], [50, 135], color=INK2, lw=0.8)
    ax.scatter(dd["y"], p, s=3, color=BLUE, alpha=0.25, linewidths=0)
    ax.set_xlim(50, 135); ax.set_ylim(50, 135); ax.set_aspect("equal")
    ax.set_xlabel("Measured DT (µs/ft)"); ax.set_ylabel("Hand-written prediction")
    ax.set_title(f"15_9-F-{wname} ({lab} well)\n{rm(dd['y'], p)}", fontsize=9, loc="left")
fig.suptitle("P-sonic (DT) prediction on practice well 15_9-F-1B: a network whose 21 non-zero weights were written by hand",
             x=0.08, ha="left", fontsize=12, color=INK)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=INK, lw=1)] + [Line2D([], [], color=c, lw=1.5) for _, _, c in models],
           ["Measured DT"] + [n for n, _, _ in models], loc="upper left", bbox_to_anchor=(0.08, 0.955), ncol=4, frameon=False, fontsize=9)
fig.savefig(FIG / "fig1_dt_prediction.png")
plt.close(fig)

# ================================================================== FIGURE 2: iterations
UNITS = ["0 Wyllie\nporosity", "1 porosity\nknee", "2 hot\nshale", "3 resist-\nivity", "4 clean\nsand", "5 cross-\nover"]
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 6, height_ratios=[1.05, 1.2, 1.15], hspace=0.75, wspace=0.25)

# row 1: error per iteration
ax = fig.add_subplot(gs[0, :3])
x = np.arange(1, 7)
for well, c, name in [(PR, BLUE, "1B practice well"), (TR, ORANGE, "11A training well")]:
    y = [H.metrics(well["y"], H.forward(n, well["Z"]))["rmse"] for _, n, _ in ITER]
    ax.plot(x, y, color=c, lw=2, marker="o", ms=6, label=name, zorder=3)
    for xi, yi, (_, _, kept) in zip(x, y, ITER):
        if not kept:
            ax.scatter([xi], [yi], s=90, facecolors="white", edgecolors=c, linewidths=2, zorder=4)
ax.axhline(H.metrics(PR["y"], H.forward(B0, PR["Z"]))["rmse"], color=AQUA, lw=1.2)
ax.annotate("Adam-trained net on 1B (5.62)", (1, H.metrics(PR["y"], H.forward(B0, PR["Z"]))["rmse"] + 0.12),
            color=INK2, fontsize=8)
ax.set_xticks(x, [l.split("  ")[0] for l, _, _ in ITER])
ax.set_xlim(0.7, 6.3)
ax.set_xlabel("Writing iteration (hollow = mistake or rejected edit)")
ax.set_ylabel("RMSE (µs/ft)")
ax.set_title("Error after each iteration", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")

# row 1 right: non-zero weight count
ax = fig.add_subplot(gs[0, 3:])
nz = [sum(int((v != 0).sum()) for v in n.values()) for _, n, _ in ITER]
cols = [BLUE if k else NEUTRAL for _, _, k in ITER]
ax.bar(x, nz, color=cols, width=0.6)
for xi, v in zip(x, nz):
    ax.annotate(str(v), (xi, v + 0.4), ha="center", fontsize=8, color=INK2)
ax.set_xticks(x, [l.split("  ")[0] for l, _, _ in ITER])
ax.set_ylabel("Non-zero weights (of 1,313)")
ax.set_xlabel("Writing iteration (gray = mistake or rejected)")
ax.set_title("Network size: every weight starts at 0", loc="left")
ax.grid(axis="x", visible=False)

# row 2: W1 heatmaps (inputs x the 6 used units) per iteration, plus output gain per unit
norm = TwoSlopeNorm(vcenter=0, vmin=-11, vmax=11)
for i, (lab, net, kept) in enumerate(ITER):
    ax = fig.add_subplot(gs[1, i])
    M = net["W1"][:, :6]
    im = ax.imshow(M, cmap=DIVERGING, norm=norm, aspect="auto")
    for (r_, c_), v in np.ndenumerate(M):
        if v != 0:
            ax.text(c_, r_, f"{v:.2g}".replace("0.", "."), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 6 else INK)
    ax.set_xticks(range(6), [str(k) for k in range(6)], fontsize=7)
    ax.set_yticks(range(6), H.FEATURES if i == 0 else [""] * 6, fontsize=7.5)
    ax.grid(False)
    ax.set_title(lab, fontsize=8.5, loc="left", color=INK if kept else INK2)
    if i == 0:
        ax.set_xlabel("hidden unit", fontsize=7.5)
cb = fig.colorbar(im, ax=fig.axes[-6:], shrink=0.8, pad=0.01)
cb.set_label("first-layer weight W1", fontsize=8)
cb.outline.set_visible(False)
fig.text(0.08, 0.655, "First-layer weights, input → hidden units 0-5 (units 6-31 stay zero). Unit 0 uses deliberately tiny weights (×0.005) to keep tanh linear; its output weight is 200.", fontsize=9.5, color=INK)

# row 3: what the network computes - response curves over kept iterations
grid = {"NPHI": np.linspace(0.03, 0.5, 200), "GR": np.linspace(2, 300, 200), "LRT": np.linspace(-0.7, 1.6, 200)}
med = np.median(np.vstack([PR["X"], TR["X"]]), axis=0)
xl = {"NPHI": "NPHI (v/v)", "GR": "GR (API)", "LRT": "log10 RT (ohm·m)"}
for j, f in enumerate(["NPHI", "GR", "LRT"]):
    ax = fig.add_subplot(gs[2, 2 * j:2 * j + 2])
    k = H.FEATURES.index(f)
    Xg = np.tile(med, (200, 1))
    Xg[:, k] = grid[f]
    if f == "GR":  # shale context: GR only matters together with shale-like porosity
        Xg[:, 0] = 0.30
    Zg = (Xg - H.MU) / H.SD
    kept = [(l, n) for l, n, kk in ITER if kk]
    for (l, n), c in zip(kept, RAMP):
        ax.plot(grid[f], H.forward(n, Zg), color=c, lw=2, label=l)
    ax.set_xlabel(xl[f] + ("  (NPHI held at 0.30)" if f == "GR" else ""))
    if j == 0:
        ax.set_ylabel("Predicted DT (µs/ft)\nother logs at median")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title(f"Learned response to {f}", loc="left")
fig.suptitle("How the hand-written network was built, iteration by iteration", x=0.08, ha="left", fontsize=12, color=INK)
fig.savefig(FIG / "fig2_iterations.png")
plt.close(fig)

# ================================================================== FIGURE 3: Track B edits
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1, 1, 0.9]})
nrm = TwoSlopeNorm(vcenter=0, vmin=-5, vmax=5)
for ax, (lab, a, b) in zip(axs[:2], [("Edit B1: cut the caliper input", B0, B1),
                                    ("Edit B2: units 27/31 → hot-shale switch", B1, B2)]):
    D = b["W1"] - a["W1"]
    im = ax.imshow(D, cmap=DIVERGING, norm=nrm, aspect="auto")
    ax.set_yticks(range(6), H.FEATURES)
    ax.set_xlabel("hidden unit (layer 1)")
    ax.grid(False)
    ch = int((np.abs(np.concatenate([(b[k] - a[k]).ravel() for k in b])) > 1e-12).sum())
    ax.set_title(f"{lab}\nchange in W1 ({ch} weights changed in total)", loc="left", fontsize=9)
cb = fig.colorbar(im, ax=axs[:2], shrink=0.85, pad=0.01)
cb.set_label("ΔW1", fontsize=8)
cb.outline.set_visible(False)
ax = axs[2]
names = ["B0 Adam on 11A", "B1 caliper cut", "B2 hot shale (WIP)"]
vals = [H.metrics(PR["y"], H.forward(n, PR["Z"]))["rmse"] for n in (B0, B1, B2)]
ax.barh(range(3), vals, color=[AQUA, BLUE, BLUE], height=0.55)
for i, v in enumerate(vals):
    ax.annotate(f"{v:.2f}", (v + 0.08, i), va="center", fontsize=8, color=INK2)
ax.set_yticks(range(3), names)
ax.invert_yaxis()
ax.set_xlim(0, 6.6)
ax.set_xlabel("RMSE on 1B (µs/ft)")
ax.grid(axis="y", visible=False)
ax.set_title("Effect on the practice well", loc="left", fontsize=9)
fig.suptitle("Track B: editing the weights of a gradient-trained network", x=0.08, y=1.06, ha="left", fontsize=12, color=INK)
fig.savefig(FIG / "fig3_trackB_edits.png")
plt.close(fig)
print("figures written to", FIG)
