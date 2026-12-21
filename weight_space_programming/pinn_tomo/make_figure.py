"""Figure for the PINN tomography experiment (reads nets/ and log/ only; no training).
    python make_figure.py  ->  figures/fig_pinn_tomo.png"""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

import core as C

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, RED, GRAY = "#257de0", "#ec4647", "#9c9c9c"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2"})

rows = [json.loads(l) for l in (C.LOG / "final_B.jsonl").read_text().splitlines()]
passes = [json.loads(l) for l in (C.LOG / "passes.jsonl").read_text().splitlines()]
net = C.load("B_s0")
edited, _ = C.apply_edits(net, [C.ROOT / "edits" / "S1b_reciprocity_trust.py"])

fig = plt.figure(figsize=(14, 8.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.28)
sub = (slice(None, None, 4), slice(None, None, 4))
X, Z = C.GX[sub], C.GZ[sub]
with torch.no_grad():
    vp = net.v(torch.tensor(X.ravel(), dtype=torch.float32), torch.tensor(Z.ravel(), dtype=torch.float32)).numpy().reshape(X.shape)
vt = C.velocity("B", X, Z)
kw = dict(extent=[0, 2, 1, 0], aspect="auto")
for k, (M, title) in enumerate([(vt, "Blind geology B: true velocity (km/s)"), (vp, "PINN velocity, seed 0 (unedited)")]):
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(M, cmap="viridis", vmin=vt.min(), vmax=vt.max(), **kw)
    ax.plot(C.REC[:, 0], C.REC[:, 1], ".", color="w", ms=2)
    ax.plot(C.TRAIN_SRC, 0 * C.TRAIN_SRC, "v", color=RED, ms=8, clip_on=False, label="training sources")
    ax.plot(C.TEST_SRC, 0 * C.TEST_SRC, "v", color="w", mec=INK, ms=8, clip_on=False, label="held-out sources")
    ax.set_title(title, loc="left", fontsize=10, weight="bold")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("depth (km)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    if k == 0:
        ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

# held-out errors along the surface for the edge source, unedited vs edited
ax = fig.add_subplot(gs[0, 2])
d = C.dataset("B")
xs = 1.9
surf = (C.REC[:, 1] == 0) & (np.abs(C.REC[:, 0] - xs) > 1e-9)   # the receiver on the source is not scored
rx = torch.tensor(C.REC[surf, 0], dtype=torch.float32)
i = list(np.round(d["src"], 3)).index(xs)
truth = d["T"][i][surf]
with torch.no_grad():
    for n, lab, col in [(net, "unedited", GRAY), (edited, "edited (reciprocity)", BLUE)]:
        e = 1000 * (n.T(rx, torch.zeros_like(rx), torch.full_like(rx, xs)).numpy() - truth)
        ax.plot(C.REC[surf, 0], e, color=col, lw=2, label=lab)
ax.axhline(0, color="#c2c2c2", lw=1)
ax.set_title(f"Traveltime error, held-out source x = {xs} km", loc="left", fontsize=10, weight="bold")
ax.set_xlabel("surface receiver x (km)")
ax.set_ylabel("predicted - true (ms)")
ax.grid(color=GRID, lw=0.6)
ax.legend(fontsize=8, frameon=False)

# bars: mean held-out RMSE on design (passes) and blind (final) for each arm
ax = fig.add_subplot(gs[1, :2])
arms = [("unedited", "unedited PINN"), ("edited", "edited: reciprocity (S1b)"),
        ("more_adam_500", "500 more Adam steps"), ("retrain_recip_loss", "retrained with reciprocity loss")]
vals = [[r[k]["tt_rmse_ms"] for r in rows] for k, _ in arms]
y = np.arange(len(arms))[::-1]
means = [np.mean(v) for v in vals]
cols = [GRAY, BLUE, GRAY, GRAY]
ax.barh(y, means, color=cols, height=0.6, zorder=2)
for yy, v, m in zip(y, vals, means):
    ax.plot(v, [yy] * 3, "o", color=INK, ms=3.5, zorder=3)
    ax.text(max(max(v), m) + 0.05, yy, f"{m:.2f} ms", va="center", fontsize=8.5)
ax.set_yticks(y)
ax.set_yticklabels([a[1] for a in arms])
ax.set_xlim(0, 3.2)
pl = np.mean([r["placebo"]["tt_rmse_ms"] for r in rows])
ax.set_ylim(-0.6, 3.95)
ax.text(3.15, 3.65, f"placebo wrapper (wrong pair): {pl:.0f} ms, off scale", ha="right", fontsize=8, color=MUTED)
ax.set_xlabel("held-out traveltime RMSE on blind geology B (ms); bar = mean of 3 seeds, dots = seeds")
ax.set_title("Blind test: geology B, new networks, edit frozen on geology A", loc="left", fontsize=10, weight="bold")
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = fig.add_subplot(gs[1, 2])
for p in passes:
    u = [r["unedited"]["tt_rmse_ms"] for r in p["runs"]]
    e = [r["edited"]["tt_rmse_ms"] for r in p["runs"]]
    lab = "S1a plain average" if "S1a" in p["edits"][0] else "S1b trust-weighted"
    ax.plot([0, 1], [np.mean(u), np.mean(e)], "-o", lw=2, color=BLUE if "S1b" in lab else GRAY, label=f"pass {p['pass']}: {lab}")
u = [r["unedited"]["tt_rmse_ms"] for r in rows]
e = [r["edited"]["tt_rmse_ms"] for r in rows]
ax.plot([0, 1], [np.mean(u), np.mean(e)], "--o", lw=2, color=INK, label="final, blind geology B")
ax.set_xticks([0, 1])
ax.set_xticklabels(["unedited", "edited"])
ax.set_xlim(-0.3, 1.3)
ax.set_ylabel("mean held-out RMSE (ms)")
ax.set_title("Design passes (A) and final (B)", loc="left", fontsize=10, weight="bold")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.legend(fontsize=7.5, frameon=False)
out = C.ROOT / "figures" / "fig_pinn_tomo.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print(out)
