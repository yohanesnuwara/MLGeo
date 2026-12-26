"""Proposal sketch (not a pre-registration): split Marmousi by DISTANCE along the inline, design at the start of the
line, test on the rest.  A: the 2D Marmousi (12 km), design 0-2.4 km (20%).  B: the 3D cube seen from above, design
x 0-1.5 km on every inline.  C: one whole inline cut at 1.5 km (y = 1.2 km, already shown before).  D: the clean
version on a new 3D model.  Windows never opened are only outlined, never shown."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import core as C

INK, INK2 = "#1f1f1f", "#6b6b6b"
DES, TEST, SEEN, TUNED, NEVER = "#2a6fdb", "#e8a33b", "#7a7a7a", "#d62728", "#9467bd"
W7_DESIGN = ("N1", "N2", "N3", "M8", "M10")
NEVER_W = ("N7", "N8", "N9", "N13", "N14", "N15", "N19", "N20", "N21")
CUT2D, CUT3D = 2.4, 1.5

fig = plt.figure(figsize=(16, 14), constrained_layout=True)
gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.25, 0.9])

# A: 2D Marmousi
d = np.load(C.MARM_FILE)
ax = fig.add_subplot(gs[0, :])
im = ax.imshow(d["v"], extent=(d["x"][0], d["x"][-1], d["z"][-1], d["z"][0]), cmap="viridis", aspect="auto")
ax.axvspan(0, CUT2D, color=DES, alpha=0.22)
ax.axvline(CUT2D, color="white", lw=2.5)
ax.text(CUT2D / 2, 0.15, "DESIGN 20%\n0-2.4 km", ha="center", va="top", color="white", fontsize=11, weight="bold")
ax.text(7.2, 0.15, "TEST 80%: 2.4-12 km", ha="center", va="top", color="white", fontsize=11, weight="bold")
for m, (x0, z0) in C.MARM.items():
    t = m in W7_DESIGN
    ax.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec=TUNED if t else "#d9d9d9", lw=2.5 if t else 1, ls="-" if t else "--"))
    ax.text(x0 + 0.05, z0 + 0.12, m + ("  W7 tuned here" if t else ""), color=TUNED if t else "#e6e6e6",
            fontsize=9.5 if t else 8, weight="bold" if t else "normal",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1) if t else None)
ax.set_title("A.  2D Marmousi (12 km x 3 km), split by distance.  Problem: M10, where W7 was tuned, falls in the "
             "test part, and old windows (grey dashed) cover the rest.", loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("distance (km)", color=INK2); ax.set_ylabel("depth (km)", color=INK2)
fig.colorbar(im, ax=ax, label="velocity (km/s)", shrink=0.9)

# B: 3D cube from above
ax = fig.add_subplot(gs[1, 0])
ax.set_xlim(0, 4.8); ax.set_ylim(4.95, -0.2); ax.set_aspect("equal")
ax.add_patch(Rectangle((0, -0.2), CUT3D, 5.15, fc=DES, alpha=0.25, ec="none"))
ax.add_patch(Rectangle((CUT3D, -0.2), 4.8 - CUT3D, 5.15, fc=TEST, alpha=0.18, ec="none"))
ax.axvline(CUT3D, color=DES, lw=2)
for m, (y, x0, _) in C.EM.items():
    c = TUNED if m in W7_DESIGN else NEVER if m in NEVER_W else SEEN
    ax.plot([x0, x0 + 2], [y, y], color=c, lw=3 if m in W7_DESIGN else 2, solid_capstyle="butt",
            ls=(0, (2, 1.5)) if m in NEVER_W else "-")
    ax.text(x0 + 1, y - 0.05, m, ha="center", va="bottom", fontsize=7, color=c)
ax.text(CUT3D / 2, 4.75, "DESIGN\nx 0-1.5 km", ha="center", va="bottom", color=DES, fontsize=10, weight="bold")
ax.text(4.1, 4.45, "TEST:\nx 1.5-4.8 km", ha="center", va="center", color="#b5701a", fontsize=10, weight="bold")
for c, ls, lab in ((TUNED, "-", "W7 was tuned here (N1-N3)"), (SEEN, "-", "already opened by other studies"),
                   (NEVER, (0, (2, 1.5)), "never opened (kept blind)")):
    ax.plot([], [], color=c, lw=2.5, ls=ls, label=lab)
ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
ax.set_xlabel("x, distance along the inline (km)", color=INK2); ax.set_ylabel("y, inline position (km)", color=INK2)
ax.set_title("B.  3D cube seen from above, cut at x = 1.5 km on every inline (31% design).\nProblem: N1-N3 all cross "
             "the cut, so most of what W7 was tuned on is in the test part.", loc="left", color=INK, fontsize=10.5)
ax.tick_params(colors=INK2, labelsize=8)

# D: clean version
ax = fig.add_subplot(gs[1, 1])
ax.set_xlim(0, 10); ax.set_ylim(10.4, -0.4); ax.set_aspect("equal")
ax.add_patch(Rectangle((0, 0), 2, 10, fc=DES, alpha=0.25, ec=DES, lw=1.5))
ax.add_patch(Rectangle((2, 0), 8, 10, fc=TEST, alpha=0.18, ec=TEST, lw=1.5))
for yy in np.arange(0.5, 10, 0.9):
    ax.plot([0, 2], [yy, yy], color=DES, lw=3)
    ax.plot([2, 10], [yy, yy], color=TEST, lw=3)
    ax.plot([1.0, 4.0, 7.0], [yy] * 3, "v", color=INK, ms=4)
ax.text(1.0, 5, "DESIGN\nfirst 20%\nof every line", ha="center", va="center", color=DES, fontsize=10, weight="bold",
        rotation=90, bbox=dict(fc="white", ec="none", alpha=0.8))
ax.text(6, 5, "TEST: last 80% of every line\nrun once, after the edit is frozen", ha="center", va="center",
        color="#b5701a", fontsize=10.5, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.85))
ax.plot([], [], "v", color=INK, label="wells (one in the design part, two in the test part)")
ax.legend(loc="lower center", fontsize=8, framealpha=0.95)
ax.set_title("D.  Clean version: a NEW 3D model nobody has opened (e.g. SEG/EAGE Overthrust)\nCut fixed in the plan "
             "before anyone looks; schematic, no data shown.", loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("distance along the inline", color=INK2); ax.set_ylabel("inline position", color=INK2)
ax.set_xticks([]); ax.set_yticks([])

# C: one whole inline cut at 1.5 km
ax = fig.add_subplot(gs[2, :])
em = np.load(C.EM_FILE)
iy = int(np.argmin(np.abs(em["y"] - 1.2)))
im = ax.imshow(em["v"][iy].T, extent=(em["x"][0], em["x"][-1], em["z"][-1], em["z"][0]), cmap="viridis", aspect="auto",
               vmin=1.5, vmax=4.0)
ax.axvspan(0, CUT3D, color=DES, alpha=0.30)
ax.axvline(CUT3D, color="white", lw=2.5)
for xw in (0.75, 2.4, 4.0):
    ax.axvline(xw, color="white", lw=1.2, ls="--")
    ax.text(xw + 0.03, 0.04, "well", ha="left", va="top", fontsize=8.5, color="white")
ax.text(0.75, 1.3, "DESIGN part", ha="center", color="white", fontsize=10, weight="bold")
ax.text(3.15, 1.3, "TEST part: scored over the whole 3.3 km x 1.4 km", ha="center", color="white", fontsize=10,
        weight="bold")
ax.set_title("C.  One inline cut by distance (y = 1.2 km, a design line already shown before).  Each part is its own "
             "tomography problem: its own sources, receivers and wells.", loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("distance along the inline (km)", color=INK2); ax.set_ylabel("depth (km)", color=INK2)
fig.colorbar(im, ax=ax, label="velocity (km/s)", shrink=0.9)

fig.suptitle("Proposal: splitting Marmousi by distance along the inline (sketch for discussion; nothing run)", x=0.01,
             ha="left", fontsize=13, color=INK)
out = C.ROOT / "figures" / "fig_zone_proposal_distance.png"
fig.savefig(out, dpi=110)
print("saved", out.relative_to(C.ROOT))
