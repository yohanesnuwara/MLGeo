"""Proposal sketch (not a pre-registration): ways to split the 3D elastic Marmousi cube by inline.
A: the user's split (first 20% of inlines for design, 80% for test) drawn over the windows already used.
B: the advised whole-line check of the frozen W7 on this cube (lines already partly seen; never-opened windows avoided).
C: what one whole-line test looks like (y = 1.2 km, the N1 design line, already shown before; 3 wells).
D: the clean version on a new 3D model nobody has opened.  Shows no data from never-opened windows."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import core as C

INK, INK2 = "#1f1f1f", "#6b6b6b"
DES, TEST, SEEN, TUNED, NEVER = "#2a6fdb", "#e8a33b", "#7a7a7a", "#d62728", "#9467bd"
W7_DESIGN = ("N1", "N2", "N3")
SEEN_W = ("N4", "N5", "N6", "N10", "N11", "N12", "N16", "N17", "N18")
NEVER_W = ("N7", "N8", "N9", "N13", "N14", "N15", "N19", "N20", "N21")
NOW_LINES = (0.0, 0.6, 1.2, 2.4, 2.7, 3.0, 3.6, 4.2, 4.8)      # contain no never-opened window
LATER_LINES = (0.9, 3.3)                                        # hold N19 / N20: only after Part B's blind test
WELLS = (0.8, 2.4, 4.0)


def windows(ax, legend=True):
    for m, (y, x0, _) in C.EM.items():
        c = TUNED if m in W7_DESIGN else SEEN if m in SEEN_W else NEVER
        ax.plot([x0, x0 + 2], [y, y], color=c, lw=3 if m in W7_DESIGN else 2, solid_capstyle="butt",
                ls="-" if m not in NEVER_W else (0, (2, 1.5)))
        ax.text(x0 + 1, y - 0.05, m, ha="center", va="bottom", fontsize=7, color=c)
    if legend:
        for c, ls, lab in ((TUNED, "-", "W7 was tuned here (N1-N3)"), (SEEN, "-", "already opened by other studies"),
                           (NEVER, (0, (2, 1.5)), "never opened (kept blind)")):
            ax.plot([], [], color=c, lw=2.5, ls=ls, label=lab)


def cube(ax, title):
    ax.set_xlim(0, 4.8); ax.set_ylim(4.95, -0.2); ax.set_aspect("equal")
    ax.set_xlabel("x, crossline direction (km)", color=INK2); ax.set_ylabel("y, inline position (km)", color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    ax.tick_params(colors=INK2, labelsize=8)


fig, axs = plt.subplots(2, 2, figsize=(15.5, 13), constrained_layout=True)

ax = axs[0, 0]
cube(ax, "A.  Your split on this cube: first 20% of inlines = design, last 80% = test\n"
         "Problem: the test block holds lines W7 was tuned on (red), and every part of it has been seen.")
ax.add_patch(Rectangle((0, 0), 4.8, 0.96, fc=DES, alpha=0.25, ec=DES, lw=1.5))
ax.add_patch(Rectangle((0, 0.96), 4.8, 3.84, fc=TEST, alpha=0.18, ec=TEST, lw=1.5))
ax.text(4.75, 0.5, "DESIGN 20%\n(y 0-0.96 km)", ha="right", va="center", color=DES, fontsize=10, weight="bold")
ax.text(4.75, 4.3, "TEST 80%\n(y 0.96-4.8 km)", ha="right", va="center", color="#b5701a", fontsize=10, weight="bold")
windows(ax)
ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

ax = axs[0, 1]
cube(ax, "B.  Advised for this cube: a whole-line check of the frozen W7 (NOT fully blind)\n"
         "9 full 4.8 km inlines now, 2 more after Part B's blind test; 3 wells per line; 3 seeds.\n"
         "Inlines holding a never-opened window (y = 0.3, 1.5, 1.8, 2.1, 3.9, 4.5) are skipped.")
windows(ax, legend=False)
for y in NOW_LINES:
    ax.plot([0, 4.8], [y, y], color=TEST, lw=6, alpha=0.55, solid_capstyle="butt", zorder=0)
for y in LATER_LINES:
    ax.plot([0, 4.8], [y, y], color=TEST, lw=6, alpha=0.25, ls=(0, (3, 2)), zorder=0)
for y in NOW_LINES + LATER_LINES:
    ax.plot(WELLS, [y] * 3, "v", color=INK, ms=6)
ax.plot([], [], color=TEST, lw=6, alpha=0.55, label="whole test line (no never-opened window on it)")
ax.plot([], [], color=TEST, lw=6, alpha=0.25, ls=(0, (3, 2)), label="added after Part B's blind test (holds N19 / N20)")
ax.plot([], [], "v", color=INK, label="wells at x = 0.8, 2.4, 4.0 km")
ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

ax = axs[1, 0]
em = np.load(C.EM_FILE)
iy = int(np.argmin(np.abs(em["y"] - 1.2)))
im = ax.imshow(em["v"][iy].T, extent=(em["x"][0], em["x"][-1], em["z"][-1], em["z"][0]), cmap="viridis", aspect="auto",
               vmin=1.5, vmax=4.0)
y, x0, z0 = C.EM["N1"]
ax.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec="white", lw=1.5, ls="--"))
ax.text(x0 + 0.05, z0 + 0.08, "today: one 2 x 1 km window (N1)", color="white", fontsize=8.5)
for xw in WELLS:
    ax.axvline(xw, color="white", lw=2)
    ax.text(xw + 0.04, 0.04, "well", ha="left", va="top", fontsize=8.5, color="white")
ax.set_title("C.  What a whole-line test scores: the full 4.8 km x 1.4 km inline (here y = 1.2 km, a design line)\n"
             "Every method gets the same 3 wells, picks and horizons; errors are scored over the whole section.",
             loc="left", color=INK, fontsize=10.5)
ax.set_xlabel("distance along the inline (km)", color=INK2); ax.set_ylabel("depth (km)", color=INK2)
fig.colorbar(im, ax=ax, label="velocity (km/s)", shrink=0.85)

ax = axs[1, 1]
ax.set_xlim(0, 10); ax.set_ylim(10.4, -0.4); ax.set_aspect("equal")
ax.add_patch(Rectangle((0, 0), 10, 2, fc=DES, alpha=0.25, ec=DES, lw=1.5))
ax.add_patch(Rectangle((0, 2), 10, 8, fc=TEST, alpha=0.18, ec=TEST, lw=1.5))
for yy in np.arange(0.25, 2, 0.5):
    ax.plot([0, 10], [yy, yy], color=DES, lw=3)
for yy in np.arange(2.5, 10, 0.75):
    ax.plot([0, 10], [yy, yy], color=TEST, lw=3)
ax.text(5, 1.0, "DESIGN: first 20% of inlines\nbuild and tune the edit here", ha="center", va="center", color=DES,
        fontsize=10.5, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.8))
ax.text(5, 6.2, "TEST: last 80% of inlines\nrun once, after the edit is frozen;\nwhole lines, several wells each",
        ha="center", va="center", color="#b5701a", fontsize=10.5, weight="bold", bbox=dict(fc="white", ec="none", alpha=0.8))
ax.set_title("D.  Clean version: a NEW 3D model nobody has opened (e.g. SEG/EAGE Overthrust)\n"
             "Split fixed in the plan before anyone looks; no data shown here (schematic).", loc="left", color=INK,
             fontsize=10.5)
ax.set_xlabel("crossline direction", color=INK2); ax.set_ylabel("inline position", color=INK2)
ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Proposal: splitting Marmousi by inline instead of by small windows (sketch for discussion; nothing run)",
             x=0.01, ha="left", fontsize=13, color=INK)
out = C.ROOT / "figures" / "fig_zone_proposal.png"
fig.savefig(out, dpi=110)
print("saved", out.relative_to(C.ROOT))
