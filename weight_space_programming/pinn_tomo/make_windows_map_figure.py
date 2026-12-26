"""Where the design and unseen (blind) windows of PLAN_weightsolve.md sit in Marmousi.

Top: the 2D Marmousi section with the design windows M8 and M10.  Middle: a map of the 3D elastic Marmousi cube with
every N window's line.  Bottom: the six depth sections through the cube that hold N1-N3 (design) and N10-N12 (unseen,
blind test run on 2026-12-26).  Windows still never opened (N19, N15, N20 lie on these sections) are greyed out.
F and G, the other two design windows, are synthetic, not Marmousi."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import core as C

INK, INK2 = "#1f1f1f", "#6b6b6b"
DES, BL, GREY = "white", "#ff3bd4", "#8c8c8c"
DESIGN_M, DESIGN_N, UNSEEN = ("M8", "M10"), ("N1", "N2", "N3"), ("N10", "N11", "N12")

fig = plt.figure(figsize=(16, 13.5), constrained_layout=True)
gs = fig.add_gridspec(4, 3, height_ratios=[1.25, 1.1, 0.75, 0.75])

# 2D Marmousi
d = np.load(C.MARM_FILE)
ax = fig.add_subplot(gs[0, :])
im = ax.imshow(d["v"], extent=(d["x"][0], d["x"][-1], d["z"][-1], d["z"][0]), cmap="viridis", aspect="auto")
for m, (x0, z0) in C.MARM.items():
    des = m in DESIGN_M
    ax.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec=DES if des else GREY, lw=2.5 if des else 1, ls="-" if des else "--"))
    ax.text(x0 + 0.05, z0 + 0.12, m + (" (design)" if des else ""), color=DES if des else "#d0d0d0", fontsize=10 if des else 8,
            weight="bold" if des else "normal")
ax.set_title("2D Marmousi: design windows M8 and M10 (white).  Grey dashed: windows of earlier studies, not used here.",
             loc="left", color=INK)
ax.set_xlabel("distance (km)", color=INK2); ax.set_ylabel("depth (km)", color=INK2)
fig.colorbar(im, ax=ax, label="velocity (km/s)", shrink=0.9)

# map view of the 3D cube
ax = fig.add_subplot(gs[1, 0:2])
ax.set_xlim(0, 4.8); ax.set_ylim(4.9, -0.25); ax.set_aspect("equal")
for m, (y, x0, z0) in C.EM.items():
    if m in DESIGN_N:
        c, lw, lab = "#2a6fdb", 4, f"{m} (design)"
    elif m in UNSEEN:
        c, lw, lab = BL, 4, f"{m} (unseen)"
    else:
        c, lw, lab = "#c4c4c4", 1.5, m
    ax.plot([x0, x0 + 2], [y, y], color=c, lw=lw, solid_capstyle="butt")
    ax.text(x0 + 1, y - 0.06, lab, ha="center", va="bottom", fontsize=9 if lw > 2 else 7, color=c if lw > 2 else INK2)
ax.set_xlabel("x, along the section (km)", color=INK2); ax.set_ylabel("y, across the cube (km)", color=INK2)
ax.set_title("3D elastic Marmousi seen from above: each window is a 2 km section at one y (well at its middle).\n"
             "Blue: design windows.  Pink: unseen windows.  Grey: windows of other studies.", loc="left", color=INK)
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
ax.text(0, 0.95, "What was used", fontsize=12, weight="bold", color=INK, va="top")
ax.text(0, 0.82, "Design data (13 networks)\n"
        "   N1, N2, N3 x 3 training seeds\n   M8, M10 (2D Marmousi)\n   F, G (synthetic, not Marmousi)\n"
        "   Used to build and choose the edit.\n\n"
        "Unseen data (9 networks)\n   N10, N11, N12 x 3 seeds\n   Opened once, after W7 was frozen,\n"
        "   for the one-time blind test.", fontsize=10.5, color=INK, va="top", family="monospace")

# sections through the cube
em = np.load(C.EM_FILE)
xs, zs = em["x"], em["z"]
for k, m in enumerate(DESIGN_N + UNSEEN):
    y, x0, z0 = C.EM[m]
    iy = int(np.argmin(np.abs(em["y"] - y)))
    ax = fig.add_subplot(gs[2 + k // 3, k % 3])
    ax.imshow(em["v"][iy].T, extent=(xs[0], xs[-1], zs[-1], zs[0]), cmap="viridis", aspect="auto", vmin=1.5, vmax=4.0)
    c = "#2a6fdb" if m in DESIGN_N else BL
    for o, (yo, xo, zo) in C.EM.items():
        if abs(yo - y) < 1e-6 and o != m:       # another window on the same section: still never opened, grey it out
            ax.add_patch(Rectangle((xo, zo), 2, 1, fc="#bdbdbd", ec=INK2, hatch="//", lw=1))
            ax.text(xo + 1, zo + 0.5, f"{o}: never opened, hidden", ha="center", va="center", fontsize=8, color=INK)
    ax.add_patch(Rectangle((x0, z0), 2, 1, fill=False, ec=DES if m in DESIGN_N else BL, lw=3))
    ax.axvline(x0 + 1, ymin=0, ymax=1, color="white", lw=0.8, ls="--")
    ax.set_title(f"{m} ({'design' if m in DESIGN_N else 'unseen'}): section at y = {y} km", loc="left", color=c, fontsize=10)
    ax.set_ylabel("depth (km)", color=INK2, fontsize=8); ax.tick_params(labelsize=7, colors=INK2)
    if k >= 3:
        ax.set_xlabel("x (km)", color=INK2, fontsize=8)
fig.suptitle("Design data and unseen data in Marmousi (PLAN_weightsolve.md).  Boxes: the 2 km x 1 km windows; dashed "
             "line: the well.", x=0.01, ha="left", fontsize=13, color=INK)
out = C.ROOT / "figures" / "fig_windows_design_unseen.png"
fig.savefig(out, dpi=110)
print("saved", out.relative_to(C.ROOT))
