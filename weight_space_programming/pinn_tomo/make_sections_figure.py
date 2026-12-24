"""Velocity sections for the stronger-PINN blind test (seed 0): true model, baseline PINN, stronger PINN + frozen
edit, tomography + structural prior (C3), and their residuals.  Blind geologies G and M10."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import htools as H
import vtools as T
import wtools as W

H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
R = {(r["model"], r["seed"]): r for r in map(json.loads, open(C.LOG / "final_strongpinn.jsonl"))}
GEO = (("G", "Geology G (synthetic, faulted)"), ("M10", "Marmousi M10 (x 5-7 km, z 1.5-2.5 km)"))
INK, INK2 = "#1f1f1f", "#6b6b6b"
fig, axs = plt.subplots(4, 4, figsize=(17, 11.5), constrained_layout=True)
for gi, (g, gname) in enumerate(GEO):
    Vt = C.velocity(g, T.CX, T.CZ)
    p0 = C.load(f"{g}_s0")
    s0 = C.load(f"{g}_s0_strong")
    ctx = HP.make_ctx(s0, g)
    s1, _ = C.apply_edits(s0, H3, ctx)
    cctx = HP.make_ctx(p0, g)
    cctx.pop("coverage")
    Vc = G.conventional(cctx)[0]["C3"]
    hor = H.horizons(g)
    mods = [("True model", Vt, None), ("Baseline PINN", T.vgrid(p0), "P0"),
            ("Stronger PINN + edit", T.vgrid(s1), "S1"), ("Tomography + structural prior", Vc, "C3")]
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    r = R[(g, 0)]
    for j, (name, V, key) in enumerate(mods):
        ax = axs[2 * gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if key is None else f"\nvel. error away {r[key]['v_away']:.3f} km/s, traveltimes {r[key]['tt_fmm']:.2f} ms"
        ax.set_title(f"{name}{sub}", loc="left", fontsize=9.5, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        if j == 0:
            for h in hor:
                ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"{gname}\ndepth in window (km)", color=INK2, fontsize=9)
        for xs in C.TRAIN_SRC:
            ax.plot(xs, 0.01, marker="*", color="#f47230", ms=7, clip_on=False)
        if j == 3:
            fig.colorbar(im, ax=ax, shrink=0.85, label="km/s")
        ax = axs[2 * gi + 1, j]
        if key is None:
            ax.axis("off")
            ax.text(0.02, 0.6, "White dashed line: the well (log + VSP).\nWhite lines: interpreted horizons.\n"
                    "Stars: the 5 training shots.\nResiduals: model minus true velocity.", transform=ax.transAxes,
                    fontsize=9.5, color=INK2, va="center")
            continue
        im2 = ax.imshow(V - Vt, extent=(0, 2, 1, 0), cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
        ax.axvline(C.WELL_X, color=INK, lw=0.8, ls="--")
        ax.set_title(f"Residual: {name}", loc="left", fontsize=9.5, color=INK)
        if j == 3:
            fig.colorbar(im2, ax=ax, shrink=0.85, label="km/s (red = too fast)")
for ax in axs[-1]:
    ax.set_xlabel("distance in window (km)", color=INK2)
fig.suptitle("Blind velocity sections, seed 0: the edit sharpens the PINN, but tomography with the log-and-horizon prior "
             "is closer to the truth in deep Marmousi", x=0.01, ha="left", fontsize=12.5, color=INK)
fig.savefig(C.ROOT / "figures" / "fig_sections_strongpinn.png", dpi=130)
print("saved")
