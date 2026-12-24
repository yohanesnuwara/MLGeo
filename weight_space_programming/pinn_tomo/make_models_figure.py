"""All velocity models from the stronger-PINN blind test (seed 0): true, baseline PINN, stronger PINN, stronger PINN +
frozen edit, tomography + structural prior.  Blind geologies F, G, M10."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import htools as H
import vtools as T

H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
R = {(r["model"], r["seed"]): r for r in map(json.loads, open(C.LOG / "final_strongpinn.jsonl"))}
GEO = (("F", "Geology F (synthetic)"), ("G", "Geology G (synthetic, faulted)"), ("M10", "Marmousi M10\n(x 5-7, z 1.5-2.5 km)"))
INK, INK2 = "#1f1f1f", "#6b6b6b"
fig, axs = plt.subplots(3, 5, figsize=(21, 10), constrained_layout=True)
for gi, (g, gname) in enumerate(GEO):
    Vt = C.velocity(g, T.CX, T.CZ)
    p0, s0 = C.load(f"{g}_s0"), C.load(f"{g}_s0_strong")
    s1, _ = C.apply_edits(s0, H3, HP.make_ctx(s0, g))
    cctx = HP.make_ctx(p0, g)
    cctx.pop("coverage")
    Vc = G.conventional(cctx)[0]["C3"]
    r = R[(g, 0)]
    mods = [("True model", Vt, None), ("Baseline PINN", T.vgrid(p0), "P0"), ("Stronger PINN", T.vgrid(s0), "S0"),
            ("Stronger PINN + edit", T.vgrid(s1), "S1"), ("Tomography + structural prior", Vc, "C3")]
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    for j, (name, V, key) in enumerate(mods):
        ax = axs[gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if key is None else f"\n{r[key]['v_away']:.3f} km/s away from well, {r[key]['tt_fmm']:.2f} ms"
        ax.set_title(name + sub, loc="left", fontsize=10, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        if j == 0:
            for h in H.horizons(g):
                ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"{gname}\ndepth (km)", color=INK2)
        if gi == 2:
            ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im, ax=axs[gi, -1], shrink=0.9, label="velocity (km/s)")
fig.suptitle("Velocity models, blind test of the stronger PINN (seed 0).  Dashed: the well.  White lines on the true "
             "model: interpreted horizons.  Numbers: velocity error away from the well, held-out traveltime error",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.savefig(C.ROOT / "figures" / "fig_models_strongpinn.png", dpi=120)
print("saved")
