"""Conventional methods C1-C4 on the windows of fig_wsolve_design_W7.png (design data), next to the true model and
the PINN + W7 weight edit.  Numbers: v_away (km/s) and tt_fmm (ms) from the study's logs.  Conventional methods use
no network, so they do not depend on the seed."""
import json

import matplotlib.pyplot as plt
import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import htools as H
import mpasses as MP
import vtools as T
import wspasses as WP

INK, INK2 = "#1f1f1f", "#6b6b6b"
P = [json.loads(x) for x in open(C.LOG / "wspasses.jsonl")]
fz = json.load(open(C.LOG / "wsolve_frozen.json"))
pk = P[fz["pass"] - 1]
RK = {(r["model"], r["seed"]): r for r in pk["runs"]}
CONV = WP.conventional_refs()
NETS = (("M8", "M8_s0_MP1"), ("M10", "M10_s0_MP1"), ("N1", "N1_s0_blindS"), ("N2", "N2_s0_blindS"))
DESC = {"C1": "C1: log carried along horizons\n(no traveltime fit there)  [log + horizons]",
        "C2": "C2: grid tomography from the log\n[picks + log]",
        "C3": "C3: tomography from C1, held close to it\n[picks + log + horizons]",
        "C4": "C4: C2 + well correction along horizons\n[picks + log + horizons]"}
fig, axs = plt.subplots(len(NETS), 6, figsize=(25, 3.6 * len(NETS) + 0.8), constrained_layout=True)
for gi, (m, name) in enumerate(NETS):
    Vt = C.velocity(m, T.CX, T.CZ)
    Vs, _ = G.conventional(MP.base_ctx(m))
    net = C.load(name)
    e, _ = C.apply_edits(net, [C.ROOT / fz["edit"]], HP.make_ctx(net, m))
    mods = [("True model", Vt, None)] + [(DESC[k], Vs[k], CONV[m][k]) for k in ("C1", "C2", "C3", "C4")] + \
           [("PINN + W7 weight edit (layers first)\n[picks + log + horizons]", T.vgrid(e), RK[(m, 0)]["W"])]
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    for j, (title, V, q) in enumerate(mods):
        ax = axs[gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if q is None else f"\n{q['v_away']:.3f} km/s away from well, {q['tt_fmm']:.2f} ms"
        ax.set_title(title + sub, loc="left", fontsize=9, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        if j == 0:
            for h in H.horizons(m):
                ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"Marmousi {m}\ndepth in window (km)", color=INK2)
        if gi == len(NETS) - 1:
            ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im, ax=axs[gi, -1], shrink=0.9, label="velocity (km/s)")
fig.suptitle("Conventional methods C1-C4 on the same windows as the weight-edit figure (design data; PINN column: seed 0).  "
             "Dashed: the well.  White lines: interpreted horizons.  Brackets: what each method uses.",
             x=0.01, ha="left", fontsize=12, color=INK)
out = C.ROOT / "figures" / "fig_conventional_sections_wsolve.png"
fig.savefig(out, dpi=110)
print("saved", out.relative_to(C.ROOT))
