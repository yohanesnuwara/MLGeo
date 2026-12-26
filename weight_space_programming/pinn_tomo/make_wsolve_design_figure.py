"""Velocity models, PLAN_weightsolve.md design networks (seed 0): true, trained PINN, + W4, + the chosen layers-first
edit, untrained network + that edit (control), tomography + structural prior (C3), residual.  Numbers come from
log/wspasses.jsonl (v_away, tt_fmm).  Design data only.
    python make_wsolve_design_figure.py [pass_number]      default: the last pass"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import htools as H
import mpasses as MP
import vtools as T

INK, INK2 = "#1f1f1f", "#6b6b6b"
P = [json.loads(x) for x in open(C.LOG / "wspasses.jsonl")]
PK = int(sys.argv[1]) if len(sys.argv) > 1 else P[-1]["pass"]
pk, p4 = P[PK - 1], P[3]
ename = pk["edit"].split("/")[-1].split("_")[0]
RK = {(r["model"], r["seed"]): r for r in pk["runs"]}
R4 = {(r["model"], r["seed"]): r for r in p4["runs"]}
import wspasses as WP
CONV = WP.conventional_refs()
NETS = (("M8", "M8_s0_MP1", "Marmousi M8"), ("M10", "M10_s0_MP1", "Marmousi M10"), ("N1", "N1_s0_blindS", "Marmousi N1"),
        ("N2", "N2_s0_blindS", "Marmousi N2"))


def random_like(net, seed):
    import torch
    torch.manual_seed(10000 + seed)
    return C.Tomo(float(net.vspan))


fig, axs = plt.subplots(len(NETS), 7, figsize=(28, 3.4 * len(NETS) + 0.8), constrained_layout=True)
for gi, (m, name, gname) in enumerate(NETS):
    Vt = C.velocity(m, T.CX, T.CZ)
    net = C.load(name)
    e4, _ = C.apply_edits(net, [C.ROOT / p4["edit"].split("pinn_tomo/")[-1]], HP.make_ctx(net, m))
    ctx = HP.make_ctx(net, m)
    ek, _ = C.apply_edits(net, [C.ROOT / pk["edit"].split("pinn_tomo/")[-1]], ctx)
    rn = random_like(net, 0)
    er, _ = C.apply_edits(rn, [C.ROOT / pk["edit"].split("pinn_tomo/")[-1]], HP.make_ctx(rn, m))
    Vc = G.conventional(MP.base_ctx(m))[0]["C3"]
    Ve = T.vgrid(ek)
    rk, r4 = RK[(m, 0)], R4[(m, 0)]
    mods = [("True model", Vt, None, "picks, log, horizons: none"), ("Trained PINN", T.vgrid(net), rk["S0"], "picks only"),
            ("PINN + W4 weight edit", T.vgrid(e4), r4["W"], "picks + log + horizons"),
            (f"PINN + {ename} weight edit (layers first)", Ve, rk["W"], "picks + log + horizons"),
            (f"Untrained network + {ename} (control)", T.vgrid(er), rk["R"], "picks + log + horizons"),
            ("Tomography + structural prior (C3)", Vc, CONV[m]["C3"], "picks + log + horizons")]
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    for j, (title, V, q, uses) in enumerate(mods):
        ax = axs[gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if q is None else f"\n{q['v_away']:.3f} km/s away from well, {q['tt_fmm']:.2f} ms  [{uses}]"
        ax.set_title(title + sub, loc="left", fontsize=9, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        if j == 0:
            for h in H.horizons(m):
                ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"{gname}, seed 0\ndepth in window (km)", color=INK2)
        if gi == len(NETS) - 1:
            ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im, ax=axs[gi, 5], shrink=0.9, label="velocity (km/s)")
    ax = axs[gi, 6]
    im2 = ax.imshow(Ve - Vt, extent=(0, 2, 1, 0), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_title(f"Residual: PINN + {ename} minus true", loc="left", fontsize=9, color=INK)
    ax.axvline(C.WELL_X, color=INK2, lw=1, ls="--")
    if gi == len(NETS) - 1:
        ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im2, ax=ax, shrink=0.9, label="residual (km/s)")
fig.suptitle(f"Velocity models, weight-solve study design networks (32 wide), pass {PK} ({ename}) against W4 and "
             "conventional tomography.  Dashed: the well.  White lines: interpreted horizons.  Brackets: what each "
             "method uses.", x=0.01, ha="left", fontsize=12, color=INK)
out = C.ROOT / "figures" / f"fig_wsolve_design_{ename}.png"
fig.savefig(out, dpi=110)
print("saved", out.relative_to(C.ROOT))
