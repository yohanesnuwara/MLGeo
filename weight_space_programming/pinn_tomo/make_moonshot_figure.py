"""Velocity models of the moonshot blind test (PLAN_moonshot.md), seed 0, windows N1-N3 of the 3D elastic Marmousi model.
E* (H3 + joint fine-tune) was not saved by final_moonshot.py, so it is recomputed here with the same call and seed, and
its metrics are checked against the log."""
import json
import multiprocessing as mp

import numpy as np

BLIND = ("N1", "N2", "N3")


def models(m):
    import torch
    import core as C
    import gtomo as G
    import hpasses as HP
    import mpasses as MP
    import vtools as T
    import wtools as W
    torch.set_num_threads(1)
    H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
    nE = C.load(f"{m}_s0_blindE")
    e, _ = C.apply_edits(nE, H3, HP.make_ctx(nE, m))
    f = C.train(m, 0, steps=8000, n_col=6000, lam=300, lr=3e-4, log_every=0, net=e, gen_offset=7000,
                prior=MP.prior_points(m), prior_w=0.03)
    Vs, _ = G.conventional(MP.base_ctx(m))
    return m, {"S0": T.vgrid(C.load(f"{m}_s0_blindS")), "P*": T.vgrid(C.load(f"{m}_s0_blindP")), "E*": T.vgrid(f),
               "C2": Vs["C2"], "C4": Vs["C4"]}, W.wmetrics(f, m)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import core as C
    import htools as H
    import vtools as T
    R = {(r["model"], r["seed"]): r for r in map(json.loads, open(C.LOG / "final_moonshot.jsonl"))}
    with mp.get_context("spawn").Pool(3) as pool:
        out = {m: (V, chk) for m, V, chk in pool.map(models, BLIND)}
    for m in BLIND:
        lg = R[(m, 0)]["E*"]
        print(m, "E* recomputed", f"{out[m][1]['v_away']:.4f}/{out[m][1]['tt_fmm']:.3f}", "logged", f"{lg['v_away']:.4f}/{lg['tt_fmm']:.3f}")
    INK, INK2 = "#1f1f1f", "#6b6b6b"
    cols = (("True model", None), ("Stronger PINN (S0)", "S0"), ("PINN + prior in training (P*)", "P*"),
            ("PINN + edit + joint fine-tune (E*)", "E*"), ("Grid tomography (C2)", "C2"), ("Tomography + kriging (C4)", "C4"))
    fig, axs = plt.subplots(3, 6, figsize=(25, 10), constrained_layout=True)
    for gi, m in enumerate(BLIND):
        y, x0, z0 = C.EM[m]
        Vt = C.velocity(m, T.CX, T.CZ)
        vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
        for j, (name, k) in enumerate(cols):
            ax = axs[gi, j]
            V = Vt if k is None else out[m][0][k]
            im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
            sub = "" if k is None else f"\n{R[(m, 0)][k]['v_away']:.3f} km/s away from well, {R[(m, 0)][k]['tt_fmm']:.2f} ms"
            ax.set_title(name + sub, loc="left", fontsize=10, color=INK)
            ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
            if j == 0:
                for h in H.horizons(m):
                    ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
                ax.set_ylabel(f"{m}: y {y} km, x {x0}-{x0 + 2} km,\nz {z0}-{z0 + 1} km   depth (km)", color=INK2)
            if gi == 2:
                ax.set_xlabel("distance (km)", color=INK2)
        fig.colorbar(im, ax=axs[gi, -1], shrink=0.9, label="velocity (km/s)")
    fig.suptitle("Moonshot blind test: 3D elastic Marmousi slices, seed 0.  Dashed: the well.  White lines: interpreted "
                 "horizons.  Numbers: velocity error away from the well, held-out traveltime error (logged)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(C.ROOT / "figures" / "fig_moonshot_blind.png", dpi=110)

    # summary: mean of 9 runs, velocity vs traveltime
    rows = list(R.values())
    fig, ax = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
    sty = {"S0": ("o", "#888888"), "S1": ("s", "#888888"), "P*": ("o", "#3a86ff"), "E*": ("^", "#3a86ff"),
           "C1": ("D", "#2a9d8f"), "C2": ("*", "#2a9d8f"), "C3": ("P", "#2a9d8f"), "C4": ("X", "#2a9d8f")}
    lab = {"S0": "S0 stronger PINN", "S1": "S1 S0 + edit", "P*": "P* PINN + prior in training",
           "E*": "E* PINN + edit + joint fine-tune", "C1": "C1 log along horizons", "C2": "C2 grid tomography",
           "C3": "C3 tomography + prior", "C4": "C4 tomography + kriging"}
    for k, (mk, c) in sty.items():
        v = np.mean([r[k]["v_away"] for r in rows]); t = np.mean([r[k]["tt_fmm"] for r in rows])
        ax.scatter(t, v, marker=mk, s=160 if mk == "*" else 80, color=c, edgecolor="white", zorder=3, label=lab[k])
    ax.set_xlabel("held-out traveltime error (ms)   (lower is better)", color=INK2)
    ax.set_ylabel("velocity error away from the well (km/s)   (lower is better)", color=INK2)
    ax.set_title("Moonshot blind test: means over 9 runs (N1-N3 x 3 seeds).  Grey/blue: PINN, green: conventional",
                 loc="left", color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(C.ROOT / "figures" / "fig_moonshot_tradeoff.png", dpi=130)
    print("saved")
