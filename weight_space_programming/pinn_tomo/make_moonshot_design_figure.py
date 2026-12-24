"""Moonshot design phase so far (PLAN_moonshot.md): velocity models on the design geologies, and every pass's mean
velocity error against held-out traveltime error, with the conventional reference."""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

import core as C
import gtomo as G
import hpasses as HP
import htools as H
import mpasses as MP
import vtools as T

torch.set_num_threads(1)
H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
P = {r["pass"]: r for r in map(json.loads, open(C.LOG / "mpasses.jsonl"))}
INK, INK2 = "#1f1f1f", "#6b6b6b"

# ---------- figure 1: models
GEO = (("F", "Geology F"), ("G", "Geology G"), ("M8", "Marmousi M8"), ("M10", "Marmousi M10"))
fig, axs = plt.subplots(4, 5, figsize=(21, 13), constrained_layout=True)
for gi, (g, gname) in enumerate(GEO):
    Vt = C.velocity(g, T.CX, T.CZ)
    r1 = {r["model"]: r for r in P[1]["runs"]}[g]
    r4 = {r["model"]: r for r in P[4]["runs"]}[g]
    c3 = P[1]["c3"][g]
    n1, n4 = C.load(f"{g}_s0_MP1"), C.load(f"{g}_s0_MP4")
    e4, _ = C.apply_edits(n4, H3, HP.make_ctx(n4, g))
    Vc = G.conventional(MP.base_ctx(g))[0]["C3"]
    mods = [("True model", Vt, None), ("Stronger PINN (pass 1)", T.vgrid(n1), r1["X0"]),
            ("PINN + prior in training, fading (pass 4)", T.vgrid(n4), r4["X0"]),
            ("... + edit (pass 4)", T.vgrid(e4), r4["X1"]), ("Tomography + structural prior", Vc, c3)]
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    for j, (name, V, m) in enumerate(mods):
        ax = axs[gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if m is None else f"\n{m['v_away']:.3f} km/s away from well, {m['tt_fmm']:.2f} ms"
        ax.set_title(name + sub, loc="left", fontsize=10, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        if j == 0:
            for h in H.horizons(g):
                ax.plot(T.CX[0], h, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"{gname}\ndepth (km)", color=INK2)
        if gi == 3:
            ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im, ax=axs[gi, -1], shrink=0.9, label="velocity (km/s)")
fig.suptitle("Moonshot design phase (seen data, seed 0).  Dashed: the well.  White lines: interpreted horizons.  "
             "Numbers: velocity error away from the well, held-out traveltime error", x=0.01, ha="left", fontsize=12, color=INK)
fig.savefig(C.ROOT / "figures" / "fig_moonshot_design_models.png", dpi=110)

# ---------- figure 2: trade-off
fig, ax = plt.subplots(figsize=(9.5, 6.5), constrained_layout=True)
cv = np.mean([P[1]["c3"][m]["v_away"] for m in MP.DESIGN]); ct = np.mean([P[1]["c3"][m]["tt_fmm"] for m in MP.DESIGN])
ax.axvspan(0, ct * 1.10, color="#2a9d8f", alpha=0.08)
ax.axvline(ct * 1.10, color="#2a9d8f", lw=0.8, ls=":")
ax.text(ct * 1.10 + 0.03, 0.335, "parity needs traveltime\nerror left of this line", color="#2a9d8f", fontsize=9, va="top")
mk = {"X0": ("o", "unedited"), "X1": ("s", "+ edit"), "Xft": ("^", "+ edit + fine-tune")}
col = {1: "#888888", 2: "#e76f51", 3: "#264653", 4: "#3a86ff", 5: "#8338ec"}
lab = {1: "1 stronger PINN", 2: "2 Fourier features", 3: "3 prior, constant", 4: "4 prior, fading", 5: "5 prior, weak"}
for p, rec in sorted(P.items()):
    for k, (m, _) in mk.items():
        v = np.mean([r[k]["v_away"] for r in rec["runs"]]); t = np.mean([r[k]["tt_fmm"] for r in rec["runs"]])
        ax.scatter(t, v, marker=m, s=70, color=col.get(p, "k"), edgecolor="white", zorder=3,
                   label=lab.get(p, str(p)) if k == "X0" else None)
ax.scatter(ct, cv, marker="*", s=300, color="#2a9d8f", edgecolor="white", zorder=4, label="tomography + structural prior")
for k, (m, l) in mk.items():
    ax.scatter([], [], marker=m, color="#aaaaaa", label=l)
ax.set_xlabel("held-out traveltime error (ms)   (lower is better)", color=INK2)
ax.set_ylabel("velocity error away from the well (km/s)   (lower is better)", color=INK2)
ax.set_xlim(2.0, 6.4); ax.set_ylim(0.16, 0.37)
ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
ax.set_title("Moonshot design passes: means over F, G, M8, M10.  Colour = pass, shape = version", loc="left", color=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(C.ROOT / "figures" / "fig_moonshot_design_tradeoff.png", dpi=130)
print("saved")
