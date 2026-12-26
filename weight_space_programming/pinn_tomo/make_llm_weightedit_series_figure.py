"""The LLM weight-editing series of PLAN_weightsolve.md (edits W1-W7, written by Claude in the cloud session) on four
design networks (seed 0): true model, trained PINN, each logged pass's edit, conventional C3, and the frozen edit's
residual.  Numbers are the logged v_away (km/s) and tt_fmm (ms) of each pass.  Design data only."""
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
CONV = WP.conventional_refs()
NETS = (("M8", "M8_s0_MP1"), ("M10", "M10_s0_MP1"), ("N1", "N1_s0_blindS"), ("N2", "N2_s0_blindS"))
SHORT = {"W1": "fit picks, then prior", "W2": "+ hold sparse areas", "W3": "weaker hold", "W4": "tied prior fills gaps",
         "W6": "layers first", "W7": "layers first + guard"}
cols = 2 + len(P) + 2
fig, axs = plt.subplots(len(NETS), cols, figsize=(3.3 * cols, 3.3 * len(NETS) + 1.0), constrained_layout=True)
for gi, (m, name) in enumerate(NETS):
    Vt = C.velocity(m, T.CX, T.CZ)
    net = C.load(name)
    panels = [("True model", Vt, None), ("Trained PINN (unedited)", T.vgrid(net), P[0]["runs"] and
              {(r["model"], r["seed"]): r for r in P[0]["runs"]}[(m, 0)]["S0"])]
    Ve = None
    for h in P:
        path = h["edit"].split("pinn_tomo/")[-1]
        tag = path.split("/")[-1].split("_")[0]
        e, _ = C.apply_edits(net, [C.ROOT / path], HP.make_ctx(net, m))
        q = {(r["model"], r["seed"]): r for r in h["runs"]}[(m, 0)]["W"]
        mark = "  (FROZEN)" if h["pass"] == fz["pass"] else ("" if h["summary"]["eligible"] else "  (not eligible)")
        panels.append((f"Pass {h['pass']}: {tag}, {SHORT.get(tag, '')}{mark}", T.vgrid(e), q))
        if h["pass"] == fz["pass"]:
            Ve = T.vgrid(e)
    panels.append(("Tomography + structural prior (C3)", G.conventional(MP.base_ctx(m))[0]["C3"], CONV[m]["C3"]))
    vmin, vmax = np.percentile(Vt, 1), np.percentile(Vt, 99)
    for j, (title, V, q) in enumerate(panels):
        ax = axs[gi, j]
        im = ax.imshow(V, extent=(0, 2, 1, 0), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
        sub = "" if q is None else f"\n{q['v_away']:.3f} km/s, {q['tt_fmm']:.2f} ms"
        ax.set_title(title + sub, loc="left", fontsize=8.5, color=INK)
        ax.axvline(C.WELL_X, color="white", lw=1, ls="--")
        ax.tick_params(labelsize=7, colors=INK2)
        if j == 0:
            for hz in H.horizons(m):
                ax.plot(T.CX[0], hz, color="white", lw=0.8, alpha=0.8)
            ax.set_ylabel(f"Marmousi {m}, seed 0\ndepth in window (km)", color=INK2)
        if gi == len(NETS) - 1:
            ax.set_xlabel("distance (km)", color=INK2)
    fig.colorbar(im, ax=axs[gi, cols - 2], shrink=0.9, label="velocity (km/s)")
    ax = axs[gi, -1]
    im2 = ax.imshow(Ve - Vt, extent=(0, 2, 1, 0), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_title("Residual: frozen edit minus true", loc="left", fontsize=8.5, color=INK)
    ax.axvline(C.WELL_X, color=INK2, lw=1, ls="--")
    ax.tick_params(labelsize=7, colors=INK2)
    fig.colorbar(im2, ax=ax, shrink=0.9, label="residual (km/s)")
fig.suptitle("LLM-written weight edits of a trained PINN (32 wide; edits W1-W7 written by Claude, one per design pass), "
             "design windows.  Numbers: velocity error away from the well, held-out traveltime error.  Dashed: the "
             "well.  White lines: horizons.", x=0.01, ha="left", fontsize=11, color=INK)
out = C.ROOT / "figures" / "fig_llm_weightedit_series.png"
fig.savefig(out, dpi=100)
print("saved", out.relative_to(C.ROOT))
