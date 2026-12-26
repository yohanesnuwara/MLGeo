"""W7 = W6 plus one truth-free guard.  Design pass 5 (W6): mean v_away -0.042 km/s, but N2 seed 0 got worse
(+0.016, over the 0.01 limit).  There the layered start fitted the picks 4.8 x worse than the trained network
(14.6 against 3.1 ms; every other network 0.9-2.1 x): the prior contradicts the data.  W7 adds: if the layered
start's training misfit is above 3 x the trained network's, skip the layers and return W4's result.  The threshold
3 was set from the design pass (it separates N2 seed 0 at 4.8 x from M8 at 2.1 x); the blind test checks it.

W6 (class W, weight solve): layers first, then the picks.
Diagnosis (pinn-tomo-wsp check_prior_fit.py, design windows only): first-arrival picks do not decide between a smooth
and a layered model, so a weight solve that starts from the smooth trained network stays smooth (W4).  Conventional
C3 gets its layers by STARTING from the log carried along the horizons and staying close to it.  A network fitted to
that layered prior can draw it (Adam, as a capacity check, reaches 0.05-0.14 km/s misfit to the prior); a 10-step
Gauss-Newton weight solve gets part of the way (about 0.2 km/s).
W6 does C3's order with weight solves only:
1. Layers: Gauss-Newton on all v-net weights, prior rows only (no picks), 10 linearisations: target = the tied prior
   (W4's, tied to the trained network where rays are dense) inside the log's range, the trained velocity outside it.
2. Picks: from that network, W4's pick solve (alpha 0.3, 6 linearisations, beta by W4's discrepancy rule), with the
   hold now toward the LAYERED velocity of step 1 on every sparse-ray cell, so the picks change the layers only where
   rays constrain them.
3. Safety (truth-free): if the final training-pick misfit exceeds 1.05 x the trained network's own, the layers cost
   too much traveltime fit; W6 then returns W4's result instead.  ctx["info"]["branch"] says which.
Each solve uses at most 10 linearisations (as in W1-W5, the limit is per solve)."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wsolve as WS  # noqa: E402

ALPHA, BETAS, ITERS, GAMMA, LAYER_ITERS, CONTRA = 0.3, (0.3, 0.1, 0.03), 6, 1.0, 10, 3.0


def fit_layers(net, names, tg, iters=LAYER_ITERS):
    """Levenberg-Marquardt on the v-net weights so that v(nodes) matches tg (no picks).  Returns (net copy, rms list)."""
    e = copy.deepcopy(net)
    th = WS._flat(e, names)
    lam, hist = 1e-4, []
    for _ in range(iters):
        v, J = WS.node_jac(e, names)
        r = tg - v
        hist.append(round(float(np.sqrt(np.mean(r ** 2))), 4))
        A, g, o0 = J.T @ J, J.T @ r, float(r @ r)
        mx = float(np.diag(A).max())
        for _ in range(8):
            dth = np.linalg.solve(A + (lam * mx + 1e-12) * np.eye(len(g)), g)
            WS._load(e, names, th + dth)
            if float(((tg - WS.node_jac_v(e)[0]) ** 2).sum()) < o0:
                th, lam = th + dth, max(lam / 5, 1e-9)
                break
            lam *= 10
        else:
            WS._load(e, names, th)
            break
    hist.append(round(float(np.sqrt(np.mean((tg - WS.node_jac_v(e)[0]) ** 2))), 4))
    return e, hist


def pick_solve(start, ctx, names, vp, wp, wk):
    e0, i0 = WS.solve_alpha(start, ctx, names, ALPHA, 0.0, vp, wp, iters=ITERS, gamma=GAMMA, wk=wk)
    limit = max(1.1 * 2.0, 1.05 * i0["misfit_ms"][-1])
    chosen, info = e0, i0
    for b in BETAS:
        e, i = WS.solve_alpha(start, ctx, names, ALPHA, b, vp, wp, iters=ITERS, gamma=GAMMA, wk=wk)
        if i["misfit_ms"][-1] <= limit:
            chosen, info = e, i
            break
    return chosen, info, limit


def edit(get, set, ctx):
    net = ctx["net"]
    names = WS.vel_params(net)
    vp, wp, inside, s = WS.prior_nodes_tied(net, ctx)
    sparse = 1.0 - np.clip(ctx["coverage"][::2, ::2].ravel() / 3.0, 0, 1)
    v_tr = WS.node_jac_v(net)[0]
    tg = np.where(inside > 0, vp, v_tr)
    layered, lhist = fit_layers(net, names, tg)
    _, pred, obs, _ = WS.rays(net, ctx["picks"])
    trained_ms = float(1000 * np.sqrt(np.mean((obs - pred) ** 2)))
    _, p1, o1, _ = WS.rays(layered, ctx["picks"])
    layered_ms = float(1000 * np.sqrt(np.mean((o1 - p1) ** 2)))
    branch = "layers first"
    if layered_ms > CONTRA * trained_ms:
        branch = "prior contradicts the picks: W4"
        chosen, info, limit = pick_solve(net, ctx, names, vp, wp, sparse * (1.0 - inside))
    else:
        chosen, info, limit = pick_solve(layered, ctx, names, vp, wp, sparse)
    if branch == "layers first" and info["misfit_ms"][-1] > 1.05 * trained_ms:
        branch = "fallback to W4 (layers cost too much pick fit)"
        chosen, info, limit = pick_solve(net, ctx, names, vp, wp, sparse * (1.0 - inside))
    for k, v in chosen.vel.state_dict().items():
        set("vel." + k, v.numpy())
    ctx["info"] = {"branch": branch, "layered_ms": round(layered_ms, 3), "s": round(s, 4), "layer_fit_rms": lhist, "beta": info["beta"],
                   "limit_ms": round(limit, 3), "trained_ms": round(trained_ms, 3),
                   "train_ms": [info["misfit_ms"][0], info["misfit_ms"][-1]],
                   "prior_rms": [info["prior_rms"][0], info["prior_rms"][-1]]}
