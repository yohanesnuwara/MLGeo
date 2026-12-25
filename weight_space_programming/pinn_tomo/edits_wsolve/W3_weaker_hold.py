"""W3 (class W, weight solve): W2 with a weaker hold, gamma = 0.3 (pass 2: the hold removed the velocity damage on N1/N3 but also halved the gain on F/G, where the log prior is good).  W2 was: W1 plus a function-space hold.  W1 was: Gauss-Newton on ALL velocity-network weights (2241), fitting the training picks through
rays traced in the network's own velocity, plus the log carried along the horizons where rays are weak (prior weight
1 - min(coverage/3, 1), fading as exp(-|x - 1| / 0.5 km), the H3 geometry).  Damping alpha = 0.3 toward the trained
weights (Marquardt-scaled), at most 6 linearisations.
Truth-free choice of the prior strength (discrepancy-style): beta from (0.3, 0.1, 0.03, 0); keep the LARGEST beta
whose final training misfit is at most max(1.1 x 2 ms, 1.05 x the beta = 0 misfit), i.e. trust the log as much as
the picks allow.
W2 adds (pass-1 diagnosis: fitting the picks moved v in the blind area, where weight damping does not reach): the
velocity is held at the trained network's value where rays are sparse and the log does not apply,
hold weight (1 - min(coverage/3, 1)) * (1 - prior weight), strength gamma = 1 (the data rows' total weight)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wsolve as WS  # noqa: E402

ALPHA, BETAS, ITERS, GAMMA = 0.3, (0.3, 0.1, 0.03), 6, 0.3


def edit(get, set, ctx):
    net = ctx["net"]
    names = WS.vel_params(net)
    vp, wp, s = WS.prior_nodes(net, ctx, L=0.5)
    cov = ctx["coverage"][::2, ::2].ravel()
    wk = (1.0 - np.clip(cov / 3.0, 0, 1)) * (1.0 - wp)
    hold = dict(gamma=GAMMA, wk=wk)
    e0, i0 = WS.solve_alpha(net, ctx, names, ALPHA, 0.0, vp, wp, iters=ITERS, **hold)
    limit = max(1.1 * 2.0, 1.05 * i0["misfit_ms"][-1])
    chosen, info = e0, i0
    for b in BETAS:
        e, i = WS.solve_alpha(net, ctx, names, ALPHA, b, vp, wp, iters=ITERS, **hold)
        if i["misfit_ms"][-1] <= limit:
            chosen, info = e, i
            break
    for k, v in chosen.vel.state_dict().items():
        set("vel." + k, v.numpy())
    ctx["info"] = {"s": round(s, 4), "beta": info["beta"], "limit_ms": round(limit, 3),
                   "train_ms": [info["misfit_ms"][0], info["misfit_ms"][-1]], "prior_rms": [info["prior_rms"][0], info["prior_rms"][-1]]}
