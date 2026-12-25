"""W4 (class W, weight solve).  Pass 1-3 diagnosis: away from the well the error sits where rays are sparse; W2/W3 held
the velocity there at the trained network's guess, which is often poor (random weights score as well on v_away).
W4 changes what fills the blind area:
- the prior is the log along the horizons TIED to the network where rays are dense (H3's column ratio), so it agrees
  with the data where they can check it;
- inside the log's range, sparse-ray cells are pulled toward that tied prior with no distance fade (prior weight
  1 - min(coverage/3, 1)); the hold toward the trained velocity applies only outside the log's range;
- if the discrepancy rule rejects the prior (beta = 0), all sparse-ray cells are held at the trained velocity, as W2.
Otherwise W2: Gauss-Newton on all 2241 v-net weights through traced rays, alpha 0.3, 6 linearisations, beta from
(0.3, 0.1, 0.03) by the largest whose training misfit is <= max(2.2 ms, 1.05 x the beta = 0 misfit), hold gamma 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wsolve as WS  # noqa: E402

ALPHA, BETAS, ITERS, GAMMA = 0.3, (0.3, 0.1, 0.03), 6, 1.0


def edit(get, set, ctx):
    net = ctx["net"]
    names = WS.vel_params(net)
    vp, wp, inside, s = WS.prior_nodes_tied(net, ctx)
    sparse = 1.0 - np.clip(ctx["coverage"][::2, ::2].ravel() / 3.0, 0, 1)
    e0, i0 = WS.solve_alpha(net, ctx, names, ALPHA, 0.0, vp, wp, iters=ITERS, gamma=GAMMA, wk=sparse)
    limit = max(1.1 * 2.0, 1.05 * i0["misfit_ms"][-1])
    chosen, info = e0, i0
    for b in BETAS:
        e, i = WS.solve_alpha(net, ctx, names, ALPHA, b, vp, wp, iters=ITERS, gamma=GAMMA, wk=sparse * (1.0 - inside))
        if i["misfit_ms"][-1] <= limit:
            chosen, info = e, i
            break
    for k, v in chosen.vel.state_dict().items():
        set("vel." + k, v.numpy())
    ctx["info"] = {"s": round(s, 4), "beta": info["beta"], "limit_ms": round(limit, 3),
                   "train_ms": [info["misfit_ms"][0], info["misfit_ms"][-1]], "prior_rms": [info["prior_rms"][0], info["prior_rms"][-1]]}
