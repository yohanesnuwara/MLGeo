"""W5 (class W, weight solve): W4 with the prior strength chosen by leave-one-training-shot-out instead of the
discrepancy rule.  Pass 4 (W4) was eligible; its beta came from the training misfit, which rewards fitting the
shots the solve already sees.  W5 picks beta from (0, 0.1, 0.3) by the mean misfit of each training shot predicted
from a solve on the other four (WS.loso_misfit, 3 linearisations), then solves once on all shots with that beta
(6 linearisations).  Truth-free.  Everything else as W4: tied prior fills the sparse-ray area inside the log's range,
hold toward the trained velocity elsewhere (gamma 1), alpha 0.3, all 2241 v-net weights."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wsolve as WS  # noqa: E402

ALPHA, BETAS, ITERS, GAMMA = 0.3, (0.0, 0.1, 0.3), 6, 1.0


def edit(get, set, ctx):
    net = ctx["net"]
    names = WS.vel_params(net)
    vp, wp, inside, s = WS.prior_nodes_tied(net, ctx)
    sparse = 1.0 - np.clip(ctx["coverage"][::2, ::2].ravel() / 3.0, 0, 1)
    hold = lambda b: sparse if b == 0 else sparse * (1.0 - inside)
    scores = {b: WS.loso_misfit(net, ctx, names, ALPHA, b, vp, wp, gamma=GAMMA, wk=hold(b), iters=3) for b in BETAS}
    beta = min(BETAS, key=lambda b: (round(scores[b][0], 3), -b))      # ties go to the larger prior strength
    e, info = WS.solve_alpha(net, ctx, names, ALPHA, beta, vp, wp, iters=ITERS, gamma=GAMMA, wk=hold(beta))
    for k, v in e.vel.state_dict().items():
        set("vel." + k, v.numpy())
    ctx["info"] = {"s": round(s, 4), "beta": beta, "loso_ms": {str(b): round(scores[b][0], 3) for b in BETAS},
                   "train_ms": [info["misfit_ms"][0], info["misfit_ms"][-1]]}
