"""Weight solve for PLAN_weightsolve.md: closed-form, linearised least-squares updates of the velocity network's
OWN weights (class W).  No Adam, no PINN loss, no T-net, no wrapper, no conventional model as target.

Each linearisation (at most 10):
  1. velocity of the network on the 0.01 km grid; fast marching for each TRAINING shot; rays traced back from each
     receiver (gtomo's tracer), giving path lengths G on gtomo's 0.02 km node grid;
  2. dv/dtheta at the nodes, by autograd through the velocity network;
  3. data rows:   (pick - predicted) / sigma          ~  -(G diag(1/v^2) J) dtheta / sigma
     prior rows:  sqrt(beta) * w_p (v_prior - v) / 0.05  ~  sqrt(beta) * w_p J dtheta / 0.05
     damping:     alpha * D (theta - theta0),  D = column norms of the data rows at the start (Marquardt-like
                  scaling: a weight that moves many traveltimes is held more firmly);
  4. solve the stacked least-squares problem; take the step if the objective falls, else halve it.
alpha is chosen inside the edit by a truth-free rule (see solve()).
Inputs: the network, the TRAINING picks, the DT log and horizons (ctx).  Never the true velocity or held-out shots."""
import copy

import numpy as np
import torch

import core as C
import gtomo as G
import htools as H
import vtools as T

SIG_V = 0.05                       # km/s: prior tolerance, the same as the moonshot's prior term
XN, ZN = G.XG.ravel(), G.ZG.ravel()


def vel_params(net, which="all"):
    names = [k for k, _ in net.vel.named_parameters()]
    if which == "out":
        names = [k for k in names if k.startswith("out.")]
    return names


def _flat(net, names):
    p = dict(net.vel.named_parameters())
    return torch.cat([p[k].detach().reshape(-1) for k in names]).double().numpy()


def _load(net, names, theta):
    p = dict(net.vel.named_parameters())
    i = 0
    with torch.no_grad():
        for k in names:
            n = p[k].numel()
            p[k].copy_(torch.as_tensor(theta[i:i + n], dtype=p[k].dtype).reshape(p[k].shape))
            i += n


def node_jac(net, names, chunk=1024):
    """Velocity at gtomo's nodes and dv/dtheta (nodes x params): per-node gradients (vmap), in chunks."""
    xs = torch.tensor(XN, dtype=torch.float32)
    zs = torch.tensor(ZN, dtype=torch.float32)
    base = {k: v.detach() for k, v in net.vel.named_parameters()}
    sel = {k: base[k] for k in names}

    def v1(w, x, z):
        d = dict(base)
        d.update(w)
        o = torch.func.functional_call(net.vel, d, (net.vfeat(x[None], z[None]),))[0, 0]
        return 1.0 + net.vspan * torch.sigmoid(o)

    g = torch.func.vmap(torch.func.grad(v1), in_dims=(None, 0, 0))
    out = []
    for i in range(0, len(XN), chunk):
        gi = g(sel, xs[i:i + chunk], zs[i:i + chunk])
        out.append(torch.cat([gi[k].reshape(gi[k].shape[0], -1) for k in names], 1).double().numpy())
    with torch.no_grad():
        v = net.v(xs, zs).double().numpy()
    return v, np.concatenate(out, 0)


def rays(net, picks):
    """Predicted times (through the network's velocity on the 0.01 km grid) and G on gtomo's nodes."""
    Vf = T.vgrid(net)
    rows, pred, obs = [], [], []
    for i, xs in enumerate(picks["src"]):
        Tt = T.fmm(Vf, xs, 0.0)
        gz, gx = np.gradient(Tt, T.DXC)
        for j, r in enumerate(picks["rec"]):
            if abs(r[0] - xs) < 1e-9 and r[1] == 0:
                continue
            rows.append(G._ray(Tt, gz, gx, xs, r[0], r[1]))
            pred.append(G._bilin(Tt, r[0], r[1], T.DXC))
            obs.append(picks["picks"][i, j])
    Gm = np.zeros((len(rows), len(XN)))
    for k, row in enumerate(rows):
        for c, L in row.items():
            Gm[k, c] = L
    return Gm, np.array(pred), np.array(obs), [int(np.where(np.isclose(picks["src"], xs))[0][0])
                                               for xs in picks["src"] for r in picks["rec"]
                                               if not (abs(r[0] - xs) < 1e-9 and r[1] == 0)]


def prior_nodes(net, ctx, L=0.5, cov_full=3.0):
    """Calibrated log carried along the horizons, at the nodes, with a per-node weight: 0 where rays are dense
    (>= cov_full rays) or outside the log's mapped range, fading with distance from the well (exp(-|x-1|/L))."""
    s, _ = G.calibrate_nonet(ctx)
    vh, inside = H.log_along_horizons(ctx, s)
    cov = ctx["coverage"]
    w = np.where(inside, 1.0 - np.clip(cov / cov_full, 0, 1), 0.0)
    if L:
        w = w * np.exp(-np.abs(ctx["CX"] - C.WELL_X) / L)
    take = lambda F: F[::2, ::2].ravel()                         # 0.01 km grid -> 0.02 km nodes (same origin)
    return take(np.where(inside, vh, 0.0)), take(w), s


def prior_nodes_tied(net, ctx, cov_full=3.0):
    """The log along the horizons, tied laterally to the network where rays are dense (H3's rule: per column, the
    median of v_net / v_log over cells with >= 3 rays inside the log's range, smoothed over 0.2 km, clipped 0.9-1.1).
    Returns the tied prior at the nodes, its weight inside the log's range ((1 - min(coverage/3, 1)), no distance
    fade), the inside mask at the nodes, and s."""
    s, _ = G.calibrate_nonet(ctx)
    vh, inside = H.log_along_horizons(ctx, s)
    vnet = T.vgrid(net, ctx["CX"], ctx["CZ"])
    cov = ctx["coverage"]
    good = inside & (cov >= 3)
    ratio = np.ones(vh.shape[1])
    for j in range(vh.shape[1]):
        if good[:, j].sum() >= 5:
            ratio[j] = np.median(vnet[good[:, j], j] / vh[good[:, j], j])
    k = int(round(0.2 / ctx["DXC"])) | 1
    ratio = np.clip(np.convolve(np.pad(ratio, k // 2, mode="edge"), np.ones(k) / k, mode="valid"), 0.9, 1.1)
    take = lambda F: F[::2, ::2].ravel()
    w = np.where(inside, 1.0 - np.clip(cov / cov_full, 0, 1), 0.0)
    return take(np.where(inside, vh * ratio[None, :], 0.0)), take(w), take(inside.astype(float)), s


def _objective(r_d, r_p, dth, alpha, D):
    return float(r_d @ r_d + r_p @ r_p + (alpha * D * dth) @ (alpha * D * dth))


def solve_alpha(net, ctx, names, alpha, beta, vp, wp, iters=6, shots=None, gamma=0.0, wk=None):
    """Gauss-Newton on the chosen weights at one damping alpha.  shots: indices of training shots to fit (None: all).
    gamma, wk: function-space hold, rows sqrt(gamma) * wk * (v0 - v) / 0.05 with v0 the trained velocity at the nodes
    (scaled like the prior: gamma = 1 gives it the data rows' total weight).  Returns (net copy, info)."""
    e = copy.deepcopy(net)
    th0 = _flat(e, names)
    th = th0.copy()
    picks = ctx["picks"]
    if shots is not None:
        picks = {"src": picks["src"][shots], "rec": picks["rec"], "picks": picks["picks"][shots]}
    sig = C.NOISE_MS / 1000
    D = None
    hist, phist = [], []
    mu = 1.0
    v0 = node_jac_v(e)[0]
    prms = lambda v: round(float(np.sqrt((wp ** 2 * (vp - v) ** 2).sum() / max(float((wp ** 2).sum()), 1e-9))), 4)
    for it in range(iters):
        Gm, pred, obs, _ = rays(e, picks)
        v, J = node_jac(e, names)
        Ad = -(Gm / v[None, :] ** 2) @ J / sig
        rd = (obs - pred) / sig
        # prior weighted so that beta = 1 gives it the same total weight as the data rows
        sw = np.sqrt(beta * len(rd) / max(float((wp ** 2).sum()), 1e-9)) * wp / SIG_V
        Ap = sw[:, None] * J
        rp = sw * (vp - v)
        if gamma and wk is not None:                                  # hold v where neither rays nor the log apply
            sk = np.sqrt(gamma * len(rd) / max(float((wk ** 2).sum()), 1e-9)) * wk / SIG_V
            Ap = np.vstack([Ap, sk[:, None] * J])
            rp = np.concatenate([rp, sk * (v0 - v)])
        if D is None:
            D = np.linalg.norm(Ad, axis=0) / np.sqrt(len(rd)) + 1e-6
        obj = _objective(rd, rp, th - th0, alpha, D)
        hist.append(round(1000 * float(np.sqrt(np.mean((obs - pred) ** 2))), 3))
        phist.append(prms(v))
        Nm = Ad.T @ Ad + Ap.T @ Ap + np.diag((alpha * D) ** 2)            # normal equations (P x P)
        g = Ad.T @ rd + Ap.T @ rp - (alpha * D) ** 2 * (th - th0)
        for _ in range(6):                                                # Levenberg-Marquardt step control
            step = np.linalg.solve(Nm + mu * np.diag(D ** 2), g)
            _load(e, names, th + step)
            _, p2, o2, _ = rays(e, picks)
            v2, _ = node_jac_v(e)
            rp2 = sw * (vp - v2) if not (gamma and wk is not None) else np.concatenate([sw * (vp - v2), sk * (v0 - v2)])
            o = _objective((o2 - p2) / sig, rp2, th + step - th0, alpha, D)
            if o < obj:
                th = th + step
                mu = max(mu / 3, 1e-3)
                break
            mu *= 10
        else:
            _load(e, names, th)
            break
    _, pred, obs, _ = rays(e, picks)
    hist.append(round(1000 * float(np.sqrt(np.mean((obs - pred) ** 2))), 3))
    phist.append(prms(node_jac_v(e)[0]))
    return e, {"alpha": alpha, "beta": beta, "gamma": gamma, "misfit_ms": hist, "prior_rms": phist}


def node_jac_v(net):
    with torch.no_grad():
        v = net.v(torch.tensor(XN, dtype=torch.float32), torch.tensor(ZN, dtype=torch.float32)).double().numpy()
    return v, None


def heldout_misfit(net, ctx, k):
    """RMS misfit (ms) of TRAINING shot k (a pick, not truth) through the network's velocity."""
    p = ctx["picks"]
    one = {"src": p["src"][[k]], "rec": p["rec"], "picks": p["picks"][[k]]}
    _, pred, obs, _ = rays(net, one)
    return float(1000 * np.sqrt(np.mean((obs - pred) ** 2)))


def loso_misfit(net, ctx, names, alpha, beta, vp, wp, gamma=0.0, wk=None, iters=3):
    """Leave-one-training-shot-out check (truth-free): for each of the training shots, solve on the others and
    measure the left-out shot's pick misfit (ms) through the solved velocity.  Returns (mean, per-shot list).
    Costs one solve per training shot: use it to CHOOSE a strength (beta, gamma), then solve once on all shots."""
    n = len(ctx["picks"]["src"])
    out = []
    for k in range(n):
        keep = [i for i in range(n) if i != k]
        e, _ = solve_alpha(net, ctx, names, alpha, beta, vp, wp, iters=iters, shots=keep, gamma=gamma, wk=wk)
        out.append(round(heldout_misfit(e, ctx, k), 3))
    return float(np.mean(out)), out
