"""L3 (class S): L2 (network where rays reach, calibrated log trend where none), but the log's lateral reach is
chosen on each side of the well separately by checking against the TRAINING first-arrival picks: fast marching
through each candidate velocity, keep the one with the lowest misfit to the training picks (surface + well).
Reach options per side: 0 (no edit), 0.25, 0.5, 1.0 km, or the whole window; weight exp(-|x - 1| / L) on that side.
Diagnosis behind it: extending a 1D log sideways ignores dip, and the PINN image does not carry the deep dip."""
import itertools
import sys

import torch
import torch.nn as nn
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import core as C  # noqa: E402
import vtools as T  # noqa: E402
import welltie as WT  # noqa: E402

REACH = (0.0, 0.25, 0.5, 1.0, np.inf)


class Blend(nn.Module):
    def __init__(self, base, a, cx, cz, zmin):
        super().__init__()
        self.base, self.zmin = base, zmin
        self.vl = RegularGridInterpolator((cz, cx), a["vl"], bounds_error=False, fill_value=None)
        self.g = RegularGridInterpolator((cz, cx), a["g"], bounds_error=False, fill_value=0.0)

    def v(self, x, z):
        vn = self.base.v(x, z)
        p = np.stack([z.numpy(), x.numpy()], -1)
        g = np.where(z.numpy() >= self.zmin, self.g(p), 0.0).astype(np.float32)
        return torch.from_numpy(1 - g) * vn + torch.from_numpy(g) * torch.from_numpy(self.vl(p).astype(np.float32))

    def T(self, x, z, xs):
        return self.base.T(x, z, xs)


def misfit(V, picks):
    e = []
    for i, s in enumerate(picks["src"]):
        TT = T.fmm(V, s, 0.0)
        for j, r in enumerate(picks["rec"]):
            if abs(r[0] - s) < 1e-9 and r[1] == 0:
                continue
            e.append(TT[int(round(r[1] / T.DXC)), int(round(r[0] / T.DXC))] - picks["picks"][i, j])
    return float(np.sqrt(np.mean(np.square(e))))


def wrap(net, ctx):
    s, _ = WT.calibrate(net, ctx)
    col, _ = WT.column(net, ctx, s)
    X, Z = ctx["CX"], ctx["CZ"]
    Vn = T.vgrid(net)
    VL = np.repeat(col[:, None], X.shape[1], 1)
    w = np.clip(ctx["coverage"] / 3.0, 0, 1)
    below = Z >= ctx["log_z"][0]
    best = None
    for Ll, Lr in itertools.product(REACH, REACH):
        dx = X - C.WELL_X
        L = np.where(dx < 0, Ll, Lr)
        lat = np.where(L == 0, 0.0, np.exp(-np.abs(dx) / np.where(L == 0, 1.0, L)))
        g = np.where(below, (1 - w) * lat, 0.0)
        V = (1 - g) * Vn + g * VL
        r = misfit(V, ctx["picks"])
        if best is None or r < best[0]:
            best = (r, Ll, Lr, g)
    r0 = misfit(Vn, ctx["picks"])
    ctx["info"] = {"s": round(s, 4), "reach_left": best[1], "reach_right": best[2],
                   "train_misfit_ms": [round(1000 * r0, 2), round(1000 * best[0], 2)]}
    return Blend(net, {"vl": VL, "g": best[3]}, X[0], Z[:, 0], ctx["log_z"][0])
