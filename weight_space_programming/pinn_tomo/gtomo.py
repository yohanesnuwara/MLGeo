"""Conventional methods for PLAN_conventional.md: no neural network anywhere.

calibrate_nonet(ctx)          checkshot calibration of the log; above the log, its top velocity continued upward
tomo(ctx, start, prior=None)  grid traveltime tomography (0.02 km slowness grid, fast marching, traced rays,
                              Gauss-Newton + LSQR with second-difference smoothing, lam by the discrepancy principle)
conventional(ctx)             C1-C4 velocity models on vtools' 0.01 km grid, plus diagnostics
Inputs are the TRAINING picks, the DT log and the horizons only; never the true velocity."""
import math

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.sparse.linalg import lsqr

import core as C
import htools as H
import vtools as T

DG = 0.02
XG, ZG = np.meshgrid(np.linspace(0, 2, int(2 / DG) + 1), np.linspace(0, 1, int(1 / DG) + 1))
NZ, NX = XG.shape
SIGMA = C.NOISE_MS / 1000
LAMS = (3.0, 1.0, 0.3, 0.1)
LAM_UNIT = 1.0        # design-phase setting (PLAN_conventional.md)
LAM_D = 0.03          # design-phase setting: damping toward the prior in C3 (pass 2: 0.3 -> 0.1; pass 3: -> 0.03, A still underfit)
ITERS = 8
A_KRIG = 0.5


def to_fine(Vg):
    f = RGI((ZG[:, 0], XG[0]), Vg)
    return f(np.stack([T.CZ.ravel(), T.CX.ravel()], -1)).reshape(T.CX.shape)


def to_coarse(Vf):
    f = RGI((T.CZ[:, 0], T.CX[0]), Vf)
    return f(np.stack([ZG.ravel(), XG.ravel()], -1)).reshape(XG.shape)


def log_column(ctx, s):
    """Calibrated, smoothed log on vtools' z grid; above the log its top value continued upward."""
    z = T.CZ[:, 0]
    lz, lv = ctx["log_z"], 304.8 / ctx["log_dt"]
    lv = np.convolve(np.pad(lv / s, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    return np.interp(z, lz, lv)            # np.interp holds the end values outside the log


def calibrate_nonet(ctx, grid=np.arange(0.90, 1.1001, 0.0025)):
    p = ctx["picks"]
    k = int(np.argmin(np.abs(np.array(C.TRAIN_SRC) - C.WELL_X)))
    xs = C.TRAIN_SRC[k]
    i = int(np.where(np.isclose(p["src"], xs))[0][0])
    well = p["rec"][:, 1] > 0
    obs = p["picks"][i, well]
    iz = np.rint(p["rec"][well, 1] / T.DXC).astype(int)
    ix = int(round(C.WELL_X / T.DXC))
    best = (np.inf, 1.0)
    for s in grid:
        V = np.repeat(log_column(ctx, s)[:, None], T.CX.shape[1], 1)
        TT = T.fmm(V, xs, 0.0)
        best = min(best, (float(np.sqrt(np.mean((TT[iz, ix] - obs) ** 2))), float(s)))
    return best[1], best[0]


def _second_diff():
    n = NZ * NX
    idx = np.arange(n).reshape(NZ, NX)
    rows, cols, vals = [], [], []
    r = 0
    for a, b, c in ((idx[:, :-2], idx[:, 1:-1], idx[:, 2:]), (idx[:-2], idx[1:-1], idx[2:])):
        for i0, i1, i2 in zip(a.ravel(), b.ravel(), c.ravel()):
            rows += [r, r, r]
            cols += [i0, i1, i2]
            vals += [1.0, -2.0, 1.0]
            r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, n))


L2 = _second_diff()


def _bilin(F, x, z, d=DG):
    nz, nx = F.shape
    fx, fz = min(max(x / d, 0.0), nx - 1.0001), min(max(z / d, 0.0), nz - 1.0001)
    i, j = int(fz), int(fx)
    a, b = fz - i, fx - j
    return (F[i, j] * (1 - a) * (1 - b) + F[i, j + 1] * (1 - a) * b + F[i + 1, j] * a * (1 - b)
            + F[i + 1, j + 1] * a * b)


def _add(row, x, z, length):
    fx, fz = min(max(x / DG, 0.0), NX - 1.0001), min(max(z / DG, 0.0), NZ - 1.0001)
    i, j = int(fz), int(fx)
    a, b = fz - i, fx - j
    for ii, jj, w in ((i, j, (1 - a) * (1 - b)), (i, j + 1, (1 - a) * b), (i + 1, j, a * (1 - b)),
                      (i + 1, j + 1, a * b)):
        k = ii * NX + jj
        row[k] = row.get(k, 0.0) + w * length


def _ray(Tt, gz, gx, xs, xr, zr, h=0.01):
    """Path-length row of G for one receiver: steps from the receiver down the traveltime gradient to the source."""
    row = {}
    x, z = xr, zr
    stop = 3 * T.DXC + 2 * h        # vtools.fmm's times are not valid inside its 3-cell source circle
    for _ in range(2000):
        d = math.hypot(x - xs, z)
        if d < stop:                 # straight final segment to the source
            for f in (0.25, 0.75):
                _add(row, x + f * (xs - x), z * (1 - f), d / 2)
            return row
        g0, g1 = _bilin(gx, x, z, T.DXC), _bilin(gz, x, z, T.DXC)
        n = math.hypot(g0, g1)
        if n < 1e-9:
            break
        xn, zn = x - h * g0 / n, max(z - h * g1 / n, 0.0)
        _add(row, 0.5 * (x + xn), 0.5 * (z + zn), h)
        x, z = xn, zn
    _add(row, 0.5 * (x + xs), 0.5 * z, np.hypot(x - xs, z))
    return row


def forward(Vg, picks):
    """Predicted times and G (rays x nodes) through the coarse velocity, for the TRAINING picks."""
    rows, pred, obs = [], [], []
    Vf = to_fine(Vg)                 # times and ray directions on the 0.01 km grid (coarse-grid times: up to 10 ms
    for i, xs in enumerate(picks["src"]):   # error next to the source); the model and G stay on the 0.02 km grid
        Tt = T.fmm(Vf, xs, 0.0)
        gz, gx = np.gradient(Tt, T.DXC)
        for j, r in enumerate(picks["rec"]):
            if abs(r[0] - xs) < 1e-9 and r[1] == 0:
                continue
            rows.append(_ray(Tt, gz, gx, xs, r[0], r[1]))
            pred.append(_bilin(Tt, r[0], r[1], T.DXC))
            obs.append(picks["picks"][i, j])
    ri = [k for k, row in enumerate(rows) for _ in row]
    ci = [c for row in rows for c in row]
    vi = [v for row in rows for v in row.values()]
    return sp.csr_matrix((vi, (ri, ci)), shape=(len(rows), NZ * NX)), np.array(pred), np.array(obs)


def tomo(ctx, start, prior=None):
    """Returns (coarse velocity, chosen lam, RMS training misfit in ms) by the discrepancy principle."""
    out = []
    for lam in LAMS:
        s = 1.0 / start.ravel()
        sp_ = None if prior is None else 1.0 / prior.ravel()
        for _ in range(ITERS):
            G, pred, obs = forward(1.0 / s.reshape(XG.shape), ctx["picks"])
            r = (obs - pred) / SIGMA
            Gs = G / SIGMA
            lu = lam * LAM_UNIT * 1e3          # slowness in s/km; second differences of order 1e-3
            if prior is None:
                A = sp.vstack([Gs, lu * L2])
                b = np.r_[r, -lu * (L2 @ s)]
            else:
                A = sp.vstack([Gs, lu * L2, LAM_D * 1e3 * sp.identity(s.size)])
                b = np.r_[r, -lu * (L2 @ (s - sp_)), -LAM_D * 1e3 * (s - sp_)]
            ds = lsqr(A, b, atol=1e-8, btol=1e-8, iter_lim=400)[0]
            s = np.clip(s + ds, 1 / 6.0, 1 / 1.0)
        _, pred, obs = forward(1.0 / s.reshape(XG.shape), ctx["picks"])
        mis = float(1000 * np.sqrt(np.mean((obs - pred) ** 2)))
        out.append((lam, mis, (1.0 / s).reshape(XG.shape)))
        if mis <= 1.1 * C.NOISE_MS:
            return out[-1][2], lam, mis
    lam, mis, V = min(out, key=lambda o: o[1])
    return V, lam, mis


def conventional(ctx):
    """C1-C4 on vtools' grid.  ctx: log, TRAINING picks, horizons (no network, no coverage)."""
    s, _ = calibrate_nonet(ctx)
    col = log_column(ctx, s)
    start = to_coarse(np.repeat(col[:, None], T.CX.shape[1], 1))
    V2c, lam2, mis2 = tomo(ctx, start)
    V2 = to_fine(V2c)
    vh, inside = H.log_along_horizons(ctx, s)
    V1 = np.where(inside, vh, V2)
    V3c, lam3, mis3 = tomo(ctx, to_coarse(V1), prior=to_coarse(V1))
    V3 = to_fine(V3c)
    ix = int(round(C.WELL_X / T.DXC))
    res = col - V2[:, ix]
    Zw = H.well_depth_map(ctx["horizons"], T.CZ[:, 0], ix)
    rk = np.interp(Zw, T.CZ[:, 0], res) * np.exp(-np.abs(T.CX - C.WELL_X) / A_KRIG)
    V4 = V2 + np.where(inside, rk, 0.0)
    info = {"s": round(s, 4), "lam_C2": lam2, "mis_C2_ms": round(mis2, 2), "lam_C3": lam3, "mis_C3_ms": round(mis3, 2)}
    return {"C1": V1, "C2": V2, "C3": V3, "C4": V4}, info
