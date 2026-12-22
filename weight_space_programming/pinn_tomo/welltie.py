"""Helpers an edit may use (PLAN_welllog.md): no true velocity here.
log_velocity(ctx)      log depth (km) and velocity (km/s) from the DT log
calibrate(net, ctx)    checkshot-style calibration: scale factor s so that a 1D model (calibrated log below 0.1 km,
                       the network's velocity at the well above) fits the training first-arrival picks at the well's
                       receivers from the nearest training shot.  Returns s with V_cal = V_log / s."""
import numpy as np

import core as C
import vtools as T


def log_velocity(ctx):
    return ctx["log_z"], 304.8 / ctx["log_dt"]


def column(net, ctx, s=1.0):
    """1D velocity column on vtools' z grid: network above the log, smoothed calibrated log below."""
    z = T.CZ[:, 0]
    vnet = T.vgrid(net, np.full((z.size, 1), C.WELL_X), z[:, None])[:, 0]
    lz, lv = log_velocity(ctx)
    lv = np.convolve(np.pad(lv / s, 4, mode="edge"), np.ones(9) / 9, mode="valid")   # 22.5 m smoothing, edge-padded
    col = np.where(z >= lz[0], np.interp(z, lz, lv), vnet)
    return col, vnet


def calibrate(net, ctx, grid=np.arange(0.90, 1.1001, 0.0025)):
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
        col, _ = column(net, ctx, s)
        V = np.repeat(col[:, None], T.CX.shape[1], 1)
        TT = T.fmm(V, xs, 0.0)
        r = float(np.sqrt(np.mean((TT[iz, ix] - obs) ** 2)))
        best = min(best, (r, float(s)))
    return best[1], best[0]
