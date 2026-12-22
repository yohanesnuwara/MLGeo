"""Interpreted horizons for the horizon study (PLAN_horizon.md).
horizons(model): formation tops at the well (4 largest |dv/dz| of the true well column, 0.15-0.95 km, >= 0.08 km
apart), auto-tracked sideways on the true velocity image (0.01 km grid; largest same-sign |dv/dz| within +-0.03 km of
the previous column), plus smooth interpretation error (std 0.010 km, correlation 0.3 km).  Returns (K, nx) depths
on vtools' x grid.  Horizons hold positions only, never velocities."""
import numpy as np

import core as C
import vtools as T

H_SEED = {"A": 71, "B": 72, "C": 73, "D": 74, "M1": 81, "M2": 82, "M3": 83, "M4": 84, "M5": 85, "M6": 86, "M7": 87}


def horizons(model, k=4):
    z, x = T.CZ[:, 0], T.CX[0]
    V = C.velocity(model, T.CX, T.CZ)
    G = np.gradient(V, T.DXC, axis=0)
    iw = int(round(C.WELL_X / T.DXC))
    g = G[:, iw].copy()
    ok = (z >= 0.15) & (z <= 0.95)
    tops = []
    for i in np.argsort(-np.abs(np.where(ok, g, 0))):
        if not ok[i] or any(abs(z[i] - z[j]) < 0.08 for j in tops):
            continue
        tops.append(i)
        if len(tops) == k:
            break
    tops = sorted(tops)
    H = np.zeros((len(tops), x.size))
    w = 3
    for h, i0 in enumerate(tops):
        sgn = np.sign(g[i0])
        H[h, iw] = z[i0]
        for step in (1, -1):
            i = i0
            cols = range(iw + 1, x.size) if step == 1 else range(iw - 1, -1, -1)
            for c in cols:
                lo, hi = max(i - w, 0), min(i + w + 1, z.size)
                seg = sgn * G[lo:hi, c]
                i = lo + int(np.argmax(seg))
                H[h, c] = z[i]
    rng = np.random.default_rng(H_SEED[model])
    L = 0.3
    K = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * L ** 2)) + 1e-8 * np.eye(x.size)
    Lc = np.linalg.cholesky(K)
    H = H + 0.010 * (rng.standard_normal((len(tops), x.size)) @ Lc.T)
    return np.clip(H, 0.10, 0.99)
