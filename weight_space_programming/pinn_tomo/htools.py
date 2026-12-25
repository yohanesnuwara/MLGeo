"""Interpreted horizons for the horizon study (PLAN_horizon.md).
horizons(model): formation tops at the well (up to 4 largest local maxima of |dv/dz| >= 2 km/s/km in the true well
column, 0.15-0.95 km, >= 0.08 km apart; PLAN_horizon.md Amendment 1), auto-tracked sideways on the true velocity image (0.01 km grid; largest same-sign |dv/dz| within +-0.03 km of
the previous column), plus smooth interpretation error (std 0.010 km, correlation 0.3 km).  Returns (K, nx) depths
on vtools' x grid.  Horizons hold positions only, never velocities."""
import numpy as np

import core as C
import vtools as T

H_SEED = {"A": 71, "B": 72, "C": 73, "D": 74, "M1": 81, "M2": 82, "M3": 83, "M4": 84, "M5": 85, "M6": 86, "M7": 87, "E": 75, "M8": 88, "M9": 89, "F": 76, "G": 77, "M10": 90, "N1": 97, "N2": 98, "N3": 99,
          "N4": 107, "N5": 108, "N6": 109, "N7": 117, "N8": 118, "N9": 119,
          "N10": 141, "N11": 142, "N12": 143, "N13": 144, "N14": 145, "N15": 146,
          "N16": 147, "N17": 148, "N18": 149, "N19": 150, "N20": 151, "N21": 152}


def horizons(model, k=4):
    z, x = T.CZ[:, 0], T.CX[0]
    V = C.velocity(model, T.CX, T.CZ)
    G = np.gradient(V, T.DXC, axis=0)
    iw = int(round(C.WELL_X / T.DXC))
    g = G[:, iw].copy()
    a = np.abs(g)
    peak = np.r_[False, (a[1:-1] >= a[:-2]) & (a[1:-1] >= a[2:]), False]   # Amendment 1: real boundaries only
    ok = (z >= 0.15) & (z <= 0.95) & peak & (a >= 2.0)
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


def well_depth_map(H, zg, ix_well):
    """For each grid column, map depth z to the matching depth at the well, following the horizons: proportional
    between horizons, constant shift above the first and below the last.  H: (K, nx).  Returns (nz, nx)."""
    K, nx = H.shape
    Zw = np.zeros((zg.size, nx))
    hw = H[:, ix_well]
    order = np.argsort(hw)
    H, hw = H[order], hw[order]
    for j in range(nx):
        hj = np.maximum.accumulate(H[:, j]) + 1e-6 * np.arange(K)            # keep knots increasing
        if K == 0:
            Zw[:, j] = zg
            continue
        mid = np.interp(zg, hj, hw)
        Zw[:, j] = np.where(zg < hj[0], zg - hj[0] + hw[0], np.where(zg > hj[-1], zg - hj[-1] + hw[-1], mid))
    return Zw


def log_along_horizons(ctx, s):
    """Calibrated, smoothed log carried along the horizons.  Returns (V, inside): V on vtools' grid, and a mask
    where the mapped well depth lies inside the log's depth range (elsewhere V is undefined)."""
    lz, lv = ctx["log_z"], 304.8 / ctx["log_dt"]
    lv = np.convolve(np.pad(lv / s, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    zg = ctx["CZ"][:, 0]
    ix = int(round(C.WELL_X / ctx["DXC"]))
    Zw = well_depth_map(ctx["horizons"], zg, ix)
    inside = (Zw >= lz[0]) & (Zw <= lz[-1]) & (ctx["CZ"] >= lz[0])
    return np.interp(Zw, lz, lv), inside


class GridBlend(__import__("torch").nn.Module):
    """v = w * v_net + (1 - w) * V_prior, with w and V_prior given on vtools' grid (bilinear); T unchanged."""

    def __init__(self, base, w, vprior, cx, cz):
        super().__init__()
        from scipy.interpolate import RegularGridInterpolator as RGI
        self.base = base
        self.wf = RGI((cz, cx), w, bounds_error=False, fill_value=None)
        self.pf = RGI((cz, cx), vprior, bounds_error=False, fill_value=None)

    def v(self, x, z):
        import torch
        vn = self.base.v(x, z)
        p = np.stack([z.detach().numpy().ravel(), x.detach().numpy().ravel()], -1)
        w = torch.from_numpy(np.clip(self.wf(p), 0, 1).reshape(z.shape).astype(np.float32))
        vp = torch.from_numpy(self.pf(p).reshape(z.shape).astype(np.float32))
        return w * vn + (1 - w) * vp

    def T(self, x, z, xs):
        return self.base.T(x, z, xs)

    def residual(self, x, z, xs):          # PLAN_moonshot.md (c): fine-tune through the edit
        x = x.clone().requires_grad_(True)
        z = z.clone().requires_grad_(True)
        import torch
        T = self.T(x, z, xs)
        gx, gz = torch.autograd.grad(T.sum(), (x, z), create_graph=True)
        return self.v(x, z) ** 2 * (gx ** 2 + gz ** 2) - 1.0
