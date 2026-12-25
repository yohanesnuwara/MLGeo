"""PINN eikonal tomography (PINNtomo-style) with weight-space edits.

Units: km, s, km/s.  Domain x in [0, 2], z in [0, 1] (z down).
Two networks, as in PINNtomo (Waheed et al. 2021):
  tau-net  (x, z, xs) -> T = d * softplus(o),  d = distance to the surface source at (xs, 0)  (factored eikonal)
  v-net    (x, z)     -> v = 1 + 3 * sigmoid(o)
Trained with Adam on picked first-arrival times (2 ms noise) plus the eikonal residual v^2 |grad T|^2 - 1 on random
collocation points.  Edits are applied to a copy of the trained weights by edit files (edits/*.py) that define
edit(get, set, ctx); they may read weights, the networks' outputs on points they choose, and the training picks,
but run no optimiser and no gradient step.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import skfmm
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
LOG, NETS = ROOT / "log", ROOT / "nets"
torch.set_num_threads(4)

DX = 0.0025
NX, NZ = int(2 / DX) + 1, int(1 / DX) + 1
GX, GZ = np.meshgrid(np.linspace(0, 2, NX), np.linspace(0, 1, NZ))
SOURCES = np.round(np.arange(0.1, 1.95, 0.2), 3)          # 10 surface sources
TRAIN_SRC, TEST_SRC = SOURCES[0::2], SOURCES[1::2]       # interleaved: 0.1 0.5 0.9 1.3 1.7 | 0.3 0.7 1.1 1.5 1.9
WELL_X = 1.0
REC = np.concatenate([np.stack([np.round(np.arange(0, 2.001, 0.05), 3), np.zeros(41)], 1),        # surface line
                      np.stack([np.full(19, WELL_X), np.round(np.arange(0.05, 0.951, 0.05), 3)], 1)])  # VSP well
NOISE_MS = 2.0


def _sig(a):
    return 1 / (1 + np.exp(-a))


MARM = {"M1": (1.0, 0.5), "M2": (4.0, 0.5), "M3": (6.0, 0.5),            # PLAN_marmousi.md
        "M4": (8.0, 0.5), "M5": (10.0, 0.5),                               # PLAN_welllog.md (blind)
        "M6": (3.0, 1.5), "M7": (7.0, 1.5),                                # PLAN_horizon.md (blind, deeper)
        "M8": (0.0, 1.5), "M9": (9.5, 1.5),                                # PLAN_conventional.md (blind, deeper)
        "M10": (5.0, 1.5)}                                                 # PLAN_strongpinn.md (blind, deeper)          # Marmousi windows: (x0, z0) km, 2 x 1 km
MARM_FILE = ROOT / "data_marmousi" / "marmvel.npz"
_marm = {}
EM = {"N1": (1.2, 0.4, 0.3), "N2": (2.4, 2.4, 0.3), "N3": (3.6, 1.4, 0.3),     # PLAN_moonshot.md: (y, x0, z0) km
      "N4": (0.6, 1.4, 0.3), "N5": (3.0, 2.4, 0.3), "N6": (4.2, 0.4, 0.3),     # reserved: LLM-harness blind test, never opened
      "N7": (1.8, 0.4, 0.3), "N8": (0.3, 2.4, 0.3), "N9": (4.5, 1.4, 0.3),     # reserved: PLAN_regularised.md (pinn-tomo-wsp), never opened
      "N10": (0.9, 2.8, 0.3), "N11": (2.1, 0.0, 0.3), "N12": (3.3, 2.8, 0.3),  # PLAN_weightsolve.md blind test (amendment 1), never opened
      "N13": (1.5, 1.4, 0.3), "N14": (3.9, 0.0, 0.3), "N15": (2.1, 2.8, 0.3),  # reserved: PLAN_llm_weightsolve.md (harness), never opened
      "N16": (0.0, 0.0, 0.3), "N17": (2.7, 0.0, 0.3), "N18": (4.8, 2.8, 0.3),  # reserved: PLAN_wide.md part A blind test, never opened
      "N19": (0.9, 0.0, 0.3), "N20": (3.3, 0.0, 0.3), "N21": (3.9, 2.8, 0.3)}  # reserved: PLAN_wide.md part B (harness) blind test, never opened
EM_FILE = ROOT / "data_em3d" / "em3d.npz"                                  # 3D elastic Marmousi P velocity, 24 m


def _em3d(model, X, Z):
    from scipy.interpolate import RegularGridInterpolator
    if "em" not in _marm:
        d = np.load(EM_FILE)
        _marm["em"] = RegularGridInterpolator((d["y"], d["x"], d["z"]), d["v"], method="linear")
    y, x0, z0 = EM[model]
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    return _marm["em"](np.stack([np.full(X.size, y), X.ravel() + x0, Z.ravel() + z0], -1)).reshape(X.shape)


def _marmousi(model, X, Z):
    from scipy.interpolate import RegularGridInterpolator
    if "f" not in _marm:
        d = np.load(MARM_FILE)
        _marm["f"] = RegularGridInterpolator((d["z"], d["x"]), d["v"], method="linear")
    x0, z0 = MARM[model]
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    return _marm["f"](np.stack([Z.ravel() + z0, X.ravel() + x0], -1)).reshape(X.shape)


def vspan_for(model):
    """PLAN_marmousi.md: v-net range 1-6 km/s if a Marmousi window's max velocity exceeds 3.9 km/s, else 1-4."""
    if (model in MARM or model in EM) and velocity(model, GX[::8, ::8], GZ[::8, ::8]).max() > 3.9:
        return 5.0
    return 3.0


def velocity(model, X, Z):
    """Geologies A (design), B (blind, reciprocity study), C (blind, velocity study), M1-M3 (Marmousi windows)."""
    if model in MARM:
        return _marmousi(model, X, Z)
    if model in EM:
        return _em3d(model, X, Z)
    if model == "A":
        v = 1.6 + 1.0 * Z                                                   # compaction trend
        v = v + 0.6 * _sig((Z - 0.55 - 0.15 * (X - 1.0)) / 0.02)            # dipping fast layer
        v = v - 0.5 * np.exp(-((X - 1.3) ** 2 / (2 * 0.12 ** 2) + (Z - 0.35) ** 2 / (2 * 0.08 ** 2)))  # gas pocket
    elif model == "B":
        v = 1.7 + 0.8 * Z
        v = v + 0.5 * _sig((Z - 0.45 + 0.10 * (X - 1.0)) / 0.03)            # layer dipping the other way
        v = v + 0.4 * np.exp(-((X - 0.6) ** 2 / (2 * 0.15 ** 2) + (Z - 0.25) ** 2 / (2 * 0.06 ** 2)))  # fast lens
        v = v - 0.3 * np.exp(-((X - 1.5) ** 2 / (2 * 0.10 ** 2) + (Z - 0.6) ** 2 / (2 * 0.10 ** 2)))   # slow pocket
    elif model == "C":   # blind geology for the velocity-edit study (PLAN_velocity.md); added before that study began
        v = 1.55 + 1.1 * Z
        top = 0.52 - 0.14 * np.exp(-((X - 0.9) ** 2) / (2 * 0.35 ** 2))      # anticline: fast layer domes up
        v = v + 0.55 * _sig((Z - top) / 0.025)
        v = v - 0.35 * np.exp(-((X - 1.55) ** 2 / (2 * 0.18 ** 2) + (Z - 0.22) ** 2 / (2 * 0.05 ** 2)))  # slow channel
        v = v + 0.3 * np.exp(-((X - 0.35) ** 2 / (2 * 0.10 ** 2) + (Z - 0.75) ** 2 / (2 * 0.12 ** 2)))   # deep fast block
    elif model == "D":   # blind geology for the horizon study (PLAN_horizon.md); added before that study began
        v = 1.6 + 0.9 * Z
        drop = 0.08 * _sig((X - 1.35) / 0.01)                                 # normal fault: right side down
        v = v + 0.45 * _sig((Z - (0.40 + 0.12 * (X - 1.0)) - drop) / 0.02)     # interface dipping right
        v = v + 0.50 * _sig((Z - (0.72 - 0.10 * (X - 1.0)) - drop) / 0.02)     # interface dipping left
        v = v - 0.30 * np.exp(-((X - 0.45) ** 2 / (2 * 0.15 ** 2) + (Z - 0.25) ** 2 / (2 * 0.05 ** 2)))  # slow lens
    elif model == "E":   # blind geology for the conventional comparison (PLAN_conventional.md)
        v = 1.65 + 0.95 * Z
        v = v + 0.40 * _sig((Z - (0.35 + 0.05 * np.sin(2 * np.pi * X / 1.2))) / 0.02)   # undulating interface
        up = 0.06 * _sig((0.6 - X) / 0.01)                                                # reverse fault, left side up
        v = v + 0.45 * _sig((Z - (0.70 + 0.10 * (X - 1.0)) + up) / 0.02)                 # dipping, faulted interface
        v = v + 0.35 * np.exp(-((X - 1.5) ** 2 / (2 * 0.12 ** 2) + (Z - 0.52) ** 2 / (2 * 0.05 ** 2)))  # fast lens
    elif model == "F":   # blind geology for the stronger-PINN study (PLAN_strongpinn.md)
        v = 1.6 + 1.0 * Z
        thick = 0.12 - 0.05 * (X - 1.0)                                                   # fast layer thins rightward
        v = v + 0.40 * (_sig((Z - 0.25) / 0.015) - _sig((Z - 0.25 - np.clip(thick, 0.02, None)) / 0.015))
        v = v + 0.50 * _sig((Z - (0.68 + 0.06 * np.cos(np.pi * (X - 1.0)))) / 0.02)       # gentle syncline
        v = v - 0.30 * np.exp(-((X - 0.55) ** 2 / (2 * 0.18 ** 2) + (Z - 0.48) ** 2 / (2 * 0.06 ** 2)))  # low-velocity zone
    elif model == "G":   # blind geology for the stronger-PINN study (PLAN_strongpinn.md)
        v = 1.55 + 1.05 * Z
        drop = 0.06 * _sig((0.7 - X) / 0.01)                                                # normal fault, left side down
        v = v + 0.30 * _sig((Z - (0.30 + 0.05 * (X - 1.0)) - drop) / 0.02)
        v = v + 0.35 * _sig((Z - (0.55 - 0.08 * (X - 1.0)) - drop) / 0.02)
        v = v + 0.40 * _sig((Z - (0.80 + 0.12 * (X - 1.0)) - drop) / 0.02)
    else:
        raise ValueError(model)
    return v


LOG_SEED = {"A": 51, "B": 52, "C": 53, "D": 54, "M1": 61, "M2": 62, "M3": 63, "M4": 64, "M5": 65, "M6": 66,
            "M7": 67, "E": 55, "M8": 68, "M9": 69, "F": 56, "G": 57, "M10": 70, "N1": 94, "N2": 95, "N3": 96,
            "N4": 104, "N5": 105, "N6": 106, "N7": 114, "N8": 115, "N9": 116,
            "N10": 131, "N11": 132, "N12": 133, "N13": 134, "N14": 135, "N15": 136,
            "N16": 137, "N17": 138, "N18": 139, "N19": 140, "N20": 141, "N21": 142}


def welllog(model):
    """Sonic log in the VSP well (PLAN_welllog.md): z 0.10-1.00 km every 2.5 m.  V_log = V_true (1 + 0.03)(1 + e),
    e = 3% Gaussian per sample smoothed by a 10 m moving average.  Returned as depth (km) and DT (us/ft)."""
    z = np.round(np.arange(0.10, 1.0 + 1e-9, DX), 4)
    vt = velocity(model, np.full_like(z, WELL_X), z)
    e = np.random.default_rng(LOG_SEED[model]).normal(0, 0.03, z.size)
    e = np.convolve(e, np.ones(4) / 4, mode="same")
    return z, 304.8 / (vt * 1.03 * (1 + e))


def fmm_times(model, xs):
    V = velocity(model, GX, GZ)
    r0 = 4 * DX
    phi = np.hypot(GX - xs, GZ) - r0
    vs = velocity(model, np.array(xs), np.array(0.0))
    return skfmm.travel_time(phi, V, dx=DX, order=2) + r0 / vs


def rec_idx():
    return np.rint(REC[:, 1] / DX).astype(int), np.rint(REC[:, 0] / DX).astype(int)


def dataset(model):
    """Reference traveltimes at the receivers for all 10 sources (cached).  Picks = reference + 2 ms noise."""
    p = LOG / f"data_{model}.npz"
    if p.exists():
        return dict(np.load(p))
    iz, ix = rec_idx()
    T = np.stack([fmm_times(model, xs)[iz, ix] for xs in SOURCES])          # (10, 60)
    noise = np.random.default_rng({"A": 11, "B": 22, "C": 33, "D": 34, "M1": 41, "M2": 42, "M3": 43, "M4": 44, "M5": 45, "M6": 46,
                                  "M7": 47, "E": 35, "M8": 48, "M9": 49, "F": 36, "G": 37,
                                  "M10": 50, "N1": 91, "N2": 92, "N3": 93,
                                  "N4": 101, "N5": 102, "N6": 103,
                                  "N7": 111, "N8": 112, "N9": 113, "N10": 121, "N11": 122, "N12": 123,
                                  "N13": 124, "N14": 125, "N15": 126,
                                  "N16": 127, "N17": 128, "N18": 129, "N19": 130, "N20": 131, "N21": 132}[model]).normal(0, NOISE_MS / 1000, T.shape)
    d = {"T": T, "picks": T + noise, "src": SOURCES, "rec": REC}
    np.savez(p, **d)
    return d


def picks_table(d, sources):
    rows = [(r[0], r[1], xs, d["picks"][i, j], d["T"][i, j]) for i, xs in enumerate(d["src"]) if xs in sources
            for j, r in enumerate(d["rec"]) if not (abs(r[0] - xs) < 1e-9 and r[1] == 0)]
    return np.array(rows, dtype=np.float32)                               # x, z, xs, pick, true


# ----------------------------------------------------------------------------------------------- networks
class MLP(nn.Module):
    def __init__(self, n_in, width, depth):
        super().__init__()
        dims = [n_in] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(width, 1)

    def forward(self, u, return_acts=False):
        acts = []
        for L in self.hidden:
            u = torch.tanh(L(u))
            acts.append(u)
        o = self.out(u)
        return (o, acts) if return_acts else o


def norm_xz(x, z):
    return torch.stack([x - 1.0, 2 * z - 1.0], -1)                         # both to [-1, 1]


class Tomo(nn.Module):
    def __init__(self, vspan=3.0, ff_n=0, ff_sigma=0.0, ff_seed=0, vel_width=32, vel_depth=3):
        """ff_n > 0: Fourier features for the v-net (PLAN_moonshot.md (a)): [sin(2 pi B u), cos(2 pi B u)] with a fixed
        random B (ff_n x 2), entries ~ N(0, ff_sigma^2), u the normalised (x, z)."""
        super().__init__()
        self.tau = MLP(3, 64, 4)
        self.ff_n = int(ff_n)
        if self.ff_n:
            g = torch.Generator().manual_seed(9000 + int(ff_seed))
            self.register_buffer("ff_B", torch.randn(self.ff_n, 2, generator=g) * float(ff_sigma))
        self.vel = MLP(2 * self.ff_n if self.ff_n else 2, vel_width, vel_depth)
        self.register_buffer("vspan", torch.tensor(float(vspan)))      # v in [1, 1 + vspan] km/s

    def vfeat(self, x, z):
        u = norm_xz(x, z)
        if self.ff_n:
            p = 2 * math.pi * u @ self.ff_B.T
            u = torch.cat([torch.sin(p), torch.cos(p)], -1)
        return u

    def v(self, x, z):
        return 1.0 + self.vspan * torch.sigmoid(self.vel(self.vfeat(x, z))[..., 0])

    def T(self, x, z, xs):
        d = torch.sqrt((x - xs) ** 2 + z ** 2 + 1e-12)
        u = torch.cat([norm_xz(x, z), (xs - 1.0)[..., None]], -1)
        return d * nn.functional.softplus(self.tau(u)[..., 0])

    def residual(self, x, z, xs):
        x = x.clone().requires_grad_(True)
        z = z.clone().requires_grad_(True)
        T = self.T(x, z, xs)
        gx, gz = torch.autograd.grad(T.sum(), (x, z), create_graph=True)
        return self.v(x, z) ** 2 * (gx ** 2 + gz ** 2) - 1.0


def colloc(n, gen):
    x = torch.rand(n, generator=gen) * 2
    z = torch.rand(n, generator=gen)
    xs = 0.1 + torch.rand(n, generator=gen) * 1.8
    return x, z, xs


def train(model="A", seed=0, steps=6000, n_col=2000, lam=1.0, lr=1e-3, log_every=1000, net=None, recip_lam=0.0,
          gen_offset=1000, history=None, snap_steps=(), vlog=None, vprior=None, net_kw=None, prior=None,
          prior_w=1.0, prior_decay=False):
    """Defaults reproduce the baseline recipe.  net: continue from these weights.  recip_lam > 0 adds a
    reciprocity loss on random surface pairs (used only as a control in the final test).
    history: optional dict, filled every 50 steps with the training loss terms and every 250 steps with held-out
    traveltime RMSE and velocity RMSE (no-grad, no random draws, so the training itself is unchanged).
    snap_steps: steps at which to store the velocity grid in history["snaps"].
    vlog: optional (z, v) well-log samples at x = WELL_X; adds a velocity misfit in units of 0.05 km/s, weight 1
    (the retrain-with-log control of PLAN_welllog.md).
    vprior: optional (x, z, v) velocity prior points, same misfit (retrain control of PLAN_horizon.md).
    net_kw: Tomo options for a new network (e.g. Fourier features).  prior: optional (x, z, v[, point weights]):
    PLAN_moonshot.md (b), loss prior_w * mean(pw * ((v - v_prior) / 0.05)^2), linearly decaying to 0 if prior_decay.
    net may be any module with T, v, residual and parameters (e.g. an edited, wrapped network for fine-tuning)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(gen_offset + seed)
    net = Tomo(vspan_for(model), **(net_kw or {})) if net is None else net
    if prior is not None:
        pr = [torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in prior]
        pw_ = pr[3] if len(pr) > 3 else torch.ones_like(pr[2])
    tab = torch.tensor(picks_table(dataset(model), TRAIN_SRC))
    x, z, xs, tp = tab[:, 0], tab[:, 1], tab[:, 2], tab[:, 3]
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)
    t0 = time.time()
    for k in range(steps):
        cx, cz, cs = colloc(n_col, gen)
        r = net.residual(cx, cz, cs)
        data = ((net.T(x, z, xs) - tp) / 0.01) ** 2                       # misfit in units of 10 ms
        loss = data.mean() + lam * (r ** 2).mean()
        if vlog is not None:
            zl = torch.as_tensor(vlog[0], dtype=torch.float32)
            vl = torch.as_tensor(vlog[1], dtype=torch.float32)
            loss = loss + (((net.v(torch.full_like(zl, WELL_X), zl) - vl) / 0.05) ** 2).mean()
        if vprior is not None:
            px, pz, pv = (torch.as_tensor(a, dtype=torch.float32) for a in vprior)
            loss = loss + (((net.v(px, pz) - pv) / 0.05) ** 2).mean()
        if prior is not None:
            wk = prior_w * (1 - k / steps) if prior_decay else prior_w
            loss = loss + wk * (pw_ * ((net.v(pr[0], pr[1]) - pr[2]) / 0.05) ** 2).mean()
        if recip_lam:
            a = 0.1 + torch.rand(n_col // 4, generator=gen) * 1.8
            b = 0.1 + torch.rand(n_col // 4, generator=gen) * 1.8
            zz = torch.zeros_like(a)
            loss = loss + recip_lam * (((net.T(a, zz, b) - net.T(b, zz, a)) / 0.01) ** 2).mean()
        if history is not None:
            _record(history, net, model, k, data, r, snap_steps)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if history is not None and k == steps - 1:
            _record(history, net, model, steps, None, None, snap_steps, force=True)
        if log_every and (k % log_every == 0 or k == steps - 1):
            print(f"  step {k:5d}  data {data.mean().item():.4f}  res {(r ** 2).mean().item():.5f}  {time.time() - t0:.0f}s",
                  flush=True)
    return net


def _record(h, net, model, k, data, r, snap_steps, force=False):
    sub = (slice(None, None, 8), slice(None, None, 8))
    if data is not None and k % 50 == 0:
        h.setdefault("step", []).append(k)
        h.setdefault("train_rms_ms", []).append(10 * float(data.mean().detach().sqrt()))   # data term back to ms
        h.setdefault("eik_rms", []).append(float((r ** 2).mean().detach().sqrt()))
    if k % 250 == 0 or force:
        d = dataset(model)
        tab = torch.tensor(picks_table(d, TEST_SRC))
        with torch.no_grad():
            err = net.T(tab[:, 0], tab[:, 1], tab[:, 2]).numpy() - tab[:, 4].numpy()
            gx = torch.tensor(GX[sub].ravel(), dtype=torch.float32)
            gz = torch.tensor(GZ[sub].ravel(), dtype=torch.float32)
            vp = net.v(gx, gz).numpy().reshape(GX[sub].shape)
        h.setdefault("eval_step", []).append(k)
        h.setdefault("test_rmse_ms", []).append(float(1000 * np.sqrt((err ** 2).mean())))
        h.setdefault("v_rmse", []).append(float(np.sqrt(((vp - velocity(model, GX[sub], GZ[sub])) ** 2).mean())))
    if k in snap_steps or (force and k not in h.get("snap_step", [])):
        with torch.no_grad():
            gx = torch.tensor(GX[sub].ravel(), dtype=torch.float32)
            gz = torch.tensor(GZ[sub].ravel(), dtype=torch.float32)
            h.setdefault("snap_step", []).append(k)
            h.setdefault("snaps", []).append(net.v(gx, gz).numpy().reshape(GX[sub].shape))


# ---------------------------------------------------------------------------------------------- evaluation
COVER = (GX >= 0.2) & (GX <= 1.8) & (GZ <= 0.6)                          # region crossed by rays (fixed a priori)


def evaluate(net, model, sources=TEST_SRC):
    """Held-out traveltime RMSE (ms) against noise-free reference, velocity RMSE (km/s), eikonal residual."""
    d = dataset(model)
    tab = torch.tensor(picks_table(d, sources))
    with torch.no_grad():
        tp = net.T(tab[:, 0], tab[:, 1], tab[:, 2]).numpy()
        sub = (slice(None, None, 8), slice(None, None, 8))
        gx, gz = torch.tensor(GX[sub].ravel(), dtype=torch.float32), torch.tensor(GZ[sub].ravel(), dtype=torch.float32)
        vp = net.v(gx, gz).numpy().reshape(GX[sub].shape)
    vt = velocity(model, GX[sub], GZ[sub])
    cov = COVER[sub]
    gen = torch.Generator().manual_seed(777)
    cx, cz, cs = colloc(20000, gen)
    r = net.residual(cx, cz, cs).detach().numpy()
    err = tp - tab[:, 4].numpy()
    return {"tt_rmse_ms": float(1000 * np.sqrt((err ** 2).mean())), "tt_mae_ms": float(1000 * np.abs(err).mean()),
            "v_rmse_cover": float(np.sqrt(((vp - vt)[cov] ** 2).mean())), "v_rmse_all": float(np.sqrt(((vp - vt) ** 2).mean())),
            "res_rms": float(np.sqrt((r ** 2).mean()))}


# ------------------------------------------------------------------------------------------------- edits
def save(net, name):
    NETS.mkdir(exist_ok=True)
    torch.save(net.state_dict(), NETS / f"{name}.pt")


def load(name):
    sd = torch.load(NETS / f"{name}.pt")
    sd.setdefault("vspan", torch.tensor(3.0))                         # nets saved before vspan existed
    kw = {}
    if "ff_B" in sd:                                                    # Fourier-feature v-net (PLAN_moonshot.md)
        kw = {"ff_n": sd["ff_B"].shape[0], "ff_sigma": 1.0, "vel_width": sd["vel.hidden.0.weight"].shape[0],
              "vel_depth": sum(1 for k in sd if k.startswith("vel.hidden.") and k.endswith(".weight"))}
    elif "vel.hidden.0.weight" in sd and sd["vel.hidden.0.weight"].shape[0] != 32:
        kw = {"vel_width": sd["vel.hidden.0.weight"].shape[0],
              "vel_depth": sum(1 for k in sd if k.startswith("vel.hidden.") and k.endswith(".weight"))}
    net = Tomo(float(sd["vspan"]), **kw)
    net.load_state_dict(sd)
    return net


def apply_edits(net, edit_files, ctx=None):
    """Run each edit file's edit(get, set, ctx) on a copy of the weights.  get/set work on numpy arrays."""
    import copy
    e = copy.deepcopy(net)
    sd = e.state_dict()
    changed = set()

    def get(k):
        return sd[k].detach().numpy().copy()

    def set_(k, a):
        a = torch.as_tensor(np.asarray(a), dtype=sd[k].dtype).reshape(sd[k].shape)
        if not torch.equal(a, sd[k]):
            changed.add(k)
        sd[k] = a

    ctx = ctx if ctx is not None else {}
    ctx.setdefault("net", e)
    for f in edit_files:
        ns = {"np": np, "torch": torch, "math": math, "__file__": str(f)}
        exec(compile(Path(f).read_text(), str(f), "exec"), ns)
        if "edit" in ns:
            with torch.no_grad():
                ns["edit"](get, set_, ctx)
            e.load_state_dict(sd)
        if "wrap" in ns:                                   # class S: structural, physics-derived, no new trained weights
            e = ns["wrap"](e, ctx)
            changed.add(f"wrap:{Path(f).stem}")
    return e, sorted(changed)


def log(name, rec):
    LOG.mkdir(exist_ok=True)
    with open(LOG / name, "a") as fh:
        fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else o.tolist()) + "\n")
