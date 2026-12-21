"""Tools for the velocity-edit study (PLAN_velocity.md).

coverage(net)  ray coverage from the network's OWN velocity (allowed for edits): a cell is on the "fat ray" of a
               training shot-receiver pair if T_shot(p) + T_rec(p) - T_shot(rec) < DELTA, using fast marching
               through v-net on a 0.01 km grid.
vmetrics(...)  velocity RMSE (all / covered region / below 0.6 km) against the true velocity, and held-out
               traveltime RMSE from fast marching through the network's velocity.
"""
import numpy as np
import skfmm
import torch

import core as C

DXC = 0.01
CX, CZ = np.meshgrid(np.linspace(0, 2, int(2 / DXC) + 1), np.linspace(0, 1, int(1 / DXC) + 1))
DELTA = 0.004          # s: fat-ray half-width, about a quarter period at 60 Hz


def vgrid(net, X=CX, Z=CZ):
    with torch.no_grad():
        return net.v(torch.tensor(X.ravel(), dtype=torch.float32),
                     torch.tensor(Z.ravel(), dtype=torch.float32)).numpy().reshape(X.shape)


def fmm(V, x0, z0, dx=DXC, X=CX, Z=CZ):
    r0 = 3 * dx
    iz, ix = int(round(z0 / dx)), int(round(x0 / dx))
    return skfmm.travel_time(np.hypot(X - x0, Z - z0) - r0, V, dx=dx, order=2) + r0 / V[iz, ix]


def coverage(net, shots=C.TRAIN_SRC):
    V = vgrid(net)
    Ts = {s: fmm(V, s, 0.0) for s in shots}
    Tr = [fmm(V, r[0], r[1]) for r in C.REC]
    cov = np.zeros_like(V)
    for s in shots:
        for j, r in enumerate(C.REC):
            if abs(r[0] - s) < 1e-9 and r[1] == 0:
                continue
            iz, ix = int(round(r[1] / DXC)), int(round(r[0] / DXC))
            cov += (Ts[s] + Tr[j] - Ts[s][iz, ix]) < DELTA
    return cov


DEEP = CZ > 0.6
COVERC = (CX >= 0.2) & (CX <= 1.8) & (CZ <= 0.6)


def vmetrics(net, model, with_tt=True):
    V = vgrid(net)
    Vt = C.velocity(model, CX, CZ)
    e = V - Vt
    m = {"v_rmse_all": float(np.sqrt((e ** 2).mean())), "v_rmse_cover": float(np.sqrt((e[COVERC] ** 2).mean())),
         "v_rmse_deep": float(np.sqrt((e[DEEP] ** 2).mean()))}
    if with_tt:   # held-out traveltimes through the network's velocity (fast marching), vs noise-free reference
        d = C.dataset(model)
        errs = []
        for i, s in enumerate(d["src"]):
            if s not in C.TEST_SRC:
                continue
            T = fmm(V, s, 0.0)
            for j, r in enumerate(C.REC):
                if abs(r[0] - s) < 1e-9 and r[1] == 0:
                    continue
                errs.append(T[int(round(r[1] / DXC)), int(round(r[0] / DXC))] - d["T"][i, j])
        m["tt_fmm_rmse_ms"] = float(1000 * np.sqrt(np.mean(np.square(errs))))
    return m


def unit_maps(net, layer=-1, X=CX, Z=CZ):
    """Activations of a v-net hidden layer on the grid: (units, nz, nx)."""
    with torch.no_grad():
        _, acts = net.vel(C.norm_xz(torch.tensor(X.ravel(), dtype=torch.float32),
                                    torch.tensor(Z.ravel(), dtype=torch.float32)), return_acts=True)
    a = acts[layer].numpy()
    return a.T.reshape(a.shape[1], *X.shape)
