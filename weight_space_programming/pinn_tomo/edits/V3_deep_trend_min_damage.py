"""V3 (class W) = V2 with two construction fixes found in pass 2 (seed 0: repurposing the "least-used" units
alone cost 0.04 km/s).  (1) Units are chosen by the smallest change in the network's own output over covered cells
when the unit is replaced by its covered mean (read from the network, no truth).  (2) If g <= g_deep the edit
does nothing.

V2: write a 'continue the depth trend' channel into the velocity network's weights.

Diagnosis: below the ray coverage the trained v-net stops increasing with depth (too slow by 0.1-0.4 km/s at
0.8-1 km on design geology A).  Nothing there constrains it; a tanh net extrapolates flat.
Rule (all numbers read from the network itself and from its own ray coverage):
  z_c    = shallowest depth at which fewer than half the cells in the row are crossed by >= 3 rays
  g      = median dv/dz of the network over covered cells           (the trend the data support)
  g_deep = mean dv/dz of the network over uncovered cells below z_c (what it does where unconstrained)
  add, in output space, a ramp of slope (g - g_deep) below z_c:  dv = max(g - g_deep, 0) * (z - z_c)_+
Construction, inside existing tensors only: the least-used units are repurposed (their covered-region mean is first
folded into the next layer's bias).  K = 3 layer-1 units become smooth steps in z at z_c + (k - 1/2) L / K
(L = 1 - z_c); one layer-2 unit sums them in its linear range (scale eps); one layer-3 unit passes it on; the output
weight 1/eps restores the size.  The velocity slope is converted to output units with dv/do = 3 s (1 - s) at the
network's mean velocity below z_c.  K = 3 and eps = 0.1 were fixed before scoring."""
import numpy as np
import torch

import core as C
import vtools as T

K, EPS = 3, 0.1


def edit(get, set, ctx):
    net, cov, CX, CZ, dx = ctx["net"], ctx["coverage"], ctx["CX"], ctx["CZ"], ctx["DXC"]
    covered = cov >= 3
    V = T.vgrid(net)
    frac = covered.mean(1)
    zrow = CZ[:, 0]
    z_c = float(zrow[np.argmax(frac < 0.5)])
    dvdz = np.gradient(V, dx, axis=0)
    g = float(np.median(dvdz[covered]))
    deep = (~covered) & (CZ > z_c)
    g_deep = float(dvdz[deep].mean())
    slope_v = max(g - g_deep, 0.0)
    if slope_v <= 0:
        ctx["info"] = {"z_c": round(z_c, 3), "g": round(g, 3), "g_deep": round(g_deep, 3), "units": [], "no_op": True}
        return
    s = (V[deep].mean() - 1.0) / 3.0
    slope_o = slope_v / (3 * s * (1 - s))
    L = 1.0 - z_c
    step = slope_o * L / K                               # each step's height in output units

    # importance of hidden units: activation std over the grid x norm of outgoing weights
    acts = [T.unit_maps(net, l) for l in range(3)]
    Ws = [get(f"vel.hidden.{l}.weight") for l in range(3)] + [get("vel.out.weight")]
    bs = [get(f"vel.hidden.{l}.bias") for l in range(3)] + [get("vel.out.bias")]

    import copy
    X_t = torch.tensor(CX.ravel(), dtype=torch.float32)
    Z_t = torch.tensor(CZ.ravel(), dtype=torch.float32)
    cov_flat = covered.ravel()
    with torch.no_grad():
        o0 = net.vel(C.norm_xz(X_t, Z_t))[:, 0].numpy()

    def least_used(l, n):                                # smallest output change on covered cells when folded
        dmg = []
        for j in range(acts[l].shape[0]):
            m = copy.deepcopy(net.vel)
            nxt = m.hidden[l + 1] if l < 2 else m.out
            with torch.no_grad():
                nxt.bias += nxt.weight[:, j] * float(acts[l][j][covered].mean())
                nxt.weight[:, j] = 0.0
                o = m(C.norm_xz(X_t, Z_t))[:, 0].numpy()
            dmg.append(np.sqrt(((o - o0)[cov_flat] ** 2).mean()))
        return list(np.argsort(dmg)[:n])

    def fold(l, j):                                      # cut unit j of layer l: replace by its covered mean
        bs[l + 1] += Ws[l + 1][:, j] * acts[l][j][covered].mean()
        Ws[l + 1][:, j] = 0.0

    u1, (u2,), (u3,) = least_used(0, K), least_used(1, 1), least_used(2, 1)
    for j in u1:
        fold(0, j)
    fold(1, u2)
    fold(2, u3)
    # layer-1 steps in z (inputs are x' = x - 1, z' = 2 z - 1)
    for k, j in enumerate(u1):
        zk = z_c + (k + 0.5) * L / K
        a = 1.0 / (L / K)                                # transition width ~ step spacing, in z' units
        Ws[0][j] = [0.0, a]
        bs[0][j] = -a * (2 * zk - 1)
    # layer 2: unit u2 sums the steps in its linear range
    Ws[1][u2] = 0.0
    Ws[1][u2, u1] = EPS * step / 2                       # tanh step in [-1, 1] -> height `step` after the 1/2 offset
    bs[1][u2] = 0.0
    # layer 3: pass through
    Ws[2][u3] = 0.0
    Ws[2][u3, u2] = 1.0
    bs[2][u3] = 0.0
    # output
    Ws[3][0, u3] = 1.0 / EPS
    bs[3][0] += K * step / 2                             # the +1/2 offsets of the K steps
    for l in range(3):
        set(f"vel.hidden.{l}.weight", Ws[l])
        set(f"vel.hidden.{l}.bias", bs[l])
    set("vel.out.weight", Ws[3])
    set("vel.out.bias", bs[3])
    ctx["info"] = {"z_c": round(z_c, 3), "g": round(g, 3), "g_deep": round(g_deep, 3), "units": [int(x) for x in u1 + [u2, u3]]}
