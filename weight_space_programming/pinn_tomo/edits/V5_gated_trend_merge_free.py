"""V5 (class W) = V4, but units are freed by merging near-duplicates instead of folding the least-damaging units
(pass 4: folding cost the covered region 0.127 -> 0.154 on seed 2).  The v-net has many unit pairs with activation
correlation > 0.98 (read from the network).  Merge j into k: a_j ~ alpha a_k + beta with alpha = sign(r) std_j / std_k,
beta = mean_j - alpha mean_k (two moments, no solver); next-layer W[:, k] += alpha W[:, j], b += beta W[:, j],
W[:, j] = 0.  Unit j is then free.

V4: a depth-trend channel gated to the region under each arm of the network's own V-shaped coverage.

Pass 3 (V3) showed that a z-only ramp also speeds up the covered deep centre (seed 2: traveltimes 3.7 -> 5.6 ms).
Construction, in existing tensors only (units are repurposed by the minimal-damage rule of V3):
  coverage boundary z_b(x) = deepest cell with >= 3 rays in column x (the network's own coverage)
  x_m = column of the deepest z_b,  z_bot = z_b(x_m)
  arm slopes  k_L = (z_bot - z_b(0.25)) / (x_m - 0.25),  k_R = (z_bot - z_b(1.75)) / (1.75 - x_m)
  u_L = z - z_bot + k_L (x_m - x)   (> 0 below the left arm),  u_R = z - z_bot + k_R (x - x_m)
  per side:  slope deficit = max(median dv/dz over covered cells - mean dv/dz over uncovered cells on that side
             below the arm, 0);  D = 1 - z_b(edge column);  K steps tanh(a (u - (k - 1/2) D / K)), a = 2 K / D,
             each of height deficit_o * D / K
  layer 1: 2K tilted steps + 1 side gate tanh(10 (x - x_m))
  layer 2: 2K soft ANDs  tanh(3 (step + side - 1))     (side = +gate on the right, -gate on the left)
  layer 3: one unit sums (and2 + 1) / 2 x height in its linear range (scale eps);  output weight 1 / eps
K = 2, eps = 0.1, gate sharpness 10, AND sharpness 3: fixed before scoring.  A side with no deficit gets no steps;
if neither side has one the edit does nothing."""
import copy

import numpy as np
import torch

import core as C
import vtools as T

K, EPS, AG, AB = 2, 0.1, 10.0, 3.0


def edit(get, set, ctx):
    net, cov, CX, CZ, dx = ctx["net"], ctx["coverage"], ctx["CX"], ctx["CZ"], ctx["DXC"]
    covered = cov >= 3
    V = T.vgrid(net)
    zrow, xcol = CZ[:, 0], CX[0]
    zb = np.array([zrow[covered[:, i]].max() if covered[:, i].any() else 0.0 for i in range(len(xcol))])
    im = int(np.argmax(zb))
    x_m, z_bot = float(xcol[im]), float(zb[im])
    iL, iR = int(round(0.25 / dx)), int(round(1.75 / dx))
    kL = (z_bot - zb[iL]) / max(x_m - 0.25, 1e-3)
    kR = (z_bot - zb[iR]) / max(1.75 - x_m, 1e-3)
    dvdz = np.gradient(V, dx, axis=0)
    g = float(np.median(dvdz[covered]))

    sides = []
    for name, k, sgn, edge in (("L", kL, -1, zb[iL]), ("R", kR, +1, zb[iR])):
        u = CZ - z_bot + k * (sgn * (CX - x_m))
        region = (~covered) & (u > 0) & ((CX - x_m) * sgn > 0)
        if region.sum() < 20 or k <= 0:
            continue
        deficit = max(g - float(dvdz[region].mean()), 0.0)
        if deficit <= 0:
            continue
        s = (V[region].mean() - 1.0) / 3.0
        D = 1.0 - float(edge)
        sides.append({"name": name, "k": k, "sgn": sgn, "D": D, "h": deficit / (3 * s * (1 - s)) * D / K})
    info = {"x_m": round(x_m, 2), "z_bot": round(z_bot, 2), "kL": round(kL, 2), "kR": round(kR, 2), "g": round(g, 2),
            "sides": [(sd["name"], round(sd["h"], 3)) for sd in sides]}
    if not sides:
        ctx["info"] = {**info, "no_op": True}
        return

    acts = [T.unit_maps(net, l) for l in range(3)]
    Ws = [get(f"vel.hidden.{l}.weight") for l in range(3)] + [get("vel.out.weight")]
    bs = [get(f"vel.hidden.{l}.bias") for l in range(3)] + [get("vel.out.bias")]
    X_t, Z_t = torch.tensor(CX.ravel(), dtype=torch.float32), torch.tensor(CZ.ravel(), dtype=torch.float32)
    cf = covered.ravel()
    with torch.no_grad():
        o0 = net.vel(C.norm_xz(X_t, Z_t))[:, 0].numpy()

    def least_damage(l, n):
        dmg = []
        for j in range(acts[l].shape[0]):
            m = copy.deepcopy(net.vel)
            nxt = m.hidden[l + 1] if l < 2 else m.out
            with torch.no_grad():
                nxt.bias += nxt.weight[:, j] * float(acts[l][j][covered].mean())
                nxt.weight[:, j] = 0.0
                o = m(C.norm_xz(X_t, Z_t))[:, 0].numpy()
            dmg.append(np.sqrt(((o - o0)[cf] ** 2).mean()))
        return [int(j) for j in np.argsort(dmg)[:n]]

    n_steps = K * len(sides)

    def merge_free(l, n):                       # free n units of layer l by merging each into its closest twin
        a = acts[l].reshape(acts[l].shape[0], -1)
        r = np.corrcoef(a)
        np.fill_diagonal(r, 0)
        freed, used = [], {-1}
        for flat in np.argsort(-np.abs(r), axis=None):
            j, k = np.unravel_index(flat, r.shape)
            if len(freed) == n:
                break
            if j in used or k in used:
                continue
            alpha = np.sign(r[j, k]) * a[j].std() / a[k].std()
            beta = a[j].mean() - alpha * a[k].mean()
            Ws[l + 1][:, k] += alpha * Ws[l + 1][:, j]
            bs[l + 1] += beta * Ws[l + 1][:, j]
            Ws[l + 1][:, j] = 0.0
            freed.append(int(j))
            used.update([int(j), int(k)])
        return freed

    u1 = merge_free(0, n_steps + 1)
    u2 = merge_free(1, n_steps)
    (u3,) = merge_free(2, 1)

    gate = u1[-1]                               # tanh(AG (x - x_m)) with x = x' + 1
    Ws[0][gate] = [AG, 0.0]
    bs[0][gate] = AG * (1.0 - x_m)
    Ws[2][u3] = 0.0
    bs[2][u3] = 0.0
    total = 0.0
    idx = 0
    for sd in sides:
        a = 2 * K / sd["D"]
        for kk in range(K):
            d = (kk + 0.5) * sd["D"] / K
            j1, j2 = u1[idx], u2[idx]
            # step in u = z - z_bot + k * sgn * (x - x_m),  with z = (z' + 1) / 2,  x = x' + 1
            Ws[0][j1] = [a * sd["k"] * sd["sgn"], a / 2]
            bs[0][j1] = a * (0.5 - z_bot + sd["k"] * sd["sgn"] * (1.0 - x_m) - d)
            # soft AND with the side gate
            Ws[1][j2] = 0.0
            Ws[1][j2, j1] = AB
            Ws[1][j2, gate] = AB * sd["sgn"]
            bs[1][j2] = -AB
            # layer 3 sums (and + 1) / 2 * h in its linear range
            Ws[2][u3, j2] = EPS * sd["h"] / 2
            total += EPS * sd["h"] / 2
            idx += 1
    bs[2][u3] = total                           # the +1/2 offsets
    Ws[3][0, u3] = 1.0 / EPS
    for l in range(3):
        set(f"vel.hidden.{l}.weight", Ws[l])
        set(f"vel.hidden.{l}.bias", bs[l])
    set("vel.out.weight", Ws[3])
    set("vel.out.bias", bs[3])
    ctx["info"] = {**info, "units": [u1, u2, u3]}
