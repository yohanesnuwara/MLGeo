"""V1 (class W): cut the last-layer velocity units whose variation lives where no ray constrains them.
For each unit j of v-net's last hidden layer, compare the variance of its contribution w_out[j] * a_j over cells
crossed by < 3 training rays with that over cells crossed by >= 3 (coverage from the network's own velocity).
Units with ratio > 3 are cut: out.bias += w_out[j] * mean_covered(a_j); w_out[j] = 0, so in the covered region
each cut unit is replaced by its average there.  Threshold 3 fixed before scoring."""
import numpy as np
import torch

import core as C
import vtools as T


def edit(get, set, ctx):
    net, cov = ctx["net"], ctx["coverage"]
    covered = cov >= 3
    a = T.unit_maps(net, -1)
    w = get("vel.out.weight")
    b = get("vel.out.bias")
    c = w[0][:, None, None] * a
    r = c[:, ~covered].var(1) / (c[:, covered].var(1) + 1e-12)
    cut = np.where(r > 3)[0]
    for j in cut:
        b[0] += w[0, j] * a[j][covered].mean()
        w[0, j] = 0.0
    set("vel.out.weight", w)
    set("vel.out.bias", b)
    ctx["info"] = {"cut_units": cut.tolist()}
