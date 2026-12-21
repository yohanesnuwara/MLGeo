"""S1b (class S): reciprocity for surface pairs, weighting each direction by how close its *source* is to a
training source.  trust(s) = exp(-dist(s, nearest training source) / h), with h = 0.2 km: half the training
source spacing, fixed by the acquisition geometry, not tuned.  Only training source positions are used.
Receivers at depth are unchanged (same gate as S1a)."""
import numpy as np
import torch
import torch.nn as nn

TRAIN = torch.tensor([0.1, 0.5, 0.9, 1.3, 1.7])
H = 0.2


def trust(s):
    return torch.exp(-(s[..., None] - TRAIN).abs().min(-1).values / H)


class RecipTrust(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def v(self, x, z):
        return self.base.v(x, z)

    def T(self, x, z, xs):
        tf = self.base.T(x, z, xs)
        tr = self.base.T(xs, torch.zeros_like(z), x)
        wf = trust(xs) / (trust(xs) + trust(x))
        g = torch.exp(-z / 0.01)
        return (1 - g) * tf + g * (wf * tf + (1 - wf) * tr)

    def residual(self, x, z, xs):
        return type(self.base).residual(self, x, z, xs)


def wrap(net, ctx):
    return RecipTrust(net)
