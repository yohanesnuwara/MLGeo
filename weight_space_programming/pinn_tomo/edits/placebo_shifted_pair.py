"""Placebo for S1b (final-test control only, never a candidate).  Same wrapper and same trust weights, but the
'reverse' evaluation uses a wrong pair: the swapped source and receiver are both moved 0.2 km to the right
(wrapped into [0.1, 1.9]).  If S1b's gain came only from averaging two network evaluations rather than from
reciprocity, this would gain too."""
import torch
import torch.nn as nn

TRAIN = torch.tensor([0.1, 0.5, 0.9, 1.3, 1.7])
H = 0.2


def trust(s):
    return torch.exp(-(s[..., None] - TRAIN).abs().min(-1).values / H)


def shift(s):
    return 0.1 + torch.remainder(s + 0.2 - 0.1, 1.8)


class Placebo(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def v(self, x, z):
        return self.base.v(x, z)

    def T(self, x, z, xs):
        tf = self.base.T(x, z, xs)
        tr = self.base.T(shift(xs), torch.zeros_like(z), shift(x))
        wf = trust(xs) / (trust(xs) + trust(x))
        g = torch.exp(-z / 0.01)
        return (1 - g) * tf + g * (wf * tf + (1 - wf) * tr)

    def residual(self, x, z, xs):
        return type(self.base).residual(self, x, z, xs)


def wrap(net, ctx):
    return Placebo(net)
