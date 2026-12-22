"""Placebo for S1b on Marmousi (control only, never a candidate).  Same blend, same trust weights and same surface
gate as S1b, but in place of the reciprocal evaluation T(xs; x) it uses the network's own forward prediction
averaged over sources 0.05 km to either side, T(x; xs +- 0.05).  If S1b's gain came from smoothing the
network's predictions across source position, rather than from reciprocity, this would gain as well."""
import torch
import torch.nn as nn

TRAIN = torch.tensor([0.1, 0.5, 0.9, 1.3, 1.7])
H, DS = 0.2, 0.05


def trust(s):
    return torch.exp(-(s[..., None] - TRAIN).abs().min(-1).values / H)


class SourceSmooth(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def v(self, x, z):
        return self.base.v(x, z)

    def T(self, x, z, xs):
        tf = self.base.T(x, z, xs)
        tr = 0.5 * (self.base.T(x, z, (xs + DS).clamp(0.1, 1.9)) + self.base.T(x, z, (xs - DS).clamp(0.1, 1.9)))
        wf = trust(xs) / (trust(xs) + trust(x))
        g = torch.exp(-z / 0.01)
        return (1 - g) * tf + g * (wf * tf + (1 - wf) * tr)

    def residual(self, x, z, xs):
        return type(self.base).residual(self, x, z, xs)


def wrap(net, ctx):
    return SourceSmooth(net)
