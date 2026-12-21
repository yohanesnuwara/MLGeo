"""S1a (class S): source-receiver reciprocity for surface pairs.
Physics: for a source and a receiver both on the surface, T(receiver x; source xs) = T(receiver xs; source x).
The gradient-trained tau-net was never told this, so the two directions disagree, most of all where one direction
extrapolates beyond the training sources.  The edit replaces T by the average of both directions for surface
receivers.  A gate exp(-z / 0.01 km) leaves receivers at depth (the VSP well, z >= 0.05 km) unchanged (weight < 0.007).
No weights change and nothing is fitted."""
import torch
import torch.nn as nn


class Recip(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def v(self, x, z):
        return self.base.v(x, z)

    def T(self, x, z, xs):
        tf = self.base.T(x, z, xs)
        tr = self.base.T(xs, torch.zeros_like(z), x)          # swap source and receiver (both at the surface)
        g = torch.exp(-z / 0.01)
        return (1 - g) * tf + g * 0.5 * (tf + tr)

    def residual(self, x, z, xs):
        return type(self.base).residual(self, x, z, xs)


def wrap(net, ctx):
    return Recip(net)
