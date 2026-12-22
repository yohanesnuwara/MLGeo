"""L1 (class S): laterally constant correction from the well.  Calibrate the log against the well's first-arrival
picks (checkshot scale s), take dv(z) = calibrated log - network velocity at the well, and add dv(z) everywhere.
Above the log (z < 0.1 km) dv tapers to 0 over 50 m.  Keeps the network's lateral structure."""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import welltie as WT  # noqa: E402



class Shift(nn.Module):
    def __init__(self, base, z, dv):
        super().__init__()
        self.base, self.z, self.dv = base, torch.tensor(z, dtype=torch.float32), torch.tensor(dv, dtype=torch.float32)

    def corr(self, x, z):
        return torch.from_numpy(np.interp(z.numpy(), self.z.numpy(), self.dv.numpy()).astype(np.float32))

    def v(self, x, z):
        return self.base.v(x, z) + self.corr(x, z)

    def T(self, x, z, xs):
        return self.base.T(x, z, xs)


def wrap(net, ctx):
    s, r = WT.calibrate(net, ctx)
    col, vnet = WT.column(net, ctx, s)
    z = ctx["CZ"][:, 0]
    dv = col - vnet
    dv = dv * np.clip((z - (ctx["log_z"][0] - 0.05)) / 0.05, 0, 1)
    ctx["info"] = {"s": round(s, 4), "dv_mean_deep": round(float(dv[z >= 0.6].mean()), 3)}
    return Shift(net, z, dv)
