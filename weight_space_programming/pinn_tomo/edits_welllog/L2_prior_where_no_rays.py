"""L2 (class S): data where rays reach, well log where they do not.  w = min(1, rays / 3) from the network's own ray
coverage (training shots).  v = w * v_net + (1 - w) * v_log_cal(z), with v_log_cal the checkshot-calibrated log
(laterally constant).  Above the log the network is kept."""
import sys

import torch
import torch.nn as nn
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import welltie as WT  # noqa: E402


class Blend(nn.Module):
    def __init__(self, base, z, col, w, zmin, cx, cz):
        super().__init__()
        self.base, self.z, self.col, self.zmin = base, z, col, zmin
        self.wf = RegularGridInterpolator((cz, cx), w, bounds_error=False, fill_value=1.0)

    def v(self, x, z):
        vn = self.base.v(x, z)
        zn, xn = z.numpy(), x.numpy()
        w = self.wf(np.stack([zn, xn], -1)).astype(np.float32)
        w = np.where(zn >= self.zmin, w, 1.0).astype(np.float32)
        vl = np.interp(zn, self.z, self.col).astype(np.float32)
        return torch.from_numpy(w) * vn + torch.from_numpy(1 - w) * torch.from_numpy(vl)

    def T(self, x, z, xs):
        return self.base.T(x, z, xs)


def wrap(net, ctx):
    s, r = WT.calibrate(net, ctx)
    col, vnet = WT.column(net, ctx, s)
    w = np.clip(ctx["coverage"] / 3.0, 0, 1)
    ctx["info"] = {"s": round(s, 4), "frac_no_rays": round(float((w < 1).mean()), 2)}
    return Blend(net, ctx["CZ"][:, 0], col, w, ctx["log_z"][0], ctx["CX"][0], ctx["CZ"][:, 0])
