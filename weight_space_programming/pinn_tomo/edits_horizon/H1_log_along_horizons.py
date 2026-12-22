"""H1 (class S): the network where its rays reach, the calibrated log carried along the interpreted horizons where
they do not.  w = min(1, rays / 3); w = 1 where the mapped well depth is outside the log.  Calibration s as in the
well-log study (welltie.calibrate)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import htools as H  # noqa: E402
import vtools as T  # noqa: E402
import welltie as WT  # noqa: E402


def wrap(net, ctx):
    s, _ = WT.calibrate(net, ctx)
    vh, inside = H.log_along_horizons(ctx, s)
    vnet = T.vgrid(net, ctx["CX"], ctx["CZ"])
    w = np.where(inside, np.clip(ctx["coverage"] / 3.0, 0, 1), 1.0)
    ctx["info"] = {"s": round(s, 4), "n_hor": int(ctx["horizons"].shape[0]), "frac_prior": round(float((1 - w).mean()), 3)}
    return H.GridBlend(net, w, np.where(inside, vh, vnet), ctx["CX"][0], ctx["CZ"][:, 0])
