"""H3 (class S): H2, with the log's influence fading with distance from the well, exp(-|x - 1| / 0.5 km): a log
represents its surroundings only within some distance (M4 diagnostic: right of the well the carried log is good,
deep left of it a faster fault block / facies the horizons cannot reveal).  Fixed length, not fitted.
H2 was: H1, with the carried log tied laterally to the network where the network is trustworthy.
Per grid column: ratio = median(v_net / v_log_along_horizons) over cells with >= 3 rays inside the log's range
(ratio 1 if fewer than 5 such cells), smoothed over 0.2 km (edge-padded), clipped to 0.9-1.1.  The prior is
v_log_along_horizons * ratio.  Absorbs lateral velocity change within layers and calibration error."""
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
    cov = ctx["coverage"]
    good = inside & (cov >= 3)
    ratio = np.ones(vh.shape[1])
    for j in range(vh.shape[1]):
        if good[:, j].sum() >= 5:
            ratio[j] = np.median(vnet[good[:, j], j] / vh[good[:, j], j])
    k = int(round(0.2 / ctx["DXC"])) | 1
    ratio = np.convolve(np.pad(ratio, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    ratio = np.clip(ratio, 0.9, 1.1)
    w = np.where(inside, np.clip(cov / 3.0, 0, 1), 1.0)
    w = 1 - (1 - w) * np.exp(-np.abs(ctx["CX"] - 1.0) / 0.5)
    ctx["info"] = {"s": round(s, 4), "n_hor": int(ctx["horizons"].shape[0]),
                   "ratio_range": [round(float(ratio.min()), 3), round(float(ratio.max()), 3)]}
    return H.GridBlend(net, w, np.where(inside, vh * ratio[None, :], vnet), ctx["CX"][0], ctx["CZ"][:, 0])
