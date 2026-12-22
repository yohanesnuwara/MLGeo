"""Diagnosis on the design networks (A, M1 seeds 0-2): the PINN vs the log at the well, the checkshot calibration,
and whether the error at the well predicts the error away from it (uses the true velocity: design data only)."""
import numpy as np

import core as C
import vtools as T
import welltie as WT

z = T.CZ[:, 0]
for m in ("A", "M1"):
    lz, ldt = C.welllog(m)
    d = C.dataset(m)
    ctx = {"log_z": lz, "log_dt": ldt, "picks": {"src": d["src"], "rec": d["rec"], "picks": d["picks"]}}
    for sd in (0, 1, 2):
        net = C.load(f"{m}_s{sd}")
        s, r = WT.calibrate(net, ctx)
        col, vnet = WT.column(net, ctx, s)
        V = T.vgrid(net)
        Vt = C.velocity(m, T.CX, T.CZ)
        ew = vnet - Vt[:, int(round(C.WELL_X / T.DXC))]                 # PINN error at the well, by depth
        away = np.abs(T.CX[0] - C.WELL_X) > 0.25
        ea = (V - Vt)[:, away].mean(1)                                  # mean PINN error away from the well, by depth
        dl = col - vnet                                                 # correction the log suggests
        sh, dp = z < 0.6, z >= 0.6
        print(f"{m} s{sd}: calib s {s:.4f} (picks RMS {1000 * r:.2f} ms) | PINN err at well rms shallow {np.sqrt((ew[sh & (z >= .1)] ** 2).mean()):.3f} "
              f"deep {np.sqrt((ew[dp] ** 2).mean()):.3f} | log-suggested corr mean deep {dl[dp].mean():+.3f} | "
              f"corr(err_well, err_away) shallow {np.corrcoef(ew[sh & (z >= .1)], ea[sh & (z >= .1)])[0, 1]:+.2f} deep {np.corrcoef(ew[dp], ea[dp])[0, 1]:+.2f} | "
              f"mean err away deep {ea[dp].mean():+.3f} at well deep {ew[dp].mean():+.3f}", flush=True)
