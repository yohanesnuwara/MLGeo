"""Metrics for the well-log study (PLAN_welllog.md).  Uses the true velocity, so only the scorer may call these.
v_away  velocity RMSE where |x - 1| > 0.25 km (PRIMARY);  v_well within 0.25 km of the well;  v_all whole window;
tt_fmm  held-out traveltime RMSE from fast marching through the velocity (GUARD).
Works on a velocity grid on vtools' 0.01 km grid, so the 1D baseline (no network) is scored the same way."""
import numpy as np

import core as C
import vtools as T

AWAY = np.abs(T.CX - C.WELL_X) > 0.25


def tt_fmm(V, model):
    d = C.dataset(model)
    errs = []
    for i, s in enumerate(d["src"]):
        if s not in C.TEST_SRC:
            continue
        TT = T.fmm(V, s, 0.0)
        for j, r in enumerate(C.REC):
            if abs(r[0] - s) < 1e-9 and r[1] == 0:
                continue
            errs.append(TT[int(round(r[1] / T.DXC)), int(round(r[0] / T.DXC))] - d["T"][i, j])
    return float(1000 * np.sqrt(np.mean(np.square(errs))))


def wmetrics_grid(V, model):
    e = V - C.velocity(model, T.CX, T.CZ)
    return {"v_away": float(np.sqrt((e[AWAY] ** 2).mean())), "v_well": float(np.sqrt((e[~AWAY] ** 2).mean())),
            "v_all": float(np.sqrt((e ** 2).mean())), "tt_fmm": tt_fmm(V, model)}


def wmetrics(net, model):
    return wmetrics_grid(T.vgrid(net), model)
