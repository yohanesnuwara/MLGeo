"""One-shot blind test of the caliper-cut weight edit on 15_9-F-5 (never used before this script).

Fixed before running, from the design-family CV (log/passes.jsonl, track MLP7):
  * Candidate: edit B1b (W1[5, :] = 0, caliper context mean folded into b1), chosen by its seed-mean CV RMSE
    (F-1 5.038 vs 5.018 unedited, F-11 5.131 vs 5.485, F-10 7.393 vs 12.380).  B1 is reported alongside.
    Note it MISSED the every-fold rule on F-1 by 0.02 us/ft.
  * Nets: Adam MLP (train_baselines recipe) on all design families F-1, F-11, F-10; seeds 0-4; every seed reported.
  * The hypothesis counts as supported on F-5 if B1b has lower seed-mean RMSE than the unedited net.
  * Reference, not a weight edit: the same Adam recipe retrained without the caliper input.
Refuses to run if log/test_mlp7.jsonl exists.
"""
import time

import numpy as np

import cv_harness as C
import harness as H
from mlp_7wells import EDIT, Zof, cut_and_fold
from train_baselines import train_adam
import torch

OUT = H.LOG / "test_mlp7.jsonl"
if OUT.exists():
    raise SystemExit("blind test already run: see log/test_mlp7.jsonl")

d = C.load()
train, test = d[d.FAMILY.isin(C.DESIGN)], d[d.FAMILY == C.BLIND]
Ztr, Zte, ytr, yte = Zof(train), Zof(test), train.DT.to_numpy(), test.DT.to_numpy()
rows, preds = [], {}
for seed in range(5):
    net = train_adam(Ztr, ytr, seed=seed)
    b1, _ = H.apply_edits(net, EDIT.read_text())
    nets = {"unedited": net, "B1": b1, "B1b": cut_and_fold(net, Ztr)}
    r = {k: H.metrics(yte, H.forward(n, Zte)) for k, n in nets.items()}
    # reference: retrain without caliper (6th input fed as zeros, so the same code path is used)
    keep = Ztr.copy(); keep[:, 5] = 0
    Zte0 = Zte.copy(); Zte0[:, 5] = 0
    r["retrained_no_caliper"] = H.metrics(yte, H.forward(train_adam(keep, ytr, seed=seed), Zte0))
    for k, n in nets.items():
        preds[f"{k}_seed{seed}"] = H.forward(n, Zte)
    rec = {"seed": seed, **{k: v for k, v in r.items()}, "time": time.time()}
    H._log(OUT.name, rec)
    rows.append(rec)
    print(f"seed {seed}  " + "  ".join(f"{k} {v['rmse']:.3f}" for k, v in r.items()), flush=True)
np.savez(H.LOG / "test_mlp7_preds.npz", depth=test.DEPTH.to_numpy(), y=yte, **preds)
for k in ("unedited", "B1", "B1b", "retrained_no_caliper"):
    print(f"mean over seeds  {k:22s} RMSE {np.mean([r[k]['rmse'] for r in rows]):.3f}  "
          f"MAE {np.mean([r[k]['mae'] for r in rows]):.3f}  R2 {np.mean([r[k]['r2'] for r in rows]):.3f}  "
          f"bias {np.mean([r[k]['bias'] for r in rows]):+.2f}")
