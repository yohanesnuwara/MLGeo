"""Retrain seed 0 on each Marmousi window with the history recorder on, to draw convergence curves and the velocity
model at several stages.  Same recipe and seed as final_marmousi.py.  Checks the result against the logged
unedited score; it is for plotting only and changes nothing in the test."""
import json

import numpy as np

import core as C

logged = {(r["window"], r["seed"]): r for r in map(json.loads, open(C.LOG / "final_marmousi.jsonl"))}
for m in ("M1", "M2", "M3"):
    h = {}
    net = C.train(m, 0, steps=10000, log_every=0, history=h, snap_steps=(0, 250, 1000, 3000))
    C.save(net, f"{m}_s0_hist")
    now, then = C.evaluate(net, m)["tt_rmse_ms"], logged[(m, 0)]["unedited"]["tt_rmse_ms"]
    print(f"{m}: held-out RMSE {now:.3f} ms (logged run {then:.3f})", flush=True)
    np.savez(C.LOG / f"hist_{m}_s0.npz", **{k: np.array(v) for k, v in h.items()})
