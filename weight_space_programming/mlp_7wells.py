"""The caliper-cut weight edit (edits/B1_cut_caliper.txt, unchanged) on the 7-well data.

For each fold of cv_harness (hold out one design family), an MLP (6-32-32-1 tanh, same Adam recipe as
train_baselines.py) is trained on the other two design families; it is scored on the held-out family with
and without the edit.  Pre-specified: the edit is the single statement W1[5, :] = 0, no tuning.
PEF is missing in 15_9-F-1A; its standardised value is set to 0 (the mean), for both nets alike.
    python mlp_7wells.py cv       cross-validation on the design families (F-1, F-11, F-10)
"""
import json
import sys
import time

import numpy as np

import cv_harness as C
import harness as H
from train_baselines import train_adam

EDIT = H.ROOT / "edits" / "B1_cut_caliper.txt"


def Zof(df):
    return np.nan_to_num(np.stack(df.Z), nan=0.0)


def train_and_edit(df, seed=0):
    net = train_adam(Zof(df), df.DT.to_numpy(), seed=seed)
    edited, _ = H.apply_edits(net, EDIT.read_text())
    return net, edited


if __name__ == "__main__" and sys.argv[1:] == ["cv"]:
    d = C.load()
    rec = {"track": "MLP7", "note": "caliper-cut edit B1 on Adam MLPs, family folds", "time": time.time(), "folds": {}}
    for hold in C.DESIGN:
        train = d[d.FAMILY.isin([f for f in C.DESIGN if f != hold])]
        test = d[d.FAMILY == hold]
        net, edited = train_and_edit(train)
        a, b = (H.metrics(test.DT.to_numpy(), H.forward(n, Zof(test))) for n in (net, edited))
        rec["folds"][hold] = {"unedited": a, "edited": b}
        print(f"hold out {hold:5s}  Adam MLP RMSE {a['rmse']:.3f} (bias {a['bias']:+.2f})  ->  caliper cut {b['rmse']:.3f} (bias {b['bias']:+.2f})", flush=True)
    H._log("passes.jsonl", rec)


if __name__ == "__main__" and sys.argv[1:2] == ["seeds"]:
    # robustness: same folds, Adam seeds 1-4 (seed 0 is the cv run above); every run is reported
    d = C.load()
    rec = {"track": "MLP7", "note": "caliper-cut edit B1, family folds, Adam seeds 1-4", "time": time.time(), "runs": []}
    for seed in (1, 2, 3, 4):
        for hold in C.DESIGN:
            train, test = d[d.FAMILY.isin([f for f in C.DESIGN if f != hold])], d[d.FAMILY == hold]
            net, edited = train_and_edit(train, seed)
            a, b = (H.metrics(test.DT.to_numpy(), H.forward(n, Zof(test)))["rmse"] for n in (net, edited))
            rec["runs"].append({"seed": seed, "hold": hold, "unedited": a, "edited": b})
            print(f"seed {seed}  hold out {hold:5s}  {a:.3f} -> {b:.3f}  {'better' if b < a else 'WORSE'}", flush=True)
    H._log("passes.jsonl", rec)


def cut_and_fold(net, Ztrain, col=5):
    """Edit B1b, designed after the seed runs above: B1 (W1[5, :] = 0) moves every hidden unit by
    -W1[5, j] * mean caliper of the context, because the context's mean caliper is not 0 in standardised
    units.  Fold that mean into the bias so only the caliper's *variation* is cut:
        b1[j] += W1[5, j] * mean(z_caliper over the training rows);  W1[5, :] = 0
    One number from the inputs (no targets, no solver)."""
    e = {k: v.copy() for k, v in net.items()}
    e["b1"] = e["b1"] + Ztrain[:, col].mean() * e["W1"][col]
    e["W1"][col] = 0.0
    return e


if __name__ == "__main__" and sys.argv[1:2] == ["fold"]:
    # pre-registered: B1b is kept only if its seed-mean RMSE beats the unedited seed-mean in every fold
    d = C.load()
    rec = {"track": "MLP7", "note": "edit B1b (cut caliper + fold its context mean into b1), seeds 0-4", "time": time.time(), "runs": []}
    for seed in range(5):
        for hold in C.DESIGN:
            train, test = d[d.FAMILY.isin([f for f in C.DESIGN if f != hold])], d[d.FAMILY == hold]
            net, b1 = train_and_edit(train, seed)
            b1b = cut_and_fold(net, Zof(train))
            r = {k: H.metrics(test.DT.to_numpy(), H.forward(n, Zof(test)))["rmse"] for k, n in
                 (("unedited", net), ("B1", b1), ("B1b", b1b))}
            rec["runs"].append({"seed": seed, "hold": hold, **r})
            print(f"seed {seed}  hold out {hold:5s}  unedited {r['unedited']:.3f}  B1 {r['B1']:.3f}  B1b {r['B1b']:.3f}", flush=True)
    import pandas as pd
    print(pd.DataFrame(rec["runs"]).groupby("hold")[["unedited", "B1", "B1b"]].mean().round(3).to_string())
    H._log("passes.jsonl", rec)
