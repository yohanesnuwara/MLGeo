"""One-shot blind test of the chosen TabPFN weight edit (edits_tabpfn/E_final.md) on 15_9-F-5.

Fixed before running:
  * Context: the three design families F-1, F-11, F-10 (bad-sonic rows removed), subsampled to ~3,000 rows exactly
    as in the CV folds.  Target: every row of 15_9-F-5.  Same 6 inputs for both models.
  * Unedited vs edited TabPFN, random_state 0 and 1.  Success = edited has lower mean RMSE than unedited.
  * TabPFN has never been run on F-5.  F-5 was used once before, for the MLP caliper-cut test.
Refuses to run if log/test_tabpfn7.jsonl exists.
"""
import time

import numpy as np

import cv_harness as C
import harness as H

OUT = H.LOG / "test_tabpfn7.jsonl"
if OUT.exists():
    raise SystemExit("blind test already run: see log/test_tabpfn7.jsonl")
EDITS = [H.ROOT / "edits_tabpfn" / "E3_linear_z_off.py", H.ROOT / "edits_tabpfn" / "E_neff_k10_L1224.py"]

d = C.load(flag_bad=True)
ctx = C._sub(d[d.FAMILY.isin(C.DESIGN)], C.CTX_ROWS)
tgt = d[d.FAMILY == C.BLIND]
y = tgt.DT.to_numpy()
preds, rows = {}, []
for seed in (0, 1):
    for name, ed in (("unedited", []), ("edited", EDITS)):
        t = time.time()
        p, _ = C.predict(ctx, tgt, ed, seed=seed)
        preds[f"{name}_seed{seed}"] = p
        r = {"model": name, "seed": seed, **H.metrics(y, p), "ctx_rows": len(ctx), "time": time.time()}
        H._log(OUT.name, r)
        rows.append(r)
        print(f"seed {seed}  {name:9s} RMSE {r['rmse']:.3f}  MAE {r['mae']:.3f}  R2 {r['r2']:.3f}  bias {r['bias']:+.2f}  ({time.time() - t:.0f}s)", flush=True)
np.savez(H.LOG / "test_tabpfn7_preds.npz", depth=tgt.DEPTH.to_numpy(), y=y, **preds)
for name in ("unedited", "edited"):
    rs = [r for r in rows if r["model"] == name]
    print(f"mean  {name:9s} RMSE {np.mean([r['rmse'] for r in rs]):.3f}  R2 {np.mean([r['r2'] for r in rs]):.3f}")
