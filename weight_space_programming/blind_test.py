"""Blind test on 15_9-F-1A: every model scored once.  Refuses to run if log/test.jsonl already exists.

Final model per track, chosen BEFORE this test by the lowest mean RMSE over the two wells seen (11A, 1B):
  Track A  hand-written net         edits A0-A3          (11A 4.11, 1B 4.05)
  Track B  edited Adam net          B1 (caliper cut)     (11A 3.34, 1B 4.42; B3 had 4.54 / 4.09)
  Track T  edited TabPFN            T1_shale_ramp        (1B 4.24; 11A is its context)
"""
import json
import pickle
import time

import numpy as np

import harness as H
import tabpfn_harness as T

ROOT, E = H.ROOT, H.ROOT / "edits"
if (H.LOG / "test.jsonl").exists():
    raise SystemExit("blind test already run: see log/test.jsonl")

W = H.load_wells()
te, tr, pr = W[H.TEST_WELL], W[H.TRAIN_WELL], W[H.PRACTICE_WELL]
PT = ROOT / "networks/pretrained_11A.npz"
mlp = {
    "A final: hand-written net (A0-A3)": H.build([E / f for f in
                                                  ("A0_physics.txt", "A1_knee_shale.txt", "A2_resistivity.txt", "A3_clean_sand.txt")])[0],
    "A0: physics only, 5 numbers, no data": H.build([E / "A0_physics.txt"])[0],
    "B final: Adam 11A + caliper cut (B1)": H.build([E / "B1_cut_caliper.txt"], PT)[0],
    "B3: Adam 11A + B1 + half hot-shale takeover": H.build([E / "B1_cut_caliper.txt", E / "B3_hot_shale_half.txt"], PT)[0],
    "Adam on 11A, unedited": H.load(PT),
    "Adam on 11A + 1B (gradient baseline)": H.load(ROOT / "networks/adam_11A_1B.npz"),
}
preds = {k: H.forward(n, te["Z"]) for k, n in mlp.items()}
with open(ROOT / "networks/gbr_11A_1B.pkl", "rb") as f:
    preds["GradientBoosting on 11A + 1B (repo's model)"] = pickle.load(f).predict(te["Z"])

for name, edits in [("TabPFN, context 11A, unedited", []),
                    ("T final: TabPFN, context 11A, edited (T1)", [T.EDITS / "T1_shale_ramp.py"])]:
    m, _ = T.regressor()
    T.apply_edit_files(m, edits)
    t = time.time()
    preds[name] = m.predict(te["Z"])
    print(f"{name}: {time.time() - t:.0f}s", flush=True)

from tabpfn import TabPFNRegressor  # noqa: E402

idx_t, idx_p = np.arange(0, len(tr["y"]), 4), np.arange(0, len(pr["y"]), 4)
m = TabPFNRegressor(device="cpu", random_state=0).fit(np.vstack([tr["Z"][idx_t], pr["Z"][idx_p]]),
                                                     np.concatenate([tr["y"][idx_t], pr["y"][idx_p]]))
preds["TabPFN, context 11A + 1B, unedited"] = m.predict(te["Z"])

np.savez(H.LOG / "test_preds.npz", depth=te["depth"], y=te["y"], **preds)
rows = []
for k, p in preds.items():
    r = {"model": k, **H.metrics(te["y"], p), "time": time.time()}
    rows.append(r)
    H._log("test.jsonl", r)
for r in sorted(rows, key=lambda r: r["rmse"]):
    print(f"{r['model']:48s} RMSE {r['rmse']:6.3f}  MAE {r['mae']:6.3f}  R2 {r['r2']:.3f}  bias {r['bias']:+.2f}")
