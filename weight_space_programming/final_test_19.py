"""Final test of the frozen TabPFN editing procedure on wells nothing has been tuned on (15/9-19 SR, A, BT2).

Frozen before running (committed with this file, before any model has seen these wells):
  * Training wells: the 7 wells / 4 families of data/volve_7wells.csv, bad-sonic rows removed (cv_harness.bad_sonic).
  * Procedure (identical to nested_cv.py): candidates
        none | n_eff K=3, ICL 12-23 | n_eff K=10, ICL 12-23 | E3 | E3 + n_eff K=3 | E3 + n_eff K=10
    Each candidate is scored by leave-one-family-out over the 4 training families (context = the other 3,
    ~3,000 rows; target <= 2,500 rows).  Lowest mean RMSE is chosen ("none" wins ties).
  * Prediction: context = all 4 families (~3,000 rows); target = every row of each new well.  Unedited TabPFN and
    the chosen edit, random_state 0 and 1, same rows and inputs (PEF missing in all three new wells, caliper missing
    in 19BT2, for both models alike).  The bad-sonic rule is applied to the new wells too (same rule as training);
    results without it are reported as well.
  * PRIMARY criterion: on 15_9-19SR (raw export, same source format as the training wells), edited TabPFN has lower
    RMSE than unedited, averaged over the two seeds.  15_9-19A and 15_9-19BT2 (vendor-processed logs) are secondary.
Refuses to run the prediction step twice (log/final19_test.jsonl).
"""
import json
import time

import numpy as np
import pandas as pd

import cv_harness as C
import harness as H
from nested_cv import CANDS

FAMS = ["F-1", "F-11", "F-10", "F-5"]
SEL = H.LOG / "final19_select.jsonl"
OUT = H.LOG / "final19_test.jsonl"


def blind():
    d = pd.read_csv(H.ROOT / "data" / "volve_15_9_19.csv")
    d["LRT"] = np.log10(d["RT"])
    d["Z"] = list((d[H.FEATURES].to_numpy(float) - H.MU) / H.SD)
    d["flag"] = C.bad_sonic(d).to_numpy()
    return d


def selection(d):
    done = {}
    if SEL.exists():
        for l in SEL.read_text().splitlines():
            r = json.loads(l)
            done[r["key"]] = r["m"]
    score = {}
    for name, ed in CANDS.items():
        rm = []
        for h in FAMS:
            key = f"{name}|{h}"
            if key not in done:
                ctx = C._sub(d[d.FAMILY.isin([f for f in FAMS if f != h])], C.CTX_ROWS)
                tgt = C._sub(d[d.FAMILY == h], C.TGT_ROWS)
                p, _ = C.predict(ctx, tgt, ed)
                done[key] = H.metrics(tgt.DT.to_numpy(), p)
                H._log(SEL.name, {"key": key, "m": done[key], "time": time.time()})
            rm.append(done[key]["rmse"])
        score[name] = float(np.mean(rm))
        print(f"  candidate {name:15s} mean RMSE over the 4 training families {score[name]:.3f}", flush=True)
    return min(score, key=lambda k: (score[k], k != "none")), score


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit("final test already run: see log/final19_test.jsonl")
    d = C.load(flag_bad=True)
    chosen, score = selection(d)
    print(f"chosen by the procedure: {chosen}", flush=True)
    b = blind()
    ctx = C._sub(d[d.FAMILY.isin(FAMS)], C.CTX_ROWS)
    preds = {}
    for seed in (0, 1):
        for model, ed in (("unedited", []), ("edited", CANDS[chosen])):
            p, _ = C.predict(ctx, b, ed, seed=seed)
            preds[f"{model}_seed{seed}"] = p
            for w, g in b.groupby("WELL"):
                m = (b.WELL == w).to_numpy()
                for flagged in (True, False):
                    k = m & (~b.flag.to_numpy() if flagged else True)
                    r = {"well": w, "model": model, "chosen": chosen, "seed": seed, "bad_sonic_removed": flagged,
                         "rows": int(k.sum()), **H.metrics(b.DT.to_numpy()[k], p[k]), "time": time.time()}
                    H._log(OUT.name, r)
            print(f"seed {seed} {model} done", flush=True)
    np.savez(H.LOG / "final19_preds.npz", well=b.WELL.to_numpy(), depth=b.DEPTH.to_numpy(), y=b.DT.to_numpy(),
             flag=b.flag.to_numpy(), **preds)
    res = pd.DataFrame([json.loads(l) for l in OUT.read_text().splitlines()])
    t = res.groupby(["well", "bad_sonic_removed", "model"])[["rmse", "mae", "r2", "bias"]].mean().round(3)
    print(t.to_string())
