"""Final test on the blind geology B, run once (refuses to rerun when log/final_B.jsonl exists).

Frozen before running (PLAN.md, amendment 2):
  * Final edit: edits/S1b_reciprocity_trust.py (pass 2: better on all 3 design seeds, lowest mean RMSE).
  * New networks trained on B, seeds 0-2, with the unchanged baseline recipe (Adam 10,000 steps).
  * PRIMARY: mean held-out traveltime RMSE over the 3 seeds, edited < unedited.
  * Controls on the same networks:  (a) 500 more Adam steps;  (b) placebo: same wrapper, wrong (shifted) pair;
    (c) gradient alternative: retrain from scratch with a reciprocity loss (recip_lam = 1), same steps.
"""
import copy
import time

import numpy as np

import core as C

OUT = C.LOG / "final_B.jsonl"
assert not OUT.exists(), "final test already run"
EDIT = [C.ROOT / "edits" / "S1b_reciprocity_trust.py"]
PLACEBO = [C.ROOT / "edits" / "placebo_shifted_pair.py"]
rows = []
for s in (0, 1, 2):
    t = time.time()
    net = C.train("B", s, steps=10000, log_every=0)
    C.save(net, f"B_s{s}")
    r = {"seed": s, "unedited": C.evaluate(net, "B")}
    r["edited"] = C.evaluate(C.apply_edits(net, EDIT)[0], "B")
    r["placebo"] = C.evaluate(C.apply_edits(net, PLACEBO)[0], "B")
    more = C.train("B", s, steps=500, log_every=0, net=copy.deepcopy(net), lr=1e-3 / 20, gen_offset=5000)
    r["more_adam_500"] = C.evaluate(more, "B")
    rl = C.train("B", s, steps=10000, log_every=0, recip_lam=1.0)
    C.save(rl, f"B_s{s}_reciploss")
    r["retrain_recip_loss"] = C.evaluate(rl, "B")
    r["seconds"] = round(time.time() - t)
    C.log(OUT.name, r)
    rows.append(r)
    print(f"seed {s}: " + "  ".join(f"{k} {r[k]['tt_rmse_ms']:.3f}" for k in
          ("unedited", "edited", "placebo", "more_adam_500", "retrain_recip_loss")) + f"   ({r['seconds']}s)", flush=True)
for k in ("unedited", "edited", "placebo", "more_adam_500", "retrain_recip_loss"):
    print(f"{k:20s} mean held-out RMSE {np.mean([r[k]['tt_rmse_ms'] for r in rows]):.3f} ms   "
          f"MAE {np.mean([r[k]['tt_mae_ms'] for r in rows]):.3f}")
u, e = (np.mean([r[k]["tt_rmse_ms"] for r in rows]) for k in ("unedited", "edited"))
print("PRIMARY:", "PASS" if e < u else "FAIL", f"({u:.3f} -> {e:.3f} ms)")
