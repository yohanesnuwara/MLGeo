"""Score one candidate edit on the design geology A, seeds 0-2 (held-out sources).  Every call is a logged pass.
    python passes.py "note" CLASS EDIT [EDIT ...]       (CLASS = W or S)
Budget: 25 passes (PLAN.md)."""
import sys
import time

import numpy as np

import core as C

BUDGET = 25
note, cls, edits = sys.argv[1], sys.argv[2], sys.argv[3:]
done = sum(1 for _ in open(C.LOG / "passes.jsonl")) if (C.LOG / "passes.jsonl").exists() else 0
assert done < BUDGET, "pass budget used up"
rows = []
for s in (0, 1, 2):
    base = C.load(f"A_s{s}")
    u = C.evaluate(base, "A")
    e, changed = C.apply_edits(base, [C.ROOT / f for f in edits])
    m = C.evaluate(e, "A")
    rows.append({"seed": s, "unedited": u, "edited": m, "changed": changed})
    print(f"seed {s}: held-out RMSE {u['tt_rmse_ms']:.3f} -> {m['tt_rmse_ms']:.3f} ms   MAE {u['tt_mae_ms']:.3f} -> {m['tt_mae_ms']:.3f}"
          f"   v_cover {u['v_rmse_cover']:.3f} -> {m['v_rmse_cover']:.3f}", flush=True)
du = [r["edited"]["tt_rmse_ms"] - r["unedited"]["tt_rmse_ms"] for r in rows]
print(f"pass {done + 1}/{BUDGET}: mean RMSE change {np.mean(du):+.3f} ms, better on {sum(x < 0 for x in du)}/3 seeds")
C.log("passes.jsonl", {"pass": done + 1, "note": note, "class": cls, "edits": edits, "runs": rows, "time": time.time()})
