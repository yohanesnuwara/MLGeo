"""Score one velocity edit (class W) on design geology A, seeds 0-2.  Every call is a logged pass (budget 25).
    python vpasses.py "note" EDIT [EDIT ...]
ctx given to edits: coverage (ray count from the network's OWN velocity), grid CX, CZ, DXC (vtools)."""
import sys
import time

import numpy as np

import core as C
import vtools as T

BUDGET = 25
note, edits = sys.argv[1], sys.argv[2:]
LOGF = C.LOG / "vpasses.jsonl"
done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
assert done < BUDGET, "pass budget used up"
rows = []
for s in (0, 1, 2):
    base = C.load(f"A_s{s}")
    u = T.vmetrics(base, "A")
    ctx = {"coverage": T.coverage(base), "CX": T.CX, "CZ": T.CZ, "DXC": T.DXC, "seed": s}
    e, changed = C.apply_edits(base, [C.ROOT / f for f in edits], ctx)
    assert not any(c.startswith("wrap:") for c in changed), "class W only"
    m = T.vmetrics(e, "A")
    rows.append({"seed": s, "unedited": u, "edited": m, "changed": changed, "info": ctx.get("info", {})})
    print(f"seed {s}: v_all {u['v_rmse_all']:.3f} -> {m['v_rmse_all']:.3f}   v_cover {u['v_rmse_cover']:.3f} -> {m['v_rmse_cover']:.3f}"
          f"   v_deep {u['v_rmse_deep']:.3f} -> {m['v_rmse_deep']:.3f}   tt_fmm {u['tt_fmm_rmse_ms']:.2f} -> {m['tt_fmm_rmse_ms']:.2f} ms"
          f"   {ctx.get('info', '')}", flush=True)
d = [r["edited"]["v_rmse_all"] - r["unedited"]["v_rmse_all"] for r in rows]
dc = np.mean([r["edited"]["v_rmse_cover"] - r["unedited"]["v_rmse_cover"] for r in rows])
print(f"vpass {done + 1}/{BUDGET}: mean v_all change {np.mean(d):+.4f}, better on {sum(x < 0 for x in d)}/3; mean v_cover change {dc:+.4f}"
      f"  -> {'ELIGIBLE' if all(x < 0 for x in d) and dc <= 0 else 'not eligible'}")
C.log(LOGF.name, {"pass": done + 1, "note": note, "edits": edits, "runs": rows, "time": time.time()})
