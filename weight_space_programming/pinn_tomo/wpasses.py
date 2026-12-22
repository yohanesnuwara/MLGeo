"""Score one well-log edit on the 6 design networks (A, M1 x seeds 0-2).  Every call is a logged pass (budget 10).
    python wpasses.py "note" EDIT [EDIT ...]
ctx given to edits (PLAN_welllog.md): the DT log, the TRAINING picks only, and ray coverage from the network's own
velocity (vtools.coverage).  Never the true velocity."""
import sys
import time

import numpy as np

import core as C
import vtools as T
import wtools as W

BUDGET = 10
LOGF = C.LOG / "wpasses.jsonl"


def make_ctx(net, model):
    d = C.dataset(model)
    tr = np.isin(d["src"], C.TRAIN_SRC)
    lz, ldt = C.welllog(model)
    return {"log_z": lz, "log_dt": ldt, "picks": {"src": d["src"][tr], "rec": d["rec"], "picks": d["picks"][tr]},
            "coverage": T.coverage(net), "CX": T.CX, "CZ": T.CZ, "DXC": T.DXC}


if __name__ == "__main__":
    note, edits = sys.argv[1], sys.argv[2:]
    done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
    assert done < BUDGET, "pass budget used up"
    rows = []
    for m in ("A", "M1"):
        for s in (0, 1, 2):
            base = C.load(f"{m}_s{s}")
            u = W.wmetrics(base, m)
            ctx = make_ctx(base, m)
            e, changed = C.apply_edits(base, [C.ROOT / f for f in edits], ctx)
            r = W.wmetrics(e, m)
            rows.append({"model": m, "seed": s, "unedited": u, "edited": r, "changed": changed, "info": ctx.get("info", {})})
            print(f"{m} s{s}: v_away {u['v_away']:.3f} -> {r['v_away']:.3f}   v_well {u['v_well']:.3f} -> {r['v_well']:.3f}"
                  f"   v_all {u['v_all']:.3f} -> {r['v_all']:.3f}   tt_fmm {u['tt_fmm']:.2f} -> {r['tt_fmm']:.2f} ms   {ctx.get('info', '')}",
                  flush=True)
    da = np.array([r["edited"]["v_away"] - r["unedited"]["v_away"] for r in rows])
    tu = np.mean([r["unedited"]["tt_fmm"] for r in rows])
    te = np.mean([r["edited"]["tt_fmm"] for r in rows])
    ok = da.mean() < 0 and da.max() <= 0.002 and te <= 1.02 * tu
    print(f"wpass {done + 1}/{BUDGET}: mean v_away change {da.mean():+.4f} (worst {da.max():+.4f}), better on {int((da < 0).sum())}/6;"
          f" tt_fmm {tu:.2f} -> {te:.2f} ms ({100 * (te - tu) / tu:+.1f}%)  -> {'ELIGIBLE' if ok else 'not eligible'}")
    C.log(LOGF.name, {"pass": done + 1, "note": note, "edits": edits, "runs": rows, "time": time.time()})
