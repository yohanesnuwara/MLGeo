"""Design passes for the conventional methods (PLAN_conventional.md): A, C, M4, M5, seed 0.  Budget 5, logged.
    python cpasses.py "note"
Reports v_away / tt_fmm for P0 (PINN), P1 (PINN + frozen H3) and C1-C4."""
import sys
import time

import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import wtools as W

BUDGET = 5
LOGF = C.LOG / "cpasses.jsonl"
H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
ARMS = ("P0", "P1", "C1", "C2", "C3", "C4")


def run(model, seed):
    net = C.load(f"{model}_s{seed}")
    r = {"model": model, "seed": seed, "P0": W.wmetrics(net, model)}
    ctx = HP.make_ctx(net, model)
    e, _ = C.apply_edits(net, H3, ctx)
    r["P1"] = W.wmetrics(e, model)
    cctx = HP.make_ctx(net, model)
    cctx.pop("coverage")             # conventional methods: picks, log, horizons only
    Vs, info = G.conventional(cctx)
    for k, V in Vs.items():
        r[k] = W.wmetrics_grid(V, model)
    r["info"] = info
    return r


if __name__ == "__main__":
    note = sys.argv[1]
    done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
    assert done < BUDGET, "pass budget used up"
    rows = []
    for m in ("A", "C", "M4", "M5"):
        t = time.time()
        r = run(m, 0)
        rows.append(r)
        print(f"{m}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS)
              + f"   {r['info']}  ({time.time() - t:.0f}s)", flush=True)
    print(f"cpass {done + 1}/{BUDGET} means: " + "  ".join(
        f"{k} {np.mean([r[k]['v_away'] for r in rows]):.3f}/{np.mean([r[k]['tt_fmm'] for r in rows]):.2f}" for k in ARMS))
    C.log(LOGF.name, {"pass": done + 1, "note": note, "runs": rows, "time": time.time()})
