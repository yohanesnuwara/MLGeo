"""Blind test of the frozen well-log edit (PLAN_welllog.md).  Run once: refuses when log/final_welllog.jsonl exists.
Geologies C, M4, M5 x seeds 0-2.  Arms: unedited, edited (L3), retrain with the calibrated log, placebo (L3 fed
another geology's log), 1D baseline (calibrated log extended sideways, no network below 0.1 km), 500 more Adam steps.
PRIMARY: mean v_away edited < unedited AND mean tt_fmm edited <= 1.02 x unedited."""
import copy
import time

import numpy as np

import core as C
import vtools as T
import welltie as WT
import wpasses as WP
import wtools as W

OUT = C.LOG / "final_welllog.jsonl"
assert not OUT.exists(), "well-log blind test already run"
EDIT = [C.ROOT / "edits_welllog" / "L3_prior_checked_by_picks.py"]
OTHER = {"C": "M4", "M4": "M5", "M5": "C"}
ARMS = ("unedited", "edited", "retrain_log", "placebo", "baseline_1d", "more_adam_500")
rows = []
for m in ("C", "M4", "M5"):
    print(f"{m}: vspan {C.vspan_for(m)}", flush=True)
    for s in (0, 1, 2):
        t = time.time()
        net = C.train(m, s, steps=10000, log_every=0)
        C.save(net, f"{m}_s{s}")
        r = {"model": m, "seed": s, "unedited": W.wmetrics(net, m)}
        ctx = WP.make_ctx(net, m)
        e, _ = C.apply_edits(net, EDIT, ctx)
        r["edited"] = W.wmetrics(e, m)
        r["edit_info"] = ctx.get("info", {})
        cal, _ = WT.calibrate(net, ctx)
        col, _ = WT.column(net, ctx, cal)
        Vb = np.where(T.CZ >= ctx["log_z"][0], np.repeat(col[:, None], T.CX.shape[1], 1), T.vgrid(net))
        r["baseline_1d"] = W.wmetrics_grid(Vb, m)
        cp = WP.make_ctx(net, m)
        cp["log_z"], cp["log_dt"] = C.welllog(OTHER[m])
        p, _ = C.apply_edits(net, EDIT, cp)
        r["placebo"] = W.wmetrics(p, m)
        r["placebo_info"] = cp.get("info", {})
        more = C.train(m, s, steps=500, log_every=0, net=copy.deepcopy(net), lr=1e-3 / 20, gen_offset=5000)
        r["more_adam_500"] = W.wmetrics(more, m)
        lz, ldt = ctx["log_z"], ctx["log_dt"]
        rl = C.train(m, s, steps=10000, log_every=0, vlog=(lz, (304.8 / ldt) / cal))
        C.save(rl, f"{m}_s{s}_retrainlog")
        r["retrain_log"] = W.wmetrics(rl, m)
        r["seconds"] = round(time.time() - t)
        C.log(OUT.name, r)
        rows.append(r)
        print(f"{m} seed {s}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS)
              + f"   {r['edit_info']}  ({r['seconds']}s)", flush=True)
print("arm: mean v_away (km/s), mean v_well, mean v_all, mean tt_fmm (ms)")
for k in ARMS:
    print(f"{k:15s} {np.mean([r[k]['v_away'] for r in rows]):.4f}  {np.mean([r[k]['v_well'] for r in rows]):.4f}  "
          f"{np.mean([r[k]['v_all'] for r in rows]):.4f}  {np.mean([r[k]['tt_fmm'] for r in rows]):.3f}")
for m in ("C", "M4", "M5"):
    print(m, "  ".join(f"{k} {np.mean([r[k]['v_away'] for r in rows if r['model'] == m]):.3f}" for k in ARMS))
u, e = (np.mean([r[k]["v_away"] for r in rows]) for k in ("unedited", "edited"))
tu, te = (np.mean([r[k]["tt_fmm"] for r in rows]) for k in ("unedited", "edited"))
print("runs with v_away improved:", sum(r["edited"]["v_away"] < r["unedited"]["v_away"] for r in rows), "/ 9;",
      "worse by > 0.002:", sum(r["edited"]["v_away"] > r["unedited"]["v_away"] + 0.002 for r in rows))
ok = e < u and te <= 1.02 * tu
print("PRIMARY:", "PASS" if ok else "FAIL", f"(v_away {u:.4f} -> {e:.4f} km/s; tt_fmm {tu:.3f} -> {te:.3f} ms)")
