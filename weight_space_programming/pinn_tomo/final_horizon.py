"""Blind test of the frozen horizon edit (PLAN_horizon.md).  Run once: refuses when log/final_horizon.jsonl exists.
Geologies D, M6, M7 x seeds 0-2.  Arms: unedited; edited (frozen); prev_edit (L3 of the well-log study, no horizons);
conventional (calibrated log along the same horizons below 0.1 km, network above; no PINN below); retrain_prior (from
scratch with a velocity prior toward the conventional model in cells the unedited rays do not reach, plus the log
samples); placebo (frozen edit fed another blind model's horizons).
PRIMARY: mean v_away edited < unedited AND mean tt_fmm edited <= 1.02 x unedited."""
import time

import numpy as np

import core as C
import hpasses as HP
import htools as H
import vtools as T
import welltie as WT
import wtools as W

OUT = C.LOG / "final_horizon.jsonl"
assert not OUT.exists(), "horizon blind test already run"
EDIT = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]   # frozen after design pass 3
assert EDIT is not None, "no edit frozen"
PREV = [C.ROOT / "edits_welllog" / "L3_prior_checked_by_picks.py"]
OTHER = {"D": "M6", "M6": "M7", "M7": "D"}
BLIND = ("D", "M6", "M7")
ARMS = ("unedited", "edited", "prev_edit", "conventional", "retrain_prior", "placebo")
rows = []
for m in BLIND:
    print(f"{m}: vspan {C.vspan_for(m)}", flush=True)
    for s in (0, 1, 2):
        t = time.time()
        net = C.train(m, s, steps=10000, log_every=0)
        C.save(net, f"{m}_s{s}")
        r = {"model": m, "seed": s, "unedited": W.wmetrics(net, m)}
        ctx = HP.make_ctx(net, m)
        e, _ = C.apply_edits(net, EDIT, ctx)
        r["edited"], r["edit_info"] = W.wmetrics(e, m), ctx.get("info", {})
        cl = HP.make_ctx(net, m)
        pe, _ = C.apply_edits(net, PREV, cl)
        r["prev_edit"] = W.wmetrics(pe, m)
        cal, _ = WT.calibrate(net, ctx)
        vh, inside = H.log_along_horizons(ctx, cal)
        Vc = np.where(inside, vh, T.vgrid(net))
        r["conventional"] = W.wmetrics_grid(Vc, m)
        cp = HP.make_ctx(net, m, hor_model=OTHER[m])
        p, _ = C.apply_edits(net, EDIT, cp)
        r["placebo"], r["placebo_info"] = W.wmetrics(p, m), cp.get("info", {})
        sel = inside & (ctx["coverage"] < 1)
        lz, lv = ctx["log_z"], (304.8 / ctx["log_dt"]) / cal
        px = np.r_[T.CX[sel], np.full(lz.size, C.WELL_X)]
        pz = np.r_[T.CZ[sel], lz]
        pv = np.r_[Vc[sel], lv]
        rp = C.train(m, s, steps=10000, log_every=0, vprior=(px, pz, pv))
        C.save(rp, f"{m}_s{s}_retrainprior")
        r["retrain_prior"] = W.wmetrics(rp, m)
        r["n_prior_points"] = int(px.size)
        r["seconds"] = round(time.time() - t)
        C.log(OUT.name, r)
        rows.append(r)
        print(f"{m} seed {s}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS)
              + f"   {r['edit_info']}  ({r['seconds']}s)", flush=True)
print("arm: mean v_away (km/s), mean v_well, mean v_all, mean tt_fmm (ms)")
for k in ARMS:
    print(f"{k:15s} {np.mean([r[k]['v_away'] for r in rows]):.4f}  {np.mean([r[k]['v_well'] for r in rows]):.4f}  "
          f"{np.mean([r[k]['v_all'] for r in rows]):.4f}  {np.mean([r[k]['tt_fmm'] for r in rows]):.3f}")
for m in BLIND:
    print(m, "  ".join(f"{k} {np.mean([r[k]['v_away'] for r in rows if r['model'] == m]):.3f}" for k in ARMS))
u, e = (np.mean([r[k]["v_away"] for r in rows]) for k in ("unedited", "edited"))
tu, te = (np.mean([r[k]["tt_fmm"] for r in rows]) for k in ("unedited", "edited"))
print("runs with v_away improved:", sum(r["edited"]["v_away"] < r["unedited"]["v_away"] for r in rows), "/ 9;",
      "worse by > 0.002:", sum(r["edited"]["v_away"] > r["unedited"]["v_away"] + 0.002 for r in rows))
ok = e < u and te <= 1.02 * tu
print("PRIMARY:", "PASS" if ok else "FAIL", f"(v_away {u:.4f} -> {e:.4f} km/s; tt_fmm {tu:.3f} -> {te:.3f} ms)")
