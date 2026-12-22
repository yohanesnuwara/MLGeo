"""Marmousi test of the frozen reciprocity edit (PLAN_marmousi.md).  Run once: refuses when log/final_marmousi.jsonl
exists.  Windows M1-M3 x seeds 0-2.  Arms: unedited, S1b edited, placebo (source smoothing), 500 more Adam steps,
retrain with a reciprocity loss.  PRIMARY: mean held-out traveltime RMSE over the 9 runs, edited < unedited."""
import copy
import time

import numpy as np

import core as C

OUT = C.LOG / "final_marmousi.jsonl"
assert not OUT.exists(), "Marmousi test already run"
assert C.MARM_FILE.exists(), "run build_marmousi.py first"
EDIT = [C.ROOT / "edits" / "S1b_reciprocity_trust.py"]
PLACEBO = [C.ROOT / "edits" / "placebo_source_smoothing.py"]
ARMS = ("unedited", "edited", "placebo", "more_adam_500", "retrain_recip_loss")
rows = []
for m in ("M1", "M2", "M3"):
    vmax = float(C.velocity(m, C.GX[::8, ::8], C.GZ[::8, ::8]).max())
    print(f"{m}: v {C.velocity(m, C.GX[::8, ::8], C.GZ[::8, ::8]).min():.2f}-{vmax:.2f} km/s, vspan {C.vspan_for(m)}",
          flush=True)
    for s in (0, 1, 2):
        t = time.time()
        net = C.train(m, s, steps=10000, log_every=0)
        C.save(net, f"{m}_s{s}")
        r = {"window": m, "seed": s, "vspan": C.vspan_for(m), "unedited": C.evaluate(net, m)}
        r["edited"] = C.evaluate(C.apply_edits(net, EDIT)[0], m)
        r["placebo"] = C.evaluate(C.apply_edits(net, PLACEBO)[0], m)
        more = C.train(m, s, steps=500, log_every=0, net=copy.deepcopy(net), lr=1e-3 / 20, gen_offset=5000)
        r["more_adam_500"] = C.evaluate(more, m)
        rl = C.train(m, s, steps=10000, log_every=0, recip_lam=1.0)
        C.save(rl, f"{m}_s{s}_reciploss")
        r["retrain_recip_loss"] = C.evaluate(rl, m)
        r["seconds"] = round(time.time() - t)
        C.log(OUT.name, r)
        rows.append(r)
        print(f"{m} seed {s}: " + "  ".join(f"{k} {r[k]['tt_rmse_ms']:.3f}" for k in ARMS) + f"   ({r['seconds']}s)",
              flush=True)
for k in ARMS:
    print(f"{k:20s} mean held-out RMSE {np.mean([r[k]['tt_rmse_ms'] for r in rows]):.3f} ms   "
          f"MAE {np.mean([r[k]['tt_mae_ms'] for r in rows]):.3f}")
for m in ("M1", "M2", "M3"):
    print(m, "  ".join(f"{k} {np.mean([r[k]['tt_rmse_ms'] for r in rows if r['window'] == m]):.3f}" for k in ARMS))
u, e = (np.mean([r[k]["tt_rmse_ms"] for r in rows]) for k in ("unedited", "edited"))
print("improved runs:", sum(r["edited"]["tt_rmse_ms"] < r["unedited"]["tt_rmse_ms"] for r in rows), "/", len(rows))
print("PRIMARY:", "PASS" if e < u else "FAIL", f"({u:.3f} -> {e:.3f} ms)")
