"""Blind comparison of PINN (+ frozen H3) against conventional methods (PLAN_conventional.md).  Run once: refuses
when log/final_conventional.jsonl exists.  Blind: E, M8, M9 (PINN seeds 0-2).  Secondary, disclosed as seen: D, M6, M7
(saved PINNs).  Conventional methods (C1-C4) use only the training picks, log and horizons: computed once per geology."""
import time

import numpy as np

import core as C
import gtomo as G
import hpasses as HP
import wtools as W

OUT = C.LOG / "final_conventional.jsonl"
assert not OUT.exists(), "conventional comparison already run"
H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
CONV = ("C1", "C2", "C3", "C4")
ARMS = ("P0", "P1") + CONV


def conv_metrics(net, m):
    cctx = HP.make_ctx(net, m)
    cctx.pop("coverage")
    Vs, info = G.conventional(cctx)
    return {k: W.wmetrics_grid(V, m) for k, V in Vs.items()}, info


rows = []
for blind, models in ((True, ("E", "M8", "M9")), (False, ("D", "M6", "M7"))):
    for m in models:
        print(f"{m}: vspan {C.vspan_for(m)}  blind={blind}", flush=True)
        conv = info = None
        for s in (0, 1, 2):
            t = time.time()
            if blind:
                net = C.train(m, s, steps=10000, log_every=0)
                C.save(net, f"{m}_s{s}")
            else:
                net = C.load(f"{m}_s{s}")
            r = {"model": m, "seed": s, "blind": blind, "P0": W.wmetrics(net, m)}
            ctx = HP.make_ctx(net, m)
            e, _ = C.apply_edits(net, H3, ctx)
            r["P1"] = W.wmetrics(e, m)
            if conv is None:
                conv, info = conv_metrics(net, m)
            r.update(conv)
            r["conv_info"] = info
            r["seconds"] = round(time.time() - t)
            C.log(OUT.name, r)
            rows.append(r)
            print(f"{m} seed {s}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS)
                  + f"   {info}  ({r['seconds']}s)", flush=True)


def summary(rr, tag):
    print(f"--- {tag}: mean v_away (km/s) / tt_fmm (ms)")
    for k in ARMS:
        print(f"{k}  {np.mean([r[k]['v_away'] for r in rr]):.4f}  {np.mean([r[k]['tt_fmm'] for r in rr]):.3f}")
    best = min(CONV, key=lambda k: np.mean([r[k]["v_away"] for r in rr]))
    pv, bv = (np.mean([r[k]["v_away"] for r in rr]) for k in ("P1", best))
    pt, bt = (np.mean([r[k]["tt_fmm"] for r in rr]) for k in ("P1", best))
    for k in CONV:
        dom = sum(r[k]["v_away"] < r["P1"]["v_away"] and r[k]["tt_fmm"] < r["P1"]["tt_fmm"] for r in rr)
        print(f"  {k} better than P1 on both metrics: {dom}/{len(rr)} runs")
    print(f"  P0 vs C2: v_away {np.mean([r['P0']['v_away'] for r in rr]):.4f} vs {np.mean([r['C2']['v_away'] for r in rr]):.4f};"
          f" tt {np.mean([r['P0']['tt_fmm'] for r in rr]):.3f} vs {np.mean([r['C2']['tt_fmm'] for r in rr]):.3f}")
    ok = pv < bv and pt <= 1.02 * bt
    print(f"  {'PRIMARY' if tag == 'BLIND' else 'secondary'}: P1 outperforms best conventional ({best})? "
          f"{'PASS' if ok else 'FAIL'}  (v_away {pv:.4f} vs {bv:.4f}; tt_fmm {pt:.3f} vs {bt:.3f})")


summary([r for r in rows if r["blind"]], "BLIND")
summary([r for r in rows if not r["blind"]], "SEEN (D, M6, M7)")
