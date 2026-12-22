"""Blind test of the stronger PINN recipe (PLAN_strongpinn.md).  Run once: refuses when log/final_strongpinn.jsonl
exists.  F, G, M10 x seeds 0-2.  Arms: P0/P1 (baseline recipe, unedited / + H3), S0/S1 (frozen stronger recipe R5,
unedited / + H3), C1-C4 (conventional, frozen in PLAN_conventional.md).  Seeds train in parallel, 1 thread each."""
import multiprocessing as mp
import time

import numpy as np

OUT_NAME = "final_strongpinn.jsonl"
STRONG = {"lam": 100, "steps": 20000, "n_col": 6000, "lr": 1e-3}       # frozen recipe R5
BLIND = ("F", "G", "M10")
ARMS = ("P0", "P1", "S0", "S1", "C1", "C2", "C3", "C4")


def job(args):
    m, s = args
    import torch
    import core as C
    import hpasses as HP
    import wtools as W
    torch.set_num_threads(1)
    H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
    t = time.time()
    r = {"model": m, "seed": s}
    for tag, kw in (("P", {"steps": 10000}), ("S", STRONG)):
        net = C.train(m, s, log_every=0, **kw)
        C.save(net, f"{m}_s{s}" + ("" if tag == "P" else "_strong"))
        r[tag + "0"] = W.wmetrics(net, m)
        ctx = HP.make_ctx(net, m)
        e, _ = C.apply_edits(net, H3, ctx)
        r[tag + "1"], r[tag + "1_info"] = W.wmetrics(e, m), ctx.get("info", {})
    r["seconds"] = round(time.time() - t)
    return r


if __name__ == "__main__":
    import core as C
    import gtomo as G
    import hpasses as HP
    import wtools as W
    OUT = C.LOG / OUT_NAME
    assert not OUT.exists(), "stronger-PINN blind test already run"
    for m in BLIND:
        C.dataset(m)                                      # generate picks once, before the workers start
    with mp.get_context("spawn").Pool(3) as pool:
        res = pool.map(job, [(m, s) for m in BLIND for s in (0, 1, 2)])
    conv = {}
    for m in BLIND:
        cctx = HP.make_ctx(C.load(f"{m}_s0"), m)
        cctx.pop("coverage")
        Vs, info = G.conventional(cctx)
        conv[m] = ({k: W.wmetrics_grid(V, m) for k, V in Vs.items()}, info)
    rows = []
    for r in res:
        r.update(conv[r["model"]][0])
        r["conv_info"] = conv[r["model"]][1]
        C.log(OUT.name, r)
        rows.append(r)
        print(f"{r['model']} seed {r['seed']}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS)
              + f"  ({r['seconds']}s)", flush=True)
    print("arm: mean v_away (km/s) / tt_fmm (ms)")
    for k in ARMS:
        print(f"{k}  {np.mean([r[k]['v_away'] for r in rows]):.4f}  {np.mean([r[k]['tt_fmm'] for r in rows]):.3f}")
    for m in BLIND:
        print(m, "  ".join(f"{k} {np.mean([r[k]['v_away'] for r in rows if r['model'] == m]):.3f}/"
                          f"{np.mean([r[k]['tt_fmm'] for r in rows if r['model'] == m]):.2f}" for k in ARMS))
    mean = lambda k, q: np.mean([r[k][q] for r in rows])
    print("S1 better than S0 on v_away:", sum(r["S1"]["v_away"] < r["S0"]["v_away"] for r in rows), "/ 9")
    ok1 = mean("S1", "v_away") < mean("S0", "v_away") and mean("S1", "tt_fmm") <= 1.02 * mean("S0", "tt_fmm")
    print("PRIMARY (edit helps the stronger PINN):", "PASS" if ok1 else "FAIL",
          f"(v_away {mean('S0', 'v_away'):.4f} -> {mean('S1', 'v_away'):.4f}; tt {mean('S0', 'tt_fmm'):.3f} -> {mean('S1', 'tt_fmm'):.3f})")
    best = min(("C1", "C2", "C3", "C4"), key=lambda k: mean(k, "v_away"))
    ok2 = mean("S1", "v_away") < mean(best, "v_away") and mean("S1", "tt_fmm") <= 1.02 * mean(best, "tt_fmm")
    print(f"CO-PRIMARY (S1 outperforms best conventional, {best}):", "PASS" if ok2 else "FAIL",
          f"(v_away {mean('S1', 'v_away'):.4f} vs {mean(best, 'v_away'):.4f}; tt {mean('S1', 'tt_fmm'):.3f} vs {mean(best, 'tt_fmm'):.3f})")
    print("C3 better than S1 on both metrics:",
          sum(r["C3"]["v_away"] < r["S1"]["v_away"] and r["C3"]["tt_fmm"] < r["S1"]["tt_fmm"] for r in rows), "/ 9")
