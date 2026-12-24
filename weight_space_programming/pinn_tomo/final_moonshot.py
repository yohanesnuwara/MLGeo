"""Blind test of the moonshot study (PLAN_moonshot.md).  Run once: refuses when log/final_moonshot.jsonl exists.
Windows N1-N3 (3D elastic Marmousi, never opened) x seeds 0-2.  Arms: S0/S1 (R5, unedited / + H3), P* (pass 5,
unedited), E* (pass 8: H3 + joint fine-tune), C1-C4 (conventional, frozen).  The PINN arms use mpasses.run_config, so
the code path is the design one.  One job per (window, seed, PINN family), 4 workers at 1 thread each."""
import multiprocessing as mp
import time

import numpy as np

OUT_NAME = "final_moonshot.jsonl"
BLIND = ("N1", "N2", "N3")
CFG = {"S": {"ft": {"steps": 0}},                                                        # R5: gives S0, S1
       "P": {"prior": {"w": 0.1, "decay": False}, "ft": {"steps": 0}},                   # P* = its X0
       "E": {"prior": {"w": 1.0, "decay": True},                                         # E* = its Xft
             "ft": {"steps": 8000, "lr": 3e-4, "prior_w": 0.03, "lam": 300}}}
ARMS = ("S0", "S1", "P*", "E*", "C1", "C2", "C3", "C4")


def job(args):
    m, s, fam = args
    import torch
    import core  # noqa: F401
    import mpasses as MP
    torch.set_num_threads(1)
    if fam == "C":
        import gtomo as G
        import wtools as W
        t = time.time()
        Vs, info = G.conventional(MP.base_ctx(m))
        return (m, s, fam, {**{k: W.wmetrics_grid(V, m) for k, V in Vs.items()}, "conv_info": info,
                            "seconds": round(time.time() - t)})
    return (m, s, fam, MP.run_config(m, s, CFG[fam], f"blind{fam}"))


if __name__ == "__main__":
    import core as C
    OUT = C.LOG / OUT_NAME
    assert not OUT.exists(), "moonshot blind test already run"
    for m in BLIND:
        C.dataset(m)
    jobs = [(m, 0, "C") for m in BLIND] + [(m, s, f) for f in ("E", "P", "S") for m in BLIND for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(4) as pool:
        out = pool.map(job, jobs)
    got = {(m, s, f): r for m, s, f, r in out}
    rows = []
    for m in BLIND:
        conv = got[(m, 0, "C")]
        for s in (0, 1, 2):
            S, P, E = got[(m, s, "S")], got[(m, s, "P")], got[(m, s, "E")]
            r = {"model": m, "seed": s, "S0": S["X0"], "S1": S["X1"], "P*": P["X0"], "E*": E["Xft"],
                 "E_unedited": E["X0"], "E_H3": E["X1"], **{k: conv[k] for k in ("C1", "C2", "C3", "C4")},
                 "conv_info": conv["conv_info"], "seconds": {"S": S["seconds"], "P": P["seconds"], "E": E["seconds"]}}
            C.log(OUT.name, r)
            rows.append(r)
            print(f"{m} seed {s}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ARMS), flush=True)
    mean = lambda k, q: np.mean([r[k][q] for r in rows])
    print("arm: mean v_away (km/s) / tt_fmm (ms)")
    for k in ARMS:
        print(f"{k:3s} {mean(k, 'v_away'):.4f}  {mean(k, 'tt_fmm'):.3f}")
    for m in BLIND:
        print(m, "  ".join(f"{k} {np.mean([r[k]['v_away'] for r in rows if r['model'] == m]):.3f}/"
                          f"{np.mean([r[k]['tt_fmm'] for r in rows if r['model'] == m]):.2f}" for k in ARMS))
    best = min(("C1", "C2", "C3", "C4"), key=lambda k: mean(k, "v_away"))
    bv, bt = mean(best, "v_away"), mean(best, "tt_fmm")
    pv, pt, ev, et = mean("P*", "v_away"), mean("P*", "tt_fmm"), mean("E*", "v_away"), mean("E*", "tt_fmm")
    print(f"best conventional: {best} {bv:.4f}/{bt:.3f}")
    print("PARITY:", "PASS" if pv <= 1.05 * bv and pt <= 1.10 * bt else "FAIL",
          f"(P* v {pv:.4f} vs limit {1.05 * bv:.4f}; tt {pt:.3f} vs limit {1.10 * bt:.3f})")
    print("MOONSHOT:", "PASS" if ev < bv and et <= 1.02 * bt else "FAIL",
          f"(E* v {ev:.4f} vs {bv:.4f}; tt {et:.3f} vs limit {1.02 * bt:.3f})")
    print(f"E* vs P*: v {ev:.4f} vs {pv:.4f}; tt {et:.3f} vs {pt:.3f};  P* vs S0: v {pv:.4f} vs {mean('S0', 'v_away'):.4f}")
    print(f"{best} better than E* on both metrics:",
          sum(r[best]["v_away"] < r["E*"]["v_away"] and r[best]["tt_fmm"] < r["E*"]["tt_fmm"] for r in rows), "/ 9")
