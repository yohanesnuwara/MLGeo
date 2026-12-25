"""Blind test of PLAN_weightsolve.md.  Run once: refuses when log/final_wsolve.jsonl exists.
Windows N10-N12 (3D elastic Marmousi, never opened) x seeds 0-2, networks trained by train_wsolve_blind.py (R5).
Arms: S0 (unedited), W* (the frozen edit, log/wsolve_frozen.json), R* (W* on an untrained network of the same shape),
C1-C4 (conventional, frozen).  The edit path is wspasses.run_one, the design one.  4 workers at 1 thread each."""
import json
import multiprocessing as mp

import numpy as np

OUT_NAME = "final_wsolve.jsonl"
BLIND = ("N10", "N11", "N12")
CONV = ("C1", "C2", "C3", "C4")


def job(args):
    m, s, what, edit = args
    import torch
    import core as C
    torch.set_num_threads(1)
    if what == "C":
        import gtomo as G
        import mpasses as MP
        import wtools as W
        Vs, info = G.conventional(MP.base_ctx(m))
        return m, s, what, {**{k: W.wmetrics_grid(V, m) for k, V in Vs.items()}, "conv_info": info}
    import wspasses as WP
    return m, s, what, WP.run_one(m, s, f"{m}_s{s}_wsblind", edit)


if __name__ == "__main__":
    import core as C
    OUT = C.LOG / OUT_NAME
    assert not OUT.exists(), "weight-solve blind test already run"
    frozen = json.load(open(C.LOG / "wsolve_frozen.json"))
    edit = str(C.ROOT / frozen["edit"])
    for m in BLIND:
        for s in (0, 1, 2):
            assert (C.NETS / f"{m}_s{s}_wsblind.pt").exists(), "blind networks not trained"
    jobs = [(m, 0, "C", None) for m in BLIND] + [(m, s, "W", edit) for m in BLIND for s in (0, 1, 2)]
    with mp.get_context("spawn").Pool(4) as pool:
        out = pool.map(job, jobs)
    got = {(m, s, w): r for m, s, w, r in out}
    rows = []
    for m in BLIND:
        conv = got[(m, 0, "C")]
        for s in (0, 1, 2):
            r = got[(m, s, "W")]
            row = {"model": m, "seed": s, "S0": r["S0"], "W*": r["W"], "R*": r["R"], "R0": r["R0"],
                   **{k: conv[k] for k in CONV}, "conv_info": conv["conv_info"], "info": r["info"], "R_info": r["R_info"],
                   "frozen": frozen}
            C.log(OUT.name, row)
            rows.append(row)
    arms = ("S0", "W*", "R*") + CONV
    mean = lambda k, q: float(np.mean([r[k][q] for r in rows]))
    for r in rows:
        print(f"{r['model']} seed {r['seed']}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in arms), flush=True)
    print("arm: mean v_away (km/s) / tt_fmm (ms)")
    for k in arms:
        print(f"{k:3s} {mean(k, 'v_away'):.4f}  {mean(k, 'tt_fmm'):.3f}")
    for m in BLIND:
        sub = [r for r in rows if r["model"] == m]
        print(m, "  ".join(f"{k} {np.mean([r[k]['v_away'] for r in sub]):.3f}/{np.mean([r[k]['tt_fmm'] for r in sub]):.2f}" for k in arms))
    wv, wt, sv, st = mean("W*", "v_away"), mean("W*", "tt_fmm"), mean("S0", "v_away"), mean("S0", "tt_fmm")
    rv, rt = mean("R*", "v_away"), mean("R*", "tt_fmm")
    best = min(CONV, key=lambda k: mean(k, "v_away"))
    bv, bt = mean(best, "v_away"), mean(best, "tt_fmm")
    print("EDIT:", "PASS" if wv < sv and wt <= st else "FAIL", f"(W* {wv:.4f}/{wt:.3f} vs S0 {sv:.4f}/{st:.3f})")
    print("MOONSHOT-W:", "PASS" if wv < bv and wt <= 1.02 * bt else "FAIL",
          f"(best conventional {best} {bv:.4f}/{bt:.3f}; W* {wv:.4f}/{wt:.3f}, tt limit {1.02 * bt:.3f})")
    print("STRONG:", "PASS" if all(wv < mean(k, "v_away") and wt < mean(k, "tt_fmm") for k in CONV) else "FAIL")
    print("NETWORK MATTERS:", "PASS" if wv < rv and wt < rt else "FAIL", f"(R* {rv:.4f}/{rt:.3f})")
    print("per network, W* better than S0 on v_away:", sum(r["W*"]["v_away"] < r["S0"]["v_away"] for r in rows), "/ 9")
