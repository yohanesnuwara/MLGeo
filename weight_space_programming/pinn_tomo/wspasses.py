"""Design passes for PLAN_weightsolve.md.  Budget 8, logged in log/wspasses.jsonl.
    python wspasses.py "note" edits_wsolve/W?.py
13 design networks: N1-N3 x seeds 0-2 (*_blindS) and F, G, M8, M10 seed 0 (*_MP1).  For each: unedited (S0), edited
(W) and the same edit on an untrained network of the same shape (R, random weights, seed 10000 + seed).
References: C1-C4 (N1-N3 from log/final_moonshot.jsonl; F, G, M8, M10 computed once, log/conv_design_wsolve.json).
4 workers at 1 thread each (passes 1-2: 2 workers, while the blind networks trained)."""
import json
import multiprocessing as mp
import sys
import time

import numpy as np

BUDGET = 8
NETS = [(m, s, f"{m}_s{s}_blindS") for m in ("N1", "N2", "N3") for s in (0, 1, 2)] + \
       [(m, 0, f"{m}_s0_MP1") for m in ("F", "G", "M8", "M10")]


def random_net(net, seed):
    import torch
    import core as C
    torch.manual_seed(10000 + seed)
    return C.Tomo(float(net.vspan))


def run_one(m, s, name, edit, with_random=True):
    import core as C
    import hpasses as HP
    import wtools as W
    t = time.time()
    base = C.load(name)
    r = {"model": m, "seed": s, "net": name, "S0": W.wmetrics(base, m)}
    ctx = HP.make_ctx(base, m)
    e, changed = C.apply_edits(base, [edit], ctx)
    r.update(W=W.wmetrics(e, m), changed=len(changed), info=ctx.get("info", {}))
    if with_random:
        rn = random_net(base, s)
        rctx = HP.make_ctx(rn, m)
        er, _ = C.apply_edits(rn, [edit], rctx)
        r.update(R0=W.wmetrics(rn, m), R=W.wmetrics(er, m), R_info=rctx.get("info", {}))
    r["seconds"] = round(time.time() - t)
    return r


def job(args):
    import torch
    import core  # noqa: F401
    torch.set_num_threads(1)
    return run_one(*args)


def conventional_refs():
    import core as C
    import gtomo as G
    import mpasses as MP
    import wtools as W
    out = {}
    for l in open(C.LOG / "final_moonshot.jsonl"):
        r = json.loads(l)
        out[r["model"]] = {k: r[k] for k in ("C1", "C2", "C3", "C4")}
    f = C.LOG / "conv_design_wsolve.json"
    if f.exists():
        out.update(json.load(open(f)))
    else:
        new = {}
        for m in ("F", "G", "M8", "M10"):
            Vs, _ = G.conventional(MP.base_ctx(m))
            new[m] = {k: W.wmetrics_grid(V, m) for k, V in Vs.items()}
        json.dump(new, open(f, "w"))
        out.update(new)
    return out


def summary(rows, conv):
    mean = lambda k, q: float(np.mean([r[k][q] for r in rows]))
    cm = lambda k, q: float(np.mean([conv[r["model"]][k][q] for r in rows]))
    d = np.array([r["W"]["v_away"] - r["S0"]["v_away"] for r in rows])
    out = {"S0": [mean("S0", "v_away"), mean("S0", "tt_fmm")], "W": [mean("W", "v_away"), mean("W", "tt_fmm")],
           "mean_dv": float(d.mean()), "worst_dv": float(d.max()),
           **{k: [cm(k, "v_away"), cm(k, "tt_fmm")] for k in ("C1", "C2", "C3", "C4")}}
    if "R" in rows[0]:
        out["R"] = [mean("R", "v_away"), mean("R", "tt_fmm")]
    out["eligible"] = bool(out["mean_dv"] < -0.005 and out["worst_dv"] <= 0.01 and out["W"][1] <= out["S0"][1])
    return out


if __name__ == "__main__":
    import core as C
    LOGF = C.LOG / "wspasses.jsonl"
    note, edit = sys.argv[1], str(C.ROOT / sys.argv[2])
    done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
    assert done < BUDGET, "pass budget used up"
    conv = conventional_refs()
    with mp.get_context("spawn").Pool(4) as pool:
        rows = []
        for r in pool.imap_unordered(job, [(m, s, n, edit) for m, s, n in NETS]):
            rows.append(r)
            print(f"  {r['net']:14s} S0 {r['S0']['v_away']:.3f}/{r['S0']['tt_fmm']:.2f}  W {r['W']['v_away']:.3f}/{r['W']['tt_fmm']:.2f}"
                  f"  R {r['R']['v_away']:.3f}/{r['R']['tt_fmm']:.2f}  C3 {conv[r['model']]['C3']['v_away']:.3f}/{conv[r['model']]['C3']['tt_fmm']:.2f}"
                  f"  {r['info']}  ({r['seconds']}s)", flush=True)
    sm = summary(rows, conv)
    print(f"wspass {done + 1}/{BUDGET}: " + "  ".join(f"{k} {v[0]:.3f}/{v[1]:.2f}" for k, v in sm.items() if isinstance(v, list))
          + f"  mean dv {sm['mean_dv']:+.4f} worst {sm['worst_dv']:+.4f}  -> {'ELIGIBLE' if sm['eligible'] else 'not eligible'}", flush=True)
    C.log(LOGF.name, {"pass": done + 1, "note": note, "edit": sys.argv[2], "runs": rows, "summary": sm, "time": time.time()})
