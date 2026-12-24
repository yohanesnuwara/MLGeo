"""Design passes for the moonshot study (PLAN_moonshot.md).  Budget 8, logged in log/mpasses.jsonl.
    python mpasses.py "note" '<config JSON>'
config: {"net_kw": {...Tomo options...}, "prior": {"w": .., "decay": bool, "L": km or null}, "ft": {"steps": .., "lr": ..}}
Base recipe R5 (lam 100, 20000 steps, 6000 collocation points).  Design networks F, G, M8, M10 at seed 0, trained in
parallel (1 thread each).  Reports X0 (unedited), X1 (+ H3), Xft (H3 + fine-tune) and C3 for reference."""
import json
import multiprocessing as mp
import sys
import time

import numpy as np

BUDGET = 8
DESIGN = ("F", "G", "M8", "M10")
R5 = {"lam": 100, "steps": 20000, "n_col": 6000, "lr": 1e-3}


def base_ctx(model):
    import core as C
    import htools as H
    d = C.dataset(model)
    tr = np.isin(d["src"], C.TRAIN_SRC)
    lz, ldt = C.welllog(model)
    import vtools as T
    return {"log_z": lz, "log_dt": ldt, "picks": {"src": d["src"][tr], "rec": d["rec"], "picks": d["picks"][tr]},
            "CX": T.CX, "CZ": T.CZ, "DXC": T.DXC, "horizons": H.horizons(model)}


def prior_points(model, L=None):
    """(b): calibrated log along the horizons (no network, no tomography), on a 0.02 km grid inside the log's range."""
    import core as C
    import gtomo as G
    import htools as H
    import vtools as T
    ctx = base_ctx(model)
    s, _ = G.calibrate_nonet(ctx)
    vh, inside = H.log_along_horizons(ctx, s)
    sl = (slice(None, None, 2), slice(None, None, 2))
    m = inside[sl]
    px, pz, pv = T.CX[sl][m], T.CZ[sl][m], vh[sl][m]
    pw = np.exp(-np.abs(px - C.WELL_X) / L) if L else np.ones_like(px)
    return px, pz, pv, pw


def run_config(model, seed, cfg, tag, save_prefix=""):
    import core as C
    import hpasses as HP
    import wtools as W
    H3 = [C.ROOT / "edits_horizon" / "H3_tied_and_local.py"]
    kw = dict(R5)
    if cfg.get("net_kw"):
        kw["net_kw"] = cfg["net_kw"]
    if cfg.get("prior"):
        p = cfg["prior"]
        kw.update(prior=prior_points(model, p.get("L")), prior_w=p["w"], prior_decay=p.get("decay", False))
    t = time.time()
    net = C.train(model, seed, log_every=0, **kw)
    C.save(net, f"{save_prefix}{model}_s{seed}_{tag}")
    r = {"X0": W.wmetrics(net, model)}
    ctx = HP.make_ctx(net, model)
    e, _ = C.apply_edits(net, H3, ctx)
    r["X1"] = W.wmetrics(e, model)
    ft = cfg.get("ft") or {"steps": 2000, "lr": 1e-4}
    if ft["steps"]:
        fkw = {}
        if ft.get("prior_w"):                       # pass 8: prior kept on (small, constant) during the fine-tune
            fkw = {"prior": prior_points(model), "prior_w": ft["prior_w"]}
        f = C.train(model, seed, steps=ft["steps"], n_col=R5["n_col"], lam=ft.get("lam", R5["lam"]), lr=ft["lr"],
                    log_every=0, net=e, gen_offset=7000, **fkw)
        r["Xft"] = W.wmetrics(f, model)
    r["seconds"] = round(time.time() - t)
    return r


def job(args):
    model, cfg, tag = args
    import torch
    import core  # noqa: F401  (sets 4 threads on import: set 1 after)
    torch.set_num_threads(1)
    r = run_config(model, 0, cfg, tag)
    r["model"] = model
    return r


def c3_reference():
    import core as C
    import gtomo as G
    import wtools as W
    f = C.LOG / "c3_design_moonshot.json"
    if f.exists():
        return json.load(open(f))
    out = {}
    for m in DESIGN:
        Vs, _ = G.conventional(base_ctx(m))
        out[m] = W.wmetrics_grid(Vs["C3"], m)
    json.dump(out, open(f, "w"))
    return out


if __name__ == "__main__":
    import core as C
    LOGF = C.LOG / "mpasses.jsonl"
    note, cfg = sys.argv[1], json.loads(sys.argv[2])
    done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
    assert done < BUDGET, "pass budget used up"
    tag = f"MP{done + 1}"
    for m in DESIGN:
        C.dataset(m)
    c3 = c3_reference()
    with mp.get_context("spawn").Pool(4) as pool:
        rows = pool.map(job, [(m, cfg, tag) for m in DESIGN])
    for r in rows:
        print(f"  {tag} {r['model']}: " + "  ".join(f"{k} {r[k]['v_away']:.3f}/{r[k]['tt_fmm']:.2f}" for k in ("X0", "X1", "Xft") if k in r)
              + f"   C3 {c3[r['model']]['v_away']:.3f}/{c3[r['model']]['tt_fmm']:.2f}  ({r['seconds']}s)", flush=True)
    mean = lambda k, q: np.mean([r[k][q] for r in rows]) if k in rows[0] else float("nan")
    cv, ct = np.mean([c3[m]["v_away"] for m in DESIGN]), np.mean([c3[m]["tt_fmm"] for m in DESIGN])
    print(f"mpass {done + 1}/{BUDGET} {cfg}\n   means: " + "  ".join(f"{k} {mean(k, 'v_away'):.3f}/{mean(k, 'tt_fmm'):.2f}" for k in ("X0", "X1", "Xft"))
          + f"   C3 {cv:.3f}/{ct:.2f}", flush=True)
    C.log(LOGF.name, {"pass": done + 1, "tag": tag, "note": note, "config": cfg, "runs": rows, "c3": c3, "time": time.time()})
