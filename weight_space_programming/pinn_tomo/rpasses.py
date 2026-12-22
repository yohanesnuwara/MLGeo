"""Recipe search for the stronger PINN (PLAN_strongpinn.md).  Budget 6 recipes, logged in log/rpasses.jsonl.
    python rpasses.py "note" '{"lam": 10}' ['{"lam": 30}' ...]       one logged pass per recipe (JSON train kwargs)
Trains A, C, M4, M5 at seed 0 (4 processes, 1 thread each) and prints ONLY truth-free numbers: tt_train_fmm (RMS
misfit to the noisy TRAINING picks of fast-marching times through the network's velocity), the PINN's own training
data RMS, and run time.  No velocity error, no held-out metric."""
import json
import multiprocessing as mp
import sys
import time

import numpy as np

BUDGET = 6
DESIGN = ("A", "C", "M4", "M5")
BASE = {"steps": 10000, "n_col": 2000, "lam": 1.0, "lr": 1e-3}


def tt_train_fmm(V, model):
    import core as C
    import vtools as T
    d = C.dataset(model)
    errs = []
    for i, s in enumerate(d["src"]):
        if s not in C.TRAIN_SRC:
            continue
        TT = T.fmm(V, s, 0.0)
        for j, r in enumerate(C.REC):
            if abs(r[0] - s) < 1e-9 and r[1] == 0:
                continue
            errs.append(TT[int(round(r[1] / T.DXC)), int(round(r[0] / T.DXC))] - d["picks"][i, j])
    return float(1000 * np.sqrt(np.mean(np.square(errs))))


def job(args):
    model, recipe, tag = args
    import torch
    import core as C               # core sets 4 threads on import: set 1 AFTER importing it (4 workers on 4 CPUs)
    import vtools as T
    torch.set_num_threads(1)
    t = time.time()
    net = C.train(model, 0, log_every=0, **recipe)
    C.save(net, f"{model}_s0_{tag}")
    tab = torch.tensor(C.picks_table(C.dataset(model), C.TRAIN_SRC))
    with torch.no_grad():
        dr = float(1000 * torch.sqrt(((net.T(tab[:, 0], tab[:, 1], tab[:, 2]) - tab[:, 3]) ** 2).mean()))
    return {"model": model, "tt_train_fmm": tt_train_fmm(T.vgrid(net), model), "pinn_data_rms_ms": dr,
            "seconds": round(time.time() - t)}


if __name__ == "__main__":
    import core as C
    LOGF = C.LOG / "rpasses.jsonl"
    note, recipes = sys.argv[1], [json.loads(a) for a in sys.argv[2:]]
    for rec in recipes:
        done = sum(1 for _ in open(LOGF)) if LOGF.exists() else 0
        assert done < BUDGET, "recipe budget used up"
        recipe = {**BASE, **rec}
        tag = f"R{done + 1}"
        with mp.get_context("spawn").Pool(4) as pool:
            rows = pool.map(job, [(m, recipe, tag) for m in DESIGN])
        for r in rows:
            print(f"  {tag} {r['model']}: tt_train_fmm {r['tt_train_fmm']:.2f} ms  pinn data rms {r['pinn_data_rms_ms']:.2f} ms"
                  f"  ({r['seconds']}s)", flush=True)
        m = np.mean([r["tt_train_fmm"] for r in rows])
        print(f"rpass {done + 1}/{BUDGET} {recipe}: mean tt_train_fmm {m:.3f} ms", flush=True)
        C.log(LOGF.name, {"pass": done + 1, "tag": tag, "note": note, "recipe": recipe, "runs": rows, "time": time.time()})
