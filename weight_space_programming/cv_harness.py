"""Leave-one-family-out evaluation of TabPFN weight edits on 7 Volve wells (data/volve_7wells.csv).

Fixed before any result was seen:
  * Blind well: 15_9-F-5 (family F-5).  Scored once at the end by blind_test_7wells.py.
  * Design families: F-1 (F-1, F-1A, F-1B), F-11 (F-11A, F-11T2), F-10.  Three folds: TabPFN gets the
    other two design families as context (~3,000 rows) and predicts the held-out family (<= 2,500 rows).
  * An edit is kept only if it lowers RMSE in every fold.
  * Running the model costs a pass (budget below), logged in log/passes.jsonl with track "CV7".
"""
import json
import time

import numpy as np
import pandas as pd
import torch

import harness as H
import tabpfn_harness as T
from tabpfn import TabPFNRegressor

DATA = H.ROOT / "data" / "volve_7wells.csv"
DESIGN, BLIND = ["F-1", "F-11", "F-10"], "F-5"
TRACK, BUDGET = "CV7", 12
CTX_ROWS, TGT_ROWS = 3000, 2500


def bad_sonic(d):
    """Data-quality flag (added at the user's request after CV7 pass 7, applied to all wells by one rule):
    a 10 m interval is bad if its median DT is more than 10 us/ft FASTER than the density-neutron Wyllie
    estimate (the rows' own logs, no model).  Only 15_9-F-10 MD 5200-5260 m triggers it (misfit -11 to -22;
    there DT 62-64 with RHOB 2.22-2.30, NPHI 0.20).  Positive misfits (shales, slow) are normal and not flagged."""
    phi = 0.75 * d.NPHI + 0.25 * (2.65 - d.RHOB) / 1.65
    misfit = d.DT - (phi * 189 + (1 - phi) * 55.5)
    b = (d.DEPTH // 10) * 10
    med = misfit.groupby([d.WELL, b]).transform("median")
    return med < -10


def load(tvd=False, drop=(), flag_bad=False):
    """tvd=True appends true vertical depth ((TVD - 3000 m) / 300 m) as an input; drop removes input logs;
    flag_bad=True removes the rows flagged by bad_sonic (from context and target alike)."""
    d = pd.read_csv(DATA)
    if flag_bad:
        d = d[~bad_sonic(d)].reset_index(drop=True)
    d["LRT"] = np.log10(d["RT"])
    Z = (d[H.FEATURES].to_numpy(float) - H.MU) / H.SD
    Z = Z[:, [i for i, f in enumerate(H.FEATURES) if f not in drop]]
    if tvd:
        Z = np.column_stack([Z, (d["TVD"].to_numpy() - 3000.0) / 300.0])
    d["Z"] = list(Z)
    return d


def _sub(df, n):
    step = max(1, int(np.ceil(len(df) / n)))
    return df.iloc[::step]


def folds(d):
    for hold in DESIGN:
        ctx = _sub(d[d.FAMILY.isin([f for f in DESIGN if f != hold])], CTX_ROWS)
        tgt = _sub(d[d.FAMILY == hold], TGT_ROWS)
        yield hold, ctx, tgt


def _count(track=TRACK):
    p = H.LOG / "passes.jsonl"
    return 0 if not p.exists() else sum(1 for l in p.read_text().splitlines() if json.loads(l)["track"] == track)


def predict(ctx, tgt, edit_files, read=None, seed=0):
    m = TabPFNRegressor(device="cpu", random_state=seed).fit(np.stack(ctx.Z), ctx.DT.to_numpy())
    T.apply_edit_files(m, edit_files)
    net = T.net_of(m)
    mods = {"head_norm": net.heads.mlp_regression.norm, "logits": net.heads.output_projection}
    store, hooks = {k: [] for k in (read or [])}, []
    for k in read or []:
        hooks.append(mods[k].register_forward_hook(lambda mod, i, o, k=k: store[k].append(o.detach().float().clone())))
    p = m.predict(np.stack(tgt.Z))
    for h in hooks:
        h.remove()
    return p, {k: torch.cat(v, 0).numpy() for k, v in store.items()}


def run(edit_files, note="", read=None, tvd=False, drop=(), flag_bad=False, track=TRACK, budget=BUDGET, seed=0):
    n = _count(track) + 1
    if n > budget:
        raise RuntimeError(f"{track} budget {budget} spent")
    d = load(tvd, drop, flag_bad)
    res, preds, acts = {}, {}, {}
    for hold, ctx, tgt in folds(d):
        p, a = predict(ctx, tgt, edit_files, read, seed)
        rep = T.report(tgt.DT.to_numpy(), p, tgt[H.FEATURES].to_numpy(float))
        rep["per_well"] = {w: H.metrics(g.DT.to_numpy(), p[tgt.WELL.to_numpy() == w])
                           for w, g in tgt.groupby("WELL")}
        res[hold], preds[hold], acts[hold] = rep, p, a
    H._log("passes.jsonl", {"track": track, "pass": n, "budget": budget, "note": note, "time": time.time(),
                             "edits": [str(f) for f in edit_files], "flag_bad": flag_bad, "seed": seed,
                             "folds": {k: {m_: v[m_] for m_ in ("rmse", "mae", "r2", "bias")} for k, v in res.items()}})
    return res, preds, acts


def show(res):
    for k, r in res.items():
        wells = "  ".join(f"{w.replace('15_9-', '')} {v['rmse']:.2f}" for w, v in r["per_well"].items())
        print(f"hold out {k:5s} RMSE {r['rmse']:.3f}  R2 {r['r2']:.3f}  bias {r['bias']:+.2f}   ({wells})")
    print(f"mean RMSE over folds {np.mean([r['rmse'] for r in res.values()]):.3f}")
