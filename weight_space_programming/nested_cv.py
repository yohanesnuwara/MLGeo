"""Nested test of the TabPFN editing *procedure*, so that no well scores an edit that was chosen on it.

Fixed before running (after track E and the F-5 blind test, at the user's request to find a fair way to test):
  * Four families: F-1, F-11, F-10, F-5 (bad-sonic rows removed, same 6 inputs for every model).
  * Outer loop: each family in turn is the TEST family.  The other three are the context.
  * Inner loop (uses only the three context families): each of them in turn is held out, the other two are the
    context; every candidate edit is scored there.  The candidate with the lowest mean inner RMSE is chosen.
    "No edit" is one of the candidates, so the procedure may decide not to edit.
  * The chosen edit and the unedited model then predict the test family, with all three context families.
  * Candidates (the edit families from track E; strengths limited to what track E tried):
      none | n_eff K=3, ICL 12-23 | n_eff K=10, ICL 12-23 | E3 | E3 + n_eff K=3, ICL 12-23 | E3 + n_eff K=10, ICL 12-23
  * Reported: outer RMSE and MAE of edited vs unedited for all four test families.  The hypothesis is supported
    if the procedure lowers RMSE on average over the four test families and on at least three of them.
  * Caveat: the candidate list was drawn up after track E (design folds) and after one look at F-5.
Results: log/nested.jsonl.  random_state 0 throughout.
"""
import json
import time
from pathlib import Path

import numpy as np

import cv_harness as C
import harness as H

E = H.ROOT / "edits_tabpfn"
CANDS = {
    "none": [],
    "neff3_late": [E / "E_neff_k3_late.py"],
    "neff10_late": [E / "E_neff_k10_L1224.py"],
    "E3": [E / "E3_linear_z_off.py"],
    "E3+neff3_late": [E / "E3_linear_z_off.py", E / "E_neff_k3_late.py"],
    "E3+neff10_late": [E / "E3_linear_z_off.py", E / "E_neff_k10_L1224.py"],
}
FAMS = ["F-1", "F-11", "F-10", "F-5"]
OUT = H.LOG / "nested.jsonl"


def score(d, ctx_fams, tgt_fam, edits):
    ctx = C._sub(d[d.FAMILY.isin(ctx_fams)], C.CTX_ROWS)
    tgt = C._sub(d[d.FAMILY == tgt_fam], C.TGT_ROWS)
    p, _ = C.predict(ctx, tgt, edits)
    return H.metrics(tgt.DT.to_numpy(), p)


def cached(key, fn):
    done = {}
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            r = json.loads(l)
            done[r["key"]] = r["m"]
    if key in done:
        return done[key]
    m = fn()
    H._log(OUT.name, {"key": key, "m": m, "time": time.time()})
    return m


if __name__ == "__main__":
    d = C.load(flag_bad=True)
    summary = []
    for test in FAMS:
        ctx3 = [f for f in FAMS if f != test]
        inner = {}
        for name, ed in CANDS.items():
            ms = [cached(f"inner|{'+'.join(sorted(set(ctx3) - {h}))}|{h}|{name}",
                         lambda h=h, ed=ed: score(d, [f for f in ctx3 if f != h], h, ed)) for h in ctx3]
            inner[name] = float(np.mean([m["rmse"] for m in ms]))
        chosen = min(inner, key=lambda k: (inner[k], k != "none"))
        u = cached(f"outer|{test}|none", lambda: score(d, ctx3, test, []))
        e = cached(f"outer|{test}|{chosen}", lambda: score(d, ctx3, test, CANDS[chosen]))
        summary.append({"test": test, "chosen": chosen, "inner_rmse": inner, "unedited": u, "edited": e})
        print(f"test {test:5s} chosen {chosen:15s}  RMSE {u['rmse']:.3f} -> {e['rmse']:.3f}   MAE {u['mae']:.3f} -> {e['mae']:.3f}", flush=True)
    H._log(OUT.name, {"key": "summary", "m": summary, "time": time.time()})
    du = [s["edited"]["rmse"] - s["unedited"]["rmse"] for s in summary]
    dm = [s["edited"]["mae"] - s["unedited"]["mae"] for s in summary]
    print(f"mean change RMSE {np.mean(du):+.3f}  MAE {np.mean(dm):+.3f};  RMSE better on {sum(x < 0 for x in du)}/4 test families")
