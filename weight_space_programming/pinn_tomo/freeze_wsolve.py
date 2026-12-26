"""Freeze PLAN_weightsolve.md by its registered rule (design passes only, log/wspasses.jsonl):
among eligible passes, the lowest mean v_away among those with mean tt_fmm <= 1.02 x C3's mean; if none qualifies,
the eligible pass with the lowest v_away/v_away(C3) + tt_fmm/tt_fmm(C3).  Nothing eligible: no edit, no blind test.
Writes log/wsolve_frozen.json.  Refuses if it exists."""
import json
import time

import core as C

f = C.LOG / "wsolve_frozen.json"
assert not f.exists(), "already frozen"
hist = [json.loads(x) for x in open(C.LOG / "wspasses.jsonl")]
el = [h for h in hist if h["summary"]["eligible"]]
assert el, "no eligible pass: the result is 'no weight edit found' and the blind test is not run"
ok = [h for h in el if h["summary"]["W"][1] <= 1.02 * h["summary"]["C3"][1]]
if ok:
    best, how = min(ok, key=lambda h: h["summary"]["W"][0]), "lowest v_away with tt <= 1.02 x C3"
else:
    best = min(el, key=lambda h: h["summary"]["W"][0] / h["summary"]["C3"][0] + h["summary"]["W"][1] / h["summary"]["C3"][1])
    how = "lowest v/vC3 + tt/ttC3 (no pass within 1.02 x C3 tt)"
rel = best["edit"].split("pinn_tomo/")[-1]
json.dump({"pass": best["pass"], "edit": rel, "rule": how, "summary": best["summary"], "passes": len(hist),
           "time": time.time()}, open(f, "w"), default=float)
print("frozen: pass", best["pass"], rel, "|", how, "| W", [round(x, 3) for x in best["summary"]["W"]])
