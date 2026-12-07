"""Track T: edit the weights of the pretrained TabPFN v3.5 regressor (219M weights) without training.

Same split as harness.py.  Context ("training rows" TabPFN learns from in-context) = 15_9-F-11A, every 4th
sample (0.4 m, 2,801 rows).  Practice = 15_9-F-1B.  Blind test = 15_9-F-1A, scored once at the end.

Rules (after Experiment 8 of RikiyaT/lm_understand-logs):
  * An edit is a python file defining  edit(get, set, acts)  that reads weights with get(name), may use
    activation statistics from earlier reads (acts), and writes tensors with set(name, tensor).
  * Forbidden in edit files (checked by text scan, and self-policed): autograd / backward passes,
    optimizers, any .fit(), least-squares or other solvers on the targets, and multiplying a whole tensor
    by a constant.
  * Running the model costs a pass (budget below), whether it is a prediction or an activation read.
    Every pass is logged in log/passes.jsonl with track "T".
"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

import harness as H

os.environ.setdefault("HF_TOKEN", "proxy-injected")
os.environ.setdefault("TABPFN_TOKEN", "proxy-injected")
from tabpfn import TabPFNRegressor  # noqa: E402

TRACK, BUDGET = "T", 20
EDITS = H.ROOT / "edits_tabpfn"
FORBIDDEN = [r"\.backward\(", r"autograd", r"torch\.optim", r"\.fit\(", r"lstsq", r"requires_grad_?\(\s*True",
             r"\bsolve\(", r"pinv\(", r"sklearn", r"scipy\.optimize"]


def regressor():
    W = H.load_wells()
    tr = W[H.TRAIN_WELL]
    idx = np.arange(0, len(tr["y"]), 4)
    m = TabPFNRegressor(device="cpu", random_state=0)
    m.fit(tr["Z"][idx], tr["y"][idx])
    return m, W


def net_of(m):
    return m.models_[0]


def apply_edit_files(m, files, acts=None):
    """Run the edit files in order on the live model.  Returns the number of tensors changed."""
    net = net_of(m)
    params = dict(net.named_parameters())
    changed = {}

    def get(name):
        return params[name].detach().clone()

    def set_(name, t):
        p = params[name]
        t = torch.as_tensor(t, dtype=p.dtype).reshape(p.shape)
        with torch.no_grad():
            p.copy_(t)
        changed[name] = True

    for f in files:
        src = Path(f).read_text()
        code = "\n".join(l.split("#", 1)[0] for l in src.splitlines())
        for pat in FORBIDDEN:
            if re.search(pat, code):
                raise ValueError(f"{f}: forbidden construct {pat}")
        ns = {"np": np, "torch": torch, "__file__": str(Path(f).resolve())}
        exec(compile(src, str(f), "exec"), ns)
        with torch.no_grad():
            ns["edit"](get, set_, acts or {})
    return len(changed)


def _count():
    p = H.LOG / "passes.jsonl"
    return 0 if not p.exists() else sum(1 for l in p.read_text().splitlines() if json.loads(l)["track"] == TRACK)


def _spend(note, kind):
    used = _count()
    if used >= BUDGET:
        raise RuntimeError(f"track {TRACK}: pass budget {BUDGET} spent")
    return used + 1


def report(y, p, X):
    r = p - y
    rep = H.metrics(y, p)
    bins = {}
    for j, f in enumerate(H.FEATURES):
        q = np.quantile(X[:, j], np.linspace(0, 1, 7))
        idx = np.clip(np.searchsorted(q, X[:, j], side="right") - 1, 0, 5)
        bins[f] = [dict(lo=round(float(q[b]), 3), hi=round(float(q[b + 1]), 3),
                        mean_resid=round(float(r[idx == b].mean()), 2)) for b in range(6) if (idx == b).any()]
    q = np.quantile(y, np.linspace(0, 1, 7))
    idx = np.clip(np.searchsorted(q, y, side="right") - 1, 0, 5)
    rep["resid_by_feature"] = bins
    rep["resid_by_true_dt"] = [round(float(r[idx == b].mean()), 2) for b in range(6)]
    return rep


def practice_pass(edit_files, note=""):
    n = _spend(note, "predict")
    m, W = regressor()
    k = apply_edit_files(m, edit_files)
    pr = W[H.PRACTICE_WELL]
    t = time.time()
    p = m.predict(pr["Z"])
    rep = report(pr["y"], p, pr["X"])
    rec = {"track": TRACK, "pass": n, "budget": BUDGET, "kind": "predict", "note": note,
           "edits": [str(Path(f).name) for f in edit_files], "tensors_changed": k, "seconds": round(time.time() - t),
           H.PRACTICE_WELL: rep, "time": time.time()}
    H._log("passes.jsonl", rec)
    return rec, p


def read_activations(edit_files, layers, note=""):
    """One pass: run the practice well and record the mean-over-estimators hidden state of every 1B row
    at the output of the given ICL blocks (and 'head' = input of the regression output projection)."""
    n = _spend(note, "read")
    m, W = regressor()
    apply_edit_files(m, edit_files)
    net = net_of(m)
    store = {L: [] for L in layers}
    hooks = []

    def mk(L):
        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            store[L].append(o.detach().float().clone())
        return hook

    named = {"head": net.heads.output_projection, "logits": net.heads.output_projection,
             "head_norm": net.heads.mlp_regression.norm, "head_hidden": net.heads.mlp_regression.mlp[1]}
    for L in layers:
        if L == "head":  # input of the output projection
            hooks.append(named[L].register_forward_hook(lambda mod, inp, out, L=L: store[L].append(inp[0].detach().float().clone())))
        elif L in named:
            hooks.append(named[L].register_forward_hook(mk(L)))
        else:
            hooks.append(net.icl_blocks[L].register_forward_hook(mk(L)))
    pr = W[H.PRACTICE_WELL]
    p = m.predict(pr["Z"])
    for h in hooks:
        h.remove()
    H._log("passes.jsonl", {"track": TRACK, "pass": n, "budget": BUDGET, "kind": "read", "note": note,
                             "layers": [str(L) for L in layers], "time": time.time(),
                             H.PRACTICE_WELL: H.metrics(pr["y"], p)})
    return store, p, W
