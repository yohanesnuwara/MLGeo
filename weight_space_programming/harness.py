"""
Weight-space programming harness for Volve P-sonic (DT) prediction.

Idea follows "Sparks of Weight Space Programming" (RikiyaT/lm_understand-logs):
an LLM reads a network's weights and the feedback of a limited number of forward
passes, then *writes* weights directly. No gradient descent, no optimizer, no
.fit(), no least-squares or other solver whose output is the weights.

Wells with a measured DT log (Volve, 0.1 m sampling):
  15_9-F-11A  -> "pretraining" well (the gradient-trained network sees only this)
  15_9-F-1B   -> practice well: the editor may run the network on it, budgeted
  15_9-F-1A   -> blind test well: scored once, at the end, for every model

Network: 6 -> 32 -> 32 -> 1, tanh, output in us/ft.  Inputs are fixed,
standardised logs (same preprocessing for every model):
  x = [NPHI, RHOB, GR, log10(RT), PEF, CALI];  z = (x - MU) / SD
"""
import ast
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = REPO / "results" / "wells_for_training_demo.csv"
LOG = ROOT / "log"

FEATURES = ["NPHI", "RHOB", "GR", "LRT", "PEF", "CALI"]
# Mean / std of 15_9-F-11A (the pretraining well), rounded and frozen.
MU = np.array([0.162, 2.47, 32.2, 0.454, 7.35, 8.635])
SD = np.array([0.0967, 0.153, 51.4, 0.477, 1.235, 0.0426])

TRAIN_WELL, PRACTICE_WELL, TEST_WELL = "15_9-F-11A", "15_9-F-1B", "15_9-F-1A"
SHAPES = {"W1": (6, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 1), "b3": (1,)}


# ----------------------------------------------------------------- data
def load_wells():
    d = pd.read_csv(DATA)
    d["LRT"] = np.log10(d["RT"])
    out = {}
    for w, g in d.groupby("WELL"):
        x = g[FEATURES].to_numpy(float)
        out[w] = dict(X=x, Z=(x - MU) / SD, y=g["DT"].to_numpy(float), depth=g["DEPTH"].to_numpy(float))
    return out


# ----------------------------------------------------------------- network
def zeros():
    return {k: np.zeros(s) for k, s in SHAPES.items()}


def load(path):
    with np.load(path) as f:
        return {k: f[k].astype(float).copy() for k in SHAPES}


def save(net, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **net)


def forward(net, Z, return_hidden=False):
    h1 = np.tanh(Z @ net["W1"] + net["b1"])
    h2 = np.tanh(h1 @ net["W2"] + net["b2"])
    y = (h2 @ net["W3"] + net["b3"])[:, 0]
    return (y, h1, h2) if return_hidden else y


def metrics(y, p):
    r = p - y
    return dict(rmse=float(np.sqrt(np.mean(r**2))), mae=float(np.mean(np.abs(r))),
                r2=float(1 - np.sum(r**2) / np.sum((y - y.mean()) ** 2)), bias=float(r.mean()))


# ----------------------------------------------------------------- edit language
# One statement per line, numpy-style assignment to a tensor slice, e.g.
#   W1[0, 3] = 2.5          b1[:] = 0          W3[4:8, 0] = [1, -1, 1, -1]
#   W2[:, 5] *= 0.5         b3[0] += 3.2       W1[:, 7] = W1[:, 6] * -1
# Values may only be numbers, lists of numbers, + - * / **, and slices of the
# network's own tensors.  No function calls, so no fitting can hide in an edit.
_ALLOWED = (ast.Module, ast.Assign, ast.AugAssign, ast.Subscript, ast.Name, ast.Load, ast.Store,
            ast.Constant, ast.Slice, ast.Tuple, ast.List, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
            ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Expr)


def apply_edits(net, text):
    net = {k: v.copy() for k, v in net.items()}
    n = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        tree = ast.parse(line)
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED):
                raise ValueError(f"line {lineno}: '{type(node).__name__}' not allowed: {line}")
            if isinstance(node, ast.Name) and node.id not in SHAPES:
                raise ValueError(f"line {lineno}: unknown name {node.id}")
        stmt = tree.body[0]
        if not isinstance(stmt, (ast.Assign, ast.AugAssign)):
            raise ValueError(f"line {lineno}: not an assignment: {line}")
        exec(compile(tree, "<edit>", "exec"), {"__builtins__": {}}, net)
        n += 1
    for k, s in SHAPES.items():
        assert net[k].shape == s, (k, net[k].shape)
    return net, n


def build(edit_files, base=None):
    """Start from `base` (path or None = all zeros) and apply edit files in order."""
    net = zeros() if base is None else load(base)
    total = 0
    for f in edit_files:
        net, n = apply_edits(net, Path(f).read_text())
        total += n
    return net, total


# ----------------------------------------------------------------- budgeted passes
def _log(name, rec):
    LOG.mkdir(exist_ok=True)
    with open(LOG / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def passes_used(track):
    p = LOG / "passes.jsonl"
    if not p.exists():
        return 0
    return sum(1 for l in p.read_text().splitlines() if json.loads(l)["track"] == track)


def practice_pass(net, track, budget, note="", wells=(PRACTICE_WELL,), probe=None):
    """One forward pass on practice data.  Returns metrics plus residual
    diagnostics binned by each input log (the feedback the editor sees).
    `probe`: optionally also return mean hidden activations per bin."""
    used = passes_used(track)
    if used >= budget:
        raise RuntimeError(f"track {track}: pass budget {budget} spent")
    W = load_wells()
    report = {"track": track, "pass": used + 1, "budget": budget, "note": note, "time": time.time()}
    for w in wells:
        d = W[w]
        p, h1, h2 = forward(net, d["Z"], return_hidden=True)
        r = p - d["y"]
        rep = metrics(d["y"], p)
        bins = {}
        for j, f in enumerate(FEATURES):
            q = np.quantile(d["X"][:, j], np.linspace(0, 1, 7))
            idx = np.clip(np.searchsorted(q, d["X"][:, j], side="right") - 1, 0, 5)
            bins[f] = [dict(lo=round(float(q[b]), 3), hi=round(float(q[b + 1]), 3),
                            mean_resid=round(float(r[idx == b].mean()), 2),
                            mean_dt=round(float(d["y"][idx == b].mean()), 2)) for b in range(6)]
        rep["resid_by_feature"] = bins
        q = np.quantile(d["y"], np.linspace(0, 1, 7))
        idx = np.clip(np.searchsorted(q, d["y"], side="right") - 1, 0, 5)
        rep["resid_by_true_dt"] = [round(float(r[idx == b].mean()), 2) for b in range(6)]
        rep["saturated_h1"] = int((np.abs(h1).mean(0) > 0.95).sum())
        if probe:
            rep["h1_mean"] = np.round(h1.mean(0), 3).tolist()
            rep["h2_mean"] = np.round(h2.mean(0), 3).tolist()
        report[w] = rep
    _log("passes.jsonl", report)
    return report


def final_test(net, name):
    """Blind-test score on 15_9-F-1A.  Called once per model, at the end."""
    d = load_wells()[TEST_WELL]
    m = metrics(d["y"], forward(net, d["Z"]))
    _log("test.jsonl", {"model": name, **m, "time": time.time()})
    return m
