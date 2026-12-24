"""LLM weight-editing harness.  The LLM proposes edits; the harness checks them, runs them in a sandbox, scores them,
enforces the budget, freezes the best one by a pre-registered rule, and runs the blind test once.

    python llm_harness/harness.py design --study llm_harness/studies/horizon_strongpinn.json
    python llm_harness/harness.py freeze --study ...
    python llm_harness/harness.py blind  --study ...
    python llm_harness/harness.py status --study ...

Options for design:
- --model MODEL_ID: claude-opus-5-6 by default.  Opus 5.6 requires 30-day data retention; under zero data retention
  use claude-opus-5-5.
- --effort low|medium|high|xhigh|max: high by default.
- --passes N: stop after N passes (the study budget still applies).
- --offline-edit FILE: use FILE as the proposal instead of calling the API.  This tests the pipeline.
- --sandbox subprocess|docker: subprocess by default.
- --no-fallbacks: do not send the server-side refusal-fallback parameter.

Run from pinn_tomo/.  Each study gets runs/<study name>/; delete that folder only to discard a study completely,
never to retry a blind test.

Credentials: `ant auth login` (Anthropic CLI), or set ANTHROPIC_API_KEY.  The key never reaches the sandbox."""
import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import prompts as P  # noqa: E402

# $ per million tokens (input, output, cache read).  Cache writes are about 1.25 x input.  Estimates only: check
# the current price list.
PRICES = {"claude-fable-5-2": (8, 40, 0.20), "claude-opus-5-6": (4, 20, 0.20), "claude-opus-5-5": (4, 20, 0.20),
          "claude-sonnet-5-6": (2, 10, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.01)}
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5",
                   "claude-sonnet-5-6", "claude-sonnet-5-5"}
STAGE_MODULES = ("core.py", "vtools.py", "htools.py", "welltie.py")
HEADER = """# ---- harness header (not written by the LLM) ----
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import htools as H  # noqa: E402
import vtools as T  # noqa: E402
import welltie as WT  # noqa: E402
# ---- LLM-written edit ----
"""
FORBIDDEN = [
    (r"^\s*(import|from)\s", "import statements are not allowed"),
    (r"\b(open|eval|exec|compile|__import__|getattr|setattr|globals|locals|vars|input|breakpoint)\s*\(",
     "forbidden builtin"),
    (r"\b(os|sys|subprocess|socket|shutil|pathlib|Path|importlib|pickle|requests|urllib|http)\b",
     "forbidden module"),
    (r"\b(H|T|WT|np|math)\s*\.\s*(C|core|os|sys|torch\.load|load|save)\b", "reaching project internals"),
    (r"\b(velocity|dataset|welllog|horizons|vmetrics|wmetrics\w*|tt_fmm)\s*\(", "truth or metric functions"),
    (r"__\w+__", "dunder access"),
]


# --------------------------------------------------------------------------------------------------- helpers
def load_study(path):
    s = json.loads(Path(path).read_text())
    s["_path"] = str(Path(path).resolve())
    s["_dir"] = HERE / "runs" / s["name"]
    return s


def netname(study, m, seed):
    return f"{m}_s{seed}{study.get('net_suffix', '')}"


def read_jsonl(p):
    return [json.loads(line) for line in open(p)] if Path(p).exists() else []


def append_jsonl(p, row):
    with open(p, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")


def check_code(code):
    problems = [why for pat, why in FORBIDDEN if re.search(pat, code, flags=re.M)]
    if not re.search(r"^def (wrap|edit)\s*\(", code, flags=re.M):
        problems.append("define def wrap(net, ctx) or def edit(get, set, ctx) at top level")
    if len(code) > 20000:
        problems.append("code longer than 20000 characters")
    try:
        compile(HEADER + code, "<edit>", "exec")
    except SyntaxError as e:
        problems.append(f"syntax error: {e}")
    return sorted(set(problems))


def ensure_nets(study, pairs):
    """Train any missing network with the study's recipe.  Training happens outside the sandbox and the LLM."""
    import core as C
    for m, seed in pairs:
        name = netname(study, m, seed)
        if not (C.NETS / f"{name}.pt").exists():
            print(f"training missing network {name} with {study['recipe']}", flush=True)
            C.save(C.train(m, seed, log_every=0, **study["recipe"]), name)


def stage(study, pairs, tag):
    """Build a sandbox stage: modules, networks, contexts.  No truth, no datasets, no blind data."""
    import core as C
    import hpasses as HP
    d = study["_dir"] / f"stage_{tag}"
    (d / "nets").mkdir(parents=True, exist_ok=True)
    (d / "ctx").mkdir(exist_ok=True)
    (d / "edits").mkdir(exist_ok=True)
    for f in STAGE_MODULES:
        shutil.copy(ROOT / f, d / f)
    shutil.copy(HERE / "sandbox_apply.py", d / "sandbox_apply.py")
    for m, seed in pairs:
        name = netname(study, m, seed)
        shutil.copy(C.NETS / f"{name}.pt", d / "nets" / f"{name}.pt")
        cp = d / "ctx" / f"{name}.pkl"
        if not cp.exists():
            ctx = HP.make_ctx(C.load(name), m)
            ctx.pop("net", None)
            with open(cp, "wb") as f:
                pickle.dump(ctx, f)
    return d


def run_sandbox(stage_dir, code, label, names, mode, timeout):
    ef = stage_dir / "edits" / f"{label}.py"
    ef.write_text(HEADER + code)
    out = stage_dir.parent / "out" / label
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(stage_dir), "OMP_NUM_THREADS": "2",
           "PYTHONHASHSEED": "0"}                                        # no API keys, no tokens
    if mode == "docker":
        cmd = ["docker", "run", "--rm", "--network", "none", "--cpus", "4", "--memory", "8g",
               "-v", f"{stage_dir}:/stage:ro", "-v", f"{out}:/out", os.environ.get("HARNESS_IMAGE", "pinn-sandbox"),
               "python", "-I", "/stage/sandbox_apply.py", f"/stage/edits/{label}.py", "/out", *names]
    else:
        cmd = [sys.executable, "-I", str(stage_dir / "sandbox_apply.py"), str(ef), str(out), *names]
    try:
        p = subprocess.run(cmd, cwd=stage_dir, env=env, timeout=timeout, capture_output=True, text=True)
        log = (p.stdout + p.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return None, f"sandbox timed out after {timeout}s"
    res = {}
    for n in names:
        if (out / f"{n}.npz").exists():
            z = np.load(out / f"{n}.npz")
            res[n] = {"V": z["V"], "changed": json.loads(str(z["changed"])), "info": json.loads(str(z["info"]))}
        elif (out / f"{n}.error.txt").exists():
            return None, f"{n}: " + (out / f"{n}.error.txt").read_text()
        else:
            return None, f"{n}: no output.  Sandbox log:\n{log}"
    return res, None


def unedited_metrics(study, pairs, cache):
    import core as C
    import wtools as W
    out = json.loads(cache.read_text()) if cache.exists() else {}
    for m, seed in pairs:
        n = netname(study, m, seed)
        if n not in out:
            out[n] = W.wmetrics(C.load(n), m)
    cache.write_text(json.dumps(out))
    return out


def score(study, pairs, res, base):
    import wtools as W
    rows = []
    for m, seed in pairs:
        n = netname(study, m, seed)
        rows.append({"net": n, "model": m, "seed": seed, "unedited": base[n],
                     "edited": W.wmetrics_grid(res[n]["V"].astype(float), m), "info": res[n]["info"],
                     "changed": res[n]["changed"]})
    return rows


def verdict(study, rows):
    r = study["rule"]
    da = np.array([x["edited"]["v_away"] - x["unedited"]["v_away"] for x in rows])
    tu = np.mean([x["unedited"]["tt_fmm"] for x in rows])
    te = np.mean([x["edited"]["tt_fmm"] for x in rows])
    ve = np.mean([x["edited"]["v_away"] for x in rows])
    ok = bool(da.mean() < -r.get("min_mean_improvement", 1e-3) and da.max() <= r["max_worst_v_away_increase"] and te <= (1 + r["max_tt_increase_frac"]) * tu)
    return {"mean_v_away_change": float(da.mean()), "worst_v_away_change": float(da.max()),
            "n_better": int((da < -1e-4).sum()), "n": len(rows), "mean_v_away": float(ve),
            "tt_unedited": float(tu), "tt_edited": float(te), "eligible": ok}


# --------------------------------------------------------------------------------------------------- the LLM
def user_message(study, history, repair=None):
    lines = [f"STUDY: {study['name']}", f"GOAL: {study['goal']}",
             f"Tolerances: worst per-network v_away increase {study['rule']['max_worst_v_away_increase']} km/s; "
             f"mean tt_fmm increase {100 * study['rule']['max_tt_increase_frac']:.0f}%.",
             f"Passes used: {len(history)} of {study['budget']}.", ""]
    if study.get("example_edit"):
        ex = (ROOT / study["example_edit"]).read_text()
        ex = "\n".join(line for line in ex.splitlines()
                       if not re.match(r"^\s*(import|from|sys\.path)", line))  # shown as a format example only
        lines += ["EXAMPLE EDIT (format only; it is not necessarily good):", ex, ""]
    for h in history:
        lines.append(f"--- pass {h['pass']}: {h.get('name')} ---")
        lines.append(f"hypothesis: {h.get('hypothesis')}")
        if h.get("error"):
            lines.append(f"RESULT: failed: ...{h['error'][-1500:]}")
        else:
            v = h["verdict"]
            lines.append(f"RESULT: {'ELIGIBLE' if v['eligible'] else 'not eligible'}; mean v_away change "
                         f"{v['mean_v_away_change']:+.4f} km/s (worst {v['worst_v_away_change']:+.4f}), better on "
                         f"{v['n_better']}/{v['n']}; tt_fmm {v['tt_unedited']:.2f} -> {v['tt_edited']:.2f} ms")
            for r in h["rows"]:
                u, e = r["unedited"], r["edited"]
                lines.append(f"  {r['net']}: v_away {u['v_away']:.3f}->{e['v_away']:.3f}  v_well {u['v_well']:.3f}->"
                             f"{e['v_well']:.3f}  tt {u['tt_fmm']:.2f}->{e['tt_fmm']:.2f}  info {r['info']}")
        lines.append("code:\n" + h.get("code", "")[:6000])
        lines.append("")
    if not history:
        lines.append("No passes yet.")
    if repair:
        lines += ["", "YOUR LAST PROPOSAL FOR THIS PASS WAS REJECTED BEFORE SCORING:", repair,
                  "Fix it and answer again."]
    else:
        lines += ["", "Propose the next edit."]
    return "\n".join(lines)


def ask_llm(args, user):
    import anthropic
    client = anthropic.Anthropic()
    kw = dict(model=args.model, max_tokens=32000,
              system=[{"type": "text", "text": P.SYSTEM, "cache_control": {"type": "ephemeral"}}],
              messages=[{"role": "user", "content": user}],
              output_config={"effort": args.effort, "format": {"type": "json_schema", "schema": P.SCHEMA}})
    if not args.no_fallbacks and args.model in FALLBACK_MODELS:
        kw.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")  # re-run on refusal
    for attempt in range(3):
        with client.beta.messages.stream(**kw) as stream:
            msg = stream.get_final_message()
        u = msg.usage
        usage = {"model": msg.model, "input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0, "stop": msg.stop_reason,
                 "request_id": getattr(msg, "_request_id", None)}
        if msg.stop_reason == "end_turn":
            text = next(b.text for b in reversed(msg.content) if b.type == "text")
            return json.loads(text), usage
        if msg.stop_reason == "refusal":
            return None, usage
        print(f"  no usable answer (stop_reason {msg.stop_reason}), retrying", flush=True)
    return None, usage


def cost(usage):
    pin, pout, pcr = PRICES.get(usage["model"], PRICES.get(usage.get("asked", ""), (0, 0, 0)))
    return (usage["input"] * pin + usage["cache_write"] * 1.25 * pin + usage["cache_read"] * pcr
            + usage["output"] * pout) / 1e6


# --------------------------------------------------------------------------------------------------- commands
def cmd_design(args, study):
    d = study["_dir"]
    d.mkdir(parents=True, exist_ok=True)
    snap = d / "study_registered.json"
    if not snap.exists():
        shutil.copy(study["_path"], snap)
    elif json.loads(snap.read_text()) != json.loads(Path(study["_path"]).read_text()):
        sys.exit("the study file changed after the design phase started; make a new study instead")
    assert not (d / "frozen.json").exists(), "already frozen: the design phase is over"
    pairs = [tuple(p) for p in study["design"]]
    ensure_nets(study, pairs)
    st = stage(study, pairs, "design")
    base = unedited_metrics(study, pairs, d / "unedited_design.json")
    names = [netname(study, m, s) for m, s in pairs]
    passes_f = d / "passes.jsonl"
    todo = args.passes or study["budget"]
    for _ in range(todo):
        history = read_jsonl(passes_f)
        if len(history) >= study["budget"]:
            print("design budget used up")
            break
        k = len(history) + 1
        row, repair = {"pass": k, "time": time.time()}, None
        for attempt in range(1 + study.get("max_repairs", 2)):
            if args.offline_edit:
                code = Path(args.offline_edit).read_text()
                code = "\n".join(line for line in code.splitlines()
                                 if not re.match(r"^\s*(import|from|sys\.path)", line))
                prop, usage = {"name": Path(args.offline_edit).stem, "hypothesis": "(offline test)", "code": code}, None
            else:
                prop, usage = ask_llm(args, user_message(study, history, repair))
                if usage:
                    usage["asked"] = args.model
                    usage["cost_usd_est"] = round(cost(usage), 4)
                    append_jsonl(d / "usage.jsonl", {"pass": k, "attempt": attempt, **usage})
            if prop is None:
                row.update(name=None, hypothesis=None, code="", error="no proposal (refusal or no usable answer)")
                break
            row.update(name=re.sub(r"\W", "_", prop["name"])[:40], hypothesis=prop["hypothesis"], code=prop["code"])
            probs = check_code(prop["code"])
            if probs:
                repair = "static check: " + "; ".join(probs)
                row["error"] = repair
                continue
            label = f"p{k:02d}_{row['name']}"
            res, err = run_sandbox(st, prop["code"], label, names, args.sandbox, study.get("timeout_s", 900))
            if err:
                repair = "sandbox: " + err
                row["error"] = repair
                continue
            row.pop("error", None)
            row["rows"] = score(study, pairs, res, base)
            row["verdict"] = verdict(study, row["rows"])
            row["code_sha"] = hashlib.sha256(prop["code"].encode()).hexdigest()[:12]
            break
        row["attempts"] = attempt + 1
        append_jsonl(passes_f, row)
        v = row.get("verdict")
        print(f"pass {k}/{study['budget']} {row.get('name')}: " + (
            f"mean v_away {v['mean_v_away_change']:+.4f} (worst {v['worst_v_away_change']:+.4f}), "
            f"tt {v['tt_unedited']:.2f}->{v['tt_edited']:.2f} ms -> {'ELIGIBLE' if v['eligible'] else 'not eligible'}"
            if v else f"FAILED: {row.get('error', '')[:200]}"), flush=True)
        if args.offline_edit:
            break


def cmd_freeze(args, study):
    d = study["_dir"]
    f = d / "frozen.json"
    assert not f.exists(), "already frozen"
    hist = read_jsonl(d / "passes.jsonl")
    elig = [h for h in hist if h.get("verdict", {}).get("eligible")]
    if not elig:
        f.write_text(json.dumps({"frozen": None, "reason": "no eligible edit in the design phase",
                                 "passes": len(hist)}))
        print("no eligible edit: nothing to test blind (that is the result)")
        return
    best = min(elig, key=lambda h: h["verdict"]["mean_v_away"])         # pre-registered rule: lowest mean v_away
    f.write_text(json.dumps({"frozen": best["pass"], "name": best["name"], "code": best["code"],
                             "code_sha": best["code_sha"], "verdict": best["verdict"], "passes": len(hist),
                             "time": time.time()}))
    (d / "FROZEN_EDIT.py").write_text(HEADER + best["code"])
    print(f"frozen pass {best['pass']} {best['name']} (sha {best['code_sha']})")


def cmd_blind(args, study):
    d = study["_dir"]
    fz = json.loads((d / "frozen.json").read_text())
    out = d / "blind.json"
    assert not out.exists(), "blind test already run: it runs once"
    if fz["frozen"] is None:
        sys.exit("nothing frozen")
    pairs = [tuple(p) for p in study["blind"]]
    ensure_nets(study, pairs)
    st = stage(study, pairs, "blind")
    names = [netname(study, m, s) for m, s in pairs]
    res, err = run_sandbox(st, fz["code"], "frozen", names, args.sandbox, study.get("timeout_s", 900))
    if err:
        out.write_text(json.dumps({"error": err, "time": time.time()}))
        sys.exit(f"frozen edit failed on blind networks (recorded as the result): {err[:300]}")
    base = unedited_metrics(study, pairs, d / "unedited_blind.json")
    rows = score(study, pairs, res, base)
    v = verdict(study, rows)
    br = study.get("blind_rule", {"max_tt_increase_frac": study["rule"]["max_tt_increase_frac"]})
    passed = v["mean_v_away_change"] < -br.get("min_mean_improvement", 1e-3) and v["tt_edited"] <= (1 + br["max_tt_increase_frac"]) * v["tt_unedited"]
    out.write_text(json.dumps({"rows": rows, "verdict": v, "PASS": bool(passed), "frozen": fz["frozen"],
                               "code_sha": fz["code_sha"], "time": time.time()}, default=float))
    for r in rows:
        print(f"  {r['net']}: v_away {r['unedited']['v_away']:.3f} -> {r['edited']['v_away']:.3f}   "
              f"tt {r['unedited']['tt_fmm']:.2f} -> {r['edited']['tt_fmm']:.2f}")
    print(f"BLIND {'PASS' if passed else 'FAIL'}: mean v_away change {v['mean_v_away_change']:+.4f} km/s, better on "
          f"{v['n_better']}/{v['n']}; tt {v['tt_unedited']:.2f} -> {v['tt_edited']:.2f} ms")


def cmd_status(args, study):
    d = study["_dir"]
    hist = read_jsonl(d / "passes.jsonl")
    usage = read_jsonl(d / "usage.jsonl")
    for h in hist:
        v = h.get("verdict")
        print(f"pass {h['pass']} {h.get('name')}: " + (f"{v['mean_v_away_change']:+.4f} km/s, tt {v['tt_unedited']:.2f}->"
              f"{v['tt_edited']:.2f}, {'ELIGIBLE' if v['eligible'] else '-'}" if v else f"failed ({h.get('error', '')[:80]})"))
    if usage:
        print(f"LLM calls {len(usage)}, estimated cost ${sum(u.get('cost_usd_est', 0) for u in usage):.2f}")
    for f in ("frozen.json", "blind.json"):
        if (d / f).exists():
            print(f, (d / f).read_text()[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("design", "freeze", "blind", "status"))
    ap.add_argument("--study", required=True)
    ap.add_argument("--model", default="claude-opus-5-6")
    ap.add_argument("--effort", default="high", choices=("low", "medium", "high", "xhigh", "max"))
    ap.add_argument("--passes", type=int, default=0)
    ap.add_argument("--offline-edit")
    ap.add_argument("--sandbox", default="subprocess", choices=("subprocess", "docker"))
    ap.add_argument("--no-fallbacks", action="store_true")
    args = ap.parse_args()
    study = load_study(args.study)
    {"design": cmd_design, "freeze": cmd_freeze, "blind": cmd_blind, "status": cmd_status}[args.command](args, study)


if __name__ == "__main__":
    main()
