"""Run one budgeted practice pass:  python run_pass.py TRACK BUDGET BASE|none EDIT_FILE... [--both] [--probe] [--note TEXT]
--both also reports the training well 11A (still one pass).
Builds the network (base + edits, in order), saves it to networks/<track>_latest.npz, prints the feedback."""
import json
import sys

import harness as H

args = sys.argv[1:]
probe = "--probe" in args
both = "--both" in args
note = ""
if "--note" in args:
    i = args.index("--note")
    note = args[i + 1]
    args = args[:i] + args[i + 2:]
args = [a for a in args if a not in ("--probe", "--both")]
track, budget, base, edits = args[0], int(args[1]), args[2], args[3:]
net, n = H.build(edits, None if base == "none" else base)
H.save(net, H.ROOT / f"networks/{track}_latest.npz")
wells = (H.TRAIN_WELL, H.PRACTICE_WELL) if both else (H.PRACTICE_WELL,)
rep = H.practice_pass(net, track, budget, note=note, probe=probe, wells=wells)
print(f"track {track}  pass {rep['pass']}/{budget}  edit statements {n}")
for w in wells:
    r = rep[w]
    print("==", w, {k: round(r[k], 3) for k in ("rmse", "mae", "r2", "bias")}, "saturated h1:", r["saturated_h1"])
    print("resid by true-DT sextile (low->high):", r["resid_by_true_dt"])
    for f, bins in r["resid_by_feature"].items():
        print(f"  {f:5s}", "  ".join(f"[{b['lo']:g},{b['hi']:g}] r={b['mean_resid']:+.1f} dt={b['mean_dt']:.0f}" for b in bins))
    if probe:
        print("h1 mean:", r["h1_mean"]); print("h2 mean:", r["h2_mean"])
