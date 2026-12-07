"""One budgeted TabPFN practice pass:  python run_tabpfn_pass.py "note" EDIT_FILE..."""
import sys
import numpy as np
import tabpfn_harness as T, harness as H
rec, p = T.practice_pass(sys.argv[2:], note=sys.argv[1])
r = rec[H.PRACTICE_WELL]
print(f"track T pass {rec['pass']}/{T.BUDGET}  tensors changed {rec['tensors_changed']}  {rec['seconds']}s")
print({k: round(r[k], 3) for k in ("rmse", "mae", "r2", "bias")})
print("resid by true-DT sextile:", r["resid_by_true_dt"])
for f, b in r["resid_by_feature"].items():
    print(f"  {f:5s}", "  ".join(f"[{x['lo']:g},{x['hi']:g}] {x['mean_resid']:+.1f}" for x in b))
np.save(H.ROOT / "log" / f"tabpfn_pass{rec['pass']}_pred.npy", p)
