"""Track E: search for a TabPFN weight edit that beats unedited TabPFN on the same data.

Declared before the first E pass (after CV7 passes 1-9):
  * Data: data/volve_7wells.csv with the bad-sonic flag (cv_harness.bad_sonic: F-10 MD 5200-5260 removed).
    Unedited and edited TabPFN always see exactly the same context and target rows and the same 6 inputs.
  * Folds: hold out one design family (F-1, F-11, F-10).  Baseline = CV7 pass 8 (unedited, same data):
    4.495 / 4.339 / 4.466 us/ft.  A candidate qualifies only if it beats the baseline in every fold.
  * Budget: 30 passes (one pass = one edit configuration scored on the 3 folds), all logged as track "E".
  * The blind well 15_9-F-5 is scored once at the end, unedited vs the chosen edit, by blind_test_tabpfn7.py.
    (F-5 has been used once before, for the MLP test, so this is a weaker blind test than that one.)
    python explore_tabpfn.py "note" EDIT.py [EDIT.py ...]
"""
import sys

import numpy as np

import cv_harness as C

BASE = {"F-1": 4.495, "F-11": 4.339, "F-10": 4.466}
TRACK, BUDGET = "E", 30

if __name__ == "__main__":
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    args = [a for i, a in enumerate(sys.argv[1:], 1) if a != "--seed" and sys.argv[i - 1] != "--seed"]
    note, edits = args[0], args[1:]
    res, preds, _ = C.run(edits, note=note, flag_bad=True, track=TRACK, budget=BUDGET, seed=seed)
    n = C._count(TRACK)
    np.savez(C.H.LOG / f"E_pass{n}_pred.npz", **preds)
    C.show(res)
    ok = all(res[k]["rmse"] < BASE[k] for k in BASE)
    print(f"E pass {n}/{BUDGET}: " + "  ".join(f"{k} {res[k]['rmse'] - BASE[k]:+.3f}" for k in BASE)
          + ("   -> beats unedited in every fold" if ok else "   -> fails the every-fold rule"))
