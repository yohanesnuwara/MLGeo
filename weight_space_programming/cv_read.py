"""One CV7 pass: run the model on the 3 design folds and keep predictions + head activations for diagnosis.
    python cv_read.py "note" [EDIT...]
Saves log/cv7_passN_pred.npz (predictions per fold) and, outside the repo, the activations."""
import sys
import tempfile
from pathlib import Path

import numpy as np

import cv_harness as C

flag = "--flag-bad" in sys.argv
note, edits = sys.argv[1], [a for a in sys.argv[2:] if a != "--flag-bad"]
res, preds, acts = C.run(edits, note=note, read=["head_norm", "logits"], flag_bad=flag)
C.show(res)
n = C._count()
np.savez(C.H.LOG / f"cv7_pass{n}_pred.npz", **{k: v for k, v in preds.items()})
out = Path(tempfile.gettempdir()) / f"cv7_pass{n}_acts.npz"  # large, kept out of the repo
np.savez(out, **{f"{f}_{k}": v.astype(np.float16) for f, a in acts.items() for k, v in a.items()})
for f, a in acts.items():
    print(f, {k: v.shape for k, v in a.items()})
