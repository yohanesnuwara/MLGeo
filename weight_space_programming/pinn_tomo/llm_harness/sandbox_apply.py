"""Runs inside the sandbox.  It applies one edit file to staged networks and writes the edited velocity grids.

    python -I sandbox_apply.py EDIT_FILE OUT_DIR NAME [NAME ...]

The stage directory holds copies of core, vtools, htools and welltie, the needed networks (nets/*.pt) and their
contexts (ctx/*.pkl).  It holds no true models, no pick datasets and no blind data.  Scoring happens outside the
sandbox, in harness.py."""
import json
import pickle
import sys
import traceback
from pathlib import Path

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import core as C  # noqa: E402
import vtools as T  # noqa: E402


def main(edit, out, names):
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        try:
            net = C.load(name)
            with open(STAGE / "ctx" / f"{name}.pkl", "rb") as f:
                ctx = pickle.load(f)
            e, changed = C.apply_edits(net, [edit], ctx)
            V = T.vgrid(e)
            if not np.all(np.isfinite(V)):
                raise ValueError("edited velocity has NaN or inf")
            info = json.dumps(ctx.get("info", {}), default=str)[:2000]
            np.savez(out / f"{name}.npz", V=V.astype(np.float32), changed=json.dumps(changed), info=info)
        except Exception:                                          # reported back to the LLM
            (out / f"{name}.error.txt").write_text(traceback.format_exc()[-3000:])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
