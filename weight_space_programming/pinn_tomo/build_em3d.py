"""Build data_em3d/em3d.npz from the Devito copy of the 3D elastic Marmousi P velocity (PLAN_moonshot.md).
    python -I build_em3d.py /path/to/elastmarm-TrueVp.raw.gz
Raw little-endian float32, 201 x 201 x 60 (axis 0 = y, axis 1 = x, axis 2 = depth), 24 m spacing, m/s.  Stored in km/s.
Prints only the shape and value range (the model is not displayed)."""
import gzip
import sys
from pathlib import Path

import numpy as np

a = np.frombuffer(gzip.open(sys.argv[1]).read(), dtype="<f4").reshape(201, 201, 60).astype(np.float32) / 1000.0
out = Path(__file__).resolve().parent / "data_em3d"
out.mkdir(exist_ok=True)
h = 0.024
np.savez(out / "em3d.npz", v=a, y=np.arange(201) * h, x=np.arange(201) * h, z=np.arange(60) * h)
print("saved", a.shape, "km/s range", float(a.min()), float(a.max()))
