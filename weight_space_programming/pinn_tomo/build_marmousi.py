"""Convert the Madagascar Marmousi velocity file (RSF header-with-data, marmvel.hh) to data_marmousi/marmvel.npz.
    python -I build_marmousi.py /path/to/marmvel.hh
    python -I build_marmousi.py --devito /path/to/devitocodes/data/Simple2D/vp_marmousi_bi
Reads the RSF text header (n1, n2, d1, d2, o1, o2, data_format, esize) and the binary block after the \\x0c\\x0c\\x04
separator.  Axis 1 is depth.  Units are converted to km and km/s."""
import re
import sys
from pathlib import Path

import numpy as np

if sys.argv[1] == "--devito":                          # Devito data repo: Simple2D/vp_marmousi_bi (PLAN amendment 1)
    v = np.fromfile(sys.argv[2], dtype="<f4").reshape(1601, 401).T  # (z, x), km/s
    z, x = np.arange(401) * 0.0075, np.arange(1601) * 0.0075
    out = Path(__file__).parent / "data_marmousi" / "marmvel.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, v=v, z=z, x=x)
    print(f"{out}: {v.shape} (z x x), x 0-{x[-1]:.2f} km, z 0-{z[-1]:.2f} km, v {v.min():.3f}-{v.max():.3f} km/s, "
          f"top row mean {v[0].mean():.3f}, bottom row mean {v[-1].mean():.3f}")
    sys.exit()
raw = Path(sys.argv[1]).read_bytes()
sep = raw.find(b"\x0c\x0c\x04")
assert sep > 0, "not an RSF .hh file"
hdr = raw[:sep].decode("latin-1")
kv = dict(re.findall(r"(\w+)=\"?([^\s\"]+)\"?", hdr))
n1, n2 = int(kv["n1"]), int(kv["n2"])
d1, d2 = float(kv["d1"]), float(kv["d2"])
o1, o2 = float(kv.get("o1", 0)), float(kv.get("o2", 0))
fmt = kv.get("data_format", "native_float")
dt = {"native_float": "<f4", "xdr_float": ">f4"}[fmt]
v = np.frombuffer(raw[sep + 3: sep + 3 + 4 * n1 * n2], dtype=dt).reshape(n2, n1).T.astype(np.float32)  # (z, x)
unit = 1000.0 if v.max() > 100 else 1.0               # m/s -> km/s
dist = 1000.0 if d1 > 1 else 1.0                      # m -> km
z = o1 / dist + np.arange(n1) * d1 / dist
x = o2 / dist + np.arange(n2) * d2 / dist
out = Path(__file__).parent / "data_marmousi" / "marmvel.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, v=v / unit, z=z, x=x)
print(f"{out}: {n1} x {n2} (z x x), dz {d1} dx {d2}, x {x[0]:.2f}-{x[-1]:.2f} km, z {z[0]:.2f}-{z[-1]:.2f} km, "
      f"v {v.min() / unit:.2f}-{v.max() / unit:.2f} km/s")
