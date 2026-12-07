"""Build a 7-well DT dataset from the LAS files of yohanesnuwara/volve-log2seismic (data/logs).

    python build_7wells.py /path/to/volve-log2seismic/data/logs

Curves: NEU -> NPHI, DEN -> RHOB, GR, RMED -> RT (the RT used in this repo's own data is the medium
resistivity: log-correlation 0.975-0.995 with RMED on 11A/1A/1B), PEF, CALI, AC -> DT.  0.15 m sampling.
Cleaning: rows missing any curve except PEF are dropped; PEF of 15_9-F-1 A is broken in this source
(correlation -0.04 with this repo's 1A PEF, median 0.05) and set to NaN (TabPFN accepts missing values);
the 59 rows of 15_9-F-11 T2 identical to 15_9-F-11 A (shared hole above the kick-off, MD 2577-2586) are dropped.
Family = wells drilled from the same slot (F-1, F-1 A, F-1 B; F-11 A, F-11 T2), used to group the folds.
"""
import sys
from pathlib import Path

import lasio
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
FILES = {"15_9-F-1": "15_9-F-1.las", "15_9-F-1A": "15_9-F-1 A.las", "15_9-F-1B": "15_9-F-1 B.las",
         "15_9-F-11A": "15_9-F-11 A.las", "15_9-F-11T2": "_15_9-F-11 T2.las", "15_9-F-10": "15_9-F-10.las",
         "15_9-F-5": "15_9-F-5.las"}
FAMILY = {"15_9-F-1": "F-1", "15_9-F-1A": "F-1", "15_9-F-1B": "F-1", "15_9-F-11A": "F-11", "15_9-F-11T2": "F-11",
          "15_9-F-10": "F-10", "15_9-F-5": "F-5"}
MAP = {"NEU": "NPHI", "DEN": "RHOB", "GR": "GR", "RMED": "RT", "PEF": "PEF", "CALI": "CALI", "AC": "DT"}

frames = []
for well, f in FILES.items():
    df = lasio.read(SRC / f).df()[list(MAP)].rename(columns=MAP)
    if well == "15_9-F-1A":
        df["PEF"] = np.nan
    df = df.dropna(subset=[c for c in MAP.values() if c != "PEF"])
    df = df[df["RT"] > 0]
    df.insert(0, "DEPTH", df.index.values)
    df.insert(0, "FAMILY", FAMILY[well])
    df.insert(0, "WELL", well)
    frames.append(df.reset_index(drop=True))
d = pd.concat(frames, ignore_index=True)
a = d[d.WELL == "15_9-F-11A"].set_index(d[d.WELL == "15_9-F-11A"].DEPTH.round(2))
t2 = d.WELL == "15_9-F-11T2"
dup = t2 & d.DEPTH.round(2).isin(a.index) & np.isclose(d.DT, d.DEPTH.round(2).map(a.DT).fillna(-1))
d = d[~dup]
# true vertical depth from the survey (Volve_All_Wells_Trajectory.csv, MD -> TVD, linear interpolation)
traj = pd.read_csv(SRC.parent / "Volve_All_Wells_Trajectory.csv")
TRAJ = {"15_9-F-1": "F-1 ACTUAL", "15_9-F-1A": "F-1 A_ACTUAL", "15_9-F-1B": "F-1 B_ACTUAL", "15_9-F-10": "F-10_ACTUAL",
        "15_9-F-11A": "F-11 A_ACTUAL", "15_9-F-11T2": "F-11 T2_ACTUAL (NOT ON NPD)", "15_9-F-5": "F-5_ACTUAL"}
d["TVD"] = np.nan
for w, t in TRAJ.items():
    s_ = traj[traj.Wellname == t].sort_values("MD")
    k = d.WELL == w
    d.loc[k, "TVD"] = np.interp(d.loc[k, "DEPTH"], s_.MD, s_.TVD)
out = Path(__file__).parent / "data" / "volve_7wells.csv"
out.parent.mkdir(exist_ok=True)
d.round(4).to_csv(out, index=False)
print(f"dropped {dup.sum()} duplicated F-11 T2 rows")
print(d.groupby("WELL").agg(rows=("DT", "size"), md_top=("DEPTH", "min"), md_base=("DEPTH", "max"), tvd_top=("TVD", "min"), tvd_base=("TVD", "max")).round(0).to_string())
