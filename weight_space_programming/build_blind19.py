"""Build the fresh blind wells (exploration well 15/9-19, three boreholes) from yohanesnuwara/Volve_field_data.

    python build_blind19.py /path/to/Volve_field_data/input_data/volve_well_logs

None of these wells has been used anywhere in this project before this script.
  * 15_9-19SR  (PRIMARY): "Export LAS from IC/15_9-19 SR.las", same raw export as the 7 wells.
        NEU is in percent in this file (median 15.6) and is divided by 100; RMED -> RT; AC -> DT.
  * 15_9-19A, 15_9-19BT2 (SECONDARY): vendor-processed LFP files; measured curves used where the file has them:
        LFP_NPHI, LFP_RHOB_LOG, LFP_GR, LFP_RT, LFP_CALI (19A only), LFP_DT_LOG.
  * No PEF in any of them (NaN; TabPFN takes missing values); 19BT2 has no caliper (NaN).
  * Sanity bounds (remove 0 of the 44,419 rows of the 7-well set): DT 40-200 us/ft, NPHI -0.05-1, RHOB 1.5-3.2, RT > 0.
"""
import sys
from pathlib import Path

import lasio
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
frames = []
sr = lasio.read(SRC / "Export LAS from IC" / "15_9-19 SR.las").df()
sr = pd.DataFrame({"NPHI": sr.NEU / 100.0, "RHOB": sr.DEN, "GR": sr.GR, "RT": sr.RMED, "PEF": np.nan,
                   "CALI": sr.CALI, "DT": sr.AC})
frames.append(("15_9-19SR", sr))
for well, f, cal in [("15_9-19A", "159-19A_LFP.las", True), ("15_9-19BT2", "159-19BT2_LFP.las", False)]:
    x = lasio.read(SRC / f).df()
    frames.append((well, pd.DataFrame({"NPHI": x.LFP_NPHI, "RHOB": x.LFP_RHOB_LOG, "GR": x.LFP_GR, "RT": x.LFP_RT,
                                       "PEF": np.nan, "CALI": x.LFP_CALI if cal else np.nan, "DT": x.LFP_DT_LOG})))
out = []
for well, df in frames:
    df = df.dropna(subset=["NPHI", "RHOB", "GR", "RT", "DT"])
    df = df[df.DT.between(40, 200) & df.NPHI.between(-0.05, 1) & df.RHOB.between(1.5, 3.2) & (df.RT > 0)]
    df.insert(0, "DEPTH", df.index.values)
    df.insert(0, "FAMILY", "19")
    df.insert(0, "WELL", well)
    out.append(df.reset_index(drop=True))
d = pd.concat(out, ignore_index=True)
p = Path(__file__).parent / "data" / "volve_15_9_19.csv"
d.round(4).to_csv(p, index=False)
print(d.groupby("WELL").agg(rows=("DT", "size"), md_top=("DEPTH", "min"), md_base=("DEPTH", "max"), dt_med=("DT", "median"),
                            nphi_med=("NPHI", "median"), cali_med=("CALI", "median")).round(2).to_string())
