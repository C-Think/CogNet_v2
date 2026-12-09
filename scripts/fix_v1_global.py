"""Correct the Global column of data collected with survey v1.

v1 scored option (a) of the Sequential/Global items as +1 towards "Global", but in the Felder-Soloman ILS
option (a) is the SEQUENTIAL answer. So v1's Global column is really a Sequential score: Global = 1 - Global_v1.
v1 also put item 42 (a Sensing/Intuitive item) on the Sequential/Global scale and did not store the raw answers,
so this correction is approximate (one item of twelve) and Sensing is based on 10 of 11 items.

    python scripts/fix_v1_global.py CogNet_Advisory_Data.csv CogNet_Advisory_Data_globalfixed.csv [--only-real]

--only-real: flip only rows with Is_Real == TRUE (use this if the synthetic rows were generated with the
correct meaning of Global). Ask yourself which applies before running.
"""
import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
only_real = "--only-real" in sys.argv
d = pd.read_csv(src)
m = d["Is_Real"].astype(str).str.upper().eq("TRUE") if only_real else pd.Series(True, index=d.index)
d.loc[m, "Global"] = 1.0 - pd.to_numeric(d.loc[m, "Global"], errors="coerce")
d["Global_Corrected_From_v1"] = m
d.to_csv(dst, index=False)
print(f"flipped Global on {int(m.sum())} of {len(d)} rows -> {dst}")
