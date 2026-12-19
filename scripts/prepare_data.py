"""Turn a raw ED visit table into the model-ready table used by train.py.

Input CSV columns: hn, sex, age_ofvisit, esi, chief_complain, register_datetime,
first_lbpn, first_hbpn, first_pr, first_rr, first_bt, first_o2sat,
first_ps, first_emv, revisit_72h_flag (prospective label: 1 if this visit is followed by an
unscheduled return within 72 h). Missing first vitals should be NaN.
`hn` is used only to count earlier visits and is NOT written to the output.

Usage: python scripts/prepare_data.py --raw visits.csv --out model_ready.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ed_return import features as F  # noqa: E402

HISTORY_CUTOFF = pd.Timestamp("2020-03-01")  # log starts 2020-01; earlier visits lack 30-day history

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

df = pd.read_csv(a.raw)
df = df[df["sex"].notna()].reset_index(drop=True)
df = F.history_features(df)
reg = pd.to_datetime(df["register_datetime"], errors="coerce")
df.loc[reg < HISTORY_CUTOFF, F.COUNT_COLS] = 0
df["register_year"] = reg.dt.year
cols = F.INPUT_COLUMNS + ["register_year", "revisit_72h_flag"]
df[cols].to_csv(a.out, index=False)
print(f"wrote {len(df):,} rows -> {a.out}")
