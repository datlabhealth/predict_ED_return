"""MAINTAINERS ONLY (needs the private dataset). Summarise the model-ready table into
examples/synthetic_spec.json: aggregate statistics only (class-wise quantiles, a correlation
matrix, and frequent complaint phrases with count >= 200). No individual record is stored.

Usage: python scripts/build_synthetic_spec.py --data model_ready.csv --out examples/synthetic_spec.json
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ed_return import features as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="examples/synthetic_spec.json")
ap.add_argument("--min-count", type=int, default=200)
a = ap.parse_args()

df = pd.read_csv(a.data)
y = df["revisit_72h_flag"].astype(int).to_numpy()
NUM = F.COUNT_COLS + ["age_ofvisit", "register_time", "esi"] + F.VITAL_COLS
Q = np.arange(1, 100)

# Gaussian copula: correlation of normal scores of ranks
Z = np.column_stack([norm.ppf(rankdata(df[c]) / (len(df) + 1)) for c in NUM])
corr = np.corrcoef(Z, rowvar=False)

spec = dict(
    prevalence=float(y.mean()),
    numeric_columns=NUM,
    correlation=corr.round(4).tolist(),
    quantiles={str(k): {c: np.percentile(df.loc[y == k, c], Q).round(3).tolist() for c in NUM}
               for k in (0, 1)},
    p_female={str(k): float((df.loc[y == k, "sex"] == "Female").mean()) for k in (0, 1)},
    year_probs={str(k): float(v) for k, v in df["register_year"].value_counts(normalize=True).items()},
)

# complaint phrases: whitespace-separated chunks without durations, frequent only
dur = re.compile(r"\d+\s*(นาที|ชม|ชั่วโมง|วัน|สัปดาห์|อาทิตย์|เดือน|min|hr|hour|day|d|wk|week|month)", re.I)
UNIT_ONLY = re.compile(r"(นาที|ชม|ชั่วโมง|วัน|สัปดาห์|อาทิตย์|เดือน|min|hrs?|hours?|days?|d|wks?|weeks?|months?)\.?(pta)?",
                       re.I)
chunk_cnt, chunk_cnt1, n_chunks, dur_cnt, has_dur = Counter(), Counter(), Counter(), Counter(), 0
for text, yy in zip(df["chief_complain"].fillna("").astype(str), y):
    parts = [p for p in re.split(r"\s+", re.sub(r"[\[\]()]", " ", text)) if p]
    kept = [p for p in parts if not re.fullmatch(r"[\d./:,-]+", p) and not dur.search(p)
            and p.lower() not in {"pta", "ชม.", "วัน", "d", "hr"} and not UNIT_ONLY.fullmatch(p)
            and 2 <= len(p) <= 40 and p not in {"+", "ครั้ง", "ข้าง", "มี", "สูง", "วันนี้"}]
    n_chunks[min(len(kept), 5)] += 1
    for p in set(kept):
        chunk_cnt[p] += 1
        if yy:
            chunk_cnt1[p] += 1
    m = re.search(r"(\d+)\s*(ชม\.?|ชั่วโมง|วัน|สัปดาห์|เดือน|hr|d|day|wk|week|month)", text, re.I)
    if m:
        has_dur += 1
        dur_cnt[(int(m.group(1)) if int(m.group(1)) <= 30 else 30, m.group(2))] += 1
keep = [(p, c) for p, c in chunk_cnt.items() if c >= a.min_count]
n1 = int(y.sum())
pooled = {p: c / len(df) for p, c in keep}
spec["phrases"] = [p for p, _ in keep]
spec["phrase_weight"] = {
    "0": [round(pooled[p], 5) for p, _ in keep],
    # class-1 weight shrunk toward the pooled rate (5 pseudo-observations)
    "1": [round((chunk_cnt1[p] + 5 * pooled[p]) / (n1 + 5), 5) for p, _ in keep],
}
tot = sum(n_chunks.values())
spec["n_phrases_probs"] = {str(k): v / tot for k, v in sorted(n_chunks.items())}
spec["p_duration"] = has_dur / len(df)
d_keep = [(k, c) for k, c in dur_cnt.items() if c >= a.min_count]
dt = sum(c for _, c in d_keep)
spec["durations"] = [[k[0], k[1]] for k, _ in d_keep]
spec["duration_probs"] = [c / dt for _, c in d_keep]
Path(a.out).write_text(json.dumps(spec, ensure_ascii=False))
print(f"{len(spec['phrases'])} phrases, {len(spec['durations'])} duration patterns -> {a.out}")
