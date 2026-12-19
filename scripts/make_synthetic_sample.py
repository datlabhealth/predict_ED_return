"""Generate synthetic ED visits from examples/synthetic_spec.json (aggregate statistics only).

The rows are NOT real patients. Marginals per outcome class and correlations between numeric
columns follow the real cohort; chief-complaint text is assembled from frequent phrases.
Use for testing the code, not for judging model performance.

Usage: python scripts/make_synthetic_sample.py --n 1000 --seed 7 --out examples/sample_synthetic_1000.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from ed_return import features as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--spec", default=str(ROOT / "examples" / "synthetic_spec.json"))
ap.add_argument("--out", default=str(ROOT / "examples" / "sample_synthetic_1000.csv"))
a = ap.parse_args()

S = json.loads(Path(a.spec).read_text())
rng = np.random.default_rng(a.seed)
n = a.n
y = (rng.random(n) < S["prevalence"]).astype(int)
cols = S["numeric_columns"]
L = np.linalg.cholesky(np.array(S["correlation"]) + 1e-6 * np.eye(len(cols)))
U = norm.cdf(rng.standard_normal((n, len(cols))) @ L.T)

df = pd.DataFrame({"revisit_72h_flag": y})
grid = np.arange(1, 100) / 100
for j, c in enumerate(cols):
    vals = np.empty(n)
    for k in (0, 1):
        m = y == k
        vals[m] = np.interp(U[m, j], grid, S["quantiles"][str(k)][c])
    df[c] = vals
for c in F.COUNT_COLS + ["esi", "register_time"]:
    df[c] = np.round(df[c]).astype(int)
df["esi"] = df["esi"].clip(1, 5)
df["register_time"] = df["register_time"].clip(0, 23)
df["age_ofvisit"] = df["age_ofvisit"].round().astype(int).clip(18, 100)
for c in F.VITAL_COLS:
    df[c] = df[c].round(1)
df["sex"] = np.where(rng.random(n) < np.where(y == 1, S["p_female"]["1"], S["p_female"]["0"]),
                     "Female", "Male")
years = sorted(S["year_probs"])
df["register_year"] = rng.choice([int(v) for v in years], n, p=[S["year_probs"][v] for v in years])

phr = np.array(S["phrases"])
w = {k: np.array(S["phrase_weight"][k]) / np.sum(S["phrase_weight"][k]) for k in ("0", "1")}
npk = sorted(S["n_phrases_probs"], key=int)
npp = [S["n_phrases_probs"][k] for k in npk]
text = []
for yy in y:
    k = max(1, int(rng.choice([int(x) for x in npk], p=npp)))
    parts = list(rng.choice(phr, size=k, replace=False, p=w[str(yy)]))
    if rng.random() < S["p_duration"]:
        i = rng.choice(len(S["durations"]), p=S["duration_probs"])
        num, unit = S["durations"][i]
        parts.append(f"{num} {unit}")
    text.append(" ".join(parts))
df["chief_complain"] = text

out = df[F.INPUT_COLUMNS + ["register_year", "revisit_72h_flag"]]
out.to_csv(a.out, index=False)
print(f"wrote {len(out)} synthetic rows ({int(y.sum())} positives) -> {a.out}")
