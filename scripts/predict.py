"""Score a CSV of ED visits.

Usage: python scripts/predict.py --input examples/sample_synthetic.csv --output preds.csv
Input columns: see DATA_DICTIONARY.md. Output: input row order + risk_72h_return (probability)
and flag_high_risk (probability >= the validated threshold).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ed_return import load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--output", default="predictions.csv")
ap.add_argument("--model", default=str(Path(__file__).resolve().parent.parent / "model"))
ap.add_argument("--variant", choices=["isotonic", "raw"], default="isotonic",
                help="isotonic = recalibrated probabilities (default); raw = paper's final model")
ap.add_argument("--threshold", type=float, default=None, help="default: threshold stored in the model")
a = ap.parse_args()

m = load_model(a.model, a.variant)
df = pd.read_csv(a.input)
t = m.threshold if a.threshold is None else a.threshold
p = m.predict_proba(df)
out = pd.DataFrame({"risk_72h_return": p.round(5), "flag_high_risk": (p >= t).astype(int)})
out.to_csv(a.output, index=False)
print(f"{len(out)} visits scored; {int(out.flag_high_risk.sum())} flagged at threshold {t:g} -> {a.output}")
