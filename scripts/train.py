"""Train the Level-1 random forest + isotonic model and write it to model/.

Usage: python scripts/train.py --data model_ready.csv --out model
Trains both released variants: "raw" (paper's final model) and "isotonic" (recalibrated).
Uses the hyper-parameters from the paper (no search). Temporal split by register_year:
train 2020-21, validation 2022 (chooses the decision threshold), test 2023.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ed_return import EDReturnModel  # noqa: E402
from ed_return import features as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="model")
ap.add_argument("--train-years", type=int, nargs="+", default=[2020, 2021])
ap.add_argument("--val-years", type=int, nargs="+", default=[2022])
ap.add_argument("--test-years", type=int, nargs="+", default=[2023])
ap.add_argument("--n-estimators", type=int, default=None, help="override (quick smoke tests only)")
a = ap.parse_args()

THRESH_GRID = np.linspace(0.05, 0.95, 19).round(4)


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


df = pd.read_csv(a.data)
tr, va, te = (df[df["register_year"].isin(y)].reset_index(drop=True)
              for y in (a.train_years, a.val_years, a.test_years))
y = lambda d: d["revisit_72h_flag"].astype(int).to_numpy()  # noqa: E731

# Fill value for missing first vitals = value the training rows carry (population median).
vital_fill = {c: float(tr[c].median()) for c in F.VITAL_COLS}

hp = {"n_estimators": a.n_estimators} if a.n_estimators else None
all_metrics = {}
for variant in ("raw", "isotonic"):
    model = EDReturnModel(hparams=hp, variant=variant).fit(tr, y(tr), vital_fill)

    p_val = model.predict_proba(va)
    f1s = [f1_score(y(va), (p_val >= t).astype(int), zero_division=0) for t in THRESH_GRID]
    model.threshold = float(THRESH_GRID[int(np.argmax(f1s))])

    metrics = {"threshold_from_validation": model.threshold}
    for name, d in (("validation", va), ("test", te)):
        if len(d) == 0 or y(d).sum() == 0:
            continue
        p = model.predict_proba(d)
        yy = y(d)
        pred = p >= model.threshold
        tp, fn = int(((pred == 1) & (yy == 1)).sum()), int(((pred == 0) & (yy == 1)).sum())
        tn, fp = int(((pred == 0) & (yy == 0)).sum()), int(((pred == 1) & (yy == 0)).sum())
        metrics[name] = dict(n=len(d), prevalence=round(float(yy.mean()), 4),
                             auroc=round(roc_auc_score(yy, p), 4),
                             auprc=round(average_precision_score(yy, p), 4),
                             f1=round(f1_score(yy, pred), 4),
                             sensitivity=round(tp / (tp + fn), 4), specificity=round(tn / (tn + fp), 4),
                             brier=round(brier_score_loss(yy, p), 5), ece=round(ece(yy, p), 5))
    all_metrics[variant] = metrics
    model.save(a.out)
print(json.dumps(all_metrics, indent=2))

meta = dict(hparams=model.hparams, seed=model.seed, vital_fill=model.vital_fill_,
            n_train=len(tr), n_val=len(va), n_test=len(te), numeric_features=F.NUMERIC_FEATURES,
            n_text_components=model.hparams["n_svd_components"], variants=all_metrics)
Path(a.out, "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print(f"saved models -> {a.out}/")
