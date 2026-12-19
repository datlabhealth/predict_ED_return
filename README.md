# predict_ED_return — open-weight model for 72-hour emergency-department return

Predicts the chance that a patient discharged from the emergency department (ED) returns
**unscheduled within 72 hours**, using only information available at **triage**.
This repository releases the trained weights of the deployment model from our paper, the code to
retrain and apply it, and a 1,000-row **synthetic** example file.

> **Paper:** Rajborirug P, Techaratsami S, Senachakr P, Vongkulbhisal K, Sitthiprawiat P, Saoraya J,
> Musikatavorn K, Kijpaisalratana N. *When and for Whom Can 72-Hour Emergency Department Return Visits Be
> Predicted? Development and Temporal Validation of Triage-Time Machine Learning Models.* JACEP Open 2026.
> <https://doi.org/10.1016/j.acepjo.2026.100546>

The paper's own limits section applies: performance is concentrated among patients with a recent ED visit (AUROC 0.877 with a visit in the prior 3 days, 0.674 without).

**Research prototype. Not a medical device. Not validated outside the one Thai tertiary hospital it was built on.** See [Limits](#limits).

## What is in the release

| Path | Content |
|---|---|
| `model/ed_return_l1_rf_raw.joblib` | Paper's final model (4 MB): text features, scaler, random forest, uncalibrated scores |
| `model/ed_return_l1_rf_isotonic.joblib` | Same forest with isotonic recalibration (18 MB) |
| `model/metadata.json`, `model/model_card.md` | Features, split sizes, threshold, results, known issues |
| `scripts/predict.py` | CSV in, risk probabilities out |
| `scripts/prepare_data.py`, `scripts/train.py` | Rebuild the model from your own visit table |
| `examples/sample_synthetic_1000.csv` | 1,000 **synthetic** visits (not real patients) |
| `DATA_DICTIONARY.md` | Input columns, types, units |
| `tests/` | 9 tests: loading, prediction, missing inputs, training smoke test |

## How it relates to the paper

The paper compares five algorithms at three tiers (triage, in-stay, post-discharge) and finds the
**triage-tier (Level 1) random forest** best, with later information adding no discrimination. We release
that model in two forms: **`raw`** (the paper's final model; Table 2 and Figs 2–4) and **`isotonic`** (the
same forest with isotonic recalibration, which the paper reports lowers calibration error). Hyper-parameters
come from the paper's 40-trial Optuna search. Training used a temporal split:
**2020–21 train, 2022 validation (picks the threshold), 2023 test.**

Released models on the 2023 test set (35,353 visits, 3.7% returned within 72 h), threshold 0.10 chosen on 2022:

| Variant | AUROC | AUPRC | Sensitivity | Specificity | Brier | Calibration error |
|---|---|---|---|---|---|---|
| `raw` (paper Table 2, L1 random forest) | 0.763 | 0.344 | 0.397 | 0.978 | 0.0297 | 0.0093 |
| `isotonic` | 0.764 | 0.361 | 0.405 | 0.977 | 0.0285 | 0.0071 |

Use `isotonic` when you need trustworthy probabilities; use `raw` to match the paper's headline numbers.
These values are reproduced by `scripts/train.py` on the private data and stored in `model/metadata.json`.
Confidence intervals, the other models and tiers, decision-curve analysis, the prior-visit-count benchmark
(AUROC 0.646) and subgroup results are in the paper.

## Install

```bash
git clone https://github.com/datlabhealth/predict_ED_return.git && cd predict_ED_return
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pinned: the weights need scikit-learn 1.8.x
python -m pytest -q                    # expect: 9 passed
```

## Use the model

```bash
python scripts/predict.py --input examples/sample_synthetic_1000.csv --output predictions.csv
```

Output columns: `risk_72h_return` (probability, 0–1) and `flag_high_risk` (1 if the probability is at or
above 0.10, the threshold chosen on validation data; override with `--threshold`). Add `--variant raw` for the paper's uncalibrated model. Rows keep the input order.

In Python:

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from ed_return import load_model
model = load_model("model", variant="isotonic")  # or "raw"
risk = model.predict_proba(pd.read_csv("examples/sample_synthetic_1000.csv"))
```

Your input needs the columns in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). If you hold a visit log
(patient id + arrival time), `ed_return.features.history_features()` derives the prior-visit counts
and arrival hour for you.

## Retrain on your own data

```bash
python scripts/prepare_data.py --raw your_visits.csv --out model_ready.csv   # builds features; drops patient id
python scripts/train.py --data model_ready.csv --out my_model                # prints validation/test metrics
```

`your_visits.csv` columns are listed at the top of `scripts/prepare_data.py`. Our full dataset is
private patient data and is **not** included. Running `train.py` on the synthetic sample only proves
the code works; its metrics are meaningless.

## About the example data

`examples/sample_synthetic_1000.csv` is **synthetic**: generated by `scripts/make_synthetic_sample.py`
from aggregate statistics (per-outcome quantiles, a correlation matrix, and complaint phrases that
occur ≥200 times). Marginal distributions resemble the real cohort, but relationships between variables
are only roughly kept, and complaint text is assembled from common phrases, so it is often not
clinically coherent. **Do not use it to judge accuracy or for research findings.** No real record is
in the file.

## Limits

- One Thai tertiary-hospital ED, 2020–2023. Expect recalibration (and re-checking of the threshold) at any other site.
- Predicts *a return visit*, not harm. Many returns are not errors in care.
- Moderate discrimination: at threshold 0.10 about 4 in 10 returns are flagged, and about 2 in 100 non-returns are.
- Chief-complaint text is short mixed Thai/English; other styles of documentation will weaken that part.
- The ED-crowding input is not used by the released weights (see `model/model_card.md`).

## License

MIT (code and weights). See [LICENSE](LICENSE).
