# Model card — Level-1 (triage) random forest (raw and isotonic-recalibrated)

Paper: Rajborirug et al., JACEP Open 2026, <https://doi.org/10.1016/j.acepjo.2026.100546>. Two variants are released: `raw` (the paper's final model, uncalibrated scores) and `isotonic`.

**Task.** Probability that an ED visit is followed by an unscheduled return within 72 h of discharge.
**Intended use.** Research and prototyping of triage-time return-risk flags. Not a diagnostic device; do not use as the sole basis for any clinical decision.

**Data.** One Thai tertiary-hospital ED, 107,831 adult visits 2020–2023, 3.0% positive. Not released.
**Split (by year).** Train 2020–21: 43,546 (2.34% positive) · Validation 2022: 28,932 (3.16%) · Test 2023: 35,353 (3.69%).

**Features (21 active numeric + 7 text components).** Prior-visit counts (4 bands), age, arrival hour and shift, parsed
duration/urgency from the complaint, ESI, sex, 8 first vital signs, 7 text components
(TF-IDF of the complaint, 1-grams, 2,000-term vocabulary, reduced by truncated SVD). Missing vitals are filled with training medians.

**Model.** `RandomForestClassifier(n_estimators=450, max_depth=10, min_samples_split=4, max_features="sqrt", random_state=41)`
as is (`raw`), or wrapped in `CalibratedClassifierCV(method="isotonic", cv=5)` (`isotonic`: five forests, probabilities averaged). No resampling or class weights.
Decision threshold 0.10 maximises F1 on the 2022 validation year.

**Results (test 2023, threshold 0.10 for both).**
- `raw`: AUROC 0.7635 · AUPRC 0.3444 · F1 0.4036 · sensitivity 0.3969 · specificity 0.9781 · Brier 0.02972 · calibration error 0.00931 (= paper Table 2, L1 random forest).
- `isotonic`: AUROC 0.7642 · AUPRC 0.3613 · F1 0.4029 · sensitivity 0.4054 · specificity 0.9767 · Brier 0.02848 · calibration error 0.00711.
- Validation 2022 (raw / isotonic): AUROC 0.7294 / 0.7316.
The paper's patient-stratified split (no patient in both train and test) lowers AUROC to 0.717; part of the result comes from recognising returning patients.

## Known issues

1. **ED-crowding input is inactive.** The paper describes a concurrent ED census measure as a Level-1 predictor
   (`num_patient_arrive`), but in the run that produced the paper's numbers this column was constant 0
   (a datetime-unit mismatch), so the forest never uses it. The released weights are that exact model, to
   reproduce the paper; the column is fixed to 0 internally and is not an input. A corrected feature would
   change results slightly and requires retraining.
2. **Weights reveal some training structure.** Trees have depth ≤10 but minimum leaf size 1 (19% of leaves
   hold a single training visit), so thresholds on exact age or vitals could in principle hint at individual
   training visits. The text vocabulary only keeps terms seen in ≥7 training notes.
3. **Single-site.** No external validation of this model. Calibration will drift elsewhere; recalibrate locally.
4. **Library versions.** Pickled scikit-learn objects only load reliably with the pinned version (1.8.x).

## Reproducing the weights

`scripts/prepare_data.py` then `scripts/train.py` on the private table reproduces the metrics above to 4 decimals (seed 41).
