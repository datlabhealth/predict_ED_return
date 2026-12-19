# Input data dictionary

One row per ED visit. Extra columns are ignored. Column names are exact.

| Column | Type | Unit / values | Missing allowed? |
|---|---|---|---|
| `age_ofvisit` | number | years (adults, 18+) | no |
| `sex` | text | `Female` or `Male` | no (other values are scored as neither) |
| `esi` | integer | Emergency Severity Index, 1 (most urgent) to 5 | no |
| `register_time` | integer | hour of arrival, 0–23 | no |
| `chief_complain` | text | free-text chief complaint (Thai/English); duration phrases such as "2 วัน", "3 hr" are parsed | empty text is ok |
| `visit_count_prev_3d` | integer | ED visits in the 3 days before arrival | missing → 0 |
| `visit_count_prev_7d` | integer | visits in days 3–7 before arrival (non-overlapping band) | missing → 0 |
| `visit_count_prev_15d` | integer | visits in days 7–15 before arrival | missing → 0 |
| `visit_count_prev_30d` | integer | visits in days 15–30 before arrival | missing → 0 |
| `first_lbpn` | number | first diastolic BP, mmHg | yes → training median |
| `first_hbpn` | number | first systolic BP, mmHg | yes |
| `first_pr` | number | first pulse, /min | yes |
| `first_rr` | number | first respiratory rate, /min | yes |
| `first_bt` | number | first body temperature, °C | yes |
| `first_o2sat` | number | first oxygen saturation, % | yes |
| `first_ps` | number | first pain score, 0–10 | yes |
| `first_emv` | number | first Glasgow Coma Scale (E+M+V), 3–15 | yes |

Training-only columns (used by `train.py`, not by `predict.py`): `register_year` (for the temporal
split) and `revisit_72h_flag` (1 if this visit was followed by an unscheduled return within 72 h
of discharge; 0 otherwise).

Fill value for a missing vital sign is the training-population median stored in `model/metadata.json`.
Values are not range-checked: clean impossible readings (e.g. a temperature of 382) before scoring.
