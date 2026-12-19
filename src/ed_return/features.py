"""Feature building for the Level-1 (triage-time) model.

Input = one row per ED visit, with the columns listed in INPUT_COLUMNS.
All feature logic is deterministic and uses no training-data statistics,
except the fill values for missing first vital signs, which the model stores.
"""
import re

import numpy as np
import pandas as pd

VITAL_STEMS = ["lbpn", "hbpn", "pr", "rr", "bt", "o2sat", "ps", "emv"]
VITAL_COLS = [f"first_{s}" for s in VITAL_STEMS]
COUNT_COLS = ["visit_count_prev_3d", "visit_count_prev_7d",
              "visit_count_prev_15d", "visit_count_prev_30d"]

INPUT_COLUMNS = (
    COUNT_COLS
    + ["age_ofvisit", "register_time", "esi", "sex", "chief_complain"]
    + VITAL_COLS
)

# Order of the numeric block fed to the scaler / model (kept identical to the paper code).
NUMERIC_FEATURES = (
    COUNT_COLS
    + ["age_ofvisit", "register_time", "register_group", "num_patient_arrive",
       "chief_complaint_time_missing", "chief_complaint_total_hr",
       "chief_complaint_urgent_level", "esi", "sex_Female", "sex_Male"]
    + VITAL_COLS
)

_TIME_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(นาที|ชม\.?|ชั่วโมง|วัน|สัปดาห์|อาทิตย์|เดือน|"
    r"min\.?s?|hr\.?s?|hour\.?s?|day\.?s?|wk\.?s?|week\.?s?|month\.?s?)",
    re.IGNORECASE,
)
# unit -> (hours multiplier, urgency level)
_UNIT_MAP = {
    "นาที": (1 / 60, 1), "ชม": (1, 2), "ชั่วโมง": (1, 2), "วัน": (24, 3),
    "สัปดาห์": (24 * 7, 4), "อาทิตย์": (24 * 7, 4), "เดือน": (24 * 30, 5),
    "min": (1 / 60, 1), "mins": (1 / 60, 1), "hr": (1, 2), "hrs": (1, 2),
    "hour": (1, 2), "hours": (1, 2), "day": (24, 3), "days": (24, 3),
    "wk": (24 * 7, 4), "wks": (24 * 7, 4), "week": (24 * 7, 4), "weeks": (24 * 7, 4),
    "month": (24 * 30, 5), "months": (24 * 30, 5),
}


def parse_chief_complaint(text):
    """Return (time_missing, total_hours, urgency_level) parsed from the free-text complaint.

    urgency_level = shortest duration unit mentioned (1=minutes ... 5=months, 0 = none)."""
    total_hr, min_level = 0.0, None
    for num, unit in _TIME_RE.findall("" if pd.isna(text) else str(text)):
        info = _UNIT_MAP.get(unit.lower().rstrip("."))
        if info is None:
            continue
        total_hr += float(num) * info[0]
        min_level = info[1] if min_level is None else min(min_level, info[1])
    has_time = min_level is not None
    return int(not has_time), round(total_hr, 4), (min_level if has_time else 0)


def check_columns(df):
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")


def build_numeric(df, vital_fill):
    """Numeric feature matrix (n_rows x len(NUMERIC_FEATURES)) as float array."""
    check_columns(df)
    out = pd.DataFrame(index=df.index)
    for c in COUNT_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    out["age_ofvisit"] = pd.to_numeric(df["age_ofvisit"], errors="coerce")
    out["register_time"] = pd.to_numeric(df["register_time"], errors="coerce")
    out["register_group"] = np.where(out["register_time"].between(0, 7), 2, 4)
    # NOTE: the paper's training run had this ED-crowding column constant at 0 (a datetime-unit
    # issue in the original feature code), so the released weights never use it. It is kept as a
    # fixed zero so the weights reproduce the paper exactly. See model/model_card.md.
    out["num_patient_arrive"] = 0.0
    parsed = np.array([parse_chief_complaint(t) for t in df["chief_complain"]], dtype=float)
    out["chief_complaint_time_missing"] = parsed[:, 0]
    out["chief_complaint_total_hr"] = parsed[:, 1]
    out["chief_complaint_urgent_level"] = parsed[:, 2]
    out["esi"] = pd.to_numeric(df["esi"], errors="coerce")
    out["sex_Female"] = (df["sex"] == "Female").astype(float)
    out["sex_Male"] = (df["sex"] == "Male").astype(float)
    for c in VITAL_COLS:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(vital_fill[c])
    out = out[NUMERIC_FEATURES]
    # age / time / crowding / esi have no stored fill in the paper pipeline; reject NaNs loudly.
    bad = out.columns[out.isna().any()].tolist()
    if bad:
        raise ValueError(f"Missing/non-numeric values in required fields: {bad}")
    return out.to_numpy(dtype=float)


def build_text(df):
    return df["chief_complain"].fillna("").astype(str).to_numpy()


def history_features(visits):
    """Derive visit-count and crowding columns from a hospital visit log.

    `visits` needs: hn (patient id), register_datetime.
    Adds visit_count_prev_{3,7,15,30}d (non-overlapping bands: 0-3, 3-7, 7-15, 15-30 days
    before arrival) and register_time (hour of arrival). Counts are only meaningful if the log covers the previous 30 days."""
    v = visits.copy()
    reg = pd.to_datetime(v["register_datetime"], errors="coerce")
    v["register_time"] = reg.dt.hour

    def prev_n(n_days):
        cutoff = np.timedelta64(n_days, "D")
        tmp = pd.DataFrame({"hn": v["hn"].values, "t": reg.values,
                            "i": np.arange(len(v))}).sort_values(["hn", "t"])
        res = np.zeros(len(v), dtype=int)
        for _, g in tmp.groupby("hn", sort=False):
            t, idx, left = g["t"].values, g["i"].values, 0
            for k in range(len(t)):
                while (t[k] - t[left]) > cutoff:
                    left += 1
                res[idx[k]] = k - left
        return res

    p3, p7, p15, p30 = (prev_n(d) for d in (3, 7, 15, 30))
    v["visit_count_prev_3d"], v["visit_count_prev_7d"] = p3, p7 - p3
    v["visit_count_prev_15d"], v["visit_count_prev_30d"] = p15 - p7, p30 - p15
    return v
