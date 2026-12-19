import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ed_return import features as F
from ed_return import load_model

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "examples" / "sample_synthetic_1000.csv"


def test_sample_has_required_columns():
    df = pd.read_csv(SAMPLE)
    assert set(F.INPUT_COLUMNS) <= set(df.columns)
    assert len(df) == 1000


def test_predict_shape_and_range():
    m = load_model(ROOT / "model")
    p = m.predict_proba(pd.read_csv(SAMPLE))
    assert p.shape == (1000,)
    assert np.all((p >= 0) & (p <= 1)) and np.isfinite(p).all()
    assert 0.0 < p.mean() < 0.2  # prevalence is a few percent


def test_missing_vitals_are_filled():
    df = pd.read_csv(SAMPLE).head(20)
    df.loc[:, F.VITAL_COLS] = np.nan
    p = load_model(ROOT / "model").predict_proba(df)
    assert np.isfinite(p).all()


def test_missing_column_is_rejected():
    df = pd.read_csv(SAMPLE).drop(columns=["esi"])
    try:
        load_model(ROOT / "model").predict_proba(df)
    except ValueError as e:
        assert "esi" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_chief_complaint_parser():
    assert F.parse_chief_complaint("ปวดท้อง 2 วัน") == (0, 48.0, 3)
    assert F.parse_chief_complaint("fever 3 hr PTA") == (0, 3.0, 2)
    assert F.parse_chief_complaint("ไข้") == (1, 0.0, 0)


def test_released_weights_match_paper_numbers():
    meta = json.loads((ROOT / "model" / "metadata.json").read_text())
    raw, iso = meta["variants"]["raw"]["test"], meta["variants"]["isotonic"]["test"]
    # paper Table 2, L1 random forest: AUROC 0.763, AUPRC 0.344, Brier 0.0297, ECE 0.0093
    assert (raw["auroc"], raw["auprc"], raw["brier"], raw["ece"]) == (0.7635, 0.3444, 0.02972, 0.00931)
    assert (iso["auroc"], iso["brier"], iso["ece"]) == (0.7642, 0.02848, 0.00711)


def test_raw_variant_loads_and_predicts():
    p = load_model(ROOT / "model", variant="raw").predict_proba(pd.read_csv(SAMPLE))
    assert p.shape == (1000,) and np.all((p >= 0) & (p <= 1))


def test_predict_cli(tmp_path):
    out = tmp_path / "p.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "predict.py"), "--input", str(SAMPLE),
                    "--output", str(out)], check=True)
    r = pd.read_csv(out)
    assert list(r.columns) == ["risk_72h_return", "flag_high_risk"] and len(r) == 1000


def test_train_smoke(tmp_path):
    """Training runs end to end on the synthetic sample (tiny forest; numbers are meaningless)."""
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train.py"), "--data", str(SAMPLE),
                    "--out", str(tmp_path / "m"), "--n-estimators", "10"], check=True,
                   capture_output=True)
    assert (tmp_path / "m" / "metadata.json").exists()
    assert (tmp_path / "m" / "ed_return_l1_rf_raw.joblib").exists()
