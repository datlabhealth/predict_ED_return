"""Level-1 random forest + isotonic recalibration, as one saveable object."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from . import features as F

# Hyper-parameters selected by Bayesian optimisation (Paper 1, EXP-020, 40 Optuna trials).
PAPER_HPARAMS = dict(
    ngram_range=(1, 1), n_svd_components=7, tfidf_max_features=2000,
    n_estimators=450, max_depth=10, min_samples_split=4, max_features="sqrt",
)
SEED = 41
MODEL_FILE = "ed_return_l1_rf_isotonic.joblib"


class EDReturnModel:
    def __init__(self, hparams=None, seed=SEED):
        self.hparams = dict(PAPER_HPARAMS, **(hparams or {}))
        self.seed = seed
        self.threshold = 0.10  # overwritten by train.py with the validation-chosen value

    def _make_rf(self):
        h = self.hparams
        return RandomForestClassifier(
            n_estimators=h["n_estimators"], max_depth=h["max_depth"],
            min_samples_split=h["min_samples_split"], max_features=h["max_features"],
            random_state=self.seed, n_jobs=-1)

    def _design(self, df, fit=False):
        num = F.build_numeric(df, self.vital_fill_)
        txt = F.build_text(df)
        if fit:
            h = self.hparams
            self.tfidf_ = TfidfVectorizer(analyzer="word", ngram_range=tuple(h["ngram_range"]),
                                          max_features=h["tfidf_max_features"], sublinear_tf=True)
            self.svd_ = TruncatedSVD(n_components=h["n_svd_components"], random_state=self.seed)
            text_block = self.svd_.fit_transform(self.tfidf_.fit_transform(txt))
            X = np.hstack([num, text_block])
            self.scaler_ = StandardScaler().fit(X)
        else:
            X = np.hstack([num, self.svd_.transform(self.tfidf_.transform(txt))])
        return self.scaler_.transform(X)

    def fit(self, df, y, vital_fill):
        """Fit text features, scaler, and the 5-fold isotonic-calibrated random forest."""
        self.vital_fill_ = {k: float(v) for k, v in vital_fill.items()}
        X = self._design(df, fit=True)
        self.model_ = CalibratedClassifierCV(estimator=self._make_rf(), method="isotonic", cv=5)
        self.model_.fit(X, np.asarray(y).astype(int))
        return self

    def predict_proba(self, df):
        """Calibrated probability of an unscheduled return within 72 h of discharge."""
        return self.model_.predict_proba(self._design(df))[:, 1]

    def predict(self, df, threshold=None):
        t = self.threshold if threshold is None else threshold
        return (self.predict_proba(df) >= t).astype(int)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / MODEL_FILE, compress=3)


def load_model(path="model"):
    """Load the saved model from a directory or a .joblib file."""
    p = Path(path)
    if p.is_dir():
        p = p / MODEL_FILE
    return joblib.load(p)
