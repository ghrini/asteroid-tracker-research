"""Non-LLM triage baselines. Each scores tracklets (higher = more likely a real single object).

- AcceptAll:   the linker as it is (no triage).
- RateRule:    a transparent hand rule: accept when the apparent rate is within a main-belt-like range.
- Stump:       the single best feature threshold, learned on the tune nights.
- LogReg:      standardised logistic regression on all features.
- GradBoost:   gradient-boosted trees (sklearn HistGradientBoosting) on all features.
Trained on tune nights only; evaluated on test nights. Labels are 1 = pure, 0 = wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from asteroid_tracker_agent.triage.features import FEATURE_COLUMNS


class Baseline:
    name = "baseline"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Baseline:
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def decide(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.score(X) >= threshold).astype(int)


class AcceptAll(Baseline):
    name = "accept_all"

    def score(self, X):
        return np.ones(len(X))


class RateRule(Baseline):
    """Accept if 0.03 <= rate <= max_rate deg/day. `max_rate` is a human choice, not learned."""

    def __init__(self, max_rate: float = 1.0, min_rate: float = 0.03):
        self.max_rate, self.min_rate = max_rate, min_rate
        self.name = f"rate_rule_le_{max_rate:g}"

    def score(self, X):
        r = X["rate_deg_day"].to_numpy()
        return ((r >= self.min_rate) & (r <= self.max_rate)).astype(float)


class Stump(Baseline):
    name = "stump"

    def fit(self, X, y):
        best = (-1.0, None, None, 1)
        for col in FEATURE_COLUMNS:
            v = X[col].to_numpy()
            for thr in np.unique(np.quantile(v, np.linspace(0.02, 0.98, 49))):
                for sign in (1, -1):
                    pred = (sign * (v - thr) >= 0).astype(int)
                    tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
                    tnr = (1 - pred[y == 0]).mean() if (y == 0).any() else 0.0
                    bal = (tpr + tnr) / 2
                    if bal > best[0]:
                        best = (bal, col, thr, sign)
        _, self.col, self.thr, self.sign = best
        self.name = f"stump({self.col} {'>=' if self.sign > 0 else '<='} {self.thr:.3g})"
        return self

    def score(self, X):
        return (self.sign * (X[self.col].to_numpy() - self.thr) >= 0).astype(float)


class LogReg(Baseline):
    name = "logreg"

    def __init__(self, c: float = 1.0):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))

    def fit(self, X, y):
        self.model.fit(X[FEATURE_COLUMNS].to_numpy(), y)
        return self

    def score(self, X):
        return self.model.predict_proba(X[FEATURE_COLUMNS].to_numpy())[:, 1]


class GradBoost(Baseline):
    name = "gradboost"

    def __init__(self, seed: int = 0):
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                                    random_state=seed)

    def fit(self, X, y):
        self.model.fit(X[FEATURE_COLUMNS].to_numpy(), y)
        return self

    def score(self, X):
        return self.model.predict_proba(X[FEATURE_COLUMNS].to_numpy())[:, 1]


def default_baselines():
    return [AcceptAll(), RateRule(1.0), RateRule(3.5), Stump(), LogReg(), GradBoost()]
