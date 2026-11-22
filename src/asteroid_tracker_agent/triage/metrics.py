"""Metrics for triage decisions. Labels: 1 = real single object (pure), 0 = false link (wrong).

Class-conditional rates are the primary numbers because the evaluation may use class-balanced
samples; `precision_at_prevalence` re-weights to the natural share of false links.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(decision: np.ndarray, y: np.ndarray) -> dict:
    """decision/y are 0/1 arrays. 'accept' = 1."""
    decision, y = np.asarray(decision).astype(int), np.asarray(y).astype(int)
    tp = int(((decision == 1) & (y == 1)).sum())
    fn = int(((decision == 0) & (y == 1)).sum())
    fp = int(((decision == 1) & (y == 0)).sum())
    tn = int(((decision == 0) & (y == 0)).sum())
    tpr = tp / max(tp + fn, 1)           # real tracklets kept
    fpr = fp / max(fp + tn, 1)           # false links wrongly accepted
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "tpr": tpr, "fpr": fpr,
            "balanced_accuracy": (tpr + (1 - fpr)) / 2}


def precision_at_prevalence(tpr: float, fpr: float, wrong_share: float) -> float:
    """Share of accepted tracklets that are real when `wrong_share` of all tracklets are false links."""
    good = (1 - wrong_share) * tpr
    bad = wrong_share * fpr
    return float(good / (good + bad)) if (good + bad) else float("nan")


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def tpr_at_fpr(scores: np.ndarray, y: np.ndarray, target_fpr: float) -> float:
    """Share of real tracklets kept by the best threshold rule `score >= t` that accepts at most `target_fpr`
    of false links. Tied scores are kept or rejected together (no random tie-breaking), so the result is an
    operating point a deterministic method can really use; accepting nothing (0.0) is always allowed.

    (Until 2026-11-22 this used one threshold `score > neg[floor(0.95 n)]`, which rejected every score tied
    with that false link: review item M8. Methods with few distinct scores, like the LLM's stated
    probabilities, were understated.)"""
    scores, y = np.asarray(scores, float), np.asarray(y).astype(int)
    neg, pos = np.sort(scores[y == 0]), np.sort(scores[y == 1])
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    t = np.unique(scores)
    fpr = (len(neg) - np.searchsorted(neg, t, side="left")) / len(neg)
    tpr = (len(pos) - np.searchsorted(pos, t, side="left")) / len(pos)
    ok = fpr <= target_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def bootstrap_ci(values_fn, n: int, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of values_fn(indices) over bootstrap resamples of range(n)."""
    rng = np.random.default_rng(seed)
    stats = [values_fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    stats = [s for s in stats if np.isfinite(s)]
    return float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))
