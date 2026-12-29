"""Statistical evaluation utilities: Stratified K-Fold CV and Bootstrap 95% CIs."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class CrossValSummary:
    method_name: str
    cv_macro_f1_mean: float
    cv_macro_f1_std: float
    ci_95_low: float
    ci_95_high: float


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 400,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric 95% percentile bootstrap confidence interval for Macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        scores[i] = f1_score(y_true[idx], y_pred[idx], average="macro")
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


def paired_bootstrap_p_value(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 600,
    seed: int = 42,
) -> float:
    """One-sided paired bootstrap test checking H1: Macro-F1(pred_a) > Macro-F1(pred_b)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    losses_or_ties = 0
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro")
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro")
        if f1_a <= f1_b:
            losses_or_ties += 1
    return round((losses_or_ties + 1) / (n_resamples + 1), 4)


def evaluate_stratified_kfold(
    name: str,
    estimator: object,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> CrossValSummary:
    """Run Stratified K-Fold CV and aggregate out-of-fold predictions for bootstrap CI."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_scores: list[float] = []
    oof_preds = np.empty_like(y)

    for train_idx, val_idx in skf.split(X, y):
        model = clone(estimator)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        oof_preds[val_idx] = preds
        fold_scores.append(float(f1_score(y[val_idx], preds, average="macro")))

    ci_low, ci_high = bootstrap_macro_f1_ci(y, oof_preds, seed=seed)
    return CrossValSummary(
        method_name=name,
        cv_macro_f1_mean=round(float(np.mean(fold_scores)), 4),
        cv_macro_f1_std=round(float(np.std(fold_scores)), 4),
        ci_95_low=ci_low,
        ci_95_high=ci_high,
    )
