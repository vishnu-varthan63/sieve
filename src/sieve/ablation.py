"""Feature-group and hyperparameter ablation runner for fault classification."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class AblationPoint:
    ablation_name: str
    feature_count: int
    macro_f1: float
    delta_vs_full: float


def run_feature_ablation(
    estimator: object,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> list[AblationPoint]:
    """Measure Macro-F1 sensitivity when dropping leading/trailing sensor feature blocks."""
    full_model = clone(estimator)
    full_model.fit(X_train, y_train)
    full_f1 = float(f1_score(y_test, full_model.predict(X_test), average="macro"))

    slices: list[tuple[str, np.ndarray]] = [
        ("all-features", np.arange(X_train.shape[1])),
        ("drop-last-4-features", np.arange(X_train.shape[1] - 4)),
        ("drop-first-4-features", np.arange(4, X_train.shape[1])),
        ("core-8-features", np.arange(0, min(8, X_train.shape[1]))),
    ]
    points: list[AblationPoint] = []
    for name, cols in slices:
        m = clone(estimator)
        m.fit(X_train[:, cols], y_train)
        score = float(f1_score(y_test, m.predict(X_test[:, cols]), average="macro"))
        points.append(
            AblationPoint(
                ablation_name=name,
                feature_count=int(len(cols)),
                macro_f1=round(score, 4),
                delta_vs_full=round(score - full_f1, 4),
            )
        )
    return points
