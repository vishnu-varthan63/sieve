"""Blend-weight hyperparameter optimizer and per-class confusion matrix reporting."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from sieve.datasets import RETRIEVAL_CORPUS, RETRIEVAL_QUERIES
from sieve.strategies import HybridSublinearStrategy


@dataclass(frozen=True)
class WeightGridPoint:
    w_word: float
    w_char: float
    w_lex: float
    top1_accuracy: float
    mrr_at_3: float


def optimize_hybrid_weights() -> list[WeightGridPoint]:
    """Grid-search retrieval blend weights (word TF-IDF, char_wb n-grams, lexical overlap)."""
    candidates = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.50, 0.30, 0.20),
        (0.35, 0.50, 0.15),
        (0.25, 0.65, 0.10),
    ]
    strategy = HybridSublinearStrategy()
    strategy.fit(RETRIEVAL_CORPUS)

    grid_results: list[WeightGridPoint] = []
    for w_w, w_c, w_l in candidates:
        hits = 0
        mrr = 0.0
        for sample in RETRIEVAL_QUERIES:
            from sklearn.metrics.pairwise import cosine_similarity
            from sieve.strategies import _tokens

            w_sim = cosine_similarity(strategy._word_vec.transform([sample.query]), strategy._word_mat).ravel()
            c_sim = cosine_similarity(strategy._char_vec.transform([sample.query]), strategy._char_mat).ravel()
            q_tok = _tokens(sample.query)
            lex = np.array(
                [len(q_tok & d_tok) / max(len(q_tok | d_tok), 1) for d_tok in strategy._tokens],
                dtype=float,
            )
            blended = w_w * w_sim + w_c * c_sim + w_l * lex
            order = np.argsort(blended)[::-1][:3]
            ranked = [strategy._ids[i] for i in order]
            if ranked and ranked[0] == sample.expected_doc_id:
                hits += 1
            if sample.expected_doc_id in ranked:
                mrr += 1.0 / (ranked.index(sample.expected_doc_id) + 1)
        n = len(RETRIEVAL_QUERIES)
        grid_results.append(
            WeightGridPoint(
                w_word=w_w,
                w_char=w_c,
                w_lex=w_l,
                top1_accuracy=round(hits / n, 4),
                mrr_at_3=round(mrr / n, 4),
            )
        )
    return grid_results


def build_error_analysis(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[list[list[int]], str]:
    """Return 4x4 confusion matrix and formatted per-class precision/recall/F1 summary."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    report_str = classification_report(
        y_true,
        y_pred,
        target_names=["nominal", "cavitation", "acoustic-loss", "imu-drift"],
        digits=4,
    )
    return cm, report_str
