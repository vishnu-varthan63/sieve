"""Candidate retrieval and classification strategies benchmarked by Sieve."""

import re
from typing import Protocol

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sieve.schemas import RetrievalDocument

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class RetrievalStrategy(Protocol):
    name: str

    def fit(self, corpus: list[RetrievalDocument]) -> None: ...
    def rank(self, query: str, top_k: int = 3) -> list[str]: ...


class LexicalJaccardStrategy:
    """Baseline exact-token Jaccard similarity retriever."""

    name = "lexical-jaccard"

    def __init__(self) -> None:
        self._docs: list[tuple[str, set[str]]] = []

    def fit(self, corpus: list[RetrievalDocument]) -> None:
        self._docs = [(d.doc_id, _tokens(f"{d.title} {d.text}")) for d in corpus]

    def rank(self, query: str, top_k: int = 3) -> list[str]:
        q_tok = _tokens(query)
        scored = [
            (len(q_tok & d_tok) / max(len(q_tok | d_tok), 1), doc_id)
            for doc_id, d_tok in self._docs
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc_id for _, doc_id in scored[:top_k]]


class TfidfCosineStrategy:
    """TF-IDF unigram + bigram cosine retrieval."""

    name = "tfidf-cosine"

    def __init__(self) -> None:
        self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._ids: list[str] = []
        self._matrix = None

    def fit(self, corpus: list[RetrievalDocument]) -> None:
        self._ids = [d.doc_id for d in corpus]
        self._matrix = self._vec.fit_transform([f"{d.title}. {d.text}" for d in corpus])

    def rank(self, query: str, top_k: int = 3) -> list[str]:
        q_vec = self._vec.transform([query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        order = np.argsort(sims)[::-1][:top_k]
        return [self._ids[i] for i in order]


class HybridSublinearStrategy:
    """Sublinear TF-IDF (word + char_wb n-grams) blended with lexical overlap."""

    name = "hybrid-sublinear-rerank"

    def __init__(self) -> None:
        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        )
        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._ids: list[str] = []
        self._tokens: list[set[str]] = []
        self._word_mat = None
        self._char_mat = None

    def fit(self, corpus: list[RetrievalDocument]) -> None:
        texts = [f"{d.title}. {d.text}" for d in corpus]
        self._ids = [d.doc_id for d in corpus]
        self._tokens = [_tokens(t) for t in texts]
        self._word_mat = self._word_vec.fit_transform(texts)
        self._char_mat = self._char_vec.fit_transform(texts)

    def rank(self, query: str, top_k: int = 3) -> list[str]:
        w_sim = cosine_similarity(self._word_vec.transform([query]), self._word_mat).ravel()
        c_sim = cosine_similarity(self._char_vec.transform([query]), self._char_mat).ravel()
        q_tok = _tokens(query)
        lex = np.array(
            [len(q_tok & d_tok) / max(len(q_tok | d_tok), 1) for d_tok in self._tokens],
            dtype=float,
        )
        blended = 0.50 * w_sim + 0.30 * c_sim + 0.20 * lex
        order = np.argsort(blended)[::-1][:top_k]
        return [self._ids[i] for i in order]


def build_fault_classifiers(seed: int = 42) -> list[tuple[str, object]]:
    """Return candidate fault-detection classifiers for head-to-head benchmarking."""
    return [
        (
            "linear-logreg",
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        ),
        (
            "random-forest-100",
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        ),
        (
            "mlp-64x32",
            make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=900,
                    learning_rate_init=0.002,
                    alpha=0.001,
                    random_state=seed,
                ),
            ),
        ),
    ]
