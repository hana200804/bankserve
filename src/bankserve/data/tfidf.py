"""TF-IDF: fitted with scikit-learn, served with numpy only. Inputs are already normalized."""

import re
from collections import Counter
from itertools import pairwise

import numpy as np

from bankserve.contracts import N_FEATURES, TOKEN_PATTERN


def fit_tfidf(texts: list[str]) -> tuple[dict[str, int], np.ndarray]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=N_FEATURES,
        sublinear_tf=True,
        lowercase=False,
        token_pattern=TOKEN_PATTERN,
        dtype=np.float32,
    ).fit(texts)
    idf = np.zeros(N_FEATURES, np.float32)
    idf[: len(vectorizer.idf_)] = vectorizer.idf_
    return {term: int(i) for term, i in vectorizer.vocabulary_.items()}, idf


class Tfidf:
    def __init__(self, vocab: dict[str, int], idf: np.ndarray):
        self._vocab = vocab
        self._idf = idf
        self._tokenize = re.compile(TOKEN_PATTERN).findall

    def transform(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self._idf)), np.float32)
        for row, text in zip(out, texts, strict=True):
            tokens = self._tokenize(text)
            terms = tokens + [f"{a} {b}" for a, b in pairwise(tokens)]
            counts = Counter(self._vocab[t] for t in terms if t in self._vocab)
            if counts:
                idx = np.fromiter(counts, np.int64)
                values = (np.log(np.fromiter(counts.values(), np.float32)) + 1) * self._idf[idx]
                row[idx] = values / np.linalg.norm(values)
        return out

    def transform_one(self, normalized: str) -> np.ndarray:
        return self.transform([normalized])
