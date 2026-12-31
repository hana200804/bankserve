"""Cheap reference model. Scores dev only; the test split is never read here."""

import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from bankserve.contracts import N_LABELS, SEED
from bankserve.data.prepare import load_split
from bankserve.data.tfidf import Tfidf, fit_tfidf


def train_linear_svc(processed_dir: Path) -> dict:
    train, dev = load_split(processed_dir, "train"), load_split(processed_dir, "dev")

    start = time.perf_counter()
    tfidf = Tfidf(*fit_tfidf(train.texts))
    features = csr_matrix(tfidf.transform(train.texts))
    tfidf_fit_s = time.perf_counter() - start
    start = time.perf_counter()
    model = LinearSVC(random_state=SEED).fit(features, train.labels)
    svc_fit_s = time.perf_counter() - start

    for text in dev.texts[:100]:  # warm-up
        model.predict(tfidf.transform_one(text))
    predicted, micros = [], []
    for text in dev.texts:
        start = time.perf_counter_ns()
        predicted.append(model.predict(tfidf.transform_one(text))[0])
        micros.append((time.perf_counter_ns() - start) / 1000)
    p50, p95 = np.percentile(micros, [50, 95])
    macro_f1 = f1_score(dev.labels, predicted, labels=range(N_LABELS), average="macro", zero_division=0)
    return {
        "dev_macro_f1": float(macro_f1),
        "dev_accuracy": float(accuracy_score(dev.labels, predicted)),
        "tfidf_fit_s": tfidf_fit_s,
        "svc_fit_s": svc_fit_s,
        "predict_one_p50_us": float(p50),  # TF-IDF and SVC, text already normalized
        "predict_one_p95_us": float(p95),
    }
