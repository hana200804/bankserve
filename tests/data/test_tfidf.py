import json
import subprocess
import sys

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from bankserve.contracts import N_FEATURES, normalize
from bankserve.data import baseline
from bankserve.data.prepare import load_split, prepare
from bankserve.data.tfidf import Tfidf, fit_tfidf

EDGE_CASES = [
    "thẻ thẻ thẻ thẻ thẻ",
    normalize("The\u0309 tie\u0302\u0300n mâ\u0301t"),
    "the\u0309 tie\u0302\u0300n",  # decomposed input that skipped normalize()
    "zzz qqq xyz",
    "thẻ zzz tiền",
    "",
    "a ? !",
    "thẻ " * 300,
]


def reference(texts):
    return TfidfVectorizer(
        ngram_range=(1, 2), max_features=N_FEATURES, sublinear_tf=True, lowercase=False, dtype=np.float32
    ).fit(texts)


def test_matches_sklearn_and_pads_small_vocabularies(synthetic_rows):
    texts = [normalize(r[0]) for r in synthetic_rows]
    vocab, idf = fit_tfidf(texts)
    assert idf.dtype == np.float32 and idf.shape == (N_FEATURES,) and np.isfinite(idf).all()
    assert len(vocab) < N_FEATURES
    tfidf = Tfidf(json.loads(json.dumps(vocab)), idf)

    cases = EDGE_CASES + texts[:200]
    got = tfidf.transform(cases)
    want = reference(texts).transform(cases).toarray()
    assert got.dtype == np.float32 and got.shape == (len(cases), N_FEATURES)
    assert np.abs(got[:, : want.shape[1]] - want).max() <= 1e-6
    assert not got[:, want.shape[1] :].any()
    for i in (3, 5, 6):
        assert not got[i].any()
    assert np.array_equal(np.vstack([tfidf.transform_one(t) for t in cases]), got)


def test_baseline_fits_on_train_only_and_never_reads_test(processed, monkeypatch):
    seen = []
    monkeypatch.setattr(baseline, "fit_tfidf", lambda texts: seen.append(texts) or fit_tfidf(texts))
    fitted = []
    fit = baseline.LinearSVC.fit
    monkeypatch.setattr(baseline.LinearSVC, "fit", lambda m, x, y: fitted.append(y) or fit(m, x, y))
    (processed / "test.jsonl").unlink()
    metrics = baseline.train_linear_svc(processed)
    assert seen == [load_split(processed, "train").texts]
    assert len(fitted) == 1 and np.array_equal(fitted[0], load_split(processed, "train").labels)
    assert 0 <= metrics["dev_macro_f1"] <= 1

    train_only = {t for text in seen[0] for t in text.split()}
    assert {t for term in fit_tfidf(seen[0])[0] for t in term.split()} <= train_only


def test_serving_import_does_not_need_training_packages():
    code = "import sys, bankserve.data.tfidf; assert not {'sklearn', 'scipy', 'duckdb'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.real_data
def test_real_dev_matches_sklearn_and_baseline_score(real_raw, tmp_path):
    prepare(real_raw, tmp_path)
    train, dev = load_split(tmp_path, "train").texts, load_split(tmp_path, "dev").texts
    vocab, idf = fit_tfidf(train)
    assert len(vocab) == N_FEATURES
    cases = dev + EDGE_CASES
    want = reference(train).transform(cases).toarray()
    assert np.abs(Tfidf(vocab, idf).transform(cases) - want).max() <= 1e-6
    assert baseline.train_linear_svc(tmp_path)["dev_macro_f1"] == pytest.approx(0.8778, abs=5e-4)
