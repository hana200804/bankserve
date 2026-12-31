import json

import numpy as np
import pytest

from bankserve.contracts import N_LABELS, decide, softmax
from bankserve.train import metrics
from bankserve.train.metrics import evaluate, select_threshold


def logits_for(predicted, scores):
    """One row per prediction, whose softmax top score is the requested one."""
    out = np.zeros((len(predicted), N_LABELS), np.float32)
    scores = np.asarray(scores, np.float64)
    out[np.arange(len(predicted)), predicted] = np.log(scores / (1 - scores) * (N_LABELS - 1))
    return out


def test_evaluate_matches_hand_computed_values():
    logits = logits_for([0, 1, 1, 5], [0.9] * 4)
    logits[3, 2] = 1  # row 3 is wrong at top-1 but its label is second
    result = json.loads(json.dumps(evaluate(logits, np.array([0, 0, 1, 2]))))
    # Class 0: P 1, R 1/2, F1 2/3. Class 1: P 1/2, R 1, F1 2/3. The other 75 classes score 0.
    assert result["macro_f1"] == pytest.approx((2 / 3 + 2 / 3) / 77)
    assert result["accuracy"] == 0.5
    # Row 1 predicts class 1, and ties behind it resolve to the lowest index, which is its label 0.
    assert result["top3_accuracy"] == 1.0
    assert result["recall"][:3] == [0.5, 1.0, 0.0]
    assert result["support"][:4] == [2, 1, 1, 0]
    assert len(result["recall"]) == len(result["support"]) == len(result["confusion_matrix"]) == 77
    assert result["confusion_matrix"][0][:2] == [1, 1]
    assert result["confusion_matrix"][2][5] == 1


def test_absent_class_still_counts_in_macro_f1():
    labels = np.arange(N_LABELS - 1)
    assert evaluate(logits_for(labels, [0.9] * 76), labels)["macro_f1"] == pytest.approx(76 / 77)


def test_tied_scores_are_accepted_or_rejected_together():
    logits = logits_for([0] * 6, [0.9] * 4 + [0.8] * 2)
    labels = np.array([0, 0, 0, 0, 0, 1])
    strict = select_threshold(logits, labels)
    assert (strict["suggested"], strict["suggested_correct"], strict["rows"]) == (4, 4, 6)
    assert 0.8 < strict["threshold"] < 0.9
    assert strict["coverage"] == pytest.approx(4 / 6) and strict["coverage_target_met"]
    assert select_threshold(logits, labels, min_accuracy=5 / 6)["coverage"] == 1.0


def test_threshold_looks_past_an_early_mistake():
    labels = np.array([1] + [0] * 19)  # the most confident row is wrong, 19 of 20 are right overall
    result = select_threshold(logits_for([0] * 20, np.linspace(0.99, 0.5, 20)), labels)
    assert (result["coverage"], result["accuracy"]) == (1.0, 0.95)


def test_coverage_target_is_half_of_the_rows():
    for right in (50, 49):
        labels = np.array([0] * right + [1] * (100 - right))
        result = select_threshold(logits_for([0] * 100, [0.9] * right + [0.8] * (100 - right)), labels, 1.0)
        assert result["coverage"] == right / 100
        assert result["coverage_target_met"] == (right == 50)


def test_rows_the_rules_send_to_a_person_do_not_set_the_threshold():
    logits = logits_for([0] * 5, [0.9, 0.8, 0.7, 0.6, 0.5])
    labels = np.array([0, 1, 0, 0, 1])
    review = np.array([False, True, False, False, False])
    result = select_threshold(logits, labels, 1.0, review=review)
    assert 0.5 < result["threshold"] < 0.6
    assert (result["suggested"], result["coverage"], result["accuracy"]) == (3, 3 / 5, 1.0)
    assert result["curve"][-1]["coverage"] == 4 / 5


def test_every_row_sent_to_a_person_by_the_rules():
    result = select_threshold(logits_for([0], [0.9]), np.array([0]), review=np.array([True]))
    assert (result["threshold"], result["coverage"], result["accuracy"], result["curve"]) == (
        2.0,
        0,
        None,
        [],
    )


def test_unreachable_accuracy_sends_everything_to_a_person():
    result = select_threshold(logits_for([0, 0], [0.9999999, 0.5]), np.array([1, 1]))
    assert result["threshold"] > 1
    assert (result["coverage"], result["suggested"], result["accuracy"]) == (0.0, 0, None)
    assert not result["coverage_target_met"]
    assert decide(1.0, result["threshold"]) == "human_review"


def test_threshold_read_from_json_routes_the_same_rows():
    rng = np.random.default_rng(0)
    logits = (rng.normal(size=(500, N_LABELS)) * 3).astype(np.float32)
    labels = np.where(rng.random(500) < softmax(logits).max(axis=1) + 0.3, logits.argmax(axis=1), 0)
    result = json.loads(json.dumps(select_threshold(logits, labels)))
    assert 0 < result["suggested"] < 500
    scores = softmax(logits).max(axis=1)
    for as_type in (float, np.float32):
        routed = np.array([decide(as_type(s), result["threshold"]) == "suggest" for s in scores])
        assert routed.sum() == result["suggested"]
        assert (logits.argmax(axis=1) == labels)[routed].sum() == result["suggested_correct"]


def test_threshold_separates_neighbouring_float32_scores(monkeypatch):
    low = np.float32(0.7)
    for high in (np.nextafter(low, np.float32(1)), np.nextafter(low, np.float32(0))):
        scores = np.zeros((2, N_LABELS), np.float32)
        scores[:, 0] = high, low
        monkeypatch.setattr(metrics, "softmax", lambda _, scores=scores: scores)
        best = int(low > high)
        labels = np.where(np.arange(2) == best, 0, 1)
        threshold = select_threshold(logits_for([0, 0], [0.7, 0.7]), labels)["threshold"]
        assert [decide(s, threshold) for s in scores[:, 0]].index("suggest") == best
        assert [decide(float(s), threshold) for s in scores[:, 0]].count("suggest") == 1
