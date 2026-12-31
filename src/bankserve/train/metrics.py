"""Dev/test quality metrics and the routing threshold. Everything returned is JSON-serializable."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from bankserve.contracts import N_LABELS, check_logits, softmax


def evaluate(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Scores every row, before any routing. A class with no rows counts as 0 in the 77-class macro-F1."""
    check_logits(logits, len(labels))
    top3 = np.argsort(-logits, axis=1, kind="stable")[:, :3]
    predicted = top3[:, 0]
    matrix = confusion_matrix(labels, predicted, labels=range(N_LABELS))
    support = matrix.sum(axis=1)
    return {
        "rows": len(labels),
        "macro_f1": float(
            f1_score(labels, predicted, labels=range(N_LABELS), average="macro", zero_division=0)
        ),
        "accuracy": float((predicted == labels).mean()),
        "top3_accuracy": float((top3 == labels[:, None]).any(axis=1).mean()),
        "recall": (matrix.diagonal() / np.maximum(support, 1)).tolist(),
        "support": support.tolist(),
        "confusion_matrix": matrix.tolist(),  # [true][predicted]
    }


def select_threshold(
    logits: np.ndarray, labels: np.ndarray, min_accuracy: float = 0.95, *, review: np.ndarray | None = None
) -> dict:
    """Largest coverage whose suggested rows (score >= threshold) reach `min_accuracy`.

    Rows marked in `review` go to a person whatever their score is. They still count in the coverage.
    """
    check_logits(logits, len(labels))
    rows = len(labels)
    if review is not None:
        logits, labels = logits[~review], labels[~review]
    scores = softmax(logits).max(axis=1)
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    correct = np.cumsum(logits.argmax(axis=1)[order] == labels[order])
    # Rows with the same score are routed together, so a cut may only fall where the score drops.
    counts = np.append(np.flatnonzero(scores[1:] < scores[:-1]) + 1, len(scores))
    counts = counts[counts > 0]  # every row may be marked for review
    accuracy = correct[counts - 1] / counts
    passing = counts[accuracy >= min_accuracy]

    suggested = int(passing[-1]) if len(passing) else 0
    if suggested == 0:
        threshold = 2.0  # no softmax score reaches it: every request goes to a person
    else:
        lowest = scores[suggested - 1]
        excluded = scores[suggested] if suggested < len(scores) else lowest
        # Midway, so rounding differences in the exported model do not flip the boundary row.
        # Kept a float32 value, because numpy compares a float32 score with a float in float32.
        middle = (lowest + excluded) / 2
        threshold = float(middle if middle > excluded else lowest)
    curve = np.unique(np.linspace(0, len(counts) - 1, 50).astype(int))
    return {
        "threshold": threshold,
        "min_accuracy": min_accuracy,
        "coverage": suggested / rows,
        "coverage_target_met": suggested / rows >= 0.5,
        "accuracy": float(correct[suggested - 1] / suggested) if suggested else None,
        "suggested": suggested,
        "suggested_correct": int(correct[suggested - 1]) if suggested else 0,
        "rows": rows,
        "curve": [
            {
                "threshold": float(scores[counts[i] - 1]),
                "coverage": float(counts[i] / rows),
                "accuracy": float(accuracy[i]),
            }
            for i in curve
            if len(counts)
        ],
    }
