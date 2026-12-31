import asyncio
import hashlib
import json
import unicodedata
from collections import Counter

import numpy as np

from bankserve.contracts import N_FEATURES, N_LABELS, NORMALIZATION, normalize
from benchmarks import probe


def test_frozen_probe_has_eight_cases_per_group():
    cases = probe.load_cases()
    assert len(cases) == len({case.id for case in cases}) == 40
    assert set(Counter(case.group for case in cases).values()) == {8}
    manifest = probe.ROOT / "data/processed/manifest.json"
    if manifest.exists():
        labels = set(json.loads(manifest.read_text("utf-8"))["labels"])
        assert all(case.expected_label is None or case.expected_label in labels for case in cases)
    for case in cases:
        if case.group in ("out_of_domain", "ambiguous"):
            assert case.expected_label is None
        if case.expected_label is None:
            assert case.expected_route == "human_review"


def test_probe_routes_guard_matches_without_dropping_the_score(bundle):
    class FakeBackend:
        async def infer(self, features, timeout_s):
            logits = np.zeros((1, N_LABELS), dtype=np.float32)
            logits[0, 0] = 20
            return logits

    case = probe.Case(
        id="test",
        group="negation",
        text="Tôi không hề làm mất thẻ",
        expected_label="label_00",
        expected_route="human_review",
    )
    report = asyncio.run(probe.evaluate([case], bundle, FakeBackend()))
    row = report["cases"][0]
    assert row["label"] == "label_00" and row["score"] > 0.99
    assert row["route"] == "human_review" and report["overall"]["suggestions"] == 0


def test_overlap_counts_normalized_text_via_manifest_fingerprints():
    case = probe.Case(
        id="test",
        group="ordinary",
        text=unicodedata.normalize("NFD", "  THẺ \t MỚI  "),
        expected_label="getting_spare_card",
        expected_route="suggest",
    )
    fingerprint = hashlib.sha256("thẻ mới".encode()).hexdigest()
    assert normalize(case.text) == "thẻ mới"
    manifest = {
        "normalization": NORMALIZATION,
        "splits": {
            "train": {"sample_id": ["a"], "fingerprint": [fingerprint]},
            "dev": {"sample_id": ["b"], "fingerprint": ["0" * 64]},
            "test": {"sample_id": ["c", "d"], "fingerprint": [fingerprint, fingerprint]},
        },
    }
    assert probe.overlap_counts([case], manifest) == {"train": 1, "dev": 0, "test": 1}


def test_wrong_suggestions_count_label_and_route_errors(bundle):
    class FakeBackend:
        calls = 0

        async def infer(self, features, timeout_s):
            assert features.shape == (1, N_FEATURES)
            assert features.any()
            logits = np.zeros((1, N_LABELS), dtype=np.float32)
            if self.calls < 4:
                logits[0, self.calls] = 20
            self.calls += 1
            return logits

    inputs = [
        ("thẻ", "ordinary", "label_00", "suggest"),
        ("tiền", "ordinary", "label_00", "suggest"),
        ("mất", "negation", "label_02", "human_review"),
        ("chuyển", "out_of_domain", None, "human_review"),
        ("khoản", "ordinary", "label_00", "suggest"),
        ("zzvvxx", "out_of_domain", None, "human_review"),
    ]
    cases = [
        probe.Case(id=str(i), group=group, text=text, expected_label=label, expected_route=route)
        for i, (text, group, label, route) in enumerate(inputs)
    ]
    backend = FakeBackend()
    report = asyncio.run(probe.evaluate(cases, bundle, backend))
    assert backend.calls == 5
    assert report["overall"] == {
        "total": 6,
        "labels_expected": 4,
        "labels_correct": 3,
        "routes_correct": 3,
        "suggestions": 4,
        "wrong_suggestions": 3,
    }
    assert [row["id"] for row in report["cases"] if row["wrong_suggestion"]] == ["1", "2", "3"]
    assert all(row["score"] > 0.99 for row in report["cases"] if row["wrong_suggestion"])
    assert report["groups"]["ordinary"]["wrong_suggestions"] == 1
    assert report["groups"]["negation"]["wrong_suggestions"] == 1
    assert report["groups"]["out_of_domain"]["wrong_suggestions"] == 1
    assert report["groups"]["out_of_domain"]["labels_expected"] == 0
    assert report["cases"][-1]["score"] is None
    assert report["cases"][-1]["label"] is None
    assert all("text" not in row for row in report["cases"])
