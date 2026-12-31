import hashlib
import json

import pytest

from bankserve.contracts import PredictRequest, normalize
from benchmarks import probe

CASES = probe.load_cases("hard")


def test_cases_are_valid_and_not_reused_from_the_probe():
    for case in CASES:
        PredictRequest(text=case.text)
        ordinary = case.group == "ordinary_with_negation_words"  # catches a guard that is too greedy
        assert case.expected_route == ("suggest" if ordinary else "human_review"), case.id
        assert (case.expected_label is not None) == ordinary, case.id
        assert not (case.mandatory and ordinary), case.id
    assert sum(case.mandatory for case in CASES) == 14
    assert not {normalize(c.text) for c in CASES} & {normalize(c.text) for c in probe.load_cases()}


def test_a_changed_file_is_rejected(tmp_path, monkeypatch):
    content = (probe.ROOT / "benchmarks/hard_cases_vi.jsonl").read_bytes()
    (tmp_path / "hard_cases_vi.jsonl").write_bytes(content.replace(b"true", b"false", 1))
    monkeypatch.setattr(probe, "__file__", str(tmp_path / "probe.py"))
    with pytest.raises(ValueError, match="frozen SHA-256"):
        probe.load_cases("hard")


@pytest.mark.real_data
def test_cases_are_not_in_the_training_or_dev_split():
    path = probe.ROOT / "data/processed/manifest.json"
    if not path.exists():
        pytest.skip("the dataset is not prepared")
    manifest = json.loads(path.read_text("utf-8"))
    assert {case.expected_label for case in CASES} - {None} <= set(manifest["labels"])
    ours = {hashlib.sha256(normalize(case.text).encode()).hexdigest() for case in CASES}
    for split in ("train", "dev"):
        assert not ours & set(manifest["splits"][split]["fingerprint"])
