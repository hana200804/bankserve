import io
import json
import unicodedata

import numpy as np
import pytest

from bankserve.contracts import DATASET_REVISION, normalize
from bankserve.data import prepare as prepare_module
from bankserve.data.prepare import load_split, prepare, split_rows


def kept(result):
    return {r.sample_id: r for r in result.train + result.dev}


def sid(i, split="train"):
    return f"{DATASET_REVISION[:8]}:{split}:{i}"


def run(synthetic_rows, extra, test_rows):
    """Extra rows get ids n, n+1, ... Returns (which extras were kept, exclusion counts)."""
    result = split_rows(synthetic_rows + extra, test_rows)
    n = len(synthetic_rows)
    return [sid(n + i) in kept(result) for i in range(len(extra))], result.excluded


def test_overlap_with_test_by_either_key(synthetic_rows, test_rows):
    extra = [("KIỂM TRA  riêng 0", "new en", 0), ("câu mới", "Held OUT 1", 1), ("câu khác", "other", 1)]
    flags, excluded = run(synthetic_rows, extra, test_rows)
    assert flags == [False, False, True]
    assert excluded == {"test_overlap": 2, "label_conflict": 0, "duplicate": 0}


def test_conflicts_use_the_whole_source_and_overlap_is_counted_first(synthetic_rows, test_rows):
    # The label 0 row is removed as an overlap but must still mark the group as conflicting.
    extra = [("câu đa nhãn", "held out 0", 0), ("Câu đa nhãn", "unique en", 1)]
    flags, excluded = run(synthetic_rows, extra, test_rows)
    assert flags == [False, False]
    assert excluded == {"test_overlap": 1, "label_conflict": 1, "duplicate": 0}


def test_conflict_is_counted_before_duplicate(synthetic_rows, test_rows):
    extra = [("câu đa nhãn", "same en", 0), ("câu đa nhãn", "same en", 1)]
    _, excluded = run(synthetic_rows, extra, test_rows)
    assert excluded == {"test_overlap": 0, "label_conflict": 2, "duplicate": 0}


def test_duplicates_compare_only_with_kept_rows(synthetic_rows, test_rows):
    # Row 1 shares EN with row 0. Row 2 shares VI only with the dropped row 1, so it stays.
    extra = [("zz a", "e1", 0), ("zz b", "e1", 0), ("zz b", "e2", 0), ("zz a", "e3", 0)]
    flags, excluded = run(synthetic_rows, extra, test_rows)
    assert flags == [True, False, True, False]
    assert excluded["duplicate"] == 2


def test_equal_tuples_keep_the_lowest_source_index(synthetic_rows, test_rows):
    a, b = ("Thẻ Mới", "new card", 3), ("thẻ mới", "New card", 3)
    first = split_rows(synthetic_rows + [a, b], test_rows)
    second = split_rows(synthetic_rows + [b, a], test_rows)
    assert [r.sample_id for r in first.train] == [r.sample_id for r in second.train]
    assert [r.sample_id for r in first.dev] == [r.sample_id for r in second.dev]
    n = len(synthetic_rows)
    assert sid(n) in kept(first) and sid(n + 1) not in kept(first)


def test_splits_are_disjoint_complete_and_test_is_untouched(synthetic_rows, test_rows):
    result = split_rows(synthetic_rows, test_rows + test_rows[:2])
    for key in ("vi", "en", "sample_id"):
        train, dev, test = ({getattr(r, key) for r in s} for s in (result.train, result.dev, result.test))
        assert not (train & dev or train & test or dev & test)
    assert {r.label for r in result.train} == {r.label for r in result.dev} == set(range(77))
    assert [r.sample_id for r in result.test] == [sid(i, "test") for i in range(79)]


def test_prepare_writes_a_reproducible_manifest_without_text(processed, tmp_path, synthetic_rows, test_rows):
    files = sorted(processed.iterdir())
    before = {p.name: p.read_bytes() for p in files}
    assert set(before) == {"manifest.json", "train.jsonl", "dev.jsonl", "test.jsonl"}
    report = prepare(tmp_path / "raw & dữ liệu's", processed)
    assert {p.name: p.read_bytes() for p in files} == before

    raw = before["manifest.json"].decode()
    manifest = json.loads(raw)
    assert report["split_sha256"] == manifest["split_sha256"]
    assert manifest["labels"][:2] == ["Intent_0", "Intent_1"]
    for vi, en, _ in synthetic_rows + test_rows:
        assert vi not in raw and normalize(vi) not in raw and en not in raw
    assert b"held out" not in b"".join(before.values())  # English never reaches disk


def test_load_split_round_trip(processed, synthetic_rows):
    split = load_split(processed, "dev")
    assert split.labels.dtype == np.int64 and len(split.texts) == len(split.sample_ids) == len(split.labels)
    index = int(split.sample_ids[0].rsplit(":", 1)[1])
    assert (
        split.texts[0] == normalize(synthetic_rows[index][0]) and split.labels[0] == synthetic_rows[index][2]
    )
    row = json.loads((processed / "dev.jsonl").read_text("utf-8").splitlines()[0])
    assert row["raw_text"] == unicodedata.normalize("NFC", synthetic_rows[index][0])


def test_load_split_detects_an_edited_file(processed):
    path = processed / "train.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"label": 5,', b'"label": 6,', 1))
    with pytest.raises(ValueError, match="does not match"):
        load_split(processed, "train")


@pytest.mark.parametrize("name", [lambda y: "same", lambda y: f"i{max(y, 1)}"])
def test_labels_must_map_one_to_one(write_raw, synthetic_rows, test_rows, tmp_path, name):
    with pytest.raises(ValueError, match="one to one"):
        prepare(write_raw(synthetic_rows, test_rows, name), tmp_path / "out")


def test_wrong_hash_is_rejected(write_raw, synthetic_rows, test_rows, tmp_path):
    raw = write_raw(synthetic_rows, test_rows)
    with open(raw / "test.parquet", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_bad_download_never_becomes_the_dataset(tmp_path, monkeypatch):
    urls = []

    def fake(url, timeout):
        urls.append(url)
        return io.BytesIO(b"not the dataset")

    monkeypatch.setattr(prepare_module.urllib.request, "urlopen", fake)
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path / "raw", tmp_path / "out")
    assert DATASET_REVISION in urls[0]
    assert not (tmp_path / "raw" / "train.parquet").exists()


@pytest.mark.real_data
def test_real_dataset_matches_the_expected_split(real_raw, tmp_path):
    report = prepare(real_raw, tmp_path / "out")
    assert report["source"] == {"train": 10003, "test": 2378}
    assert report["excluded"] == {"test_overlap": 374, "label_conflict": 29, "duplicate": 407}
    assert report["kept"] == 9193
    assert report["splits"] == {"train": 7814, "dev": 1379, "test": 2378}
    assert report["min_per_label"] == {"train": 29, "dev": 5}

    source = [
        [r[:3] for r in prepare_module._read(real_raw / f"{split}.parquet")] for split in ("train", "test")
    ]
    result = split_rows(*source)
    for key in ("vi", "en", "sample_id"):
        train, dev, test = ({getattr(r, key) for r in s} for s in (result.train, result.dev, result.test))
        assert not (train & dev or train & test or dev & test)
    assert load_split(tmp_path / "out", "train").sample_ids == [r.sample_id for r in result.train]
