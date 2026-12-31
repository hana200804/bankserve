from pathlib import Path

import duckdb
import pytest

from bankserve.contracts import sha256_file
from bankserve.data import prepare as prepare_module


@pytest.fixture
def write_raw(tmp_path, monkeypatch):
    """Write synthetic parquet files and pin their hashes, so prepare() runs offline."""
    raw = tmp_path / "raw & dữ liệu's"

    def write(train, test, label_name=lambda label: f"Intent_{label}"):
        raw.mkdir(exist_ok=True)
        hashes = {}
        for split, rows in {"train": train, "test": test}.items():
            params = {
                "vi": [r[0] for r in rows],
                "en": [r[1] for r in rows],
                "label": [r[2] for r in rows],
                "name": [label_name(r[2]) for r in rows],
            }
            query = (
                "SELECT unnest($vi) AS text, unnest($en) AS og_text, "
                "unnest($label) AS label, unnest($name) AS label_text"
            )
            path = raw / f"{split}.parquet"
            duckdb.sql(query, params=params).write_parquet(str(path))
            hashes[split] = sha256_file(path)
        monkeypatch.setattr(prepare_module, "DATASET_SHA256", hashes)
        return raw

    return write


@pytest.fixture
def test_rows():
    return [(f"Kiểm tra riêng {label}", f"held out {label}", label) for label in range(77)]


@pytest.fixture
def processed(tmp_path, write_raw, synthetic_rows, test_rows):
    out = tmp_path / "processed"
    prepare_module.prepare(write_raw(synthetic_rows, test_rows), out)
    return out


@pytest.fixture
def real_raw():
    raw = Path(__file__).parents[2] / "data" / "raw"
    if not all((raw / f"{split}.parquet").exists() for split in ("train", "test")):
        pytest.skip("pinned dataset is not in data/raw")
    return raw
