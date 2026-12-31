"""Download, verify, deduplicate and split the pinned dataset. Training-time only."""

import hashlib
import json
import os
import shutil
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split

from bankserve.contracts import (
    DATASET,
    DATASET_REVISION,
    DATASET_SHA256,
    N_LABELS,
    NORMALIZATION,
    SEED,
    normalize,
    sha256_file,
)


class Row(NamedTuple):
    sample_id: str
    vi: str
    en: str  # only for duplicate detection, never written to disk
    label: int
    raw_text: str


@dataclass(frozen=True)
class SplitResult:
    train: list[Row]
    dev: list[Row]
    test: list[Row]
    excluded: dict[str, int]


@dataclass(frozen=True)
class Split:
    sample_ids: list[str]
    texts: list[str]
    raw_texts: list[str]  # NFC with original case, for the teacher
    labels: np.ndarray


def _rows(source: list[tuple[str, str, int]], split: str) -> list[Row]:
    return [
        Row(
            f"{DATASET_REVISION[:8]}:{split}:{i}",
            normalize(vi),
            normalize(en),
            label,
            unicodedata.normalize("NFC", vi),
        )
        for i, (vi, en, label) in enumerate(source)
    ]


def split_rows(train_rows: list[tuple[str, str, int]], test_rows: list[tuple[str, str, int]]) -> SplitResult:
    """Rows are raw (vi, en, label) in source file order. Test rows are only used as duplicate keys."""
    train, test = _rows(train_rows, "train"), _rows(test_rows, "test")
    test_vi, test_en = {r.vi for r in test}, {r.en for r in test}
    labels_of = defaultdict(set)
    for r in train:
        labels_of[r.vi].add(r.label)

    kept, seen_vi, seen_en = [], set(), set()
    excluded = {"test_overlap": 0, "label_conflict": 0, "duplicate": 0}
    # Sorting is stable, so rows with equal keys stay in source order.
    for r in sorted(train, key=lambda r: (r.vi, r.en, r.label)):
        if r.vi in test_vi or r.en in test_en:
            excluded["test_overlap"] += 1
        elif len(labels_of[r.vi]) > 1:
            excluded["label_conflict"] += 1
        elif r.vi in seen_vi or r.en in seen_en:
            excluded["duplicate"] += 1
        else:
            kept.append(r)
            seen_vi.add(r.vi)
            seen_en.add(r.en)

    fit, dev = train_test_split(kept, test_size=0.15, stratify=[r.label for r in kept], random_state=SEED)
    return SplitResult(fit, dev, test, excluded)


def _fetch(raw_dir: Path, split: str) -> Path:
    path = raw_dir / f"{split}.parquet"
    downloaded = path
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        downloaded = path.with_suffix(".part")
        url = (
            f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}"
            f"/data/{split}-00000-of-00001.parquet"
        )
        with urllib.request.urlopen(url, timeout=60) as response, open(downloaded, "wb") as f:
            shutil.copyfileobj(response, f)
    if sha256_file(downloaded) != DATASET_SHA256[split]:
        raise ValueError(f"SHA-256 mismatch for {downloaded}")
    os.replace(downloaded, path)
    return path


def _read(path: Path) -> list[tuple[str, str, int, str]]:
    import duckdb  # only needed to read the source files, so Colab can use load_split without it

    query = "SELECT text, og_text, label, label_text FROM read_parquet(?, file_row_number=true)"
    return duckdb.execute(query + " ORDER BY file_row_number", [str(path)]).fetchall()


def _label_names(rows: list[tuple[str, str, int, str]]) -> list[str]:
    pairs = sorted({(label, name) for _, _, label, name in rows})
    names = [name for _, name in pairs]
    if [label for label, _ in pairs] != list(range(N_LABELS)) or len(set(names)) != N_LABELS:
        raise ValueError(f"label and label_text must map one to one over 0..{N_LABELS - 1}")
    return names


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def prepare(raw_dir: Path, out_dir: Path) -> dict:
    source = {split: _read(_fetch(Path(raw_dir), split)) for split in ("train", "test")}
    labels = _label_names(source["train"] + source["test"])
    result = split_rows(*([r[:3] for r in source[split]] for split in ("train", "test")))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for name in ("train", "dev", "test"):
        rows = getattr(result, name)
        path = out_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                line = {"sample_id": r.sample_id, "text": r.vi, "raw_text": r.raw_text, "label": r.label}
                f.write(_dump(line) + "\n")
        splits[name] = {
            "jsonl_sha256": sha256_file(path),
            "sample_id": [r.sample_id for r in rows],
            "label": [r.label for r in rows],
            "fingerprint": [hashlib.sha256(r.vi.encode()).hexdigest() for r in rows],
        }
    # Library versions stay outside this hash so the same split has the same id on Colab.
    split_sha256 = hashlib.sha256(_dump({"labels": labels, "splits": splits}).encode()).hexdigest()
    manifest = {
        "schema": 1,
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "source_sha256": DATASET_SHA256,
        "normalization": NORMALIZATION,
        "seed": SEED,
        "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "excluded": result.excluded,
        "labels": labels,
        "splits": splits,
        "split_sha256": split_sha256,
    }
    (out_dir / "manifest.json").write_text(_dump(manifest) + "\n", "utf-8", newline="\n")
    return {
        "source": {split: len(rows) for split, rows in source.items()},
        "excluded": result.excluded,
        "kept": len(result.train) + len(result.dev),
        "splits": {name: len(s["label"]) for name, s in splits.items()},
        "min_per_label": {
            name: min(Counter(s["label"]).values()) for name, s in splits.items() if name != "test"
        },
        "split_sha256": split_sha256,
    }


def load_split(processed_dir: Path, name: str) -> Split:
    processed_dir = Path(processed_dir)
    manifest = json.loads((processed_dir / "manifest.json").read_text("utf-8"))
    path = processed_dir / f"{name}.jsonl"
    if sha256_file(path) != manifest["splits"][name]["jsonl_sha256"]:
        raise ValueError(f"{path} does not match manifest.json, run prepare again")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return Split(
        [r["sample_id"] for r in rows],
        [r["text"] for r in rows],
        [r["raw_text"] for r in rows],
        np.array([r["label"] for r in rows], np.int64),
    )
