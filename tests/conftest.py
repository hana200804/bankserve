"""Synthetic fixtures only: no dataset text, vocabulary or trained weight may appear here."""

import json

import numpy as np
import pytest

from bankserve.contracts import (
    BUNDLE_FILES,
    N_FEATURES,
    N_LABELS,
    NORMALIZATION,
    SEED,
    TOKEN_PATTERN,
    load_bundle,
    write_manifest,
)

WORDS = ["thẻ", "tiền", "mất", "chuyển", "khoản", "phí", "atm", "mật", "khẩu", "tài"]


def write_linear_onnx(path, weights: np.ndarray) -> None:
    """logits = features @ weights, same names, dims and opset as the real export."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "w"], ["logits"])],
        "synthetic",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", N_FEATURES])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", N_LABELS])],
        [numpy_helper.from_array(weights.astype(np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path)


@pytest.fixture
def make_bundle(tmp_path):
    """make_bundle("v1", scale=20.0, threshold=0.5): word i of WORDS predicts label_{i:02d}."""

    def make(name: str = "bundle", *, scale: float = 20.0, threshold: float = 0.5, shift: int = 0):
        path = tmp_path / name
        path.mkdir()
        weights = np.zeros((N_FEATURES, N_LABELS), np.float32)
        for i in range(len(WORDS)):
            weights[i, (i + shift) % N_LABELS] = scale
        write_linear_onnx(path / "model.onnx", weights)
        vocab = {w: i for i, w in enumerate(WORDS)}
        config = {"threshold": threshold, "normalization": NORMALIZATION, "token_pattern": TOKEN_PATTERN}
        for file, value in {
            "vocab.json": vocab,
            "labels.json": [f"label_{i:02d}" for i in range(N_LABELS)],
            "config.json": config,
        }.items():
            (path / file).write_text(json.dumps(value, ensure_ascii=False), "utf-8", newline="\n")
        np.save(path / "idf.npy", np.ones(N_FEATURES, np.float32))
        write_manifest(path, model_format="fp32", source={"variant": "synthetic", "split_sha256": "s"})
        assert all((path / f).exists() for f in BUNDLE_FILES)
        return load_bundle(path)

    return make


@pytest.fixture
def bundle(make_bundle):
    return make_bundle()


@pytest.fixture
def synthetic_rows():
    """(vi, en, label) tuples covering all 77 labels, 20 per label, all distinct."""
    rng = np.random.default_rng(SEED)
    rows = []
    for label in range(N_LABELS):
        for j in range(20):
            extra = " ".join(rng.choice(WORDS, 3))
            rows.append((f"Câu {extra} nhãn{label} số{j}", f"sentence {label} {j}", label))
    return rows
