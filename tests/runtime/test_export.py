import io
import json
import sys

import numpy as np
import pytest
import torch

from bankserve.contracts import N_FEATURES, N_LABELS, BackendError
from bankserve.runtime.export import check_parity, export_fp32, quantize_int8, run_batches
from bankserve.runtime.ort_backend import create_session
from bankserve.train.mlp import build_model, load_model, predict

ROWS = 37  # leaves a partial last batch at both 8 and 32
LABELS = np.arange(ROWS) % N_LABELS


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A random small MLP exported from a run directory, with a console that cannot print emoji."""
    run_dir = tmp_path_factory.mktemp("lượt chạy & thử")
    torch.manual_seed(0)
    torch.save(build_model(hidden=16).state_dict(), run_dir / "checkpoint.pt")
    (run_dir / "config.json").write_text(json.dumps({"hidden": 16}), "utf-8")
    console = io.TextIOWrapper(io.BytesIO(), "cp1252")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "stdout", console)
        info = export_fp32(run_dir, run_dir / "fp32.onnx")
    features = np.random.default_rng(0).random((ROWS, N_FEATURES), np.float32)
    return run_dir, info, features, predict(load_model(run_dir), torch.from_numpy(features))


def test_fp32_matches_pytorch(exported):
    run_dir, info, features, reference = exported
    assert info["opset"]["ai.onnx"] == 18 and info["ops"]["Gemm"] == 2
    assert [p.name for p in run_dir.glob("fp32*")] == ["fp32.onnx"]  # weights are inside the file
    assert b".py" not in (run_dir / "fp32.onnx").read_bytes()  # no stack trace with local paths
    report = check_parity(reference, run_dir / "fp32.onnx", features, LABELS, 0.5)
    assert report["last_batch_rows"] == {"1": 1, "8": 5, "32": 5}
    assert len(report["runs"]) == 9
    assert all(r["vs_reference"]["max_abs_logit"] < 1e-4 for r in report["runs"])


@pytest.mark.parametrize("swap", ["columns", "rows"])
def test_parity_catches_swapped_logits(exported, swap):
    run_dir, _, features, reference = exported
    wrong = reference.copy()
    if swap == "columns":
        wrong[:, [3, 4]] = wrong[:, [4, 3]]
    else:
        wrong[[3, 4]] = wrong[[4, 3]]
    with pytest.raises(ValueError, match="differs from the reference"):
        check_parity(wrong, run_dir / "fp32.onnx", features, LABELS, 0.5)


def test_parity_rejects_nan(exported):
    run_dir, _, features, reference = exported
    features = features.copy()
    features[-1, 0] = np.nan  # in the partial last batch
    with pytest.raises(BackendError, match="invalid logits"):
        check_parity(reference, run_dir / "fp32.onnx", features, LABELS, 0.5, strict=False)


def test_differences_are_counted_per_row(exported):
    run_dir, _, features, reference = exported
    other = reference.copy()
    other[0] = -reference[0]  # another top label, still an unsure score
    other[1, reference[1].argmax()] = 50  # same top label, now a certain score
    report = check_parity(other, run_dir / "fp32.onnx", features, LABELS, 0.5, strict=False)
    for run in report["runs"]:
        assert (run["vs_reference"]["top1_changed"], run["vs_reference"]["route_changed"]) == (1, 1)
        assert (run["vs_single"]["top1_changed"], run["vs_single"]["route_changed"]) == (0, 0)


def test_int8_is_integer_and_batch_sensitivity_is_reported(exported):
    run_dir, _, features, _ = exported
    info = quantize_int8(run_dir / "fp32.onnx", run_dir / "int8.onnx")
    assert info["ops"]["MatMulInteger"] == 2
    assert info["bytes"] < (run_dir / "fp32.onnx").stat().st_size / 3
    features = features * np.linspace(0.1, 1, ROWS, dtype=np.float32)[:, None]  # rows with unequal ranges
    fp32 = run_batches(create_session(run_dir / "fp32.onnx"), features, 1)
    report = check_parity(fp32, run_dir / "int8.onnx", features, LABELS, 0.5, strict=False)
    single, *_, batched = report["runs"]
    assert single["vs_single"]["max_abs_logit"] == 0 < single["vs_reference"]["max_abs_logit"]
    assert batched["vs_single"]["max_abs_logit"] > 0  # the scale is shared by the whole batch


def test_quantizing_a_graph_without_matmul_is_refused(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    info = [helper.make_tensor_value_info(n, TensorProto.FLOAT, ["batch", 4]) for n in ("features", "logits")]
    graph = helper.make_graph([helper.make_node("Relu", ["features"], ["logits"])], "g", info[:1], info[1:])
    path = tmp_path / "relu.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path)
    with pytest.raises(ValueError, match="MatMulInteger"):
        quantize_int8(path, tmp_path / "int8.onnx")
