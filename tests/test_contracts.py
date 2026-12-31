import json
import os
import unicodedata

import numpy as np
import pytest
from pydantic import ValidationError

from bankserve.cli import main
from bankserve.contracts import (
    BUNDLE_FILES,
    NORMALIZATION,
    TOKEN_PATTERN,
    BackendError,
    BundleError,
    PredictRequest,
    check_features,
    check_logits,
    decide,
    load_bundle,
    needs_person,
    normalize,
    softmax,
    write_manifest,
)


def test_normalize_merges_unicode_forms_case_and_space():
    composed = "Thẻ  của\tTÔI\n"
    assert normalize(unicodedata.normalize("NFD", composed)) == normalize(composed) == "thẻ của tôi"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Tôi không bị mất thẻ", True, id="explicit-denial"),
        pytest.param("Em không mất ví", True, id="negated-event"),
        pytest.param("Mình chưa từng mở tài khoản", True, id="never"),
        pytest.param("Tôi chẳng có ký giấy đó", True, id="negated-assertion"),
        pytest.param("Không khoản tiền nào bị tính thêm phí", True, id="negated-quantifier"),
        pytest.param("Tôi chưa ký hợp đồng, cũng chưa cần gia hạn", True, id="parallel-denial"),
        pytest.param("Hạn mức là bao nhiêu? Đổi địa chỉ ở đâu?", True, id="two-questions"),
        pytest.param("Tôi muốn cập nhật địa chỉ. Cho tôi hỏi lịch mở cửa.", True, id="two-requests"),
        pytest.param("Khóa thẻ cũ rồi đổi mã PIN giúp tôi", True, id="two-actions"),
        pytest.param("Tôi có thể khóa thẻ không?", False, id="yes-no-khong"),
        pytest.param("Thẻ của tôi đã được gửi chưa ?", False, id="yes-no-chua"),
        pytest.param("Thẻ dùng để rút tiền và thanh toán được không?", False, id="coordinated-yes-no"),
        pytest.param("Tôi chưa nhận được mã xác nhận", False, id="missing-code"),
        pytest.param("Tôi muốn cập nhật họ và tên", False, id="coordinated-nouns"),
        pytest.param("Chẳng hạn tôi muốn đổi địa chỉ", False, id="example-marker"),
    ],
)
def test_needs_person(text, expected):
    assert needs_person(normalize(text)) is expected


@pytest.mark.parametrize("name", BUNDLE_FILES)
@pytest.mark.parametrize("damage", ["delete", "alter"])
def test_damaged_or_missing_file_is_rejected(bundle, name, damage):
    f = bundle.path / name
    f.unlink() if damage == "delete" else f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(BundleError):
        load_bundle(bundle.path)


def test_reordered_labels_are_rejected_even_with_a_rebuilt_manifest(bundle):
    labels = bundle.labels[::-1]
    (bundle.path / "labels.json").write_text(json.dumps(labels), "utf-8")
    write_manifest(bundle.path, model_format="fp32", source={})
    with pytest.raises(BundleError):  # the registry holds the original hash
        load_bundle(bundle.path, expected_sha256=bundle.sha256)


@pytest.mark.parametrize(
    ("file", "value"),
    [
        ("vocab.json", []),
        ("vocab.json", {"a": 0, "b": 0}),
        ("vocab.json", {"a": 8192}),
        ("labels.json", ["x"] * 77),
        ("config.json", {"threshold": 0.5}),
    ],
)
def test_inconsistent_content_is_rejected(bundle, file, value):
    (bundle.path / file).write_text(json.dumps(value), "utf-8")
    write_manifest(bundle.path, model_format="fp32", source={})
    with pytest.raises(BundleError):
        load_bundle(bundle.path)


def test_tensor_contract():
    check_features(np.zeros((32, 8192), np.float32))
    for bad in (np.zeros((33, 8192), np.float32), np.zeros((1, 8192)), np.zeros(8192, np.float32)):
        with pytest.raises(ValueError):
            check_features(bad)
    with pytest.raises(BackendError):
        check_logits(np.full((1, 77), np.nan, np.float32), 1)
    with pytest.raises(BackendError):
        check_logits(np.zeros((2, 77), np.float32), 1)


def test_softmax_is_stable_and_routing_is_inclusive():
    p = softmax(np.array([[1000.0, 0.0]], np.float32))
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1)
    assert decide(0.5, 0.5) == "suggest"
    assert decide(0.49, 0.5) == decide(1.0, 1.01) == "human_review"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"text": "  "},
        {"text": "a" * 1001},
        {"text": 1},
        {"text": "a", "top_k": 0},
        {"text": "a", "top_k": 6},
        {"text": "a", "top_k": "3"},
        {"text": "a", "x": 1},
    ],
)
def test_invalid_requests(body):
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(body)


def test_request_is_trimmed_before_length_check():
    assert PredictRequest(text=" " * 50 + "a" * 1000).text == "a" * 1000


def test_cli_needs_a_command():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_onnxruntime_telemetry_is_off():
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"


GOOD_CONFIG = {"threshold": 0.5, "normalization": NORMALIZATION, "token_pattern": TOKEN_PATTERN}


@pytest.mark.parametrize(
    ("file", "value"),
    [
        ("vocab.json", {}),
        ("vocab.json", {"a": None}),
        ("vocab.json", {"a": 0.2, "b": 0.8}),
        ("vocab.json", {"a": True}),
        ("vocab.json", {"a": -1}),
        ("labels.json", list(range(77))),
        ("labels.json", [{}] * 77),
        ("config.json", GOOD_CONFIG | {"threshold": -0.1}),
        ("config.json", GOOD_CONFIG | {"threshold": True}),
        ("config.json", GOOD_CONFIG | {"threshold": "0.5"}),
        ("config.json", GOOD_CONFIG | {"threshold": float("inf")}),
        ("config.json", GOOD_CONFIG | {"threshold": float("nan")}),
        ("config.json", GOOD_CONFIG | {"normalization": "other"}),
        ("config.json", GOOD_CONFIG | {"token_pattern": "other"}),
        ("idf.npy", np.zeros(8192, np.float32)),
        ("idf.npy", np.ones(8192, np.float64)),
        ("idf.npy", np.ones(77, np.float32)),
        ("idf.npy", np.full(8192, np.nan, np.float32)),
    ],
)
def test_malformed_content_is_always_a_bundle_error(bundle, file, value):
    if file == "idf.npy":
        np.save(bundle.path / file, value)
    else:
        (bundle.path / file).write_text(json.dumps(value), "utf-8")
    write_manifest(bundle.path, model_format="fp32", source={})
    with pytest.raises(BundleError):
        load_bundle(bundle.path)


def test_weights_outside_the_hashed_files_are_refused(bundle):
    import onnx

    model = onnx.load(bundle.model_path)
    onnx.save(model, bundle.model_path, save_as_external_data=True, location="w.bin", size_threshold=0)
    assert (bundle.path / "w.bin").exists()
    write_manifest(bundle.path, model_format="fp32", source={})
    with pytest.raises(BundleError):
        load_bundle(bundle.path)


def test_unknown_model_format_is_refused(bundle):
    write_manifest(bundle.path, model_format="fp16", source={})
    with pytest.raises(BundleError, match="unsupported manifest"):
        load_bundle(bundle.path)


def test_malformed_manifest_is_a_bundle_error(bundle):
    (bundle.path / "manifest.json").write_text(
        json.dumps({"schema": 1, "files": list(BUNDLE_FILES)}), "utf-8"
    )
    with pytest.raises(BundleError):
        load_bundle(bundle.path)
