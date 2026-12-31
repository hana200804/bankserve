"""Build and verify bundles from synthetic training runs."""

import json
import shutil

import pytest

from bankserve.contracts import BUNDLE_FILES, NORMALIZATION, TOKEN_PATTERN, BundleError, load_bundle
from bankserve.release.bundle import build_bundle


@pytest.fixture
def run_dir(tmp_path, make_bundle):
    source = make_bundle("source")
    run = tmp_path / "run"
    run.mkdir()
    for name in BUNDLE_FILES:
        shutil.copyfile(source.path / name, run / ("fp32.onnx" if name == "model.onnx" else name))
    config = {"variant": "ce", "seed": 42, "split_sha256": "a" * 64, "code_sha256": "b" * 64}
    (run / "config.json").write_text(json.dumps(config), "utf-8")
    (run / "metrics.json").write_text(json.dumps({"threshold": {"threshold": 0.79}}), "utf-8")
    return run


@pytest.mark.parametrize("model_format", ["fp32", "int8"])
def test_build_bundle_is_immutable(run_dir, tmp_path, model_format):
    if model_format == "int8":
        shutil.copyfile(run_dir / "fp32.onnx", run_dir / "int8.onnx")
    destination = tmp_path / "destination"
    first = build_bundle(run_dir, model_format, destination)
    assert first.threshold == 0.79
    assert first.manifest["model_format"] == model_format
    assert first.manifest["source"] == {
        "run_id": "run",
        "variant": "ce",
        "seed": 42,
        "split_sha256": "a" * 64,
        "code_sha256": "b" * 64,
    }
    config = json.loads((first.path / "config.json").read_text("utf-8"))
    assert config["normalization"] == NORMALIZATION
    assert config["token_pattern"] == TOKEN_PATTERN
    assert build_bundle(run_dir, model_format, destination).sha256 == first.sha256
    (run_dir / "metrics.json").write_text(json.dumps({"threshold": {"threshold": 0.8}}), "utf-8")
    with pytest.raises(BundleError, match="manifest hash"):
        build_bundle(run_dir, model_format, destination)
    assert load_bundle(destination).sha256 == first.sha256


def test_failed_build_leaves_no_bundle(run_dir, tmp_path):
    (run_dir / "idf.npy").unlink()
    destination = tmp_path / "broken"
    with pytest.raises(BundleError, match="cannot package training run"):
        build_bundle(run_dir, "fp32", destination)
    assert not destination.exists()


@pytest.mark.parametrize("damage", ["checksum", "label_order", "missing_file"])
def test_bundle_damage_is_rejected(run_dir, tmp_path, damage):
    destination = tmp_path / "destination"
    first = build_bundle(run_dir, "fp32", destination)
    if damage == "checksum":
        (destination / "model.onnx").write_bytes(b"bad checksum")
    elif damage == "label_order":
        labels = destination / "labels.json"
        labels.write_text(json.dumps(list(reversed(first.labels))), "utf-8")
    else:
        (destination / "vocab.json").unlink()
    with pytest.raises(BundleError):
        load_bundle(destination, expected_sha256=first.sha256)
    with pytest.raises(BundleError):
        build_bundle(run_dir, "fp32", destination)
