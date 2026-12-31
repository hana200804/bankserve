"""Offline tests against a real SQLite registry and its local artifact store."""

import json

import pytest

from bankserve.contracts import MODEL_NAME, BundleError, load_bundle
from bankserve.release import registry


@pytest.fixture
def local_store(tmp_path, make_bundle):
    db = tmp_path / "registry space & dấu" / "mlflow.db"
    run = tmp_path / "run"
    run.mkdir()
    config = {
        "variant": "ce",
        "seed": 42,
        "split_sha256": "a" * 64,
        "code_sha256": "b" * 64,
        "versions": {"numpy": "test"},
    }
    metrics = {"dev": {"accuracy": 0.8, "support": [1, 2]}, "threshold": {"threshold": 0.5, "accuracy": None}}
    (run / "config.json").write_text(json.dumps(config), "utf-8")
    (run / "metrics.json").write_text(json.dumps(metrics), "utf-8")
    (run / "export_report.json").write_text("{}", "utf-8")
    first, second = make_bundle("v1"), make_bundle("v2", shift=1)
    v1 = registry.register(first, run, tracking_uri=db)
    v2 = registry.register(second, run, tracking_uri=db)
    return db, run, first, second, v1, v2


def test_register_signature_metadata_and_aliases(local_store):
    from mlflow.models import Model

    db, run, first, _, v1, v2 = local_store
    assert (v1, v2) == ("1", "2")
    assert registry.register(first, run, tracking_uri=db) == v1
    client = registry._client(db)
    registered = client.get_model_version(MODEL_NAME, v1)
    assert registered.tags["bundle_sha256"] == first.sha256
    logged = client.get_run(registered.run_id)
    assert logged.info.status == "FINISHED"
    for key in ("seed", "split_sha256", "code_sha256", "versions.numpy", "registration.python"):
        assert key in logged.data.params
    assert logged.data.metrics == {"dev.accuracy": 0.8, "threshold.threshold": 0.5}
    assert {item.path for item in client.list_artifacts(registered.run_id, "reports")} == {
        "reports/config.json",
        "reports/metrics.json",
        "reports/export_report.json",
    }
    model = Model.load(client.download_artifacts(registered.run_id, "onnx/MLmodel"))
    assert "onnx" in model.flavors
    for schema, name, shape in (
        (model.signature.inputs, "features", (-1, 8192)),
        (model.signature.outputs, "logits", (-1, 77)),
    ):
        spec = schema.inputs[0]
        assert (spec.name, spec.shape, spec.type.name) == (name, shape, "float32")
    assert registry.get_alias("candidate", tracking_uri=db) is None
    registry.set_alias("candidate", v2, tracking_uri=db)
    assert registry.get_alias("candidate", tracking_uri=db) == v2
    registry.set_alias("candidate", None, tracking_uri=db)
    assert registry.get_alias("candidate", tracking_uri=db) is None


def test_materialize_exact_version_and_recheck_existing(local_store, tmp_path):
    db, _, first, second, v1, v2 = local_store
    releases = tmp_path / "releases"
    registry.set_alias("candidate", v2, tracking_uri=db)
    path1 = registry.materialize(v1, releases, tracking_uri=db)
    assert path1 == releases / v1 / "bundle"
    assert load_bundle(path1).sha256 == first.sha256
    path2 = registry.materialize(v2, releases, tracking_uri=db)
    assert load_bundle(path2).sha256 == second.sha256
    assert registry.materialize(v2, releases, tracking_uri=db) == path2
    (path2 / "vocab.json").unlink()
    with pytest.raises(BundleError):
        registry.materialize(v2, releases, tracking_uri=db)
    assert not (path2 / "vocab.json").exists()


def test_corrupt_registry_artifact_is_rejected(local_store, tmp_path):
    from pathlib import Path

    from mlflow.utils.file_utils import local_file_uri_to_path

    db, _, _, _, _, v2 = local_store
    client = registry._client(db)
    model_version = client.get_model_version(MODEL_NAME, v2)
    uri = client.get_run(model_version.run_id).info.artifact_uri
    artifact = Path(local_file_uri_to_path(uri)) / "bundle" / "idf.npy"
    assert artifact.is_file()
    artifact.write_bytes(b"broken registry artifact")
    releases = tmp_path / "releases"
    with pytest.raises(BundleError, match="checksum mismatch"):
        registry.materialize(v2, releases, tracking_uri=db)
    assert not (releases / v2 / "bundle").exists()
