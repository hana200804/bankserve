"""Run the CPU demo against synthetic parquet and a real local API."""

import json
import socket
from pathlib import Path

import duckdb
import numpy as np
import pytest

from bankserve import cli
from bankserve.contracts import N_LABELS, sha256_file
from bankserve.data import prepare
from bankserve.release import deploy, registry
from bankserve.runtime import export
from bankserve.train import mlp


def _write_raw(rows, path):
    vi, en, label = zip(*rows, strict=True)
    query = (
        "SELECT unnest($vi) AS text, unnest($en) AS og_text, "
        "unnest($label) AS label, unnest($name) AS label_text"
    )
    params = {"vi": list(vi), "en": list(en), "label": list(label), "name": [f"Intent_{i}" for i in label]}
    duckdb.sql(query, params=params).write_parquet(str(path))
    return sha256_file(path)


def test_demo_from_raw_then_reuse_and_restart(tmp_path, monkeypatch, synthetic_rows, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BANKSERVE_BACKEND", "ort")
    monkeypatch.setenv("BANKSERVE_RELEASES_DIR", "releases")
    cli.RAW.mkdir(parents=True)
    held_out = [(f"Kiểm tra {i}", f"held out {i}", i) for i in range(N_LABELS)]
    hashes = {
        name: _write_raw(rows, cli.RAW / f"{name}.parquet")
        for name, rows in (("train", synthetic_rows), ("test", held_out))
    }
    monkeypatch.setattr(prepare, "DATASET_SHA256", hashes)
    monkeypatch.setattr(
        prepare.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download")
    )

    train, promote = mlp.train, deploy.promote
    with socket.socket() as main, socket.socket() as stage:
        main.bind(("127.0.0.1", 0))
        stage.bind(("127.0.0.1", 0))
        port, staging_port = main.getsockname()[1], stage.getsockname()[1]
    monkeypatch.setattr(cli, "PORT", port)
    monkeypatch.setattr(mlp, "train", lambda *a: train(*a, epochs=1))
    monkeypatch.setattr(deploy, "promote", lambda alias: promote(alias, port=port, staging_port=staging_port))

    def prediction():
        status, response = cli._request("/v1/predict", {"text": "nhãn0"})
        assert status == 200
        response.pop("request_id")
        return response

    releases = tmp_path / "releases"
    try:
        assert cli.main(["demo", "--backend", "ort"]) == 0, capsys.readouterr()
        initial = prediction()
        assert initial["model_version"] == "1"
        assert initial["predictions"]
        pointer = (releases / "current.json").read_bytes()
        assert cli.main(["smoke", "--backend", "ort"]) == 0
        assert cli.main(["smoke", "--backend", "triton"]) == 1

        for module, name in ((prepare, "prepare"), (mlp, "train"), (export, "export_run")):
            monkeypatch.setattr(module, name, lambda *a: pytest.fail("expected a cached demo stage"))
        pid_record = (releases / "server.json").read_bytes()
        assert cli.main(["demo"]) == 0, capsys.readouterr()
        assert (releases / "server.json").read_bytes() == pid_record
        assert cli.main(["stop"]) == 0
        assert cli.main(["demo"]) == 0, capsys.readouterr()
        assert (releases / "server.json").read_bytes() != pid_record
        assert prediction() == initial
        assert (releases / "current.json").read_bytes() == pointer
        assert registry.get_alias("candidate") == registry.get_alias("champion") == "1"
        assert json.loads(pointer)["version"] == "1"
    finally:
        deploy.stop_service(releases)


def test_bench_passes_its_arguments_through(monkeypatch):
    seen = []
    monkeypatch.setattr("benchmarks.bench.main", lambda argv: seen.append(argv) or 0)
    assert cli.main(["bench", "--suite", "release", "--run", "runs/x", "--targets", "ort-fp32"]) == 0
    assert seen == [["--run", str(Path("runs/x")), "--suite", "release", "--targets", "ort-fp32"]]


@pytest.mark.parametrize("variant", ["kd", "pruned"])
def test_train_passes_the_variant_through(variant, monkeypatch):
    seen = []
    monkeypatch.setattr("bankserve.train.mlp.train", lambda *args: seen.append(args))
    assert cli.main(["train", "--variant", variant, "--seed", "43"]) == 0
    assert seen == [(variant, 43, cli.PROCESSED, cli.RUNS)]


def test_import_teacher_records_metrics_and_provenance(tmp_path, monkeypatch):
    teacher = pytest.importorskip("bankserve.train.teacher_bundle")
    monkeypatch.chdir(tmp_path)
    cli.PROCESSED.mkdir(parents=True)
    labels, ids = [f"label_{i}" for i in range(N_LABELS)], ["train:1", "train:2"]
    split_hash = "a" * 64
    (cli.PROCESSED / "manifest.json").write_text(
        json.dumps({"labels": labels, "split_sha256": split_hash, "splits": {"train": {"sample_id": ids}}}),
        "utf-8",
    )
    bundle = tmp_path / "teacher & fixture"
    teacher.write_teacher_bundle(
        bundle,
        ids,
        np.zeros((len(ids), N_LABELS), np.float32),
        labels,
        {"dev": {"macro_f1": 0.7}},
        split_hash,
        "b" * 64,
    )
    assert cli.main(["import-teacher", "--path", str(bundle)]) == 0
    client = registry._client(registry._database(registry.DEFAULT_TRACKING_URI))
    experiment = client.get_experiment_by_name("bank-teacher")
    (run,) = client.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.metrics == {"dev.macro_f1": 0.7}
    assert run.data.params["split_sha256"] == split_hash
    assert run.data.params["train_rows"] == "2"
    assert not client.list_artifacts(run.info.run_id)
