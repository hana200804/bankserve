"""Exercise deployment and recovery through real local ORT API subprocesses."""

import errno
import json
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from bankserve import cli
from bankserve.contracts import MODEL_NAME, BundleError, load_bundle, write_manifest
from bankserve.data.tfidf import Tfidf
from bankserve.release import _local, deploy, registry
from infra.triton.model_repository import write_repository


@pytest.fixture
def local_release(tmp_path, make_bundle):
    with socket.socket() as main, socket.socket() as staging:
        main.bind(("127.0.0.1", 0))
        staging.bind(("127.0.0.1", 0))
        port, staging_port = main.getsockname()[1], staging.getsockname()[1]
    root = tmp_path / "releases"
    db = tmp_path / "mlflow" / "mlflow.db"
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text('{"variant":"synthetic","seed":42}', "utf-8")
    (run / "metrics.json").write_text('{"threshold":{"threshold":0.5}}', "utf-8")
    options = {"releases_dir": root, "tracking_uri": db, "port": port, "staging_port": staging_port}

    def register(name, **kwargs):
        bundle = make_bundle(name, **kwargs)
        return registry.register(bundle, run, tracking_uri=db)

    try:
        yield root, db, options, register
    finally:
        deploy.stop_service(root)
        for closed in (port, staging_port):
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", closed), timeout=0.5)


@pytest.fixture
def small_bundle(make_bundle):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    path = make_bundle("small").path
    weights = np.zeros((64, 3), np.float32)
    weights[63, 0] = weights[0, 1] = 20
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "w"], ["logits"])],
        "synthetic_small",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 64])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, path / "model.onnx")
    (path / "vocab.json").write_text('{"orchard": 63, "forest": 0}', "utf-8")
    (path / "labels.json").write_text('["fruit", "trees", "other"]', "utf-8")
    idf = np.zeros(64, np.float32)
    idf[63], idf[0] = 2, 1
    np.save(path / "idf.npy", idf)
    write_manifest(path, model_format="fp32", source={"variant": "synthetic_small"})
    return load_bundle(path)


def _promote(version, options):
    registry.set_alias("candidate", version, tracking_uri=options["tracking_uri"])
    assert deploy.promote("candidate", **options) == version


def _prediction(port):
    status, result = deploy._request(port, "/v1/predict", {"text": "thẻ", "top_k": 1})
    assert status == 200
    result.pop("request_id")
    return result


def _assert_release(root, db, version, previous, port):
    assert json.loads((root / "current.json").read_bytes()) == {
        "version": version,
        "bundle_sha256": registry.bundle_sha256(version, tracking_uri=db),
        "previous": previous,
    }
    assert registry.get_alias("champion", tracking_uri=db) == version
    assert registry.get_alias("previous", tracking_uri=db) == previous
    assert _prediction(port)["model_version"] == version


def test_promote_rollback_and_serve_without_registry(local_release):
    root, db, options, register = local_release
    port = options["port"]
    v1, v2 = register("v1"), register("v2", shift=1)
    _promote(v1, options)
    original = _prediction(port)
    _assert_release(root, db, v1, None, port)
    _promote(v2, options)
    _assert_release(root, db, v2, v1, port)
    assert _prediction(port)["predictions"] != original["predictions"]
    assert deploy.rollback(**options) == v1
    _assert_release(root, db, v1, v2, port)
    assert _prediction(port) == original
    db.parent.rename(db.parent.with_name("offline"))
    assert _prediction(port) == original


@pytest.mark.parametrize(
    ("fixture", "width", "labels", "text", "top_label"),
    [("bundle", 8192, 77, "thẻ", "label_00"), ("small_bundle", 64, 3, "orchard forest", "fruit")],
)
def test_release_serves_bundle_dimensions(
    local_release, request, monkeypatch, fixture, width, labels, text, top_label
):
    from mlflow.models import Model

    root, db, options, _ = local_release
    bundle = request.getfixturevalue(fixture)
    version = registry.register(bundle, root.parent / "run", tracking_uri=db)
    _promote(version, options)
    released = load_bundle(root / version / "bundle", expected_sha256=bundle.sha256)
    assert (released.n_features, released.n_labels) == (width, labels)
    client = registry._client(db)
    registered = client.get_model_version(MODEL_NAME, version)
    signature = Model.load(client.download_artifacts(registered.run_id, "onnx/MLmodel")).signature
    assert signature.inputs.inputs[0].shape == (-1, width)
    assert signature.outputs.inputs[0].shape == (-1, labels)

    model = write_repository(released.path, int(version), "off", root / "triton")
    config = (model / "config.pbtxt").read_text("utf-8")
    assert f'input [{{ name: "features" data_type: TYPE_FP32 dims: [{width}] }}]' in config
    assert f'output [{{ name: "logits" data_type: TYPE_FP32 dims: [{labels}] }}]' in config
    assert released.model_path.read_bytes() == (model / version / "model.onnx").read_bytes()
    port = options["port"]
    monkeypatch.setenv("BANKSERVE_RELEASES_DIR", str(root))
    monkeypatch.setattr(cli, "PORT", port)
    assert cli.main(["smoke", "--backend", "ort"]) == 0

    status, body = deploy._request(port, "/v1/predict", {"text": text, "top_k": 5})
    assert status == 200
    assert len(body["predictions"]) == min(labels, 5)
    assert body["predictions"][0]["label"] == top_label
    if labels == 3:
        assert [pred["label"] for pred in body["predictions"]] == ["fruit", "trees", "other"]
    for invalid in (0, 6):
        assert deploy._request(port, "/v1/predict", {"text": text, "top_k": invalid})[0] == 422


def test_small_tfidf_uses_idf_width_and_weights(small_bundle):
    tfidf = Tfidf(small_bundle.vocab, small_bundle.idf)
    rows = tfidf.transform(["orchard forest", "zzunknown"])
    assert rows.shape == (2, 64) and rows.dtype == np.float32
    assert np.count_nonzero(rows) == 2
    np.testing.assert_array_equal(rows[0, [63, 0]], np.array([2, 1], np.float32) / np.sqrt(np.float32(5)))
    np.testing.assert_array_equal(tfidf.transform_one("orchard forest"), rows[:1])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("feature count", r"features: float32\[batch, 65\]"),
        ("label count", r"logits: float32\[batch, 4\]"),
        ("duplicate label", "distinct names"),
        ("idf dtype", "finite float32"),
        ("input dtype", r"features: float32\[batch, 64\]"),
        ("output dtype", r"logits: float32\[batch, 3\]"),
    ],
    ids=["feature_count", "label_count", "duplicate_label", "idf_dtype", "input_dtype", "output_dtype"],
)
def test_rejects_incompatible_small_bundle(small_bundle, change, message):
    import onnx
    from onnx import TensorProto, helper

    path = small_bundle.path
    if change == "feature count":
        np.save(path / "idf.npy", np.pad(small_bundle.idf, (0, 1)))
    elif change == "label count":
        (path / "labels.json").write_text(json.dumps([*small_bundle.labels, "extra"]), "utf-8")
    elif change == "duplicate label":
        (path / "labels.json").write_text(json.dumps([small_bundle.labels[0]] * 3), "utf-8")
    elif change == "idf dtype":
        np.save(path / "idf.npy", small_bundle.idf.astype(np.float64))
    else:
        model = onnx.load(small_bundle.model_path)
        graph = model.graph
        if change == "input dtype":
            graph.input[0].type.tensor_type.elem_type = TensorProto.DOUBLE
            graph.node[0].input[0] = "cast_features"
            graph.node.insert(
                0, helper.make_node("Cast", ["features"], ["cast_features"], to=TensorProto.FLOAT)
            )
        else:
            graph.output[0].type.tensor_type.elem_type = TensorProto.DOUBLE
            graph.node[0].output[0] = "float_logits"
            graph.node.append(helper.make_node("Cast", ["float_logits"], ["logits"], to=TensorProto.DOUBLE))
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, small_bundle.model_path)
    digest = write_manifest(path, model_format="fp32", source={})
    with pytest.raises(BundleError, match=message):
        load_bundle(path, expected_sha256=digest)


def test_invalid_candidate_leaves_the_running_release_intact(local_release, make_bundle):
    import onnx

    root, db, options, register = local_release
    port = options["port"]
    v1 = register("v1")
    _promote(v1, options)
    original = _prediction(port)
    old_pid = (root / "server.json").read_bytes()

    candidate = make_bundle("bad", shift=1)
    model = onnx.load(candidate.model_path)
    model.graph.output[0].name = model.graph.node[0].output[0] = "unexpected"
    onnx.save(model, candidate.model_path)
    write_manifest(candidate.path, model_format="fp32", source={"variant": "synthetic"})
    with pytest.raises(BundleError, match="model must have logits"):
        load_bundle(candidate.path)
    _assert_release(root, db, v1, None, port)
    assert (root / "server.json").read_bytes() == old_pid
    assert registry.get_alias("candidate", tracking_uri=db) == v1
    assert _prediction(port) == original


def test_candidate_that_cannot_start_leaves_the_running_release_intact(local_release):
    root, db, options, register = local_release
    v1, v2 = register("v1"), register("v2", shift=1)
    _promote(v1, options)
    original = _prediction(options["port"])
    old_pid = (root / "server.json").read_bytes()
    registry.set_alias("candidate", v2, tracking_uri=db)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", options["staging_port"]))
        with pytest.raises(RuntimeError, match="server exited during startup"):
            deploy.promote("candidate", **options)
    _assert_release(root, db, v1, None, options["port"])
    assert (root / "server.json").read_bytes() == old_pid
    assert registry.get_alias("candidate", tracking_uri=db) == v2
    assert _prediction(options["port"]) == original


def test_failure_after_pointer_and_alias_changes_restores_release(local_release, monkeypatch):
    root, db, options, register = local_release
    port = options["port"]
    v1, v2 = register("v1"), register("v2", shift=1)
    monkeypatch.setenv("BANKSERVE_MAX_INFLIGHT", "3")
    _promote(v1, options)
    original = _prediction(port)
    pointer = (root / "current.json").read_bytes()
    old_process = json.loads((root / "server.json").read_bytes())
    assert old_process["port"] == port and old_process["settings"]["BANKSERVE_MAX_INFLIGHT"] == "3"

    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            new_port = sock.getsockname()[1]
        if new_port != options["staging_port"]:
            break
    monkeypatch.setenv("BANKSERVE_MAX_INFLIGHT", "9")
    set_alias = registry.set_alias

    def fail_after_update(alias, version, **kwargs):
        set_alias(alias, version, **kwargs)
        if alias == "previous" and version == v1:
            assert json.loads((root / "current.json").read_bytes())["version"] == v2
            assert _prediction(new_port)["model_version"] == v2
            raise RuntimeError("injected after alias update")

    monkeypatch.setattr(registry, "set_alias", fail_after_update)
    registry.set_alias("candidate", v2, tracking_uri=db)
    with pytest.raises(RuntimeError, match="injected after alias update"):
        deploy.promote("candidate", **{**options, "port": new_port})
    assert (root / "current.json").read_bytes() == pointer
    new_process = json.loads((root / "server.json").read_bytes())
    assert new_process["port"] == port
    assert new_process["settings"] == old_process["settings"]
    assert deploy._process.stamp(old_process["pid"]) != old_process["created"]
    assert new_process["created"] != old_process["created"]
    _assert_release(root, db, v1, None, port)
    assert registry.get_alias("candidate", tracking_uri=db) == v2
    assert _prediction(port) == original
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", new_port), timeout=0.5)


def test_recovery_stops_at_first_error_and_keeps_live_server_consistent(local_release, monkeypatch):
    root, db, options, register = local_release
    port = options["port"]
    v1, v2 = register("v1"), register("v2", shift=1)
    _promote(v1, options)
    original = _prediction(port)
    old_process = json.loads((root / "server.json").read_bytes())
    registry.set_alias("candidate", v2, tracking_uri=db)

    # Failure before stopping the old server must leave that server running undisturbed.
    with monkeypatch.context() as patch:
        patch.setattr(deploy, "write_atomic", lambda *_: (_ for _ in ()).throw(OSError("pointer failed")))
        with pytest.raises(OSError, match="pointer failed"):
            deploy.promote("candidate", **options)
    assert deploy._process.stamp(old_process["pid"]) == old_process["created"]
    assert _prediction(port) == original

    # If stopping the new server fails during recovery, pointer and aliases must stay with the live v2.
    set_alias, stop_main, stop_calls = registry.set_alias, deploy._stop_main, 0

    def fail_alias(alias, version, **kwargs):
        set_alias(alias, version, **kwargs)
        if alias == "previous" and version == v1:
            raise RuntimeError("injected after alias update")

    def fail_second_stop(path):
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 2:
            raise TimeoutError("cannot stop v2")
        stop_main(path)

    with monkeypatch.context() as patch:
        patch.setattr(registry, "set_alias", fail_alias)
        patch.setattr(deploy, "_stop_main", fail_second_stop)
        with pytest.raises(TimeoutError, match="cannot stop v2") as exc_info:
            deploy.promote("candidate", **options)
    assert isinstance(exc_info.value.__context__, RuntimeError)
    assert "injected after alias update" in str(exc_info.value.__context__)
    assert json.loads((root / "current.json").read_bytes())["version"] == v2
    assert registry.get_alias("champion", tracking_uri=db) == v2
    assert _prediction(port)["model_version"] == v2


def test_recovery_stops_before_restarting_or_rewinding_aliases_when_pointer_fails(tmp_path, monkeypatch):
    calls = []

    def fail_pointer(*_):
        raise OSError("cannot write pointer")

    monkeypatch.setattr(deploy, "_stop_main", lambda *_: calls.append("stop_new"))
    monkeypatch.setattr(deploy, "_restore_pointer", fail_pointer)
    monkeypatch.setattr(deploy, "_restore_main", lambda *_: calls.append("restore_main"))
    monkeypatch.setattr(registry, "set_alias", lambda *_, **__: calls.append("restore_alias"))
    try:
        try:
            raise RuntimeError("original failure")
        except RuntimeError:
            deploy._recover_ort(
                tmp_path,
                b'{"version":"1"}',
                {"pid": 1, "created": 1, "port": 8088, "settings": {}},
                "1",
                None,
                True,
                [("champion", "1")],
                tmp_path / "mlflow.db",
                5.0,
            )
    except OSError as exc:
        assert "cannot write pointer" in str(exc)
        assert isinstance(exc.__context__, RuntimeError) and "original failure" in str(exc.__context__)
    else:
        pytest.fail("expected OSError from _restore_pointer")
    assert calls == ["stop_new"]


def test_stale_pid_record_does_not_stop_another_process(tmp_path, monkeypatch):
    pid_file = tmp_path / "server.json"
    pid_file.write_text('{"pid":123,"created":100}', "utf-8")
    monkeypatch.setattr(deploy._process, "stamp", lambda pid: 200)
    monkeypatch.setattr(deploy._process, "stop", lambda *args: pytest.fail("signaled a reused PID"))
    deploy.stop_service(tmp_path)
    assert not pid_file.exists()


def test_stop_refuses_to_hide_an_unfinished_triton_deploy(tmp_path, monkeypatch):
    monkeypatch.delenv("BANKSERVE_BACKEND", raising=False)
    (tmp_path / deploy.TRITON_TRANSACTION).write_text("{}", "utf-8")
    with pytest.raises(RuntimeError, match="BANKSERVE_BACKEND=triton"):
        deploy.stop_service(tmp_path)


def test_process_stop_ignores_reused_pid_with_different_stamp():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        # Its own console: if this check ever breaks, the break signal must not reach the developer's shell.
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        created = deploy._process.stamp(child.pid)
        assert created is not None
        deploy._process.stop(child.pid, created + 1)
        assert child.poll() is None
    finally:
        child.kill()
        child.wait(timeout=5)


def test_windows_handle_ignores_access_denied_only_when_not_terminating(monkeypatch):
    def make_error(code):
        exc = PermissionError("access denied") if code == 5 else OSError("winerror")
        exc.winerror = code
        return exc

    error_code = 5
    fake_winapi = SimpleNamespace(
        SYNCHRONIZE=0x00100000,
        OpenProcess=lambda *_: (_ for _ in ()).throw(make_error(error_code)),
    )
    monkeypatch.setitem(sys.modules, "_winapi", fake_winapi)

    assert deploy._process._windows_handle(4) is None
    with pytest.raises(PermissionError):
        deploy._process._windows_handle(4, terminate=True)

    error_code = 87
    assert deploy._process._windows_handle(4, terminate=True) is None

    error_code = 6
    with pytest.raises(OSError):
        deploy._process._windows_handle(4)


def test_windows_lock_retries_edeadlk_only(tmp_path, monkeypatch):
    calls = []
    outcomes = [OSError(errno.EDEADLK, "deadlock"), OSError(errno.EDEADLK, "deadlock"), None]

    def fake_locking(fd, mode, size):
        calls.append((mode, size))
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(_local, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_LOCK=1, locking=fake_locking))

    with _local.lock(tmp_path / ".deploy.lock"):
        pass
    assert calls == [(1, 1), (1, 1), (1, 1)]

    calls.clear()
    outcomes[:] = [OSError(errno.EACCES, "denied")]
    with pytest.raises(OSError) as exc_info:
        with _local.lock(tmp_path / ".deploy.lock"):
            pass
    assert exc_info.value.errno == errno.EACCES
    assert calls == [(1, 1)]


def test_deploy_lock_serializes_concurrent_promote(tmp_path, monkeypatch):
    holder_code = (
        "import sys; from pathlib import Path; from bankserve.release._local import lock\n"
        "with lock(Path(sys.argv[1])):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(tmp_path / ".deploy.lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "LOCKED"
        entered = threading.Event()
        errors = []
        monkeypatch.setattr(deploy, "_resume", lambda *_: entered.set() or SimpleNamespace(backend="ort"))
        monkeypatch.setattr(registry, "get_alias", lambda *_, **__: "1")
        monkeypatch.setattr(deploy, "_deploy_ort", lambda *_, **__: "1")

        def run_promote():
            try:
                assert deploy.promote("candidate", tmp_path) == "1"
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=run_promote)
        worker.start()
        assert not entered.wait(0.3), "promote entered while .deploy.lock was held"
        holder.stdin.close()
        holder.wait(timeout=5)
        worker.join(timeout=5)
        assert not worker.is_alive() and entered.is_set() and not errors
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)
