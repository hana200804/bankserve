"""Exercise release recovery against the local Triton Compose profile."""

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from bankserve.contracts import (
    N_FEATURES,
    N_LABELS,
    NORMALIZATION,
    TOKEN_PATTERN,
    TRITON_MODEL_NAME,
    BundleError,
    load_bundle,
    write_manifest,
)
from bankserve.release import _triton, deploy, registry
from infra.triton.model_repository import write_repository


def test_repository_matches_bundle_and_refuses_corruption(bundle):
    repository = _triton.repository_for("1", bundle)
    model = repository / TRITON_MODEL_NAME
    config = (model / "config.pbtxt").read_text("utf-8")
    assert "versions: [1]" in config
    assert "max_batch_size: 1" in config
    assert f'key: "bundle_sha256" value: {{ string_value: "{bundle.sha256}" }}' in config
    assert (model / "1/model.onnx").read_bytes() == bundle.model_path.read_bytes()
    assert _triton.repository_for("1", bundle) == repository
    (model / "config.pbtxt").write_text(config + "# tampered\n", "utf-8")
    with pytest.raises(BundleError, match="repository differs"):
        _triton.repository_for("1", bundle)
    (model / "config.pbtxt").write_text(config, "utf-8")
    (model / "1/model.onnx").write_bytes(b"corrupt")
    with pytest.raises(BundleError, match="repository differs"):
        _triton.repository_for("1", bundle)


def test_verify_version_checks_exact_version_and_readiness(monkeypatch):
    responses: dict[str, tuple[int, bytes]] = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            status, body = responses[self.path]
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(_triton, "HTTP_PORT", server.server_address[1])
    model = f"/v2/models/{TRITON_MODEL_NAME}"
    ready = f"{model}/versions/1/ready"
    try:
        responses[model] = (200, b'{"versions": ["1"]}')
        responses[ready] = (200, b"")
        _triton.verify_version("1")

        responses[model] = (200, b'{"versions": ["1", "2"]}')
        with pytest.raises(RuntimeError, match="requested model version"):
            _triton.verify_version("1")

        responses[model] = (404, b"{}")
        with pytest.raises(RuntimeError, match="requested model version"):
            _triton.verify_version("1")

        responses[model] = (200, b'{"versions": ["1"]}')
        responses[ready] = (503, b"")
        with pytest.raises(RuntimeError, match="not ready"):
            _triton.verify_version("1")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class _SimulatedCrash(BaseException):
    """Sentinel representing a killed deploy process that skips exception handlers."""


def _make_synthetic_bundle(path: Path, shift: int):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    path.mkdir(parents=True)
    words = ["thẻ", "tiền", "mất", "chuyển", "khoản", "phí", "atm", "mật", "khẩu", "tài"]
    weights = np.zeros((N_FEATURES, N_LABELS), np.float32)
    for i in range(len(words)):
        weights[i, (i + shift) % N_LABELS] = 20.0
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "w"], ["logits"])],
        "synthetic",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", N_FEATURES])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", N_LABELS])],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.save(model, path / "model.onnx")
    config = {"threshold": 0.5, "normalization": NORMALIZATION, "token_pattern": TOKEN_PATTERN}
    for name, value in {
        "vocab.json": {w: i for i, w in enumerate(words)},
        "labels.json": [f"label_{i:02d}" for i in range(N_LABELS)],
        "config.json": config,
    }.items():
        (path / name).write_text(json.dumps(value, ensure_ascii=False), "utf-8", newline="\n")
    np.save(path / "idf.npy", np.ones(N_FEATURES, np.float32))
    write_manifest(path, model_format="fp32", source={"variant": "synthetic"})
    return load_bundle(path)


@pytest.fixture(scope="module")
def triton_registry(tmp_path_factory):
    """Register two synthetic versions once so parametrized cases only copy the SQLite DB."""
    tpl = tmp_path_factory.mktemp("triton_tpl")
    db = tpl / "mlflow" / "mlflow.db"
    run = tpl / "run"
    run.mkdir()
    (run / "config.json").write_text('{"variant":"synthetic","seed":42}', "utf-8")
    (run / "metrics.json").write_text('{"threshold":{"threshold":0.5}}', "utf-8")
    v1 = registry.register(_make_synthetic_bundle(tpl / "v1", 0), run, tracking_uri=db)
    v2 = registry.register(_make_synthetic_bundle(tpl / "v2", 1), run, tracking_uri=db)
    return db, v1, v2


class _FakeTritonEnv:
    def __init__(self, root: Path, db: Path, v1: str, v2: str):
        self.root = root
        self.db = db
        self.v1 = v1
        self.v2 = v2
        self.options = {"releases_dir": root, "tracking_uri": db, "timeout_s": 5.0}
        self.triton: str | None = None
        self.api: str | None = None
        self.candidate: str | None = None
        self.down_calls = 0
        self.actions: list[str] = []
        self.killed = False
        self.hooks: dict[str, object] = {}

    def _trigger(self, name: str) -> None:
        hook = self.hooks.get(name)
        if hook is not None:
            hook()

    def pointer_version(self) -> str | None:
        pointer = self.root / "current.json"
        return json.loads(pointer.read_bytes())["version"] if pointer.exists() else None

    def snapshot(self) -> tuple[str | None, str | None, str | None, str | None, str | None, str | None]:
        return (
            self.triton,
            self.api,
            self.candidate,
            self.pointer_version(),
            registry.get_alias("champion", tracking_uri=self.db),
            registry.get_alias("previous", tracking_uri=self.db),
        )

    def make_stack(self):
        env = self

        class FakeStack:
            def __init__(self, releases: Path, timeout_s: float):
                self.releases = releases
                self.timeout_s = timeout_s

            def is_running(self) -> bool:
                return env.triton is not None or env.api is not None

            def check_available(self) -> None:
                env._trigger("check_available")

            def up(self, service: str, repository: Path) -> None:
                env._trigger(f"before_up_{service}")
                env.actions.append(f"up:{service}")
                if service == "triton":
                    model_dir = repository / TRITON_MODEL_NAME
                    versions = [p.name for p in model_dir.iterdir() if p.is_dir()]
                    assert len(versions) == 1
                    env.triton = versions[0]
                elif service == "api-triton":
                    env.api = json.loads((self.releases / "current.json").read_bytes())["version"]
                else:
                    raise AssertionError(f"unexpected service {service}")
                env._trigger(f"after_up_{service}")

            def start_candidate(self, version: str, bundle, repository: Path, port: int) -> None:
                env._trigger("before_start_candidate")
                env.actions.append("start_candidate")
                env.candidate = version
                env._trigger("after_start_candidate")

            def stop_candidate(self) -> None:
                if env.killed:
                    return
                env._trigger("before_stop_candidate")
                env.actions.append("stop_candidate")
                env.candidate = None

            def down(self) -> None:
                env._trigger("before_down")
                env.actions.append("down")
                env.candidate = None
                env.triton = None
                env.api = None
                env.down_calls += 1

        return FakeStack

    def verify_version(self, version: str) -> None:
        self._trigger("verify_version")
        if self.triton != version:
            raise RuntimeError("Triton does not report exactly the requested model version")

    def verify_api(self, child, port: int, version: str, bundle, timeout_s: float, *, backend: str = "ort"):
        stage = "main" if port == _triton.API_PORT else "staging"
        self._trigger(f"verify_{stage}")
        if backend != "triton":
            raise RuntimeError("unexpected backend")
        served = self.api if stage == "main" else self.candidate
        if served != version or self.triton != version:
            raise RuntimeError("release server reported an unexpected version or bundle")

    def crash_deploy(self, monkeypatch, crash_point: str) -> None:
        """Promote candidate and simulate process death right after crash_point."""
        write_atomic = deploy.write_atomic
        set_alias = registry.set_alias

        def kill():
            self.killed = True
            raise _SimulatedCrash(crash_point)

        def wrap_write(path: Path, data: bytes):
            write_atomic(path, data)
            if crash_point == "after_journal" and path.name == deploy.TRITON_TRANSACTION:
                kill()
            if crash_point == "write_pointer" and path.name == "current.json":
                kill()

        def wrap_alias(alias: str, version: str | None, **kwargs):
            set_alias(alias, version, **kwargs)
            if crash_point == f"set_{alias}":
                kill()

        hook_map = {
            "up_triton": "after_up_triton",
            "start_candidate": "after_start_candidate",
            "up_api": "after_up_api-triton",
        }
        with monkeypatch.context() as patch:
            # Skip in-process recovery so the killed process leaves its exact mid-flight state.
            patch.setattr(deploy, "_recover_triton", lambda *a, **kw: None)
            patch.setattr(deploy, "write_atomic", wrap_write)
            patch.setattr(registry, "set_alias", wrap_alias)
            if crash_point in hook_map:
                self.hooks[hook_map[crash_point]] = kill
            try:
                with pytest.raises(_SimulatedCrash):
                    deploy.promote("candidate", **self.options)
            finally:
                self.hooks.clear()
                self.killed = False


@pytest.fixture
def fake_triton(tmp_path, monkeypatch, triton_registry):
    tpl_db, v1, v2 = triton_registry
    root = tmp_path / "releases"
    db = tmp_path / "mlflow" / "mlflow.db"
    db.parent.mkdir(parents=True)
    shutil.copyfile(tpl_db, db)
    monkeypatch.setenv("BANKSERVE_BACKEND", "triton")
    monkeypatch.setenv("BANKSERVE_TRITON_ADDRESS", _triton.GRPC_ADDRESS)
    env = _FakeTritonEnv(root, db, v1, v2)
    env.real_check_port = deploy._check_port

    def in_process_repo_subprocess(cmd, **_kwargs):
        # Avoid spawning a fresh Python interpreter on every repository_for call in offline tests.
        write_repository(
            Path(cmd[cmd.index("--bundle") + 1]),
            int(cmd[cmd.index("--version") + 1]),
            cmd[cmd.index("--batching") + 1],
            Path(cmd[cmd.index("--out") + 1]),
        )

    monkeypatch.setattr(_triton, "Stack", env.make_stack())
    monkeypatch.setattr(_triton, "verify_version", env.verify_version)
    monkeypatch.setattr(_triton.subprocess, "run", in_process_repo_subprocess)
    monkeypatch.setattr(deploy, "_verify", env.verify_api)
    monkeypatch.setattr(deploy, "_check_port", lambda port: None)
    return env


@pytest.mark.parametrize(
    "crash_point",
    [
        "after_journal",
        "up_triton",
        "start_candidate",
        "write_pointer",
        "up_api",
        "set_champion",
        "set_previous",
    ],
)
def test_triton_deploy_crash_converges_on_retry(fake_triton, monkeypatch, crash_point):
    env = fake_triton
    journal = env.root / deploy.TRITON_TRANSACTION
    registry.set_alias("candidate", env.v1, tracking_uri=env.db)
    assert deploy.promote("candidate", **env.options) == env.v1
    assert not journal.exists()
    assert env.snapshot() == (env.v1, env.v1, None, env.v1, env.v1, None)

    registry.set_alias("candidate", env.v2, tracking_uri=env.db)
    env.crash_deploy(monkeypatch, crash_point)
    assert journal.exists()
    if crash_point == "start_candidate":
        assert env.candidate == env.v2

    assert deploy.promote("champion", **env.options) == env.v1
    assert not journal.exists()
    assert env.snapshot() == (env.v1, env.v1, None, env.v1, env.v1, None)


@pytest.mark.parametrize(
    ("fail_step", "expected_mid"),
    [
        ("stop_candidate", ("2", "2", "2", "2", "2", "1")),
        ("up_triton", ("2", "2", None, "2", "2", "1")),
        ("verify_version", ("1", "2", None, "2", "2", "1")),
        ("restore_pointer", ("1", "2", None, "2", "2", "1")),
        ("up_api", ("1", "2", None, "1", "2", "1")),
        ("verify_main", ("1", "1", None, "1", "2", "1")),
        ("restore_alias", ("1", "1", None, "1", "2", "1")),
    ],
)
def test_triton_recovery_stops_at_first_error_and_converges(
    fake_triton, monkeypatch, fail_step, expected_mid
):
    env = fake_triton
    journal = env.root / deploy.TRITON_TRANSACTION
    registry.set_alias("candidate", env.v1, tracking_uri=env.db)
    assert deploy.promote("candidate", **env.options) == env.v1
    registry.set_alias("candidate", env.v2, tracking_uri=env.db)
    env.crash_deploy(monkeypatch, "set_previous")
    # Simulate a leftover candidate container so stop_candidate is exercised first.
    env.candidate = env.v2

    def fail(*_args, **_kwargs):
        raise RuntimeError(f"recovery failed at {fail_step}")

    hook_map = {
        "stop_candidate": "before_stop_candidate",
        "up_triton": "before_up_triton",
        "verify_version": "verify_version",
        "up_api": "before_up_api-triton",
        "verify_main": "verify_main",
    }
    with monkeypatch.context() as patch:
        if fail_step in hook_map:
            env.hooks[hook_map[fail_step]] = fail
        elif fail_step == "restore_pointer":
            patch.setattr(deploy, "_restore_pointer", fail)
        elif fail_step == "restore_alias":
            patch.setattr(registry, "set_alias", fail)
        try:
            with pytest.raises(RuntimeError, match=f"recovery failed at {fail_step}"):
                deploy.promote("champion", **env.options)
        finally:
            env.hooks.clear()

    assert journal.exists()
    assert env.snapshot() == expected_mid

    assert deploy.promote("champion", **env.options) == env.v1
    assert not journal.exists()
    assert env.snapshot() == (env.v1, env.v1, None, env.v1, env.v1, None)


def test_triton_live_failure_initial_crash_and_stop_with_journal(fake_triton, monkeypatch):
    env = fake_triton
    journal = env.root / deploy.TRITON_TRANSACTION

    # Crash on first deploy (was_running=False) leaves nothing running once recovered.
    registry.set_alias("candidate", env.v1, tracking_uri=env.db)
    env.crash_deploy(monkeypatch, "set_champion")
    assert journal.exists()
    with pytest.raises(ValueError, match="alias champion has no version"):
        deploy.promote("champion", **env.options)
    assert not journal.exists()
    assert env.snapshot() == (None, None, None, None, None, None)

    assert deploy.promote("candidate", **env.options) == env.v1
    assert not journal.exists()

    # In-process failure must run _recover_triton immediately without needing a second promote.
    registry.set_alias("candidate", env.v2, tracking_uri=env.db)
    env.hooks["verify_staging"] = lambda: (_ for _ in ()).throw(RuntimeError("staging smoke failed"))
    try:
        with pytest.raises(RuntimeError, match="staging smoke failed"):
            deploy.promote("candidate", **env.options)
    finally:
        env.hooks.clear()
    assert not journal.exists()
    assert env.snapshot() == (env.v1, env.v1, None, env.v1, env.v1, None)

    # stop_service with a journal must stop containers, restore pointer and aliases, and not restart v1.
    env.crash_deploy(monkeypatch, "set_previous")
    assert journal.exists()
    downs_before = env.down_calls
    deploy.stop_service(env.root)
    assert env.down_calls == downs_before + 1
    assert not journal.exists()
    assert env.snapshot() == (None, None, None, env.v1, env.v1, None)

    # Plain stop_service without a journal still brings the Triton stack down.
    assert deploy.promote("champion", **env.options) == env.v1
    downs_before = env.down_calls
    deploy.stop_service(env.root)
    assert env.down_calls == downs_before + 1
    assert env.triton is None and env.api is None


def test_triton_guards_corrupt_old_repo_and_ort_busy_port(fake_triton, monkeypatch, tmp_path):
    env = fake_triton
    journal = env.root / deploy.TRITON_TRANSACTION
    registry.set_alias("candidate", env.v1, tracking_uri=env.db)
    assert deploy.promote("candidate", **env.options) == env.v1

    # M7: corrupt old Triton repository is rejected before touching containers or writing a journal.
    old_config = env.root / env.v1 / "triton" / TRITON_MODEL_NAME / "config.pbtxt"
    original_config = old_config.read_bytes()
    old_config.write_bytes(original_config + b"# corrupt\n")
    registry.set_alias("candidate", env.v2, tracking_uri=env.db)
    env.actions.clear()
    with pytest.raises(BundleError, match="repository differs"):
        deploy.promote("candidate", **env.options)
    assert env.actions == []
    assert not journal.exists()
    assert env.snapshot() == (env.v1, env.v1, None, env.v1, env.v1, None)
    old_config.write_bytes(original_config)

    # M-B5: running local ORT server blocks Triton deploy before touching containers.
    (env.root / "server.json").write_text(
        json.dumps({"pid": 99999, "created": 42, "port": 8088, "settings": {}}), "utf-8"
    )
    with monkeypatch.context() as patch:
        patch.setattr(deploy._process, "stamp", lambda pid: 42 if pid == 99999 else None)
        with pytest.raises(RuntimeError, match="stop the local ORT service"):
            deploy.promote("candidate", **env.options)
    assert env.actions == []
    (env.root / "server.json").unlink()

    # M-B3 and M-B4: unfinished journal blocks wrong backend and wrong registry.
    env.crash_deploy(monkeypatch, "set_previous")
    assert journal.exists()
    with monkeypatch.context() as patch:
        patch.setenv("BANKSERVE_BACKEND", "ort")
        with pytest.raises(RuntimeError, match="BANKSERVE_BACKEND=triton"):
            deploy.promote("candidate", **env.options)
    with pytest.raises(RuntimeError, match="different registry"):
        deploy.promote("champion", releases_dir=env.root, tracking_uri=tmp_path / "other.db", timeout_s=5.0)
    assert journal.exists()
    deploy.stop_service(env.root)
    assert not journal.exists()

    # H3: ORT rejects an occupied main port upfront without touching current.json or calling Docker.
    pointer_before = (env.root / "current.json").read_bytes()
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            staging_port = free.getsockname()[1]
        with monkeypatch.context() as patch:
            patch.setenv("BANKSERVE_BACKEND", "ort")
            patch.setattr(deploy, "_check_port", env.real_check_port)
            patch.setattr(
                _triton,
                "Stack",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("ORT must not touch Docker")),
            )
            patch.setattr(
                deploy,
                "write_atomic",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not touch pointer")),
            )
            patch.setattr(
                deploy,
                "_start_server",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not start staging")),
            )
            with pytest.raises(RuntimeError, match=f"port {busy_port} is already in use"):
                deploy.promote(
                    "candidate",
                    releases_dir=env.root,
                    tracking_uri=env.db,
                    port=busy_port,
                    staging_port=staging_port,
                    timeout_s=5.0,
                )
    assert (env.root / "current.json").read_bytes() == pointer_before
    assert registry.get_alias("champion", tracking_uri=env.db) == env.v1
    assert not (env.root / "server.json").exists()


def test_write_repository_checks_version_existing_model_and_bundle(make_bundle, tmp_path):
    v1, v2 = make_bundle("v1"), make_bundle("v2", shift=1)
    out = tmp_path / "models"
    for bad_version in (0, -1):
        with pytest.raises(ValueError, match="version"):
            write_repository(v1.path, bad_version, "off", out)
    model = write_repository(v1.path, 1, "off", out)
    config = (model / "config.pbtxt").read_text("utf-8")
    assert f'key: "bundle_sha256" value: {{ string_value: "{v1.sha256}" }}' in config
    # A second release must not be mixed into the same repository directory.
    with pytest.raises(FileExistsError):
        write_repository(v2.path, 2, "off", out)
    assert sorted(p.name for p in model.iterdir()) == ["1", "config.pbtxt"]
    assert (model / "config.pbtxt").read_text("utf-8") == config

    (v2.path / "labels.json").write_text("[]", "utf-8")
    corrupt_out = tmp_path / "corrupt"
    with pytest.raises(BundleError):
        write_repository(v2.path, 2, "off", corrupt_out)
    assert not (corrupt_out / TRITON_MODEL_NAME).exists()


@pytest.mark.triton
@pytest.mark.skipif(os.environ.get("BANKSERVE_TRITON_DRILL") != "1", reason="requires local Triton images")
def test_triton_release_drill(tmp_path, monkeypatch, make_bundle):
    root = tmp_path / "releases with spaces & smoke"
    db = tmp_path / "mlflow" / "mlflow.db"
    run_dir = tmp_path / "synthetic-run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text('{"variant":"synthetic","seed":42}', "utf-8")
    (run_dir / "metrics.json").write_text('{"threshold":{"threshold":0.5}}', "utf-8")
    monkeypatch.setenv("BANKSERVE_BACKEND", "triton")
    monkeypatch.setenv("BANKSERVE_TRITON_ADDRESS", _triton.GRPC_ADDRESS)
    stack = _triton.Stack(root, 45)
    options = {"releases_dir": root, "tracking_uri": db, "timeout_s": 45}
    journal = root / deploy.TRITON_TRANSACTION
    pointer = root / "current.json"
    events = []

    def prediction():
        status, body = deploy._request(_triton.API_PORT, "/v1/predict", {"text": "thẻ", "top_k": 1})
        assert status == 200
        body.pop("request_id")
        assert body["backend"] == "triton"
        return body

    def current(stage, version, previous):
        digest = registry.bundle_sha256(version, tracking_uri=db)
        assert json.loads(pointer.read_bytes()) == {
            "version": version,
            "bundle_sha256": digest,
            "previous": previous,
        }
        assert registry.get_alias("champion", tracking_uri=db) == version
        assert registry.get_alias("previous", tracking_uri=db) == previous
        assert not journal.exists()
        _triton.verify_version(version)
        status, body = deploy._request(_triton.API_PORT, "/health/ready")
        assert status == 200
        assert body == {"model_version": version, "bundle_sha256": digest, "backend": "triton"}
        result = prediction()
        assert result["model_version"] == version
        events.append({"stage": stage, "version": version, "previous": previous, "http_status": status})
        return result

    def candidate(version):
        registry.set_alias("candidate", version, tracking_uri=db)

    stack.check_available()
    try:
        v1, v2, bad = [
            registry.register(make_bundle(name, shift=shift), run_dir, tracking_uri=db)
            for shift, name in enumerate(("v1", "v2", "bad"))
        ]
        candidate(v1)
        assert deploy.promote("candidate", **options) == v1
        initial = current("promote_v1", v1, None)
        candidate(v2)
        assert deploy.promote("candidate", **options) == v2
        assert current("promote_v2", v2, v1)["predictions"] != initial["predictions"]
        assert deploy.rollback(**options) == v1
        assert current("rollback_v1", v1, v2) == initial

        bad_path = registry.materialize(bad, root, tracking_uri=db)
        (bad_path / "idf.npy").write_bytes(b"broken bundle")
        candidate(bad)
        with pytest.raises(BundleError, match="checksum mismatch"):
            deploy.promote("candidate", **options)
        assert current("corrupt_bundle_rejected", v1, v2) == initial

        original_pointer = pointer.read_bytes()
        verify = deploy._verify
        set_alias = registry.set_alias
        candidate(v2)

        def fail_staging(*args, **kwargs):
            verify(*args, **kwargs)
            if args[1] == 8089 and args[2] == v2:
                assert pointer.read_bytes() == original_pointer
                raise RuntimeError("injected staging failure")

        with monkeypatch.context() as patch:
            patch.setattr(deploy, "_verify", fail_staging)
            with pytest.raises(RuntimeError, match="injected staging failure"):
                deploy.promote("candidate", **options)
        assert current("failure_before_pointer", v1, v2) == initial

        def fail_alias(alias, version, **kwargs):
            set_alias(alias, version, **kwargs)
            if alias == "previous" and version == v1:
                assert json.loads(pointer.read_bytes())["version"] == v2
                assert prediction()["model_version"] == v2
                raise RuntimeError("injected alias failure")

        with monkeypatch.context() as patch:
            patch.setattr(registry, "set_alias", fail_alias)
            with pytest.raises(RuntimeError, match="injected alias failure"):
                deploy.promote("candidate", **options)
        assert current("failure_after_pointer_and_aliases", v1, v2) == initial

        crash = """
import os
import sys
from pathlib import Path
from bankserve.release import deploy, registry

set_alias = registry.set_alias
def crash(alias, version, **kwargs):
    set_alias(alias, version, **kwargs)
    if alias == 'champion':
        os._exit(73)

registry.set_alias = crash
deploy.promote('candidate', Path(sys.argv[1]), tracking_uri=Path(sys.argv[2]), timeout_s=45)
"""
        result = subprocess.run([sys.executable, "-c", crash, str(root), str(db)], timeout=180, check=False)
        assert result.returncode == 73
        assert journal.exists()
        assert json.loads(pointer.read_bytes())["version"] == v2
        assert registry.get_alias("champion", tracking_uri=db) == v2
        started = time.monotonic()
        assert deploy.promote("champion", **options) == v1
        assert current("deploy_process_died_and_recovered", v1, v2) == initial
        events[-1].update(crash_exit_code=result.returncode, recovery_s=round(time.monotonic() - started, 3))

        stack.compose("kill", "api-triton")
        started = time.monotonic()
        assert deploy.promote("champion", **options) == v1
        assert current("api_process_died_and_restarted", v1, v2) == initial
        events[-1]["restart_s"] = round(time.monotonic() - started, 3)

        db.parent.rename(db.parent.with_name("registry-offline"))
        assert prediction() == initial
        events.append({"stage": "registry_offline", "version": v1, "http_status": 200})
    finally:
        try:
            deploy.stop_service(root)
            assert not stack.is_running()
            events.append({"stage": "stack_removed"})
        finally:
            report = json.dumps({"backend": "triton", "events": events}, indent=2)
            print(report)
            if path := os.environ.get("BANKSERVE_TRITON_DRILL_REPORT"):
                Path(path).write_text(report + "\n", "utf-8")
