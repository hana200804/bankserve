"""Validate a release, switch the configured backend, and recover on failure."""

import http.client
import json
import math
import os
import socket
import time
from contextlib import closing
from pathlib import Path

from bankserve.api.settings import Settings
from bankserve.contracts import Bundle, PredictResponse, load_bundle
from bankserve.release import _process, _triton, registry
from bankserve.release._local import lock, write_atomic

TRITON_TRANSACTION = ".triton-transaction.json"


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2) + "\n").encode("utf-8")


def _location(path: Path | None) -> Path:
    return Path(path if path is not None else os.environ.get("BANKSERVE_RELEASES_DIR", "releases")).resolve()


def _service_env(root: Path, settings: dict[str, str]) -> dict[str, str]:
    env = {**os.environ, **settings, "BANKSERVE_RELEASES_DIR": str(root), "BANKSERVE_BACKEND": "ort"}
    env.pop("BANKSERVE_TRITON_ADDRESS", None)
    return env


def _request(port: int, path: str, body: dict | None = None) -> tuple[int, dict]:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as conn:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())


def _check_port(port: int) -> None:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"release server port {port} is already in use")


def _start_server(root: Path, port: int, settings: dict[str, str], *args: str):
    _check_port(port)
    return _process.start(["--port", str(port), *args], _service_env(root, settings))


def _verify(
    child, port: int, version: str, bundle: Bundle, timeout_s: float, *, backend: str = "ort"
) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        if child is not None and (exit_code := child.poll()) is not None:
            raise RuntimeError(f"release server exited during startup ({exit_code})")
        try:
            status, ready = _request(port, "/health/ready")
        except (OSError, http.client.HTTPException):
            status = None
        if status == 200:
            if ready != {"model_version": version, "backend": backend, "bundle_sha256": bundle.sha256}:
                raise RuntimeError("release server reported an unexpected version or bundle")
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("release server did not become ready")
        time.sleep(0.05)

    # An out-of-vocabulary request would succeed without exercising ONNX inference.
    text = next((term for term, index in bundle.vocab.items() if bundle.idf[index] > 0), None)
    if text is None:
        raise RuntimeError("bundle has no term for inference smoke test")
    for _ in range(2):  # warm-up, then smoke
        status, body = _request(port, "/v1/predict", {"text": text, "top_k": 1})
        if status != 200:
            raise RuntimeError(f"release prediction failed ({status})")
        result = PredictResponse.model_validate(body)
        if (
            result.model_version != version
            or result.backend != backend
            or len(result.predictions) != 1
            or result.predictions[0].label not in bundle.labels
        ):
            raise RuntimeError("release smoke test did not return a prediction from the expected version")


def _service_state(root: Path) -> dict | None:
    try:
        state = json.loads((root / "server.json").read_text("utf-8"))
    except FileNotFoundError:
        return None
    return state if _process.stamp(state["pid"]) == state["created"] else None


def _stop_main(root: Path) -> None:
    state = _service_state(root)
    if state is not None:
        _process.stop(state["pid"], state["created"])
    (root / "server.json").unlink(missing_ok=True)


def stop_service(releases_dir: Path | None = None) -> None:
    """Stop the local server managed for this releases directory."""
    root = _location(releases_dir)
    with lock(root / ".deploy.lock"):
        if Settings.from_env().backend == "triton":
            _triton.Stack(root, 30).down()
            journal = root / TRITON_TRANSACTION
            if journal.exists():
                state = json.loads(journal.read_text("utf-8"))
                # Stop finishes an aborted deploy without restarting the previous containers.
                pointer = state["pointer"].encode("utf-8") if state["pointer"] is not None else None
                _restore_pointer(root / "current.json", pointer)
                _restore_aliases(state["aliases"], state["registry"])
                journal.unlink()
        else:
            if (root / TRITON_TRANSACTION).exists():
                raise RuntimeError("a Triton deployment is unfinished, stop it with BANKSERVE_BACKEND=triton")
            _stop_main(root)


def _start_main(root: Path, port: int, settings: dict, version: str, bundle: Bundle, timeout: float) -> None:
    child = _start_server(root, port, settings)
    try:
        created = _process.stamp(child.pid)
        if created is None:
            raise RuntimeError("main release server exited before its PID was recorded")
        _verify(child, port, version, bundle, timeout)
        write_atomic(
            root / "server.json",
            _json_bytes({"pid": child.pid, "created": created, "port": port, "settings": settings}),
        )
    except BaseException:
        _process.stop_child(child)
        raise


def _parse_current(data: bytes) -> dict:
    current = json.loads(data)
    registry._numeric_version(current["version"])
    if current["previous"] is not None:
        registry._numeric_version(current["previous"])
    if not isinstance(current["bundle_sha256"], str):
        raise ValueError("current release has no bundle hash")
    return current


def _read_current(root: Path) -> tuple[bytes | None, dict]:
    try:
        data = (root / "current.json").read_bytes()
    except FileNotFoundError:
        return None, {"version": None, "previous": None}
    return data, _parse_current(data)


def _restore_pointer(path: Path, original: bytes | None) -> None:
    if original is None:
        path.unlink(missing_ok=True)
    elif not path.exists() or path.read_bytes() != original:
        write_atomic(path, original)


def _restore_main(root: Path, state: dict, version: str, bundle: Bundle, timeout: float) -> None:
    if _process.stamp(state["pid"]) != state["created"]:
        _start_main(root, state["port"], state["settings"], version, bundle, timeout)


def _release_bundle(version: str, root: Path, tracking_uri: str | Path) -> Bundle:
    path = registry.materialize(version, root, tracking_uri=tracking_uri)
    return load_bundle(path, expected_sha256=registry.bundle_sha256(version, tracking_uri=tracking_uri))


def _recover_ort(
    root: Path,
    original_pointer: bytes | None,
    old_service: dict | None,
    old_version: str | None,
    old_bundle: Bundle | None,
    started_new: bool,
    changed_aliases: list[tuple[str, str | None]],
    tracking_uri: str | Path,
    timeout_s: float,
) -> None:
    # Stop at the first recovery error so pointer and aliases never diverge from the live process.
    if started_new:
        _stop_main(root)
    _restore_pointer(root / "current.json", original_pointer)
    if old_service is not None:
        _restore_main(root, old_service, old_version, old_bundle, timeout_s)
    for alias, target in reversed(changed_aliases):
        registry.set_alias(alias, target, tracking_uri=tracking_uri)


def _deploy_ort(
    version: str,
    root: Path,
    settings: Settings,
    *,
    tracking_uri: str | Path,
    port: int,
    staging_port: int,
    timeout_s: float,
) -> str:
    env = {
        f"BANKSERVE_{key.upper()}": str(getattr(settings, key))
        for key in ("timeout_s", "max_inflight", "ort_threads", "pool_workers")
    }
    original, current = _read_current(root)
    old_version = current["version"]
    old_service = _service_state(root)
    old_bundle = None
    if old_service is not None:
        if old_version is None:
            raise RuntimeError("running release has no current pointer")
        old_bundle = load_bundle(root / old_version / "bundle", expected_sha256=current["bundle_sha256"])
    else:
        # Reject an occupied main port before materializing or changing current.json.
        _check_port(port)

    bundle = _release_bundle(version, root, tracking_uri)
    candidate = _start_server(root, staging_port, env, "--release", version, "--bundle-sha256", bundle.sha256)
    try:
        _verify(candidate, staging_port, version, bundle, timeout_s)
    finally:
        _process.stop_child(candidate)

    aliases = {a: registry.get_alias(a, tracking_uri=tracking_uri) for a in ("champion", "previous")}
    previous = current["previous"] if old_version == version else old_version
    pointer = root / "current.json"
    started_new = False
    changed_aliases: list[tuple[str, str | None]] = []
    try:
        write_atomic(
            pointer, _json_bytes({"version": version, "bundle_sha256": bundle.sha256, "previous": previous})
        )
        _stop_main(root)
        _start_main(root, port, env, version, bundle, timeout_s)
        started_new = True
        for alias, target in (("champion", version), ("previous", previous)):
            if aliases[alias] != target:
                changed_aliases.append((alias, aliases[alias]))
                registry.set_alias(alias, target, tracking_uri=tracking_uri)
    except BaseException:
        _recover_ort(
            root,
            original,
            old_service,
            old_version,
            old_bundle,
            started_new,
            changed_aliases,
            tracking_uri,
            timeout_s,
        )
        raise
    return version


def _restore_aliases(aliases: dict, tracking_uri: str | Path) -> None:
    for alias, version in aliases.items():
        if registry.get_alias(alias, tracking_uri=tracking_uri) != version:
            registry.set_alias(alias, version, tracking_uri=tracking_uri)


def _recover_triton(root: Path, tracking_uri: str | Path, timeout_s: float) -> None:
    journal = root / TRITON_TRANSACTION
    if not journal.exists():
        return
    state = json.loads(journal.read_text("utf-8"))
    if state["registry"] != str(registry._database(tracking_uri)):
        raise RuntimeError("unfinished Triton deployment belongs to a different registry")
    stack = _triton.Stack(root, timeout_s)
    pointer = root / "current.json"
    previous_pointer = state["pointer"].encode("utf-8") if state["pointer"] is not None else None
    # Stop at the first recovery error so pointer and aliases never get ahead of the live containers.
    if state["was_running"]:
        stack.stop_candidate()
        if previous_pointer is None:
            raise RuntimeError("unfinished Triton deployment has no saved pointer")
        current = _parse_current(previous_pointer)
        version = current["version"]
        bundle = load_bundle(root / version / "bundle", expected_sha256=current["bundle_sha256"])
        repository = _triton.repository_for(version, bundle)
        stack.up("triton", repository)
        _triton.verify_version(version)
        _restore_pointer(pointer, previous_pointer)
        stack.up("api-triton", repository)
        _verify(None, _triton.API_PORT, version, bundle, timeout_s, backend="triton")
    else:
        stack.down()
        _restore_pointer(pointer, previous_pointer)
    _restore_aliases(state["aliases"], tracking_uri)
    journal.unlink()


def _deploy_triton(
    version: str,
    root: Path,
    settings: Settings,
    *,
    tracking_uri: str | Path,
    port: int,
    staging_port: int,
    timeout_s: float,
) -> str:
    if port != _triton.API_PORT or settings.triton_address not in (_triton.GRPC_ADDRESS, "localhost:8002"):
        raise ValueError("the Triton Compose profile uses local API port 8088 and gRPC port 8002")
    if _service_state(root) is not None:
        raise RuntimeError("stop the local ORT service before deploying the Triton profile")
    stack = _triton.Stack(root, timeout_s)
    stack.check_available()
    original, current = _read_current(root)
    old_version = current["version"]
    was_running = stack.is_running()
    _check_port(staging_port)
    if was_running:
        if old_version is None:
            raise RuntimeError("running Triton release has no current pointer")
        old_bundle = load_bundle(root / old_version / "bundle", expected_sha256=current["bundle_sha256"])
        # Verify the previous Triton repository before replacing the running container.
        _triton.repository_for(old_version, old_bundle)
    else:
        _check_port(port)

    bundle = _release_bundle(version, root, tracking_uri)
    repository = _triton.repository_for(version, bundle)
    aliases = {
        alias: registry.get_alias(alias, tracking_uri=tracking_uri) for alias in ("champion", "previous")
    }
    journal = root / TRITON_TRANSACTION
    # A killed deploy process cannot run its exception handlers. Recovery starts from this snapshot.
    write_atomic(
        journal,
        _json_bytes(
            {
                "registry": str(registry._database(tracking_uri)),
                "pointer": original.decode("utf-8") if original is not None else None,
                "aliases": aliases,
                "was_running": was_running,
            }
        ),
    )
    try:
        stack.up("triton", repository)
        _triton.verify_version(version)
        try:
            stack.start_candidate(version, bundle, repository, staging_port)
            _verify(None, staging_port, version, bundle, timeout_s, backend="triton")
        finally:
            stack.stop_candidate()

        previous = current["previous"] if old_version == version else old_version
        write_atomic(
            root / "current.json",
            _json_bytes({"version": version, "bundle_sha256": bundle.sha256, "previous": previous}),
        )
        stack.up("api-triton", repository)
        _triton.verify_version(version)
        _verify(None, port, version, bundle, timeout_s, backend="triton")
        for alias, target in (("champion", version), ("previous", previous)):
            if aliases[alias] != target:
                registry.set_alias(alias, target, tracking_uri=tracking_uri)
        journal.unlink()
    except BaseException:
        _recover_triton(root, tracking_uri, timeout_s)
        raise
    return version


def _resume(root: Path, tracking_uri: str | Path, port: int, staging_port: int, timeout_s: float) -> Settings:
    if port == staging_port or not all(0 < p <= 65535 for p in (port, staging_port)):
        raise ValueError("main and staging servers require distinct TCP ports")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("startup timeout must be finite and positive")
    settings = Settings.from_env()
    if (root / TRITON_TRANSACTION).exists():
        if settings.backend != "triton":
            raise RuntimeError("recover the unfinished deployment with BANKSERVE_BACKEND=triton")
        _recover_triton(root, tracking_uri, timeout_s)
    return settings


def promote(
    alias: str,
    releases_dir: Path | None = None,
    *,
    tracking_uri: str | Path = registry.DEFAULT_TRACKING_URI,
    port: int = 8088,
    staging_port: int = 8089,
    timeout_s: float = 30.0,
) -> str:
    root = _location(releases_dir)
    with lock(root / ".deploy.lock"):
        settings = _resume(root, tracking_uri, port, staging_port, timeout_s)
        version = registry.get_alias(alias, tracking_uri=tracking_uri)
        if version is None:
            raise ValueError(f"alias {alias} has no version")
        deploy = _deploy_triton if settings.backend == "triton" else _deploy_ort
        return deploy(
            version,
            root,
            settings,
            tracking_uri=tracking_uri,
            port=port,
            staging_port=staging_port,
            timeout_s=timeout_s,
        )


def rollback(
    releases_dir: Path | None = None,
    *,
    tracking_uri: str | Path = registry.DEFAULT_TRACKING_URI,
    port: int = 8088,
    staging_port: int = 8089,
    timeout_s: float = 30.0,
) -> str:
    root = _location(releases_dir)
    with lock(root / ".deploy.lock"):
        settings = _resume(root, tracking_uri, port, staging_port, timeout_s)
        _, current = _read_current(root)
        if current["previous"] is None:
            raise ValueError("current release has no previous version")
        deploy = _deploy_triton if settings.backend == "triton" else _deploy_ort
        return deploy(
            current["previous"],
            root,
            settings,
            tracking_uri=tracking_uri,
            port=port,
            staging_port=staging_port,
            timeout_s=timeout_s,
        )
