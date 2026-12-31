import json
import shutil
import sys
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from bankserve.api import server
from bankserve.api.settings import Settings
from bankserve.runtime import ort_backend


@pytest.fixture
def releases(bundle, tmp_path, monkeypatch):
    root = tmp_path / "bản phát hành & thử"
    shutil.copytree(bundle.path, root / "3" / "bundle")
    write_current(root, version="3", bundle_sha256=bundle.sha256, previous=None)
    monkeypatch.setenv("BANKSERVE_RELEASES_DIR", str(root))
    return root


def write_current(root, **current):
    (root / "current.json").write_text(json.dumps(current), "utf-8")


@pytest.fixture
def served(monkeypatch):
    """Replace the backend constructor and socket loop; collect what the server would have served."""
    seen = []

    class OrtBackend:
        name = "ort"

        def __init__(self, model_path, model_version, threads, workers, *, n_features, n_labels):
            assert model_path.is_file() and (threads, workers) == (1, 1)
            assert (n_features, n_labels) == (8192, 77)
            self.model_version = model_version

        async def ready(self):
            return True

        async def close(self): ...

    async def fake_serve(self):
        assert self.config.access_log is False
        transport = httpx.ASGITransport(app=self.config.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            seen.append((self.config.host, self.config.port, (await client.get("/health/ready")).json()))

    monkeypatch.setattr(ort_backend, "OrtBackend", OrtBackend)
    monkeypatch.setattr(server.uvicorn.Server, "serve", fake_serve)
    return seen


def test_serves_current_release_on_localhost(releases, bundle, served):
    server.main([])
    ready = {"model_version": "3", "backend": "ort", "bundle_sha256": bundle.sha256}
    assert served == [("127.0.0.1", 8088, ready)]


def test_named_release_ignores_current(releases, bundle, served):
    shutil.copytree(bundle.path, releases / "4" / "bundle")
    server.main(["--port", "8089", "--release", "4", "--bundle-sha256", bundle.sha256])
    assert served[0][1] == 8089 and served[0][2]["model_version"] == "4"


def test_bad_release_exits_with_a_short_message(releases, bundle, served):
    def exit_message(argv=()):
        with pytest.raises(SystemExit) as e:
            server.main(list(argv))
        assert e.value.code not in (0, None) and "\n" not in str(e.value.code)
        return str(e.value.code)

    assert "hash differs" in exit_message(["--release", "3", "--bundle-sha256", "0" * 64])
    exit_message(["--release", "3"])  # a named release without its hash is refused
    write_current(releases, version="3", bundle_sha256=None)  # must not switch verification off
    assert "bundle_sha256" in exit_message()
    write_current(releases, version="9", bundle_sha256=bundle.sha256)
    assert "BundleError" in exit_message()
    write_current(releases, version="3", bundle_sha256=bundle.sha256)
    (releases / "3" / "bundle" / "labels.json").write_text("[]", "utf-8")
    assert "checksum mismatch: labels.json" in exit_message()
    (releases / "current.json").unlink()
    assert "current.json" in exit_message()
    assert not served


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("BANKSERVE_BACKEND", "triton")
    monkeypatch.setenv("BANKSERVE_TIMEOUT_S", "0.25")
    monkeypatch.setenv("BANKSERVE_MAX_INFLIGHT", "8")
    s = Settings.from_env()
    assert (s.backend, s.timeout_s, s.max_inflight, s.triton_address) == ("triton", 0.25, 8, "127.0.0.1:8002")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("BACKEND", "gpu"),
        ("TRITON_ADDRESS", ""),
        ("TIMEOUT_S", "nan"),
        ("TIMEOUT_S", "0"),
        ("TIMEOUT_S", "soon"),
        ("MAX_INFLIGHT", "0"),
        ("ORT_THREADS", "1.5"),
        ("POOL_WORKERS", "-1"),
    ],
)
def test_bad_settings_name_the_field(monkeypatch, name, value):
    monkeypatch.setenv(f"BANKSERVE_{name}", value)
    with pytest.raises(ValueError, match=f"(?i){name}"):
        Settings.from_env()


@pytest.mark.parametrize("version", ["", "..", "../3", "a/b", "C:x"])
def test_release_version_cannot_leave_the_releases_directory(releases, bundle, served, version):
    write_current(releases, version=version, bundle_sha256=bundle.sha256)
    for argv in ([], ["--release", version, "--bundle-sha256", bundle.sha256]):
        with pytest.raises(SystemExit) as e:
            server.main(argv)
        assert "invalid release version" in str(e.value.code)
    assert not served


def test_triton_backend_is_selected_by_settings(bundle, monkeypatch):
    bundle = replace(bundle, idf=bundle.idf[:64], labels=bundle.labels[:3])
    made = []
    module = SimpleNamespace(
        TritonBackend=lambda address, version, sha256, **dims: made.append((address, version, sha256, dims))
    )
    monkeypatch.setitem(sys.modules, "bankserve.runtime.triton_backend", module)
    server.create_backend(bundle, "3", Settings(backend="triton", triton_address="triton:8002"))
    assert made == [("triton:8002", "3", bundle.sha256, {"n_features": 64, "n_labels": 3})]
