"""Tests against a real Triton server started by compose. Skipped unless BANKSERVE_TRITON_ADDRESS is set.

BANKSERVE_RELEASES_DIR must hold the release the server is running.
"""

import asyncio
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from bankserve.api.app import create_app
from bankserve.api.server import current_release
from bankserve.api.settings import Settings
from bankserve.contracts import N_FEATURES, SEED, BackendError, load_bundle
from bankserve.runtime.ort_backend import OrtBackend
from bankserve.runtime.triton_backend import TritonBackend

ADDRESS = os.environ.get("BANKSERVE_TRITON_ADDRESS", "")
ROOT = Path(__file__).parents[2]

pytestmark = [
    pytest.mark.triton,
    pytest.mark.skipif(not ADDRESS, reason="BANKSERVE_TRITON_ADDRESS is not set"),
]


@pytest.fixture(scope="module")
def release():
    host, port = ADDRESS.rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=2).close()
    except OSError:
        pytest.skip(f"no Triton server at {ADDRESS}")
    settings = Settings.from_env()
    version, sha256 = current_release(settings)
    return version, load_bundle(settings.releases_dir / version / "bundle", expected_sha256=sha256)


@pytest.fixture(scope="module")
def run():
    """One loop for every test: gRPC's poller thread dies when a loop closes with events pending."""
    with asyncio.Runner() as runner:
        yield runner.run


def test_logits_match_ort_for_concurrent_single_rows(release, run):
    version, bundle = release
    rng = np.random.default_rng(SEED)
    x = rng.random((64, N_FEATURES), np.float32) * (rng.random((64, N_FEATURES)) < 0.002)
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    async def main():
        triton, ort = TritonBackend(ADDRESS, version, bundle.sha256), OrtBackend(bundle.model_path, version)
        try:
            assert await triton.ready()
            # Sent together so that a batching server mixes rows of different requests.
            got = await asyncio.gather(*(triton.infer(row[None], 5.0) for row in x))
            want = [await ort.infer(row[None], 5.0) for row in x]
        finally:
            await triton.close()
            await ort.close()
        return np.concatenate(got), np.concatenate(want)

    got, want = run(main())
    print(f"max abs logit difference {np.abs(got - want).max():.3g}")
    np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-4)
    assert (got.argmax(1) == want.argmax(1)).all()


def test_version_that_is_not_loaded_is_not_ready(release, run):
    async def main():
        backend = TritonBackend(ADDRESS, str(int(release[0]) + 1), release[1].sha256)
        wrong_hash = TritonBackend(ADDRESS, release[0], "0" * 64)
        try:
            assert not await backend.ready()
            assert not await wrong_hash.ready()
            with pytest.raises(BackendError):
                await backend.infer(np.zeros((1, N_FEATURES), np.float32), 5.0)
        finally:
            await backend.close()
            await wrong_hash.close()

    run(main())


def model_ready_over_http() -> bool:
    try:
        return httpx.get("http://127.0.0.1:8001/v2/models/bank_intent/ready", timeout=2).status_code == 200
    except httpx.TransportError:
        return False


def compose(*args: str) -> None:
    subprocess.run(["docker", "compose", "--profile", "triton", *args], cwd=ROOT, check=True, timeout=60)


def test_outage_returns_503_and_the_same_connection_recovers(release, run):
    version, bundle = release
    body = {"text": next(iter(bundle.vocab))}

    async def main():
        app = create_app(bundle, TritonBackend(ADDRESS, version, bundle.sha256), Settings(backend="triton"))
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client,
        ):

            async def status() -> int:
                return (await client.post("/v1/predict", json=body)).status_code

            assert await status() == 200
            await asyncio.to_thread(compose, "stop", "triton")
            try:
                down = []
                for _ in range(20):
                    down.append(await status())
                    await asyncio.sleep(0.5)
                assert (await client.get("/health/ready")).status_code == 503
            finally:
                await asyncio.to_thread(compose, "start", "triton")
            # Asked over HTTP: a second gRPC client would share the first one's connection and its backoff.
            deadline = time.monotonic() + 30
            while not await asyncio.to_thread(model_ready_over_http):
                assert time.monotonic() < deadline, "Triton did not come back"
                await asyncio.sleep(0.1)
            start = time.monotonic()
            while await status() != 200:
                assert time.monotonic() - start < 5, "client did not reconnect"
                await asyncio.sleep(0.1)
            print(f"client recovered in {time.monotonic() - start:.2f} s")
            # Only calls made while the lost connection is first retried may run into the deadline instead.
            assert set(down[2:]) == {503} and set(down) <= {503, 504}
            assert (await client.get("/health/ready")).status_code == 200

    run(main())
