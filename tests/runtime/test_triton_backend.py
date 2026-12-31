"""Contract tests against an in-process fake gRPC server. They say nothing about a real Triton server."""

import asyncio
import socket
from contextlib import asynccontextmanager

import grpc
import numpy as np
import pytest
from tritonclient.grpc import model_config_pb2, service_pb2, service_pb2_grpc

from bankserve.contracts import (
    N_FEATURES,
    N_LABELS,
    BackendError,
    BackendTimeout,
    BackendUnavailable,
)
from bankserve.runtime.triton_backend import TritonBackend

# One loop for every test: gRPC's poller thread dies when a loop closes with events pending, then tests hang.
RUNNER = asyncio.Runner()
BUNDLE_SHA = "a" * 64


class FakeTriton(service_pb2_grpc.GRPCInferenceServiceServicer):
    """Serves bank_intent version 3 only: feature i predicts label i."""

    def __init__(self):
        self.delay, self.abort, self.scale, self.server_ready = 0.0, None, 1.0, True
        self.output_name, self.rows_dropped = "logits", 0
        self.n_labels = N_LABELS
        self.bundle_sha256: str | None = BUNDLE_SHA
        self.calls, self.peers, self.cancelled = 0, set(), asyncio.Event()

    async def ServerReady(self, request, context):
        return service_pb2.ServerReadyResponse(ready=self.server_ready)

    async def ModelReady(self, request, context):
        if (request.name, request.version) != ("bank_intent", "3"):
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown model")
        return service_pb2.ModelReadyResponse(ready=True)

    async def ModelConfig(self, request, context):
        if (request.name, request.version) != ("bank_intent", "3"):
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown model")
        config = model_config_pb2.ModelConfig(name="bank_intent")
        if self.bundle_sha256 is not None:
            config.parameters["bundle_sha256"].string_value = self.bundle_sha256
        return service_pb2.ModelConfigResponse(config=config)

    async def ModelInfer(self, request, context):
        self.calls += 1
        self.peers.add(context.peer())
        if (request.model_name, request.model_version) != ("bank_intent", "3"):
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown model")
        if self.abort:
            await context.abort(self.abort, "secret input")
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        (tensor,) = request.inputs
        assert (tensor.name, tensor.datatype) == ("features", "FP32")
        x = np.frombuffer(request.raw_input_contents[0], np.float32).reshape(tensor.shape)
        y = x[: len(x) - self.rows_dropped, : self.n_labels] * np.float32(self.scale)
        response = service_pb2.ModelInferResponse(model_name="bank_intent", model_version="3")
        response.outputs.add(name=self.output_name, datatype="FP32", shape=y.shape)
        response.raw_output_contents.append(y.tobytes())
        return response


@asynccontextmanager
async def triton(version="3", bundle_sha256=BUNDLE_SHA, **dimensions):
    fake, server = FakeTriton(), grpc.aio.server()
    service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(fake, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    backend = TritonBackend(f"127.0.0.1:{port}", version, bundle_sha256, **dimensions)
    try:
        yield fake, server, backend
    finally:
        await backend.close()
        await server.stop(None)


def one_hot(*labels: int) -> np.ndarray:
    x = np.zeros((len(labels), N_FEATURES), np.float32)
    x[range(len(labels)), labels] = 1
    return x


def test_infer_keeps_row_order_on_one_connection():
    async def main():
        async with triton() as (fake, _, backend):
            assert (backend.name, backend.model_version) == ("triton", "3")
            assert await backend.ready()
            for labels in ([5], [76, 0, 9], list(range(32))):
                logits = await backend.infer(one_hot(*labels), 5)
                assert logits.dtype == np.float32 and logits.argmax(1).tolist() == labels
            assert fake.calls == 3 and len(fake.peers) == 1

    RUNNER.run(main())


def test_bad_features_never_reach_the_server():
    async def main():
        async with triton() as (fake, _, backend):
            with pytest.raises(ValueError, match="features must be"):
                await backend.infer(np.zeros((1, 5), np.float32), 1)
            assert fake.calls == 0

    RUNNER.run(main())


def test_triton_client_checks_release_dimensions():
    async def main():
        async with triton(n_features=64, n_labels=3) as (fake, _, backend):
            fake.n_labels = 3
            features = np.zeros((2, 64), np.float32)
            features[[0, 1], [2, 0]] = 1
            logits = await backend.infer(features, 5)
            assert logits.shape == (2, 3) and logits.argmax(1).tolist() == [2, 0]
            with pytest.raises(ValueError, match="features must be"):
                await backend.infer(one_hot(1), 5)
            assert fake.calls == 1
            fake.n_labels = 4
            with pytest.raises(BackendError, match="invalid logits"):
                await backend.infer(features, 5)

    RUNNER.run(main())


@pytest.mark.parametrize("broken", [{"scale": np.nan}, {"rows_dropped": 1}, {"output_name": "other"}])
def test_invalid_response_is_an_error(broken):
    async def main():
        async with triton() as (fake, _, backend):
            vars(fake).update(broken)
            with pytest.raises(BackendError):
                await backend.infer(one_hot(1, 2), 5)

    RUNNER.run(main())


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (grpc.StatusCode.UNAVAILABLE, BackendUnavailable),
        (grpc.StatusCode.DEADLINE_EXCEEDED, BackendTimeout),
        (grpc.StatusCode.INTERNAL, BackendError),
    ],
)
def test_status_mapping_without_retry_or_server_message(status, error):
    async def main():
        async with triton() as (fake, _, backend):
            fake.abort = status
            with pytest.raises(BackendError) as e:
                await backend.infer(one_hot(1), 5)
            assert type(e.value) is error and "secret" not in str(e.value)
            assert fake.calls == 1

    RUNNER.run(main())


def test_deadline_is_in_seconds():
    async def main():
        async with triton() as (fake, _, backend):
            fake.delay = 0.2
            await backend.infer(one_hot(1), 5)
            fake.delay = 5
            start = asyncio.get_running_loop().time()
            with pytest.raises(BackendTimeout):
                await backend.infer(one_hot(1), 0.2)
            assert 0.1 < asyncio.get_running_loop().time() - start < 2

    RUNNER.run(main())


def test_cancelling_the_caller_cancels_the_call():
    async def main():
        async with triton() as (fake, _, backend):
            fake.delay = 30
            task = asyncio.create_task(backend.infer(one_hot(1), 30))
            while not fake.calls:
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(fake.cancelled.wait(), 5)

    RUNNER.run(main())


def test_another_version_is_not_ready_and_not_served():
    async def main():
        async with triton(version="4") as (_, _, backend):
            assert not await backend.ready()
            with pytest.raises(BackendError):
                await backend.infer(one_hot(1), 5)

    RUNNER.run(main())


def test_server_not_ready():
    async def main():
        async with triton() as (fake, _, backend):
            fake.server_ready = False
            assert not await backend.ready()

    RUNNER.run(main())


def test_bundle_hash_mismatch_or_missing_is_not_ready():
    async def main():
        async with triton() as (fake, _, backend):
            fake.bundle_sha256 = "b" * 64
            assert not await backend.ready()
            fake.bundle_sha256 = None
            assert not await backend.ready()
            fake.bundle_sha256 = BUNDLE_SHA
            assert await backend.ready()
        async with triton(bundle_sha256="") as (fake, _, backend):
            fake.bundle_sha256 = ""
            assert not await backend.ready()

    RUNNER.run(main())


def test_server_stopping_during_a_call():
    async def main():
        async with triton() as (fake, server, backend):
            fake.delay = 30
            task = asyncio.create_task(backend.infer(one_hot(1), 10))
            while not fake.calls:
                await asyncio.sleep(0.01)
            await server.stop(None)
            with pytest.raises(BackendUnavailable):
                await task
            with pytest.raises(BackendUnavailable):
                await backend.infer(one_hot(1), 5)
            assert not await backend.ready()

    RUNNER.run(main())


def test_closed_backend_refuses():
    async def main():
        async with triton() as (_, _, backend):
            await backend.close()
            with pytest.raises(BackendUnavailable):
                await backend.infer(one_hot(1), 1)
            assert not await backend.ready()

    RUNNER.run(main())


def test_reconnects_every_second_while_the_server_is_away():
    async def main():
        attempts, loop = [], asyncio.get_running_loop()

        def refuse(_, writer):
            attempts.append(loop.time())
            writer.close()

        async with await asyncio.start_server(refuse, "127.0.0.1", 0) as server:
            backend = TritonBackend(f"127.0.0.1:{server.sockets[0].getsockname()[1]}", "3", BUNDLE_SHA)
            async with asyncio.timeout(15):
                while len(attempts) < 5:
                    await backend.ready()
                    await asyncio.sleep(0.05)
            await backend.close()
        # gRPC's default backoff grows to two minutes and needs at least 7 s for the fifth attempt.
        assert attempts[4] - attempts[0] < 6

    RUNNER.run(main())


def test_server_that_never_answers_is_unavailable_before_the_deadline():
    async def main():
        # The kernel completes the connection and nobody reads it. An asyncio server would wait on exit for
        # a reconnect that arrives late, which hung this test on Linux.
        with socket.create_server(("127.0.0.1", 0)) as server:
            backend = TritonBackend(f"127.0.0.1:{server.getsockname()[1]}", "3", BUNDLE_SHA)
            try:
                with pytest.raises(BackendUnavailable):
                    await backend.infer(one_hot(1), 5)
            finally:
                await backend.close()

    RUNNER.run(main())
