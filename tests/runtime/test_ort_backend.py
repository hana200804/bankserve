import asyncio
import threading

import numpy as np
import pytest

from bankserve.contracts import N_FEATURES, N_LABELS, BackendError, BackendTimeout, BackendUnavailable
from bankserve.runtime.ort_backend import OrtBackend


def one_hot(*words: int) -> np.ndarray:
    x = np.zeros((len(words), N_FEATURES), np.float32)
    x[range(len(words)), words] = 1
    return x


class SlowSession:
    """Blocks until released and records the first feature index of every job that really ran."""

    def __init__(self):
        self.started, self.release, self.ran = threading.Event(), threading.Event(), []

    def run(self, _, feeds):
        self.ran.append(int(feeds["features"][0].argmax()))
        self.started.set()
        self.release.wait(10)
        return [np.zeros((len(feeds["features"]), N_LABELS), np.float32)]


@pytest.fixture
def slow(bundle):
    backend = OrtBackend(bundle.model_path, "1")
    backend._session = SlowSession()
    yield backend, backend._session
    backend._session.release.set()


async def until_started(session):
    assert await asyncio.to_thread(session.started.wait, 5)


@pytest.mark.parametrize("batch", [1, 7, 32])
def test_infer_keeps_row_order(bundle, batch):
    async def main():
        backend = OrtBackend(bundle.model_path, "3", threads=1, workers=2)
        words = [(i * 3) % 10 for i in range(batch)]
        logits = await backend.infer(one_hot(*words), 5)
        assert (backend.name, backend.model_version) == ("ort", "3")
        assert logits.dtype == np.float32 and logits.shape == (batch, N_LABELS)
        assert logits.argmax(1).tolist() == words
        assert await backend.ready()
        await backend.close()

    asyncio.run(main())


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((1, N_FEATURES - 1), np.float32),
        np.zeros((1, N_FEATURES), np.float64),
        np.zeros(N_FEATURES, np.float32),
        np.zeros((0, N_FEATURES), np.float32),
        np.zeros((33, N_FEATURES), np.float32),
    ],
)
def test_rejects_bad_features(bundle, x):
    with pytest.raises(ValueError, match="features must be"):
        asyncio.run(OrtBackend(bundle.model_path, "1").infer(x, 1))


def test_nan_output_is_an_error(bundle):
    x = one_hot(1)
    x[0, 1] = np.nan
    with pytest.raises(BackendError, match="invalid logits"):
        asyncio.run(OrtBackend(bundle.model_path, "1").infer(x, 1))


def test_runtime_failure_hides_the_original_message(bundle):
    class Broken:
        def run(self, *_):
            raise RuntimeError("secret input")

    async def main():
        backend = OrtBackend(bundle.model_path, "1")
        backend._session = Broken()
        with pytest.raises(BackendError) as e:
            await backend.infer(one_hot(1), 1)
        assert "secret" not in str(e.value) and e.value.__suppress_context__
        assert not await backend.ready()

    asyncio.run(main())


def test_timeout_keeps_the_loop_free_and_drops_queued_jobs(slow):
    backend, session = slow

    async def main():
        running = asyncio.create_task(backend.infer(one_hot(1), 5))
        await until_started(session)
        with pytest.raises(BackendTimeout):  # queued behind the only worker
            await backend.infer(one_hot(2), 0.05)
        cancelled = asyncio.create_task(backend.infer(one_hot(3), 5))
        await asyncio.sleep(0.01)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        session.release.set()
        await running
        await backend.infer(one_hot(4), 5)
        await backend.close()

    asyncio.run(main())
    assert session.ran == [1, 4]


def test_timeout_of_a_running_job(slow):
    backend, session = slow

    async def main():
        with pytest.raises(BackendTimeout):
            await backend.infer(one_hot(1), 0.05)
        session.release.set()
        await backend.infer(one_hot(2), 5)

    asyncio.run(main())


def test_close_finishes_accepted_jobs_then_refuses(slow):
    backend, session = slow

    async def main():
        jobs = [asyncio.create_task(backend.infer(one_hot(i), 5)) for i in (1, 2)]
        await until_started(session)
        closing = asyncio.create_task(backend.close())
        await asyncio.sleep(0.01)
        session.release.set()
        await asyncio.gather(closing, *jobs)
        with pytest.raises(BackendUnavailable):
            await backend.infer(one_hot(1), 1)
        assert not await backend.ready()
        await backend.close()

    asyncio.run(main())


@pytest.mark.parametrize("change", ["input name", "output name", "features", "labels", "fixed batch"])
def test_rejects_a_model_with_another_interface(bundle, tmp_path, change):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rows = 4 if change == "fixed batch" else "batch"
    width = N_FEATURES - (change == "features")
    labels = N_LABELS - (change == "labels")
    x = "x" if change == "input name" else "features"
    y = "y" if change == "output name" else "logits"
    graph = helper.make_graph(
        [helper.make_node("MatMul", [x, "w"], [y])],
        "wrong",
        [helper.make_tensor_value_info(x, TensorProto.FLOAT, [rows, width])],
        [helper.make_tensor_value_info(y, TensorProto.FLOAT, [rows, labels])],
        [numpy_helper.from_array(np.zeros((width, labels), np.float32), "w")],
    )
    path = tmp_path / "wrong.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path)
    with pytest.raises(BackendError, match="model must have"):
        OrtBackend(path, "1")
