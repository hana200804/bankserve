"""In-process ONNX Runtime backend, CPU only."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from bankserve.contracts import (
    N_FEATURES,
    N_LABELS,
    BackendError,
    BackendTimeout,
    BackendUnavailable,
    check_features,
    check_logits,
)


def create_session(
    model_path: Path, threads: int = 1, *, n_features: int = N_FEATURES, n_labels: int = N_LABELS
) -> ort.InferenceSession:
    """Load a model and refuse one whose input or output differs from the contract."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # From bytes, so a model cannot pull in a weight file that the bundle hash does not cover.
    session = ort.InferenceSession(Path(model_path).read_bytes(), options, providers=["CPUExecutionProvider"])
    for want, tensors in (
        (("features", n_features), session.get_inputs()),
        (("logits", n_labels), session.get_outputs()),
    ):
        got = [(t.name, *t.shape[1:]) for t in tensors]
        # A dynamic dimension is reported as a name or None, a fixed one as an int.
        if got != [want] or tensors[0].type != "tensor(float)" or isinstance(tensors[0].shape[0], int):
            raise BackendError(f"model must have {want[0]}: float32[batch, {want[1]}]")
    return session


class OrtBackend:
    name = "ort"

    def __init__(
        self,
        model_path: Path,
        model_version: str,
        threads: int = 1,
        workers: int = 1,
        *,
        n_features: int = N_FEATURES,
        n_labels: int = N_LABELS,
    ):
        self.model_version = model_version
        self._n_features = n_features
        self._n_labels = n_labels
        self._session = create_session(model_path, threads, n_features=n_features, n_labels=n_labels)
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="ort")

    def _run(self, features: np.ndarray) -> np.ndarray:
        return self._session.run(["logits"], {"features": features})[0]

    async def infer(self, features: np.ndarray, timeout_s: float) -> np.ndarray:
        check_features(features, self._n_features)
        try:
            job = self._pool.submit(self._run, features)
        except RuntimeError:
            raise BackendUnavailable("backend is closed") from None
        try:
            async with asyncio.timeout(timeout_s):
                # Cancelling the wrapper also cancels a job that is still queued. A running one finishes.
                logits = await asyncio.wrap_future(job)
        except TimeoutError:
            raise BackendTimeout("inference timed out") from None
        except Exception as e:
            raise BackendError(f"onnxruntime failed: {type(e).__name__}") from None
        check_logits(logits, len(features), self._n_labels)
        return logits

    async def ready(self) -> bool:
        try:
            await self.infer(np.zeros((1, self._n_features), np.float32), timeout_s=1.0)
        except BackendError:
            return False
        return True

    async def close(self) -> None:
        # Accepted jobs still finish, so no caller is left with a cancelled future.
        await asyncio.to_thread(self._pool.shutdown)
