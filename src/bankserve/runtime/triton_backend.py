"""Triton backend over one reused gRPC connection. No retry: the caller owns the deadline."""

import numpy as np
from grpc.aio import UsageError
from tritonclient.grpc import InferInput
from tritonclient.grpc.aio import InferenceServerClient
from tritonclient.utils import InferenceServerException

from bankserve.contracts import (
    N_FEATURES,
    N_LABELS,
    TRITON_MODEL_NAME,
    BackendError,
    BackendTimeout,
    BackendUnavailable,
    check_features,
    check_logits,
)

ERRORS = {
    "StatusCode.UNAVAILABLE": BackendUnavailable,
    "StatusCode.DEADLINE_EXCEEDED": BackendTimeout,
}
# gRPC lets one connection attempt take 20 s and backs off for up to two minutes. While a stopped container
# drops packets, callers would wait for their deadline, and after a restart they would keep failing.
CHANNEL_ARGS = [
    ("grpc.min_reconnect_backoff_ms", 500),  # also the time limit of one connection attempt
    ("grpc.max_reconnect_backoff_ms", 1000),
]


class TritonBackend:
    """Create it inside the running event loop, which the channel binds to."""

    name = "triton"

    def __init__(
        self,
        address: str,
        model_version: str,
        bundle_sha256: str,
        *,
        n_features: int = N_FEATURES,
        n_labels: int = N_LABELS,
    ):
        self.model_version = model_version
        self.bundle_sha256 = bundle_sha256
        self._n_features = n_features
        self._n_labels = n_labels
        self._client = InferenceServerClient(address, channel_args=CHANNEL_ARGS)

    async def infer(self, features: np.ndarray, timeout_s: float) -> np.ndarray:
        check_features(features, self._n_features)
        tensor = InferInput("features", features.shape, "FP32")
        tensor.set_data_from_numpy(features)
        try:
            # client_timeout is the gRPC deadline in seconds. `timeout` is microseconds in Triton's batcher.
            result = await self._client.infer(
                TRITON_MODEL_NAME, [tensor], model_version=self.model_version, client_timeout=timeout_s
            )
            logits = result.as_numpy("logits")
        except InferenceServerException as e:
            # The server's message is dropped because it may describe the request.
            raise ERRORS.get(e.status(), BackendError)(f"triton call failed: {e.status()}") from None
        except UsageError:
            raise BackendUnavailable("backend is closed") from None
        except Exception as e:
            raise BackendError(f"invalid triton response: {type(e).__name__}") from None
        if logits is None:
            raise BackendError("triton response has no logits")
        check_logits(logits, len(features), self._n_labels)
        return logits

    async def ready(self) -> bool:
        if not self.bundle_sha256:
            return False
        try:
            if not (
                await self._client.is_server_ready(client_timeout=1.0)
                and await self._client.is_model_ready(
                    TRITON_MODEL_NAME, self.model_version, client_timeout=1.0
                )
            ):
                return False
            response = await self._client.get_model_config(
                TRITON_MODEL_NAME, self.model_version, client_timeout=1.0
            )
        except (InferenceServerException, UsageError):
            return False
        param = response.config.parameters.get("bundle_sha256")
        return param is not None and param.string_value == self.bundle_sha256

    async def close(self) -> None:
        await self._client.close()
