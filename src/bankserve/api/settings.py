"""Service settings, read once at startup from BANKSERVE_* environment variables."""

import math
import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    backend: str = "ort"
    releases_dir: Path = Path("releases")
    triton_address: str = "127.0.0.1:8002"
    timeout_s: float = 1.0  # whole request: reading the body, queueing and inference
    max_inflight: int = 64
    ort_threads: int = 1
    pool_workers: int = 1

    def __post_init__(self) -> None:
        if self.backend not in ("ort", "triton"):
            raise ValueError("backend must be ort or triton")
        if not self.triton_address:
            raise ValueError("triton_address must not be empty")
        if not 0 < self.timeout_s < math.inf:
            raise ValueError("timeout_s must be a positive number")
        for name in ("max_inflight", "ort_threads", "pool_workers"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")

    @classmethod
    def from_env(cls) -> "Settings":
        values = {}
        for f in fields(cls):
            name = f"BANKSERVE_{f.name.upper()}"
            if name in os.environ:
                try:
                    values[f.name] = f.type(os.environ[name])
                except ValueError:
                    raise ValueError(f"{name} must be {f.type.__name__}") from None
        return cls(**values)
