"""What a measurement was taken on."""

import ctypes
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from benchmarks.load import serving_sha256

ROOT = Path(__file__).resolve().parents[1]


def output(*command: str) -> str:
    return subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, encoding="utf-8", errors="replace", timeout=60
    ).stdout.strip()


def power_source() -> str:
    if os.name != "nt":
        return "unknown"
    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS, first byte is ACLineStatus
    ctypes.windll.kernel32.GetSystemPowerStatus(status)
    return {0: "battery", 1: "mains"}.get(status[0], "unknown")


def host_cpu_busy(seconds: float = 1.0) -> float | None:
    """Share of all host cores in use. Anything but the benchmark makes the numbers unofficial."""
    if os.name != "nt":
        return None

    def times() -> list[int]:
        values = [ctypes.c_uint64() for _ in range(3)]
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, values))
        return [v.value for v in values]  # idle, kernel including idle, user

    a = times()
    time.sleep(seconds)
    idle, kernel, user = (y - x for x, y in zip(a, times(), strict=True))
    return 1 - idle / (kernel + user)


def cpu_name() -> str:
    if os.name != "nt":
        return platform.processor()
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()


def describe() -> dict:
    return {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "git": output("git", "rev-parse", "HEAD"),
        "git_dirty": bool(
            output("git", "status", "--porcelain", "--", "src", "benchmarks", "infra", "compose.yaml")
        ),
        "serving_sha256": serving_sha256(ROOT / "src/bankserve"),
        "os": platform.platform(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "power": power_source(),
        "power_plan": output("powercfg", "/getactivescheme") if os.name == "nt" else None,
        "host_cpu_busy_before": host_cpu_busy(),
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ("numpy", "onnxruntime", "scikit-learn", "torch", "tritonclient")
        },
    }
