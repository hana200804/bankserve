"""Manage the Triton Compose profile for a single local releases directory."""

import hashlib
import http.client
import json
import math
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from bankserve.contracts import TRITON_MODEL_NAME, Bundle, BundleError, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]
API_PORT = 8088
HTTP_PORT = 8001
GRPC_ADDRESS = "127.0.0.1:8002"


class Stack:
    def __init__(self, releases: Path, timeout_s: float):
        self.releases = releases
        key = hashlib.sha256(os.fsencode(os.path.normcase(releases))).hexdigest()[:16]
        self.project = f"bankserve-release-{key}"
        self.candidate = f"{self.project}-candidate"
        self.timeout_s = timeout_s

    def _docker(self, *args: str, repository: Path | None = None) -> str:
        env = {
            **os.environ,
            "BANKSERVE_RELEASES": self.releases.as_posix(),
            "BANKSERVE_TRITON_MODELS": (repository or self.releases).as_posix(),
        }
        env.pop("COMPOSE_PROFILES", None)
        result = subprocess.run(
            ["docker", *args],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_s + 20,
            check=False,
        )
        if result.returncode:
            detail = result.stderr.strip().splitlines()
            raise RuntimeError(
                f"Docker command failed ({result.returncode}): {detail[-1] if detail else args[0]}"
            )
        return result.stdout

    def compose(self, *args: str, repository: Path | None = None) -> str:
        return self._docker(
            "compose",
            "--project-name",
            self.project,
            "--file",
            str(PROJECT_ROOT / "compose.yaml"),
            "--profile",
            "triton",
            *args,
            repository=repository,
        )

    def _running(self) -> list[tuple[str, str]]:
        rows = self._docker("ps", "--format", '{{.Names}}|{{.Label "com.docker.compose.project"}}')
        return [(name, project) for name, _, project in (row.partition("|") for row in rows.splitlines())]

    def is_running(self) -> bool:
        return any(project == self.project for _, project in self._running())

    def check_available(self) -> None:
        if any(
            name.startswith("bankserve-") and project != self.project for name, project in self._running()
        ):
            raise RuntimeError("another bankserve stack is running; wait for it to stop")

    def up(self, service: str, repository: Path) -> None:
        self.check_available()
        self.compose(
            "up",
            "--detach",
            "--no-build",
            "--pull",
            "never",
            "--force-recreate",
            "--no-deps",
            "--wait",
            "--wait-timeout",
            str(math.ceil(self.timeout_s)),
            service,
            repository=repository,
        )

    def start_candidate(self, version: str, bundle: Bundle, repository: Path, port: int) -> None:
        self.check_available()
        self.compose(
            "run",
            "--no-deps",
            "--detach",
            "--pull",
            "never",
            "--name",
            self.candidate,
            "--publish",
            f"127.0.0.1:{port}:{API_PORT}",
            "api-triton",
            "python",
            "-m",
            "bankserve.api.server",
            "--host",
            "0.0.0.0",
            "--port",
            str(API_PORT),
            "--release",
            version,
            "--bundle-sha256",
            bundle.sha256,
            repository=repository,
        )

    def stop_candidate(self) -> None:
        rows = self._docker(
            "ps",
            "--all",
            "--filter",
            f"label=com.docker.compose.project={self.project}",
            "--format",
            "{{.ID}} {{.Names}}",
        )
        for row in rows.splitlines():
            container, name = row.split(" ", 1)
            if name == self.candidate:
                self._docker("rm", "--force", container)

    def down(self) -> None:
        self.stop_candidate()
        self.compose("down")


def repository_for(version: str, bundle: Bundle) -> Path:
    target = bundle.path.parent / "triton"
    with TemporaryDirectory(prefix=".triton-", dir=target.parent) as directory:
        staged = Path(directory) / "repository"
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "infra/triton/model_repository.py"),
                "--bundle",
                str(bundle.path),
                "--version",
                version,
                "--batching",
                "off",
                "--out",
                str(staged),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            timeout=30,
            check=True,
        )
        # The mounted repository must remain stable even when the same version is retried.
        if not target.exists():
            staged.rename(target)
        else:
            for relative in (
                Path(TRITON_MODEL_NAME) / "config.pbtxt",
                Path(TRITON_MODEL_NAME) / version / "model.onnx",
            ):
                if not (target / relative).is_file() or sha256_file(target / relative) != sha256_file(
                    staged / relative
                ):
                    raise BundleError("materialized Triton repository differs from its bundle")
    return target


def verify_version(version: str) -> None:
    model = f"/v2/models/{TRITON_MODEL_NAME}"
    with closing(http.client.HTTPConnection("127.0.0.1", HTTP_PORT, timeout=2)) as connection:
        connection.request("GET", model)
        response = connection.getresponse()
        if response.status != 200 or json.loads(response.read()).get("versions") != [version]:
            raise RuntimeError("Triton does not report exactly the requested model version")
        connection.request("GET", f"{model}/versions/{version}/ready")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("requested Triton model version is not ready")
