"""Run the serving image against an offline synthetic release."""

import json
import os
import shutil
import subprocess
import time
from uuid import uuid4

import pytest


def _docker(*args, check=True):
    return subprocess.run(["docker", *args], check=check, capture_output=True, text=True, timeout=30)


def test_serving_image(tmp_path, make_bundle):
    image = os.environ.get("BANKSERVE_TEST_IMAGE")
    if not image:
        pytest.skip("set BANKSERVE_TEST_IMAGE to exercise a built API image")
    bundle = make_bundle()
    releases = tmp_path / "releases"
    version = releases / "1"
    version.mkdir(parents=True)
    shutil.copytree(bundle.path, version / "bundle")
    (releases / "current.json").write_text(
        json.dumps({"version": "1", "bundle_sha256": bundle.sha256, "previous": None}), "utf-8"
    )
    name = f"bankserve-image-smoke-{uuid4().hex}"
    try:
        _docker(
            "run",
            "--detach",
            "--name",
            name,
            "--network",
            "none",
            "--mount",
            f"type=bind,source={releases},target=/app/releases,readonly",
            image,
        )
        deadline = time.monotonic() + 60
        while True:
            state = _docker("inspect", "--format", "{{.State.Status}} {{.State.Health.Status}}", name)
            if state.stdout.strip() == "running healthy":
                break
            if state.stdout.strip() != "running starting" or time.monotonic() >= deadline:
                pytest.fail(f"API container state {state.stdout.strip()}\n{_docker('logs', name).stderr}")
            time.sleep(1)
        result = _docker("exec", name, "python", "-m", "bankserve", "smoke", "--backend", "ort")
        assert json.loads(result.stdout) == {
            "backend": "ort",
            "model_version": "1",
            "bundle_sha256": bundle.sha256,
        }
    finally:
        _docker("rm", "--force", name, check=False)
