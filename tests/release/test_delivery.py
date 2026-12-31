"""Smoke the release workflow's image in a disposable Compose project."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not os.environ.get("BANKSERVE_DELIVERY_REPORT"), reason="requires a built delivery image")
def test_delivery_image(tmp_path, make_bundle):
    bundle = make_bundle()
    releases = tmp_path / "releases"
    version = releases / "1"
    version.mkdir(parents=True)
    shutil.copytree(bundle.path, version / "bundle")
    (releases / "current.json").write_text(
        json.dumps({"version": "1", "bundle_sha256": bundle.sha256, "previous": None}), "utf-8"
    )
    project = f"bankserve-delivery-{uuid4().hex}"
    env = {**os.environ, "BANKSERVE_RELEASES": releases.as_posix()}
    env.pop("COMPOSE_PROFILES", None)
    override = tmp_path / "delivery.compose.yaml"
    image = os.environ.get("BANKSERVE_DELIVERY_IMAGE", "bankserve-api:dev")
    # GitHub runners for private repositories have 2 CPUs, fewer than compose.yaml asks for.
    override.write_text(
        f"services:\n  api-ort:\n    image: {json.dumps(image)}\n    cpus: 2\n",
        "utf-8",
    )
    command = [
        "docker",
        "compose",
        "--project-name",
        project,
        "--file",
        str(ROOT / "compose.yaml"),
        "--file",
        str(override),
        "--profile",
        "ort",
    ]

    def docker(*args, check=True):
        return subprocess.run(
            args, cwd=ROOT, env=env, check=check, capture_output=True, text=True, timeout=75
        )

    running = docker("docker", "ps", "--format", "{{.Names}}").stdout.splitlines()
    assert not any(name.startswith("bankserve-") for name in running), "another bankserve stack is running"
    try:
        docker(*command, "up", "-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "45")
        container = docker(*command, "ps", "--quiet", "api-ort").stdout.strip()
        (instance,) = json.loads(docker("docker", "inspect", container).stdout)
        assert (
            instance["Image"]
            == docker("docker", "image", "inspect", "--format", "{{.Id}}", image).stdout.strip()
        )
        mounts = instance["Mounts"]
        assert any(mount["Destination"] == "/app/releases" and not mount["RW"] for mount in mounts)
        result = docker(
            *command, "exec", "-T", "api-ort", "python", "-m", "bankserve", "smoke", "--backend", "ort"
        )
        response = json.loads(result.stdout)
        assert response == {"backend": "ort", "model_version": "1", "bundle_sha256": bundle.sha256}
        response.update(
            synthetic_bundle=True,
            read_only_mount=True,
            image_id=instance["Image"],
        )
        Path(os.environ["BANKSERVE_DELIVERY_REPORT"]).write_text(
            json.dumps(response, indent=2) + "\n", "utf-8"
        )
    except subprocess.CalledProcessError as error:
        logs = docker(*command, "logs", "--no-color", check=False)
        pytest.fail(f"{error.stderr}\n{logs.stdout}\n{logs.stderr}")
    finally:
        docker(*command, "down")
