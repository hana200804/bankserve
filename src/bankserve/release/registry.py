"""Track and register ONNX releases in the local MLflow SQLite store."""

import json
import math
import os
import platform
import re
import shutil
import subprocess
import time
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory

from bankserve.contracts import (
    BUNDLE_FILES,
    MODEL_NAME,
    Bundle,
    BundleError,
    load_bundle,
    sha256_file,
)
from bankserve.release._local import lock, publish_bundle

DEFAULT_TRACKING_URI = "sqlite:///artifacts/mlflow/mlflow.db"
ALIASES = ("candidate", "champion", "previous")


def _database(tracking_uri: str | Path) -> Path:
    if isinstance(tracking_uri, str):
        if "://" in tracking_uri and not tracking_uri.startswith("sqlite:///"):
            raise ValueError("the release registry requires a local SQLite database")
        tracking_uri = tracking_uri.removeprefix("sqlite:///")
    return Path(tracking_uri).resolve()


def _client(db: Path):
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "1"
    # SQLite handles must close after use so Windows can move the registry directory.
    os.environ.setdefault("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    from mlflow import MlflowClient

    uri = f"sqlite:///{db.as_posix()}"
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _numeric_version(version: str) -> str:
    if not isinstance(version, str) or not re.fullmatch(r"[1-9][0-9]*", version):
        raise ValueError("expected a numeric MLflow model version")
    return version


def _registered_hash(model_version) -> str:
    sha256 = model_version.tags.get("bundle_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise BundleError("registered version has no valid bundle_sha256 tag")
    return sha256


def _leaves(data: dict, prefix: str = ""):
    for name, value in data.items():
        key = f"{prefix}{name}"
        if isinstance(value, dict):
            yield from _leaves(value, f"{key}.")
        elif type(value) in (str, bool, int, float):
            yield key, value


def _provenance(config: dict) -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "onnx", "onnxruntime", "mlflow-skinny", "pandas"):
        info[package] = package_version(package)
    root = Path(__file__).resolve().parents[3]
    lockfile = root / "uv.lock"
    if lockfile.is_file():
        info["lock_sha256"] = sha256_file(lockfile)
    if config.get("git_sha"):
        info["git_sha"] = config["git_sha"]
    else:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        else:
            if result.returncode == 0:
                info["git_sha_at_registration"] = result.stdout.strip()
    return info


def _log_run(client, run, bundle: Bundle, run_dir: Path, staged: Path) -> None:
    import numpy as np
    import onnx
    from mlflow import onnx as mlflow_onnx
    from mlflow.entities import Metric, Param
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec

    run_id = run.info.run_id
    config = json.loads((run_dir / "config.json").read_text("utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    params = dict(_leaves(config))
    params.update(_leaves({"registration": _provenance(config)}))
    params["model_format"] = bundle.manifest["model_format"]
    timestamp = int(time.time() * 1000)
    client.log_batch(
        run_id,
        params=[Param(key, str(value)) for key, value in params.items()],
        metrics=[
            Metric(key, value, timestamp, 0)
            for key, value in _leaves(metrics)
            if type(value) in (int, float) and math.isfinite(value)
        ],
    )
    for name in ("config.json", "metrics.json", "export_report.json"):
        report = run_dir / name
        if report.is_file():
            client.log_artifact(run_id, str(report), "reports")

    signature = ModelSignature(
        inputs=Schema([TensorSpec(np.dtype("float32"), (-1, bundle.n_features), "features")]),
        outputs=Schema([TensorSpec(np.dtype("float32"), (-1, bundle.n_labels), "logits")]),
    )
    model = onnx.load(bundle.model_path, load_external_data=False)
    mlflow_onnx.save_model(
        model,
        str(staged / "onnx"),
        signature=signature,
        pip_requirements=[
            f"{name}=={package_version(name)}" for name in ("mlflow-skinny", "numpy", "onnx", "onnxruntime")
        ],
        onnx_execution_providers=["CPUExecutionProvider"],
        save_as_external_data=False,
    )
    client.log_artifacts(run_id, str(staged / "onnx"), "onnx")
    client.log_artifacts(run_id, str(bundle.path), "bundle")


def register(bundle: Bundle, run_dir: Path, *, tracking_uri: str | Path = DEFAULT_TRACKING_URI) -> str:
    """Log one run and register its ONNX model. A bundle hash identifies one version."""
    run_dir = Path(run_dir)
    bundle = load_bundle(bundle.path, expected_sha256=bundle.sha256)
    db = _database(tracking_uri)
    with lock(db.with_suffix(".register.lock")):
        client = _client(db)
        tags = {"bundle_sha256": bundle.sha256}
        existing = client.search_model_versions(
            filter_string=f"name = '{MODEL_NAME}' AND tags.bundle_sha256 = '{bundle.sha256}'",
            max_results=1,
        )
        if existing:
            return str(existing[0].version)

        experiment = client.get_experiment_by_name(MODEL_NAME)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else client.create_experiment(MODEL_NAME, artifact_location=(db.parent / "artifacts").as_uri())
        )
        if not client.search_registered_models(filter_string=f"name = '{MODEL_NAME}'", max_results=1):
            client.create_registered_model(MODEL_NAME)
        run = client.create_run(experiment_id, run_name=run_dir.name, tags=tags)
        run_id = run.info.run_id
        try:
            with TemporaryDirectory(prefix=".register-", dir=db.parent) as directory:
                staged = Path(directory)
                snapshot = staged / "bundle"
                snapshot.mkdir()
                for name in (*BUNDLE_FILES, "manifest.json"):
                    shutil.copyfile(bundle.path / name, snapshot / name)
                verified = load_bundle(snapshot, expected_sha256=bundle.sha256)
                _log_run(client, run, verified, run_dir, staged)
            client.set_terminated(run_id, status="FINISHED")
            model_version = client.create_model_version(
                MODEL_NAME, f"{run.info.artifact_uri.rstrip('/')}/onnx", run_id=run_id, tags=tags
            )
        except BaseException:
            client.set_terminated(run_id, status="FAILED")
            raise
        return str(model_version.version)


def bundle_sha256(version: str, *, tracking_uri: str | Path = DEFAULT_TRACKING_URI) -> str:
    client = _client(_database(tracking_uri))
    return _registered_hash(client.get_model_version(MODEL_NAME, _numeric_version(version)))


def materialize(version: str, releases_dir: Path, *, tracking_uri: str | Path = DEFAULT_TRACKING_URI) -> Path:
    """Download and verify this exact model version before publishing its bundle."""
    version = _numeric_version(version)
    client = _client(_database(tracking_uri))
    model_version = client.get_model_version(MODEL_NAME, version)
    sha256 = _registered_hash(model_version)
    target = Path(releases_dir).resolve() / version / "bundle"
    if target.exists() or target.is_symlink():
        return load_bundle(target, expected_sha256=sha256).path
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".materialize-", dir=target.parent) as directory:
        staged = Path(client.download_artifacts(model_version.run_id, "bundle", directory))
        return publish_bundle(staged, target, sha256).path


def _check_alias(alias: str) -> None:
    if alias not in ALIASES:
        raise ValueError("alias must be candidate, champion or previous")


def set_alias(alias: str, version: str | None, *, tracking_uri: str | Path = DEFAULT_TRACKING_URI) -> None:
    _check_alias(alias)
    client = _client(_database(tracking_uri))
    if version is None:
        client.delete_registered_model_alias(MODEL_NAME, alias)
    else:
        client.set_registered_model_alias(MODEL_NAME, alias, _numeric_version(version))


def get_alias(alias: str, *, tracking_uri: str | Path = DEFAULT_TRACKING_URI) -> str | None:
    _check_alias(alias)
    client = _client(_database(tracking_uri))
    from mlflow.exceptions import MlflowException

    try:
        version = client.get_registered_model(MODEL_NAME).aliases.get(alias)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    return str(version) if version is not None else None
