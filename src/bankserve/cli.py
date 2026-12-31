"""Command line entry point. Owned by Lead; each command imports its package only when it runs."""

import argparse
import http.client
import json
import math
import os
import re
import sys
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
RUNS = Path("artifacts/runs")
BUNDLES = Path("artifacts/bundles")
PORT = 8088


class CommandError(Exception):
    """A CLI error whose message is safe to show."""


def _utf8() -> None:
    # Windows consoles default to a legacy code page; the exporter and labels need UTF-8.
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def cmd_prepare(args) -> int:
    from bankserve.data.prepare import prepare

    print(json.dumps(prepare(RAW, PROCESSED)))
    return 0


def _cached_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _prepare_if_needed() -> dict:
    from bankserve.contracts import DATASET, DATASET_REVISION, NORMALIZATION, sha256_file
    from bankserve.data import prepare

    manifest = _cached_json(PROCESSED / "manifest.json")
    if (
        manifest.get("dataset") == DATASET
        and manifest.get("revision") == DATASET_REVISION
        and manifest.get("normalization") == NORMALIZATION
        and manifest.get("source_sha256") == prepare.DATASET_SHA256
        and manifest.get("split_sha256")
    ):
        try:
            if all(
                sha256_file(PROCESSED / f"{name}.jsonl") == manifest["splits"][name]["jsonl_sha256"]
                for name in ("train", "dev")
            ):
                return manifest
        except (KeyError, OSError, TypeError):
            pass
    prepare.prepare(RAW, PROCESSED)
    return _cached_json(PROCESSED / "manifest.json")


def _run_dir(variant: str, seed: int) -> Path:
    return RUNS / f"{variant}-s{seed}"


def cmd_train(args) -> int:
    from bankserve.train.mlp import train

    print(train(args.variant, args.seed, PROCESSED, RUNS))
    return 0


def _export(run: Path, model_format: str) -> Path:
    from bankserve.contracts import sha256_file
    from bankserve.runtime.export import export_run

    config = _cached_json(run / "config.json")
    split = _cached_json(PROCESSED / "manifest.json").get("split_sha256")
    if not split or config.get("split_sha256") != split:
        raise CommandError("run is missing or uses a different split; train the requested variant and seed")
    report = _cached_json(run / "export_report.json")
    model = report.get(model_format)
    path = run / f"{model_format}.onnx"
    if (
        report.get("split_sha256") == split
        and isinstance(model, dict)
        and report.get("checkpoint_sha256") == sha256_file(run / "checkpoint.pt")
        and path.is_file()
        and model.get("sha256") == sha256_file(path)
    ):
        return path
    export_run(run, PROCESSED)
    return path


def cmd_export(args) -> int:
    print(_export(_run_dir(args.variant, args.seed), args.format))
    return 0


def cmd_baseline(args) -> int:
    from bankserve.data.baseline import train_linear_svc

    print(json.dumps(train_linear_svc(PROCESSED)))
    return 0


def cmd_import_teacher(args) -> int:
    from bankserve.contracts import sha256_file
    from bankserve.release import registry
    from bankserve.release._local import lock
    from bankserve.train.teacher_bundle import load_teacher_logits

    try:
        rows = len(load_teacher_logits(args.path, PROCESSED))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise CommandError("teacher bundle failed file, split, label or logits validation") from exc
    manifest_path = args.path / "manifest.json"
    manifest = _cached_json(manifest_path)
    code = manifest.get("code_sha256", "")
    if not isinstance(code, str) or not re.fullmatch(r"[0-9a-f]{64}", code):
        raise CommandError("teacher bundle has no valid code SHA-256")
    metrics = _cached_json(args.path / "metrics.json")

    db = registry._database(registry.DEFAULT_TRACKING_URI)
    with lock(db.with_suffix(".teacher.lock")):
        client = registry._client(db)
        from mlflow.entities import Metric, Param

        experiment = client.get_experiment_by_name("bank-teacher")
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else client.create_experiment(
                "bank-teacher", artifact_location=(db.parent / "artifacts").as_uri()
            )
        )
        run = client.create_run(experiment_id, run_name="teacher-import")
        run_id = run.info.run_id
        try:
            params = {key: manifest[key] for key in ("backbone", "revision", "split_sha256", "code_sha256")}
            params.update(bundle_manifest_sha256=sha256_file(manifest_path), train_rows=rows)
            stamp = int(time.time() * 1000)
            client.log_batch(
                run_id,
                params=[Param(key, str(value)) for key, value in params.items()],
                metrics=[
                    Metric(key, value, stamp, 0)
                    for key, value in registry._leaves(metrics)
                    if type(value) in (int, float) and math.isfinite(value)
                ],
            )
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
    print(f"Imported teacher metrics into MLflow run {run_id} ({rows} training rows).")
    return 0


def _release_dir() -> Path:
    return Path(os.environ.get("BANKSERVE_RELEASES_DIR", "releases"))


def _request(path: str, payload: dict | None = None) -> tuple[int, dict]:
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)) as connection:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())


def _smoke(backend: str) -> dict:
    from bankserve.contracts import PredictResponse, load_bundle

    root = _release_dir()
    current = _cached_json(root / "current.json")
    version, sha256 = current.get("version"), current.get("bundle_sha256")
    if (
        not isinstance(version, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", version)
        or not isinstance(sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", sha256)
    ):
        raise CommandError("current release pointer is missing or invalid")
    bundle = load_bundle(root / version / "bundle", expected_sha256=sha256)
    expected = {"model_version": version, "bundle_sha256": sha256, "backend": backend}
    if _request("/health/ready") != (200, expected):
        raise CommandError("API readiness does not match the current version, backend and bundle")

    known = next((term for term, index in bundle.vocab.items() if bundle.idf[index] > 0), None)
    if known is None:
        raise CommandError("bundle has no term that exercises inference")
    unknown = "bankservesmokeunknown"
    while unknown in bundle.vocab:
        unknown += "x"
    for text, oov in ((known, False), (unknown, True)):
        status, body = _request("/v1/predict", {"text": text, "top_k": 1})
        if status != 200:
            raise CommandError(f"API prediction returned HTTP {status}")
        result = PredictResponse.model_validate(body)
        if result.model_version != version or result.backend != backend:
            raise CommandError("prediction returned the wrong version or backend")
        if oov:
            if result.route != "human_review" or result.predictions:
                raise CommandError("unknown text should return human_review with empty predictions")
        elif len(result.predictions) != 1 or result.predictions[0].label not in bundle.labels:
            raise CommandError("known text did not produce a prediction from the current bundle")
    status, body = _request("/v1/predict", {"text": ""})
    if status != 422 or body.get("error", {}).get("code") != "invalid_request":
        raise CommandError("empty text should return HTTP 422 invalid_request")
    return expected


def cmd_smoke(args) -> int:
    print(json.dumps(_smoke(args.backend)))
    return 0


def cmd_promote(args) -> int:
    from bankserve.release.deploy import promote
    from bankserve.release.gate import has_pass_decision

    version = promote(args.alias)
    passed = has_pass_decision(_release_dir() / version, os.environ.get("BANKSERVE_BACKEND", "ort"))
    print(f"Promoted version {version}. Release gate PASS decision: {'yes' if passed else 'no'}.")
    return 0


def cmd_rollback(args) -> int:
    from bankserve.release.deploy import rollback

    print(f"Rolled back to version {rollback()}.")
    return 0


def cmd_stop(args) -> int:
    from bankserve.release.deploy import stop_service

    stop_service()
    print("Local API stopped.")
    return 0


def _demo_run() -> Path:
    from bankserve.contracts import SEED
    from bankserve.train import mlp

    manifest = _prepare_if_needed()
    run = _run_dir("ce", SEED)
    config = _cached_json(run / "config.json")
    expected = {
        "variant": "ce",
        "seed": SEED,
        "split_sha256": manifest["split_sha256"],
        "code_sha256": mlp.code_sha256(),
    }
    needed = ("checkpoint.pt", "metrics.json", "dev_logits.npy", "vocab.json", "idf.npy", "labels.json")
    if any(config.get(key) != value for key, value in expected.items()) or not all(
        (run / name).is_file() and (run / name).stat().st_size for name in needed
    ):
        print(f"Training CE seed {SEED}.", flush=True)
        return mlp.train("ce", SEED, PROCESSED, RUNS)
    print(f"Reusing CE seed {SEED}.", flush=True)
    return run


def cmd_demo(args) -> int:
    from bankserve.release import deploy, registry
    from bankserve.release._local import publish_bundle
    from bankserve.release.bundle import build_bundle

    os.environ["BANKSERVE_BACKEND"] = args.backend
    run = _demo_run()
    _export(run, "fp32")
    BUNDLES.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".demo-", dir=BUNDLES) as staging:
        bundle = build_bundle(run, "fp32", Path(staging) / "bundle")
        target = BUNDLES / f"{run.name}-fp32-{bundle.sha256}"
        bundle = publish_bundle(bundle.path, target, bundle.sha256)
    version = registry.register(bundle, run)
    if registry.get_alias("candidate") != version:
        registry.set_alias("candidate", version)

    current = _cached_json(_release_dir() / "current.json")
    healthy = False
    if (
        current.get("version") == version
        and current.get("bundle_sha256") == bundle.sha256
        and registry.get_alias("champion") == version
    ):
        try:
            _smoke(args.backend)
            healthy = True
        except (CommandError, OSError, http.client.HTTPException):
            pass
    if not healthy:
        if deploy.promote("candidate") != version:
            raise CommandError("candidate alias changed during deployment")
        _smoke(args.backend)
    print(f"Version {version} ready at http://127.0.0.1:{PORT}/docs")
    print("Stop with: uv run --no-sync python -m bankserve stop")
    return 0


def cmd_bench(args) -> int:
    # benchmarks/ is not part of the package, so this works from the repository root only.
    from benchmarks.bench import main as bench

    argv = ["--run", str(args.run), "--suite", args.suite]
    return bench(argv + (["--targets", args.targets] if args.targets else []))


def cmd_gate(args) -> int:
    from bankserve.release.gate import EXIT_CODES, decision_path, evaluate, write_decision

    report = evaluate(
        args.run,
        args.bundle,
        args.benchmark,
        args.hard,
        args.target,
        args.processed,
        args.reference_runs or args.run.parent,
    )
    path = args.output or decision_path(report["bundle_sha256"] or "unverified", args.target)
    write_decision(path, report)
    print(f"{report['status']} [{report['allowed_use']}] {path}")
    return EXIT_CODES[report["status"]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bankserve", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="download, verify and split the dataset").set_defaults(func=cmd_prepare)
    sub.add_parser("baseline", help="score LinearSVC on the dev split").set_defaults(func=cmd_baseline)
    from bankserve.contracts import SEED

    for name, func in (("train", cmd_train), ("export", cmd_export)):
        command = sub.add_parser(name)
        command.add_argument("--variant", default="ce", choices=("ce", "kd", "pruned"))
        command.add_argument("--seed", type=int, default=SEED)
        if name == "export":
            command.add_argument("--format", choices=("fp32", "int8"), default="fp32")
        command.set_defaults(func=func)
    teacher = sub.add_parser("import-teacher", help="validate a teacher bundle and record its metrics")
    teacher.add_argument("--path", type=Path, required=True)
    teacher.set_defaults(func=cmd_import_teacher)
    demo = sub.add_parser("demo", help="prepare, train and serve the default CPU model")
    demo.add_argument("--backend", choices=("ort",), default="ort")
    demo.set_defaults(func=cmd_demo)
    smoke = sub.add_parser("smoke", help="verify the running HTTP API against the current release")
    smoke.add_argument("--backend", choices=("ort", "triton"), default="ort")
    smoke.set_defaults(func=cmd_smoke)
    promote = sub.add_parser("promote", help="activate an MLflow alias")
    promote.add_argument("--alias", choices=("candidate", "champion", "previous"), required=True)
    promote.set_defaults(func=cmd_promote)
    sub.add_parser("rollback", help="restore the previous release").set_defaults(func=cmd_rollback)
    sub.add_parser("stop", help="stop the managed local service").set_defaults(func=cmd_stop)
    bench = sub.add_parser("bench", help="measure the Compose stacks, one at a time")
    bench.add_argument("--suite", choices=("explore", "release"), default="explore")
    bench.add_argument("--run", type=Path, default=RUNS / f"ce-s{SEED}")
    bench.add_argument("--targets", help="comma separated, all by default")
    bench.set_defaults(func=cmd_bench)
    from bankserve.release.gate import TARGETS

    gate = sub.add_parser("gate", help="write a release decision from dev, HTTP and hard-case evidence")
    gate.add_argument("--run", type=Path, required=True)
    gate.add_argument("--bundle", type=Path, required=True)
    gate.add_argument("--benchmark", type=Path, required=True)
    gate.add_argument("--hard", type=Path, help="hard probe result; defaults to the bundle's probe filename")
    gate.add_argument("--target", choices=TARGETS, default="ort-fp32")
    gate.add_argument("--processed", type=Path, default=PROCESSED)
    gate.add_argument(
        "--reference-runs", type=Path, help="CE control run directory parent; defaults to run parent"
    )
    gate.add_argument(
        "--output", type=Path, help="decision file; defaults to the bundle and target's gate directory"
    )
    gate.set_defaults(func=cmd_gate)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except CommandError as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
    except FileNotFoundError as exc:
        filename = Path(exc.filename).name if exc.filename else "required input"
        print(f"{args.command}: missing {filename}", file=sys.stderr)
    except ModuleNotFoundError as exc:
        print(f"{args.command}: required module {exc.name} is unavailable", file=sys.stderr)
    except ConnectionError:
        print(
            f"{args.command}: connection failed; verify the local service or dataset source", file=sys.stderr
        )
    except Exception as exc:
        print(f"{args.command}: {type(exc).__name__}", file=sys.stderr)
    return 1
