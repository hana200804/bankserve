"""Record the evidence and limits for one bundle and one HTTP serving configuration."""

import hashlib
import json
import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from bankserve import contracts
from bankserve.contracts import SEED, BackendError, BundleError, sha256_file
from bankserve.release._local import write_atomic

TARGETS = {
    "ort-fp32": ("fp32", True),
    "ort-int8": ("int8", True),
    "triton-off": ("fp32", True),
    "triton-500": ("fp32", False),
    "triton-2000": ("fp32", False),
}
DECISIONS = Path("artifacts/gate")
EXIT_CODES = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}
HARD_CHECK = "mandatory_human_review"
LIMITS = {
    "release_seed": "seed = 42",
    "fp32_top1_changes": "0 across B=1,8,32 and all orders",
    "dev_macro_f1": "3-seed mean >= 0.85",
    "dev_macro_f1_loss_vs_ce_fp32": "3-seed mean loss <= 0.005",
    "int8_batch_routing": "batch size 1 or 0 route changes vs single",
    "dev_suggest_accuracy": "correct / suggested >= 0.95",
    "dev_suggest_coverage": "suggested / all dev rows >= 0.50",
    "http_p95_ms": "p95 <= 50 ms in each official r50 round",
    "http_failure_rate": "failed / requests < 0.001 in each official r50 round",
    "http_schedule": "3,000 requests and 0 drops in each official r50 round",
    HARD_CHECK: "14 of 14 mandatory cases go to human review",
}
_NO_EXPECTED_HASH = object()


class _InvalidEvidence(ValueError):
    pass


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise _InvalidEvidence(reason)


def _count(value, minimum=0) -> int:
    _require(type(value) is int and value >= minimum, "invalid count")
    return value


def _number(value, maximum=math.inf) -> float:
    _require(
        type(value) in (int, float) and 0 <= value <= maximum and math.isfinite(value),
        "invalid metric",
    )
    return value


class Evidence:
    def __init__(self):
        self.files = {}

    def hash(self, path: Path, expected=_NO_EXPECTED_HASH) -> str:
        path = path.resolve()
        self.files[path] = None
        digest = sha256_file(path)
        self.files[path] = digest
        if expected is not _NO_EXPECTED_HASH:
            _require(digest == expected, f"hash mismatch: {path.name}")
        return digest

    def json(self, path: Path) -> dict | list:
        path = path.resolve()
        self.files[path] = None
        raw = path.read_bytes()
        self.files[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)


def _checks(names: tuple[str, ...], measure: Callable) -> dict:
    evidence = Evidence()
    error = None
    try:
        measured = measure(evidence)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        # Only our validation messages can be shown. Parser and library errors can contain input data.
        error = "missing evidence" if isinstance(exc, FileNotFoundError) else "invalid or stale evidence"
        if isinstance(exc, _InvalidEvidence):
            error = str(exc)
        measured = {}
    except (BackendError, BundleError):
        error, measured = "bundle or runtime verification failed", {}
    sources = [{"file": str(path), "sha256": digest} for path, digest in evidence.files.items()]
    result = {}
    for name in names:
        value, passed = measured.get(name, (None, None))
        status = "INCONCLUSIVE" if passed is None else "PASS" if passed else "FAIL"
        result[name] = {"value": value, "limit": LIMITS[name], "sources": sources, "status": status}
        if error:
            result[name]["reason"] = error
    return result


def _export(e: Evidence, run: Path, model_format: str, code: str, split: str, seed=None):
    report = e.json(run / "export_report.json")
    config = e.json(run / "config.json")
    _require(config["code_sha256"] == code, "training code changed; retrain the run")
    _require(config["split_sha256"] == split == report["split_sha256"], "dev split hash mismatch")
    _require(report["split"] == "dev", "export report must use dev")
    if seed is not None:
        _require(type(config["seed"]) is int and config["seed"] == seed, "wrong comparison seed")
    e.hash(run / "checkpoint.pt", report["checkpoint_sha256"])
    model = report[model_format]
    e.hash(run / f"{model_format}.onnx", model["sha256"])
    parity = model["parity_with_pytorch" if model_format == "fp32" else "parity_with_fp32"]
    _require(
        {(row["batch"], row["order"]) for row in parity["runs"]}
        == {(batch, order) for batch in (1, 8, 32) for order in ("as_is", "reversed", "shuffled")}
        and len(parity["runs"]) == 9,
        "incomplete export parity report",
    )
    return config, model, parity


def _single_f1(parity: dict) -> Decimal:
    row = next(row for row in parity["runs"] if (row["batch"], row["order"]) == (1, "as_is"))
    return Decimal(str(_number(row["macro_f1"], 1)))


def _quality(e: Evidence, run: Path, processed: Path, reference: Path, bundle, target: str) -> dict:
    from bankserve.train.experiments import SEEDS
    from bankserve.train.mlp import VARIANTS, code_sha256

    model_format, single = TARGETS[target]
    split = e.json(processed / "manifest.json")["split_sha256"]
    code = code_sha256()
    config, model, parity = _export(e, run, model_format, code, split)
    _require(config["variant"] in VARIANTS, "unrecognized candidate variant")
    _require(
        bundle.manifest["files"]["model.onnx"] == model["sha256"]
        and bundle.manifest["model_format"] == model_format,
        "bundle does not match selected export",
    )
    candidate, ce = [], []
    for seed in SEEDS:
        peer = run if config["seed"] == seed else run.parent / f"{config['variant']}-s{seed}"
        baseline = reference / f"ce-s{seed}"
        peer_config, _, exported = _export(e, peer, model_format, code, split, seed)
        ce_config, _, control = _export(e, baseline, "fp32", code, split, seed)
        _require(
            peer_config["variant"] == config["variant"]
            and peer_config.get("distillation") == config.get("distillation")
            and ce_config["variant"] == "ce",
            "comparison runs must use the same candidate recipe and CE controls",
        )
        candidate.append(_single_f1(exported))
        ce.append(_single_f1(control))
    routes = None
    if model_format == "int8":
        _, _, fp32 = _export(e, run, "fp32", code, split)
        routes = max(_count(row["vs_single"]["route_changed"]) for row in parity["runs"])
    else:
        fp32 = parity
    top1 = max(_count(row["vs_reference"]["top1_changed"]) for row in fp32["runs"])
    mean = sum(candidate) / len(SEEDS)
    loss = (sum(ce) - sum(candidate)) / len(SEEDS)
    return {
        "fp32_top1_changes": (top1, top1 == 0),
        "dev_macro_f1": (float(mean), mean >= Decimal("0.85")),
        "dev_macro_f1_loss_vs_ce_fp32": (float(loss), loss <= Decimal("0.005")),
        "int8_batch_routing": (
            {"format": model_format, "single_row": single, "max_route_changes": routes},
            model_format != "int8" or single or routes == 0,
        ),
    }


def _suggestions(bundle, dev) -> tuple[int, int]:
    from bankserve.contracts import check_logits, decide, needs_person, normalize, softmax
    from bankserve.data.tfidf import Tfidf
    from bankserve.runtime.ort_backend import create_session

    session = create_session(bundle.model_path, n_features=bundle.n_features, n_labels=bundle.n_labels)
    tfidf = Tfidf(bundle.vocab, bundle.idf)
    suggested = correct = 0
    for raw_text, label in zip(dev.raw_texts, dev.labels, strict=True):
        text = normalize(raw_text)
        if needs_person(text):
            continue
        features = tfidf.transform_one(text)
        if not features.any():
            continue
        (logits,) = session.run(["logits"], {"features": features})
        check_logits(logits, 1, bundle.n_labels)
        prediction = int(logits[0].argmax())
        if decide(float(softmax(logits[0])[prediction]), bundle.threshold) == "suggest":
            suggested += 1
            correct += int(prediction == label)
    return suggested, correct


def _wilson(correct: int, total: int) -> list[float] | None:
    if not total:
        return None
    rate, z = correct / total, 1.959963984540054
    center = rate + z**2 / (2 * total)
    half = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * total)) / total)
    scale = 1 + z**2 / total
    return [max(0.0, (center - half) / scale), min(1.0, (center + half) / scale)]


def _routing(e: Evidence, run: Path, processed: Path, bundle) -> dict:
    from bankserve.data.prepare import load_split
    from bankserve.train.mlp import code_sha256

    manifest = e.json(processed / "manifest.json")
    metrics = e.json(run / "metrics.json")["threshold"]
    model_format = bundle.manifest["model_format"]
    config, model, parity = _export(e, run, model_format, code_sha256(), manifest["split_sha256"])
    _require(
        bundle.manifest["files"]["model.onnx"] == model["sha256"]
        and bundle.manifest["source"]
        == {
            "run_id": run.name,
            **{key: config[key] for key in ("variant", "seed", "code_sha256", "split_sha256")},
        },
        "bundle does not match training run",
    )
    for name in ("vocab.json", "idf.npy", "labels.json"):
        e.hash(run / name, bundle.manifest["files"][name])
    _require(
        bundle.threshold == _number(metrics["threshold"]) == _number(parity["threshold"]),
        "bundle, metrics and export thresholds differ",
    )
    e.hash(processed / "dev.jsonl", manifest["splits"]["dev"]["jsonl_sha256"])
    dev = load_split(processed, "dev")
    _require(bundle.labels == manifest["labels"], "bundle label order differs from dev")
    rows = _count(len(dev.labels), 1)
    _require(_count(metrics["rows"], 1) == rows == _count(parity["rows"], 1), "dev row counts differ")
    suggested, correct = _suggestions(bundle, dev)
    return {
        "dev_suggest_accuracy": (
            {
                "correct": correct,
                "suggested": suggested,
                "ratio": correct / suggested if suggested else None,
                "wilson_95": _wilson(correct, suggested),
            },
            suggested > 0 and Fraction(correct, suggested) >= Fraction(95, 100),
        ),
        "dev_suggest_coverage": (
            {"suggested": suggested, "rows": rows, "ratio": suggested / rows, "threshold": bundle.threshold},
            Fraction(suggested, rows) >= Fraction(1, 2),
        ),
    }


def _http(e: Evidence, directory: Path, bundle, run: Path, target: str) -> dict:
    from benchmarks.bench import SUITES, is_official
    from benchmarks.environment import ROOT
    from benchmarks.load import problems, serving_sha256

    env = e.json(directory / "environment.json")
    settings = env["settings"]
    _require(
        env["official"] is True
        and env["git_dirty"] is False
        and env["power"] in ("mains", "unknown")
        and is_official("release", settings, env["git_dirty"]),
        "benchmark is not an official release run",
    )
    _require(target in settings["targets"] and env["run"] == run.name, "benchmark used another run or target")
    e.hash(ROOT / "compose.yaml", env["compose_sha256"])
    model_format = TARGETS[target][0]
    _require(
        env["serving_sha256"] == serving_sha256(Path(contracts.__file__).parent),
        "benchmark serving code hash mismatch",
    )
    _require(
        env["model_sha256"][model_format] == bundle.manifest["files"]["model.onnx"]
        and env["bundle_bytes"][model_format] == sum(p.stat().st_size for p in bundle.path.iterdir())
        and env["bundle_sha256"][model_format] == bundle.sha256,
        "benchmark used a different model bundle",
    )
    rounds = [
        row
        for row in e.json(directory / "runs.json")
        if (row["target"], row["mode"], row["value"]) == (target, "open", 50)
    ]
    expected = SUITES["release"]["rounds"]
    _require(
        len(rounds) == expected
        and {_count(row["round"], 1) for row in rounds} == set(range(1, expected + 1)),
        "incomplete official r50 rounds",
    )
    latencies, failures, schedule = [], [], []
    rounds.sort(key=lambda row: row["round"])
    for row in rounds:
        for metric in ("offered", "lag_p99_ms", "generator_cpu"):
            _number(row[metric])
        _require(row["problems"] == [] and not problems(row), "invalid r50 load generator evidence")
        requests, ok, dropped = _count(row["requests"], 1), _count(row["ok"]), _count(row["dropped"])
        failed = _count(row["timeouts"]) + dropped + sum(_count(n) for n in row["errors"].values())
        _require(ok + failed == requests, "r50 counts do not add up")
        p95 = row["p95_ms"]
        if ok:
            _number(p95)
        else:
            _require(p95 is None, "r50 p95 requires successful requests")
        latencies.append(p95)
        failures.append({"failed": failed, "requests": requests, "ratio": failed / requests})
        schedule.append({"requests": requests, "dropped": dropped})
    return {
        "http_p95_ms": (latencies, all(p is not None and p <= 50 for p in latencies)),
        "http_failure_rate": (
            failures,
            all(Fraction(row["failed"], row["requests"]) < Fraction(1, 1000) for row in failures),
        ),
        "http_schedule": (schedule, all(row == {"requests": 3000, "dropped": 0} for row in schedule)),
    }


def _hard(e: Evidence, path: Path, bundle) -> dict:
    from benchmarks.probe import SETS

    report = e.json(path)
    _require(
        report["case_set"] == "hard"
        and report["cases_sha256"] == SETS["hard"][1]
        and report["bundle_sha256"] == bundle.sha256
        and report["model_format"] == bundle.manifest["model_format"]
        and _number(report["threshold"]) == bundle.threshold,
        "hard probe used a different case set, bundle or threshold",
    )
    counts = report["mandatory"]
    total = _count(counts["total"])
    suggested, reviewed = _count(counts["suggestions"]), _count(counts["routes_correct"])
    _require(
        total == 14 and reviewed + suggested == total and _count(counts["wrong_suggestions"]) == suggested,
        "invalid mandatory hard-case counts",
    )
    return {HARD_CHECK: ({"reviewed": reviewed, "mandatory": total}, reviewed == total)}


def decision_path(bundle_sha: str, target: str) -> Path:
    return DECISIONS / bundle_sha / target / "release_decision.json"


def evaluate(run, bundle_path, benchmark, hard, target, processed, reference) -> dict:
    bundle = None

    def verified(e):
        nonlocal bundle
        digest = e.hash(bundle_path / "manifest.json")
        if bundle is None:
            bundle = contracts.load_bundle(bundle_path, expected_sha256=digest)
        _require(bundle.sha256 == digest, "bundle changed while checking evidence")
        _require(bundle.manifest["model_format"] == TARGETS[target][0], "target uses a different format")
        return bundle

    def seed(e):
        config = e.json(run / "config.json")
        _require(verified(e).manifest["source"]["seed"] == config["seed"], "bundle seed mismatch")
        return {"release_seed": (_count(config["seed"]), config["seed"] == SEED)}

    def hard_check(e):
        candidate = verified(e)
        path = hard or Path("artifacts/probe") / f"hard-{TARGETS[target][0]}-{candidate.sha256}.json"
        return _hard(e, path, candidate)

    checks = (
        _checks(("release_seed",), seed)
        | _checks(
            ("fp32_top1_changes", "dev_macro_f1", "dev_macro_f1_loss_vs_ce_fp32", "int8_batch_routing"),
            lambda e: _quality(e, run, processed, reference, verified(e), target),
        )
        | _checks(
            ("dev_suggest_accuracy", "dev_suggest_coverage"),
            lambda e: _routing(e, run, processed, verified(e)),
        )
        | _checks(
            ("http_p95_ms", "http_failure_rate", "http_schedule"),
            lambda e: _http(e, benchmark, verified(e), run, target),
        )
        | _checks((HARD_CHECK,), hard_check)
    )
    nonpassing = {name: row["status"] for name, row in checks.items() if row["status"] != "PASS"}
    status = "INCONCLUSIVE" if "INCONCLUSIVE" in nonpassing.values() else "FAIL" if nonpassing else "PASS"
    return {
        "status": status,
        "allowed_use": (
            "auto_suggest"
            if status == "PASS"
            else "staff_review"
            if nonpassing == {HARD_CHECK: "FAIL"}
            else "none"
        ),
        "bundle_sha256": bundle.sha256 if bundle else None,
        "threshold": bundle.threshold if bundle else None,
        "target": target,
        "checks": checks,
    }


def write_decision(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def has_pass_decision(version_dir: Path, backend: str) -> bool:
    try:
        evidence = Evidence()
        manifest_file = version_dir / "bundle/manifest.json"
        manifest = evidence.json(manifest_file)
        bundle_sha = evidence.files[manifest_file.resolve()]
        target = "triton-off" if backend == "triton" else f"ort-{manifest['model_format']}"
        if target not in TARGETS:
            return False
        decision = evidence.json(decision_path(bundle_sha, target))
        if not (
            (decision["status"], decision["allowed_use"], decision["bundle_sha256"], decision["target"])
            == ("PASS", "auto_suggest", bundle_sha, target)
            and set(decision["checks"]) == set(LIMITS)
            and all(
                check["status"] == "PASS"
                and check["limit"] == LIMITS[name]
                and check["sources"]
                and all(sha256_file(Path(s["file"])) == s["sha256"] for s in check["sources"])
                for name, check in decision["checks"].items()
            )
        ):
            return False

        from benchmarks.environment import ROOT
        from benchmarks.load import serving_sha256

        sources = decision["checks"]["http_p95_ms"]["sources"]
        env_path = next(Path(s["file"]) for s in sources if Path(s["file"]).name == "environment.json")
        env = evidence.json(env_path)
        return env["serving_sha256"] == serving_sha256(Path(contracts.__file__).parent) and env[
            "compose_sha256"
        ] == sha256_file(ROOT / "compose.yaml")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, StopIteration):
        return False
