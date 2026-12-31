"""Release decisions use synthetic evidence except for the separate local CLI drill."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bankserve import cli, contracts
from bankserve.release import deploy, gate
from bankserve.release.bundle import build_bundle
from benchmarks.bench import SUITES
from benchmarks.environment import ROOT
from benchmarks.load import serving_sha256
from benchmarks.probe import SETS


def write(path, value):
    path.write_text(json.dumps(value), "utf-8")


@pytest.fixture
def evidence(tmp_path, make_bundle, monkeypatch):
    from bankserve.train import mlp

    monkeypatch.setattr(mlp, "code_sha256", lambda: "training-code")
    monkeypatch.setattr(gate, "DECISIONS", tmp_path / "gate")
    monkeypatch.setattr(gate, "_suggestions", lambda bundle, dev: (20, 19))
    generated = make_bundle("generated")
    run = tmp_path / "ce-s42"
    bundle_dir = tmp_path / "releases/1/bundle"
    model_sha = contracts.sha256_file(generated.model_path)
    parity = {
        "rows": 40,
        "threshold": 0.5,
        "runs": [
            {"batch": b, "order": order, "macro_f1": 0.85, "vs_reference": {"top1_changed": 0}}
            for b in (1, 8, 32)
            for order in ("as_is", "reversed", "shuffled")
        ],
    }
    for seed in (42, 43, 44):
        peer = tmp_path / f"ce-s{seed}"
        peer.mkdir()
        shutil.copyfile(generated.model_path, peer / "fp32.onnx")
        (peer / "checkpoint.pt").write_bytes(b"synthetic checkpoint")
        write(
            peer / "config.json",
            {
                "variant": "ce",
                "seed": seed,
                "split_sha256": "synthetic-dev",
                "code_sha256": "training-code",
            },
        )
        write(
            peer / "export_report.json",
            {
                "split": "dev",
                "split_sha256": "synthetic-dev",
                "checkpoint_sha256": contracts.sha256_file(peer / "checkpoint.pt"),
                "fp32": {"sha256": model_sha, "parity_with_pytorch": parity},
            },
        )
    for name in ("vocab.json", "idf.npy", "labels.json"):
        shutil.copyfile(generated.path / name, run / name)
    metrics = run / "metrics.json"
    write(metrics, {"threshold": {"rows": 40, "threshold": 0.5}})
    bundle = build_bundle(run, "fp32", bundle_dir)
    processed = tmp_path / "processed"
    processed.mkdir()
    dev = processed / "dev.jsonl"
    row = {"sample_id": "synthetic", "raw_text": "synthetic", "text": "synthetic", "label": 0}
    dev.write_text((json.dumps(row) + "\n") * 40, "utf-8")
    write(
        processed / "manifest.json",
        {
            "split_sha256": "synthetic-dev",
            "labels": bundle.labels,
            "splits": {"dev": {"jsonl_sha256": contracts.sha256_file(dev)}},
        },
    )
    bench = tmp_path / "bench"
    bench.mkdir()
    env = {
        "official": True,
        "git_dirty": False,
        "power": "mains",
        "run": run.name,
        "settings": SUITES["release"] | {"targets": ["ort-fp32"]},
        "serving_sha256": serving_sha256(Path(contracts.__file__).parent),
        "compose_sha256": contracts.sha256_file(ROOT / "compose.yaml"),
        "model_sha256": {"fp32": model_sha},
        "bundle_sha256": {"fp32": bundle.sha256},
        "bundle_bytes": {"fp32": sum(p.stat().st_size for p in bundle.path.iterdir())},
    }
    environment, runs = bench / "environment.json", bench / "runs.json"
    write(environment, env)
    rounds = [
        {
            "round": number,
            "target": "ort-fp32",
            "mode": "open",
            "value": 50,
            "problems": [],
            "requests": 3000,
            "ok": 2998,
            "dropped": 0,
            "timeouts": 1,
            "errors": {"http_503": 1},
            "offered": 50,
            "lag_p99_ms": 1,
            "generator_cpu": 0.2,
            "p95_ms": 50,
            "failure_rate": 0.0007,
        }
        for number in (1, 2, 3)
    ]
    write(runs, rounds)
    hard = tmp_path / f"hard-fp32-{bundle.sha256}.json"
    probe = {
        "case_set": "hard",
        "cases_sha256": SETS["hard"][1],
        "bundle_sha256": bundle.sha256,
        "model_format": "fp32",
        "threshold": bundle.threshold,
        "mandatory": {"total": 14, "routes_correct": 14, "suggestions": 0, "wrong_suggestions": 0},
    }
    write(hard, probe)
    argv = [
        "gate",
        "--run",
        str(run),
        "--bundle",
        str(bundle.path),
        "--benchmark",
        str(bench),
        "--hard",
        str(hard),
        "--processed",
        str(processed),
    ]
    decision = gate.decision_path(bundle.sha256, "ort-fp32")
    return SimpleNamespace(**locals())


def run_gate(evidence, code):
    assert cli.main(evidence.argv) == code
    return json.loads(evidence.decision.read_text("utf-8"))


def test_gate_pass_records_numeric_limits_counts_hashes_and_wilson(evidence, capsys):
    report = run_gate(evidence, 0)
    assert "PASS [auto_suggest]" in capsys.readouterr().out
    assert report["status"] == "PASS" and report["allowed_use"] == "auto_suggest"
    assert report["bundle_sha256"] == evidence.bundle.sha256
    assert report["threshold"] == 0.5
    assert all(check["status"] == "PASS" and check["limit"] for check in report["checks"].values())
    accuracy = report["checks"]["dev_suggest_accuracy"]["value"]
    assert (accuracy["correct"], accuracy["suggested"], accuracy["ratio"]) == (19, 20, 0.95)
    assert accuracy["wilson_95"] == pytest.approx([0.7638688, 0.9911186])
    assert report["checks"]["dev_suggest_coverage"]["value"]["ratio"] == 0.5
    assert report["checks"]["dev_macro_f1"]["value"] == 0.85
    for check in report["checks"].values():
        assert check["sources"]
        for source in check["sources"]:
            assert source["sha256"] == hashlib.sha256(Path(source["file"]).read_bytes()).hexdigest()


def test_only_hard_failure_allows_staff_review(evidence, monkeypatch):
    evidence.probe["mandatory"].update(routes_correct=8, suggestions=6, wrong_suggestions=6)
    write(evidence.hard, evidence.probe)
    report = run_gate(evidence, 1)
    assert report["status"] == "FAIL" and report["allowed_use"] == "staff_review"
    assert report["checks"][gate.HARD_CHECK]["status"] == "FAIL"
    assert report["checks"][gate.HARD_CHECK]["value"] == {"mandatory": 14, "reviewed": 8}
    monkeypatch.setattr(gate, "_suggestions", lambda bundle, dev: (20, 18))
    assert run_gate(evidence, 1)["allowed_use"] == "none"
    evidence.runs.unlink()
    report = run_gate(evidence, 2)
    assert report["allowed_use"] == "none"
    assert report["checks"][gate.HARD_CHECK]["status"] == "FAIL"


def test_release_seed_and_fp32_top1_parity_fail_on_a_changed_value(evidence):
    config_path = evidence.run / "config.json"
    config = json.loads(config_path.read_text("utf-8"))
    write(config_path, config | {"seed": 43})
    bundle = build_bundle(evidence.run, "fp32", evidence.tmp_path / "bundle43")
    checks = gate.evaluate(
        evidence.run,
        bundle.path,
        evidence.bench,
        evidence.hard,
        "ort-fp32",
        evidence.processed,
        evidence.tmp_path,
    )["checks"]
    assert checks["release_seed"]["status"] == "FAIL"
    write(config_path, config)
    source = evidence.run / "export_report.json"
    report = json.loads(source.read_text("utf-8"))
    report["fp32"]["parity_with_pytorch"]["runs"][-1]["vs_reference"]["top1_changed"] = 1
    write(source, report)
    assert run_gate(evidence, 1)["checks"]["fp32_top1_changes"]["status"] == "FAIL"


def test_int8_compares_with_ce_fp32_and_allows_single_row_when_batch_routes_change(evidence):
    for seed in (42, 43, 44):
        run = evidence.tmp_path / f"ce-s{seed}"
        path = run / "export_report.json"
        report = json.loads(path.read_text("utf-8"))
        synthetic = report["fp32"]
        parity = synthetic["parity_with_pytorch"]
        for row in parity["runs"]:
            row["vs_single"] = {"route_changed": int(row["batch"] > 1)}
        shutil.copyfile(run / "fp32.onnx", run / "int8.onnx")
        report["int8"] = {"sha256": synthetic["sha256"], "parity_with_fp32": parity}
        write(path, report)
    bundle = build_bundle(evidence.run, "int8", evidence.tmp_path / "int8-bundle")
    checks = gate.evaluate(
        evidence.run,
        bundle.path,
        evidence.bench,
        evidence.hard,
        "ort-int8",
        evidence.processed,
        evidence.tmp_path,
    )["checks"]
    assert checks["int8_batch_routing"]["status"] == "PASS"
    assert checks["int8_batch_routing"]["value"]["max_route_changes"] == 1
    assert checks["http_p95_ms"]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("attribute", "key", "value", "check"),
    [
        ("env", "official", False, "http_p95_ms"),
        ("env", "git_dirty", True, "http_p95_ms"),
        ("env", "power", "battery", "http_p95_ms"),
        ("env", "settings", SUITES["explore"] | {"targets": ["ort-fp32"]}, "http_p95_ms"),
        ("env", "serving_sha256", "old-serving-code", "http_p95_ms"),
        ("env", "compose_sha256", "old-compose", "http_p95_ms"),
        ("env", "model_sha256", {"fp32": "old-model"}, "http_p95_ms"),
        ("env", "bundle_sha256", {"fp32": "old-bundle"}, "http_p95_ms"),
        ("env", "bundle_sha256", {}, "http_p95_ms"),
        ("probe", "cases_sha256", "wrong-cases", gate.HARD_CHECK),
        ("probe", "bundle_sha256", "old-bundle", gate.HARD_CHECK),
        ("probe", "threshold", 0.6, gate.HARD_CHECK),
        (
            "probe",
            "mandatory",
            {"total": 0, "routes_correct": 0, "suggestions": 0, "wrong_suggestions": 0},
            gate.HARD_CHECK,
        ),
    ],
)
def test_stale_or_unofficial_evidence_is_inconclusive(evidence, attribute, key, value, check):
    data = getattr(evidence, attribute)
    data[key] = value
    write(evidence.environment if attribute == "env" else evidence.hard, data)
    report = run_gate(evidence, 2)
    assert report["status"] == "INCONCLUSIVE" and report["allowed_use"] == "none"
    assert report["checks"][check]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("change", "check"),
    [
        ({"p95_ms": 50.00001}, "http_p95_ms"),
        ({"ok": 2997, "timeouts": 2}, "http_failure_rate"),
        ({"dropped": 1, "timeouts": 0}, "http_schedule"),
        ({"requests": 2999, "ok": 2997}, "http_schedule"),
    ],
)
def test_each_http_round_must_pass_on_exact_values(evidence, change, check):
    evidence.rounds[1].update(change)
    write(evidence.runs, evidence.rounds)
    report = run_gate(evidence, 1)
    assert report["checks"][check]["status"] == "FAIL"
    assert report["allowed_use"] == "none"


@pytest.mark.parametrize("change", [{"round": 1}, {"lag_p99_ms": 5.0001}, {"offered": 40}, {"ok": 2997}])
def test_incomplete_or_invalid_http_rounds_are_inconclusive(evidence, change):
    evidence.rounds[1].update(change)
    write(evidence.runs, evidence.rounds)
    assert run_gate(evidence, 2)["checks"]["http_p95_ms"]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("file", "replace", "check"),
    [
        ("config.json", {"code_sha256": "pre-review-guard"}, "dev_suggest_accuracy"),
        ("metrics.json", {"threshold": {"threshold": 0.6, "rows": 40}}, "dev_suggest_accuracy"),
        ("export_report.json", {"checkpoint_sha256": "old-checkpoint"}, "dev_macro_f1"),
        ("fp32.onnx", None, "dev_macro_f1"),
    ],
)
def test_release_evidence_does_not_survive_run_changes(evidence, file, replace, check):
    path = evidence.run / file
    if replace is None:
        path.write_bytes(b"changed")
    else:
        write(path, json.loads(path.read_text("utf-8")) | replace)
    assert run_gate(evidence, 2)["checks"][check]["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize(
    ("value", "control", "check"),
    [(0.849999, None, "dev_macro_f1"), (0.85, 0.865001, "dev_macro_f1_loss_vs_ce_fp32")],
)
def test_quality_checks_three_seeds_against_ce_fp32(evidence, value, control, check):
    source = evidence.tmp_path / "ce-s43/export_report.json"
    export = json.loads(source.read_text("utf-8"))
    if control is not None:
        reference = evidence.tmp_path / "reference"
        reference.mkdir()
        evidence.argv += ["--reference-runs", str(reference)]
        for seed in (42, 43, 44):
            shutil.copytree(evidence.tmp_path / f"ce-s{seed}", reference / f"ce-s{seed}")
        for row in export["fp32"]["parity_with_pytorch"]["runs"]:
            row["macro_f1"] = control
        write(reference / "ce-s43/export_report.json", export)
    for row in export["fp32"]["parity_with_pytorch"]["runs"]:
        row["macro_f1"] = value
    write(source, export)
    assert run_gate(evidence, 1)["checks"][check]["status"] == "FAIL"


@pytest.mark.parametrize(
    ("suggested", "correct", "check"),
    [
        (20, 18, "dev_suggest_accuracy"),
        (19, 19, "dev_suggest_coverage"),
        (0, 0, "dev_suggest_accuracy"),
    ],
)
def test_dev_uses_exact_counts_and_no_suggestions_fail(evidence, monkeypatch, suggested, correct, check):
    monkeypatch.setattr(gate, "_suggestions", lambda bundle, dev: (suggested, correct))
    report = run_gate(evidence, 1)
    assert report["checks"][check]["status"] == "FAIL"
    if suggested == 0:
        assert report["checks"]["dev_suggest_accuracy"]["value"]["wilson_95"] is None


def test_dev_route_matches_api_guard_empty_vector_and_fixed_threshold(make_bundle):
    bundle = make_bundle(threshold=0.8)
    dev = SimpleNamespace(
        raw_texts=["ATM", "không mất thẻ", "zzzzz", "ATM TIỀN"],
        labels=np.array([6, 0, 0, 6]),
    )
    assert gate._suggestions(bundle, dev) == (1, 1)
    zero_threshold = make_bundle("zero-threshold", threshold=0.0)
    empty = SimpleNamespace(raw_texts=["zzzzz"], labels=np.array([0]))
    assert gate._suggestions(zero_threshold, empty) == (0, 0)


def test_promote_reports_only_a_matching_pass_without_requiring_it(evidence, capsys, monkeypatch):
    from benchmarks import load

    monkeypatch.setattr(deploy, "promote", lambda alias: "1")
    monkeypatch.setenv("BANKSERVE_RELEASES_DIR", str(evidence.bundle.path.parent.parent))
    monkeypatch.setenv("BANKSERVE_BACKEND", "ort")
    argv = ["promote", "--alias", "candidate"]
    assert cli.main(argv) == 0
    assert "PASS decision: no" in capsys.readouterr().out
    run_gate(evidence, 0)
    capsys.readouterr()
    assert cli.main(argv) == 0
    assert "PASS decision: yes" in capsys.readouterr().out
    monkeypatch.setenv("BANKSERVE_BACKEND", "triton")
    assert cli.main(argv) == 0
    assert "PASS decision: no" in capsys.readouterr().out
    monkeypatch.setenv("BANKSERVE_BACKEND", "ort")
    with monkeypatch.context() as changed:
        changed.setattr(load, "serving_sha256", lambda package: "changed")
        assert cli.main(argv) == 0
        assert "PASS decision: no" in capsys.readouterr().out
    evidence.hard.unlink()
    assert cli.main(argv) == 0
    assert "PASS decision: no" in capsys.readouterr().out


def test_trivy_ci_scans_locally_and_blocks_only_fixable_critical_findings():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
    scans = re.findall(
        r"uses: aquasecurity/trivy-action@[a-f0-9]{40}[^\n]*\n(.*?)(?=^      - )", workflow, re.M | re.S
    )
    assert len(scans) == 2
    report, blocker = scans
    assert 'exit-code: "0"' in report and "severity:" not in report and "ignore-unfixed:" not in report
    assert all(
        option in blocker
        for option in (
            'exit-code: "1"',
            "severity: CRITICAL",
            'ignore-unfixed: "true"',
            "trivyignores: .github/workflows/trivy-exceptions",
        )
    )
    for step in scans:
        assert all(
            option in step for option in ("bankserve-api:ci", "TRIVY_IMAGE_SRC: docker", 'cache: "false"')
        )
        assert "output:" not in step
    assert "upload-artifact" not in workflow and "upload-sarif" not in workflow
    notes = (ROOT / ".github/workflows/trivy-exceptions").read_text("utf-8").splitlines()
    for i, line in enumerate(notes):
        if line.strip() and not line.lstrip().startswith("#"):
            assert i and re.match(r"#\s+\w", notes[i - 1])
