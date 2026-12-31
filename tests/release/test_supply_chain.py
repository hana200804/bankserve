"""Offline checks on what CI executes and what Git publishes."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
PRIVATE = re.compile(
    r"\.(parquet|onnx|onnx\.data|pt|npz|npy|db|db-\w+|jsonl|pem|key)$|(^|/)(\.env[^/]*|vocab\.json)$",
    re.IGNORECASE,
)
PUBLIC = {"benchmarks/probe_vi.jsonl", "benchmarks/hard_cases_vi.jsonl"}  # written by hand, no dataset text


def test_workflows_exist():
    assert WORKFLOWS  # an empty parametrize below would pass silently


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_workflow_is_pinned_and_least_privilege(path):
    text = path.read_text("utf-8")
    uses = re.findall(r"^[\s-]*uses:\s*(.*)$", text, re.MULTILINE)
    assert uses
    unpinned = [u for u in uses if not re.match(r"[\w./-]+@[0-9a-f]{40}(\s|$)", u)]
    assert not unpinned
    assert "pull_request_target" not in text
    assert text.count("persist-credentials: false") == text.count("actions/checkout@")
    assert re.search(r"^permissions:\n  contents: read\n(?! )", text, re.MULTILINE)
    assert not re.search(r"write-all|:\s*write\b", text)
    assert not re.search(r"\bsecrets(\.|\[)", text)
    assert not re.search(r"^[ \t]+permissions\s*:", text, re.MULTILINE)


def test_git_tracks_no_data_weights_or_secrets():
    files = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    assert not [f for f in files.split("\0") if PRIVATE.search(f) and f not in PUBLIC]


@pytest.mark.parametrize(
    ("dockerfile", "user"),
    [("infra/images/api.Dockerfile", "10001:10001"), ("infra/triton/Dockerfile", "1000:1000")],
)
def test_images_are_pinned_and_not_root(dockerfile, user):
    text = (ROOT / dockerfile).read_text("utf-8")
    bases = re.findall(r"^FROM (\S+)", text, re.MULTILINE)
    assert bases and all(re.search(r"@sha256:[0-9a-f]{64}$", b) for b in bases)
    assert re.findall(r"^USER (\S+)", text, re.MULTILINE)[-1] == user


@pytest.mark.parametrize(
    "name", ["vocab.json", "train.jsonl", "mlflow.db-wal", "a.pem", "m.onnx", ".env.local"]
)
def test_private_file_names_are_recognised(name):
    assert PRIVATE.search(f"src/bankserve/{name}")
