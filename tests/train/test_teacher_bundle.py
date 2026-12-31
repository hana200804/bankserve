import ast
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from bankserve.contracts import N_LABELS, sha256_file
from bankserve.data import prepare as prepare_module
from bankserve.train import teacher, teacher_bundle
from bankserve.train.teacher_bundle import (
    NOTEBOOK,
    load_teacher_logits,
    make_colab_package,
    write_teacher_bundle,
)

ROOT = Path(__file__).parents[2]
SECRET = "chỉ có trong tập kiểm tra"


@pytest.fixture
def processed(tmp_path, synthetic_rows, monkeypatch):
    source = {"train": synthetic_rows, "test": [(f"{SECRET} {i}", f"out {i}", i) for i in range(N_LABELS)]}
    monkeypatch.setattr(prepare_module, "_fetch", lambda _, split: split)
    monkeypatch.setattr(prepare_module, "_read", lambda s: [(*r, f"nhãn_{r[2]}") for r in source[s]])
    out = tmp_path / "dữ liệu & processed"
    prepare_module.prepare(tmp_path, out)
    return out


@pytest.fixture
def make(processed, tmp_path):
    """Write a valid bundle, after changing any of its parts."""
    data = json.loads((processed / "manifest.json").read_text("utf-8"))
    ids = data["splits"]["train"]["sample_id"]

    def write(**changes):
        logits = np.arange(len(ids) * N_LABELS, dtype=np.float32).reshape(-1, N_LABELS)
        parts = {"sample_ids": ids, "logits": logits, "labels": data["labels"], "metrics": {}}
        parts |= {"split_sha256": data["split_sha256"], "code_sha256": "code"}
        parts |= {k: change(parts[k]) for k, change in changes.items()}
        write_teacher_bundle(tmp_path / "bundle", **parts)
        return tmp_path / "bundle"

    return write


def test_logits_are_joined_by_id_not_by_position(make, processed):
    expected = load_teacher_logits(make(), processed)
    assert expected[3, 5] == 3 * N_LABELS + 5
    order = np.random.default_rng(0).permutation(len(expected))
    shuffled = make(sample_ids=lambda ids: [ids[i] for i in order], logits=lambda x: x[order])
    np.testing.assert_array_equal(load_teacher_logits(shuffled, processed), expected)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sample_ids": lambda ids: ids[:-1], "logits": lambda x: x[:-1]}, "exactly once"),
        ({"sample_ids": lambda ids: [*ids, "x"], "logits": lambda x: np.vstack([x, x[:1]])}, "exactly once"),
        (
            {"sample_ids": lambda ids: [*ids, ids[0]], "logits": lambda x: np.vstack([x, x[:1]])},
            "exactly once",
        ),
        ({"sample_ids": lambda ids: [ids[1], *ids[1:]]}, "exactly once"),
        ({"logits": lambda x: x[:-1]}, "must be float32"),
        ({"logits": lambda x: x[:, :-1]}, "must be float32"),
        ({"logits": lambda x: x.astype(np.float64)}, "must be float32"),
        ({"logits": lambda x: np.where(x == 7, np.nan, x)}, "finite"),
        ({"logits": lambda x: np.where(x == 7, np.inf, x)}, "finite"),
        ({"labels": lambda names: [names[1], names[0], *names[2:]]}, "label order"),
        ({"split_sha256": lambda _: "other"}, "another split"),
    ],
)
def test_wrong_content_is_refused(make, processed, changes, message):
    with pytest.raises(ValueError, match=message):
        load_teacher_logits(make(**changes), processed)


@pytest.mark.parametrize(
    ("key", "message"), [("backbone", "backbone"), ("revision", "backbone"), ("schema", "unsupported")]
)
def test_bundle_of_another_backbone_or_format_is_refused(make, processed, key, message):
    path = make() / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {key: "other"}), "utf-8")
    with pytest.raises(ValueError, match=message):
        load_teacher_logits(path.parent, processed)


@pytest.mark.parametrize("name", teacher_bundle.TEACHER_FILES)
def test_altered_file_is_refused(make, processed, name):
    path = make() / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match=f"checksum mismatch: {name}"):
        load_teacher_logits(path.parent, processed)


def test_pickled_ids_are_refused(make, processed, monkeypatch):
    savez = np.savez
    monkeypatch.setattr(
        np,
        "savez",
        lambda path, sample_id, logits: savez(path, sample_id=sample_id.astype(object), logits=logits),
    )
    with pytest.raises(ValueError, match="allow_pickle"):
        load_teacher_logits(make(), processed)


def test_package_runs_after_unzip_and_holds_no_test_text(processed, tmp_path):
    out = tmp_path / "private & gói" / "colab.zip"
    report = make_colab_package(processed, out)
    assert report["sha256"] == sha256_file(out)
    root = tmp_path / "colab"
    with zipfile.ZipFile(out) as z:
        z.extractall(root)
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert files.keys() == {"package.json", *report["files"]}
    assert not [n for n in files if "test" in n]
    # JSON may escape the text, so look for it in both spellings.
    spellings = (SECRET.encode(), json.dumps(SECRET)[1:-1].encode())
    assert not [n for n, data in files.items() if any(s in data for s in spellings)]
    index = json.loads(files["package.json"])
    assert index["files"] == {n: hashlib.sha256(files[n]).hexdigest() for n in index["files"]}

    check = (
        "import sys; sys.path.insert(0, 'src')\n"
        "import bankserve, bankserve.train.teacher\n"
        "from bankserve.data.prepare import load_split\n"
        "from bankserve.train.mlp import code_sha256\n"
        "print(bankserve.__file__, code_sha256(), "
        "*(len(load_split('data/processed', n).labels) for n in ('train', 'dev')))"
    )
    done = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", check],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert done.returncode == 0, done.stderr
    path, colab_code_hash, *rows = done.stdout.rsplit(maxsplit=3)
    assert (root / path).resolve() == (root / "src/bankserve/__init__.py").resolve()
    from bankserve.train.mlp import code_sha256

    assert colab_code_hash == code_sha256()
    assert rows == ["1309", "231"]


def test_notebook_unzips_over_an_older_package_without_keeping_its_files(processed, tmp_path, monkeypatch):
    package, root = tmp_path / "colab.zip", tmp_path / "content"
    make_colab_package(processed, package)
    stale = root / "src" / "bankserve" / "removed.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("")
    cells = json.loads((ROOT / NOTEBOOK).read_text("utf-8"))["cells"]
    source = next(s for s in ("".join(c["source"]) for c in cells) if "extractall" in s)
    assert source.count('Path("/content/bankserve")') == 1
    monkeypatch.setattr(sys, "path", sys.path[:])  # the cell puts the package on the path
    exec(source.replace('Path("/content/bankserve")', "TARGET"), {"PACKAGE": package, "TARGET": root})
    assert (root / "src" / "bankserve" / "contracts.py").exists() and not stale.exists()


def test_package_refuses_data_that_differs_from_the_manifest(processed, tmp_path):
    (processed / "dev.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="dev.jsonl does not match"):
        make_colab_package(processed, tmp_path / "colab.zip")


def test_notebook_is_clean_and_calls_functions_that_exist():
    notebook = json.loads((ROOT / NOTEBOOK).read_text("utf-8"))
    assert notebook["nbformat"] == 4
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert cells and all(c["outputs"] == [] and c["execution_count"] is None for c in cells)
    lines = "".join("".join(c["source"]) + "\n" for c in cells).splitlines()
    tree = ast.parse("\n".join(line for line in lines if not line.lstrip().startswith(("!", "%"))))

    imported = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "bankserve.train.teacher_bundle"
    ]
    assert imported and all(hasattr(teacher_bundle, a.name) for n in imported for a in n.names)
    used = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "teacher"
    }
    assert {"rehearse", "train", "export_bundle"} <= used
    assert all(hasattr(teacher, name) for name in used)
