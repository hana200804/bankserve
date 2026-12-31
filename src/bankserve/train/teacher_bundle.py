"""What travels between the laptop and Colab: the code and data package out, the teacher logits back."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

import bankserve
from bankserve.contracts import N_LABELS, sha256_file

BACKBONE = "FacebookAI/xlm-roberta-base"
BACKBONE_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"  # tokenizer and weights
TEACHER_FILES = ("train_logits.npz", "labels.json", "metrics.json")
NOTEBOOK = "notebooks/01_teacher_colab.ipynb"


def _read_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")


def write_teacher_bundle(
    out_dir: Path,
    sample_ids: list[str],
    logits: np.ndarray,
    labels: list[str],
    metrics: dict,
    split_sha256: str,
    code_sha256: str,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # np.array(list[str]) is a unicode dtype; an object array could only be read back with pickle.
    np.savez(out_dir / "train_logits.npz", sample_id=np.array(sample_ids), logits=logits)
    _write_json(out_dir / "labels.json", labels)
    _write_json(out_dir / "metrics.json", metrics)
    # Written last, so an interrupted export leaves a bundle that does not load.
    _write_json(
        out_dir / "manifest.json",
        {
            "schema": 1,
            "backbone": BACKBONE,
            "revision": BACKBONE_REVISION,
            "code_sha256": code_sha256,
            "split_sha256": split_sha256,
            "files": {name: sha256_file(out_dir / name) for name in TEACHER_FILES},
        },
    )


def load_teacher_logits(bundle_dir: Path, processed_dir: Path) -> np.ndarray:
    """float32[train rows, 77] before softmax, joined by sample_id into the order of the train split."""
    bundle_dir = Path(bundle_dir)
    manifest = _read_json(bundle_dir / "manifest.json")
    data = _read_json(Path(processed_dir) / "manifest.json")
    if manifest["schema"] != 1 or set(manifest["files"]) != set(TEACHER_FILES):
        raise ValueError("unsupported teacher bundle manifest")
    for name, want in manifest["files"].items():
        if sha256_file(bundle_dir / name) != want:
            raise ValueError(f"checksum mismatch: {name}")
    if (manifest["backbone"], manifest["revision"]) != (BACKBONE, BACKBONE_REVISION):
        raise ValueError("teacher bundle comes from another backbone")
    if manifest["split_sha256"] != data["split_sha256"]:
        raise ValueError("teacher bundle was trained on another split")
    if _read_json(bundle_dir / "labels.json") != data["labels"]:
        raise ValueError("teacher bundle has another label order")

    with np.load(bundle_dir / "train_logits.npz", allow_pickle=False) as arrays:
        sample_ids, logits = arrays["sample_id"], arrays["logits"]
    if logits.dtype != np.float32 or logits.shape != (len(sample_ids), N_LABELS):
        raise ValueError(f"teacher logits must be float32[N, {N_LABELS}], got {logits.dtype}{logits.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("teacher logits must be finite")
    wanted = data["splits"]["train"]["sample_id"]
    row_of = {sample_id: row for row, sample_id in enumerate(sample_ids.tolist())}
    if len(row_of) != len(sample_ids) or row_of.keys() != set(wanted):
        raise ValueError("teacher bundle must hold every train sample_id exactly once")
    return logits[[row_of[sample_id] for sample_id in wanted]]


def make_colab_package(processed_dir: Path, out_zip: Path) -> dict:
    """Code, notebook, train and dev. The test text stays on the laptop."""
    processed_dir, out_zip = Path(processed_dir), Path(out_zip)
    package = Path(bankserve.__file__).parent
    manifest = _read_json(processed_dir / "manifest.json")
    files = {f"src/bankserve/{p.relative_to(package).as_posix()}": p for p in package.rglob("*.py")}
    files[NOTEBOOK] = package.parents[1] / NOTEBOOK
    for name in ("manifest.json", "train.jsonl", "dev.jsonl"):
        files[f"data/processed/{name}"] = processed_dir / name
    content = {name: path.read_bytes() for name, path in sorted(files.items())}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in content.items()}
    for split in ("train", "dev"):
        if hashes[f"data/processed/{split}.jsonl"] != manifest["splits"][split]["jsonl_sha256"]:
            raise ValueError(f"{split}.jsonl does not match manifest.json, run prepare again")

    index = {"split_sha256": manifest["split_sha256"], "files": hashes}
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("package.json", json.dumps(index, indent=2))
        for name, data in content.items():
            z.writestr(name, data)
    return {"path": str(out_zip), "sha256": sha256_file(out_zip), **index}
