"""Score the frozen bundles and the LinearSVC baseline on the test split, once.

The whole computation runs on dev first, so a broken input or bundle cannot use up the only attempt.
python -m benchmarks.final_test ce=releases/1/bundle@<sha256> chosen=releases/3/bundle@<sha256>
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.svm import LinearSVC

from bankserve.contracts import N_FEATURES, SEED, decide, load_bundle, needs_person, sha256_file, softmax
from bankserve.data.prepare import Split, load_split
from bankserve.data.tfidf import Tfidf, fit_tfidf
from bankserve.release._local import write_atomic
from bankserve.runtime.export import run_batches
from bankserve.runtime.ort_backend import create_session
from bankserve.train.metrics import evaluate
from benchmarks.environment import ROOT


def _score(split: Split, tfidf: Tfidf, svc: LinearSVC, bundles: dict) -> dict:
    review = np.array([needs_person(text) for text in split.texts])
    scores = svc.decision_function(tfidf.transform(split.texts)).astype(np.float32)
    result = {"linear_svc": evaluate(scores, split.labels)}
    for name, (bundle, session) in bundles.items():
        features = Tfidf(bundle.vocab, bundle.idf).transform(split.texts)
        logits = run_batches(session, features, 1)
        suggested = [decide(s, bundle.threshold) == "suggest" for s in softmax(logits).max(axis=1).tolist()]
        # The rules and an empty vector send a request to a person whatever its score is, as in the API.
        kept = ~review & features.any(axis=1) & np.array(suggested)
        correct = logits.argmax(axis=1) == split.labels
        result[name] = evaluate(logits, split.labels) | {
            "bundle_sha256": bundle.sha256,
            "model_format": bundle.manifest["model_format"],
            "threshold": bundle.threshold,
            "suggested": int(kept.sum()),
            "suggested_correct": int(correct[kept].sum()),
            "coverage": float(kept.mean()),
            "suggest_accuracy": float(correct[kept].mean()) if kept.any() else None,
        }
    return result


def main(
    argv: list[str] | None = None,
    processed: Path = ROOT / "data/processed",
    out: Path = ROOT / "artifacts/final/test.json",
) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("bundles", nargs=2, metavar="NAME=DIRECTORY@SHA256", help="ce and chosen")
    args = parser.parse_args(argv)
    manifest = json.loads((processed / "manifest.json").read_text("utf-8"))
    bundles = {}
    for text in args.bundles:
        name, _, rest = text.partition("=")
        directory, _, sha256 = rest.rpartition("@")
        if name not in ("ce", "chosen") or name in bundles or not (directory and sha256):
            parser.error(f"expected ce=DIRECTORY@SHA256 and chosen=DIRECTORY@SHA256, got {text!r}")
        bundle = load_bundle(Path(directory), expected_sha256=sha256)
        if bundle.labels != manifest["labels"]:
            raise ValueError(f"{name} has another label order than the split")
        if bundle.manifest["source"].get("split_sha256") != manifest["split_sha256"]:
            raise ValueError(f"{name} was trained on another split")
        source = bundle.manifest["source"].get("variant"), bundle.manifest["model_format"]
        if name == "ce" and source != ("ce", "fp32"):
            raise ValueError(f"ce must be the CE FP32 control, got {source}")
        bundles[name] = bundle, create_session(bundle.model_path)
    train = load_split(processed, "train")
    tfidf = Tfidf(*fit_tfidf(train.texts))
    svc = LinearSVC(random_state=SEED).fit(csr_matrix(tfidf.transform(train.texts)), train.labels)

    _score(load_split(processed, "dev"), tfidf, svc, bundles)
    for _, session in bundles.values():
        run_batches(session, np.zeros((1, N_FEATURES), np.float32), 1)  # dev has no empty vector
    if sha256_file(processed / "test.jsonl") != manifest["splits"]["test"]["jsonl_sha256"]:
        raise ValueError("test.jsonl differs from the manifest")

    out.parent.mkdir(parents=True, exist_ok=True)
    # Claimed before the test split is read, so a second attempt fails even if this one is interrupted.
    out.with_suffix(".started").open("x").close()
    result = _score(load_split(processed, "test"), tfidf, svc, bundles)
    report = {"at": datetime.now(UTC).isoformat(), "split_sha256": manifest["split_sha256"], "models": result}
    write_atomic(out, json.dumps(report, indent=2).encode("utf-8"))
    for name, r in result.items():
        extra = f", coverage {r['coverage']:.4f}" if "coverage" in r else ""
        print(f"{name}: macro-F1 {r['macro_f1']:.4f}, accuracy {r['accuracy']:.4f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
