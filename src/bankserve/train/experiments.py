"""Compare pruning and distillation with their controls on the dev split.

python -m bankserve.train.experiments
"""

import json
from pathlib import Path

import numpy as np

from bankserve.contracts import decide, needs_person, sha256_file, softmax
from bankserve.data.prepare import load_split
from bankserve.data.tfidf import Tfidf
from bankserve.runtime.export import _difference, export_run, run_batches
from bankserve.runtime.ort_backend import create_session
from bankserve.train.metrics import evaluate
from bankserve.train.mlp import FINE_TUNE_EPOCHS, _write_json, code_sha256, train

SEEDS = (42, 43, 44)
# Each pair answers one question on FP32 dev macro-F1, seed by seed.
PAIRS = (
    ("pruned", "ce"),
    ("pruned", "ce-continued"),
    ("pruned", "small96"),
    ("ce-continued", "ce"),
    ("small96", "ce"),
    ("kd", "ce"),
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def _ce_run(seed: int, processed_dir: Path, runs_dir: Path) -> Path:
    """Every variant and seed must come from the same code, so a CE run of other code is trained again."""
    run_dir = runs_dir / f"ce-s{seed}"
    if run_dir.exists() and _read_json(run_dir / "config.json")["code_sha256"] == code_sha256():
        return run_dir
    return train("ce", seed, processed_dir, runs_dir)


def _export(run_dir: Path, processed_dir: Path) -> dict:
    """The CE runs may already be exported, and another process may be serving from those files."""
    path = run_dir / "export_report.json"
    if path.exists():
        report = _read_json(path)
        files = {"checkpoint.pt": report["checkpoint_sha256"]}
        files |= {f"{f}.onnx": report[f]["sha256"] for f in ("fp32", "int8")}
        if all((run_dir / name).exists() and sha256_file(run_dir / name) == h for name, h in files.items()):
            return report
    return export_run(run_dir, processed_dir)


def _routing(logits: np.ndarray, labels: np.ndarray, threshold: float, review: np.ndarray) -> dict:
    kept = ~review & np.array(
        [decide(s, threshold) == "suggest" for s in softmax(logits).max(axis=1).tolist()]
    )
    correct = logits.argmax(axis=1) == labels
    return {
        "coverage": float(kept.mean()),
        "suggest_accuracy": float(correct[kept].mean()) if kept.any() else None,
    }


def _spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values), "per_seed": values}


def measure(run_dir: Path, ce_dir: Path, processed_dir: Path) -> dict:
    """Score both ONNX files one row at a time, against the CE FP32 model of the same seed."""
    report = _export(run_dir, processed_dir)
    dev = load_split(processed_dir, "dev")
    own, reference = (_read_json(d / "metrics.json")["threshold"]["threshold"] for d in (run_dir, ce_dir))
    vocab, idf = _read_json(run_dir / "vocab.json"), np.load(run_dir / "idf.npy", allow_pickle=False)
    features = Tfidf(vocab, idf).transform(dev.texts)
    review = np.array([needs_person(text) for text in dev.texts]) | ~features.any(axis=1)
    ce_logits = np.load(ce_dir / "dev_logits.npy", allow_pickle=False)
    result = {}
    for model_format in ("fp32", "int8"):
        logits = run_batches(create_session(run_dir / f"{model_format}.onnx"), features, 1)
        scores = evaluate(logits, dev.labels)
        change = _difference(logits, ce_logits, reference)
        rerouted = _difference(logits[~review], ce_logits[~review], reference)["route_changed"]
        parity = report[model_format]["parity_with_pytorch" if model_format == "fp32" else "parity_with_fp32"]
        result[model_format] = {
            "macro_f1": scores["macro_f1"],
            "accuracy": scores["accuracy"],
            "recall": scores["recall"],
            "own_threshold": {"threshold": own, **_routing(logits, dev.labels, own, review)},
            "ce_threshold": {
                "threshold": reference,
                **_routing(logits, dev.labels, reference, review),
                "route_changed_vs_ce": rerouted / len(dev.labels),
                "top1_changed_vs_ce": change["top1_changed"] / len(dev.labels),
            },
            "bytes": report[model_format]["bytes"],
            # Worst case over batch 1, 8, 32 and three row orders, with this model's own threshold.
            "parity": {
                key: max(r["vs_reference"][key] for r in parity["runs"])
                for key in ("max_abs_logit", "top1_changed", "route_changed")
            },
        }
    return result


def _recall_changes(variant: list[dict], ce: list[dict], support: list[int], labels: list[str]) -> dict:
    """FP32 recall minus CE recall, averaged over seeds. `support` is the dev rows of the class."""
    delta = np.array([v["fp32"]["recall"] for v in variant]) - [c["fp32"]["recall"] for c in ce]
    order = np.argsort(delta.mean(axis=0), kind="stable")

    def rows(indices):
        return [
            {
                "label": int(i),
                "name": labels[i],
                "support": support[i],
                "mean_change": float(delta[:, i].mean()),
                "per_seed": delta[:, i].tolist(),
            }
            for i in indices
        ]

    return {"most_lost": rows(order[:5]), "most_gained": rows(order[::-1][:5])}


def compare(
    processed_dir: Path,
    runs_dir: Path,
    out_path: Path,
    seeds: tuple[int, ...] = SEEDS,
    teacher_dir: Path = Path("private/teacher_bundle"),
) -> dict:
    """Train every variant but a CE run of the current code, export, score on dev and write one report."""
    processed_dir, runs_dir, out_path = Path(processed_dir), Path(runs_dir), Path(out_path)
    manifest = _read_json(processed_dir / "manifest.json")
    variants = ["ce", "ce-continued", "pruned", "small96"]
    has_teacher = (Path(teacher_dir) / "manifest.json").exists()
    if has_teacher:
        variants.append("kd")
    results = {variant: [] for variant in variants}
    for seed in seeds:
        ce_dir = _ce_run(seed, processed_dir, runs_dir)
        if _read_json(ce_dir / "config.json")["split_sha256"] != manifest["split_sha256"]:
            raise ValueError(f"{ce_dir.name} was trained on another split, train it again")
        for variant in variants:
            run_dir = ce_dir
            if variant != "ce":
                run_dir = train(variant, seed, processed_dir, runs_dir, teacher_dir=teacher_dir)
            entry = {"seed": seed, **measure(run_dir, ce_dir, processed_dir)}
            trained = _read_json(run_dir / "metrics.json")
            if "before_fine_tune" in trained:
                entry["before_fine_tune"] = trained["before_fine_tune"]
            if variant == "small96":
                # It picks its best epoch among more epochs than CE does. This is its score without them.
                first = [h["dev_macro_f1"] for h in trained["history"][:-FINE_TUNE_EPOCHS]]
                entry["macro_f1_without_extra_epochs"] = max(first)
            results[variant].append(entry)
            print(variant, seed, round(entry["fp32"]["macro_f1"], 4), round(entry["int8"]["macro_f1"], 4))

    labels = load_split(processed_dir, "dev").labels
    support = np.bincount(labels, minlength=len(manifest["labels"])).tolist()

    def f1(variant):
        return [r["fp32"]["macro_f1"] for r in results[variant]]

    report = {
        "split": "dev",
        "split_sha256": manifest["split_sha256"],
        "rows": len(labels),
        "seeds": list(seeds),
        "kd": "measured" if has_teacher else "blocked: the Colab teacher bundle does not exist yet",
        "summary": {
            variant: {
                model_format: {
                    "macro_f1": _spread([r[model_format]["macro_f1"] for r in rows]),
                    "accuracy": _spread([r[model_format]["accuracy"] for r in rows]),
                    "coverage": _spread([r[model_format]["own_threshold"]["coverage"] for r in rows]),
                    "coverage_at_ce_threshold": _spread(
                        [r[model_format]["ce_threshold"]["coverage"] for r in rows]
                    ),
                    "route_changed_vs_ce": _spread(
                        [r[model_format]["ce_threshold"]["route_changed_vs_ce"] for r in rows]
                    ),
                    "bytes": rows[0][model_format]["bytes"],
                }
                for model_format in ("fp32", "int8")
            }
            for variant, rows in results.items()
        },
        "macro_f1_change": {
            f"{a} - {b}": _spread([x - y for x, y in zip(f1(a), f1(b), strict=True)])
            for a, b in PAIRS
            if a in results
        },
        "small96_macro_f1_without_extra_epochs": _spread(
            [r["macro_f1_without_extra_epochs"] for r in results["small96"]]
        ),
        "recall_vs_ce": {
            variant: _recall_changes(rows, results["ce"], support, manifest["labels"])
            for variant, rows in results.items()
            if variant != "ce"
        },
        "runs": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, report)
    return report


if __name__ == "__main__":
    compare(Path("data/processed"), Path("artifacts/runs"), Path("artifacts/experiments/g4_dev.json"))
