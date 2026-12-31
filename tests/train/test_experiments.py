import json

import numpy as np
import pytest

from bankserve.contracts import N_LABELS, softmax
from bankserve.data import prepare as prepare_module
from bankserve.train import experiments, mlp
from bankserve.train.metrics import evaluate


def test_comparison_uses_paired_seeds_and_reports_kd_as_blocked(tmp_path, synthetic_rows, monkeypatch):
    source = {"train": synthetic_rows, "test": [(f"riêng {i}", f"out {i}", i) for i in range(N_LABELS)]}
    monkeypatch.setattr(prepare_module, "_fetch", lambda _, split: split)
    monkeypatch.setattr(prepare_module, "_read", lambda s: [(*r, f"nhãn_{r[2]}") for r in source[s]])
    processed, runs = tmp_path / "dữ liệu & processed", tmp_path / "runs"
    prepare_module.prepare(tmp_path, processed)
    (processed / "test.jsonl").unlink()  # nothing here may read the test split

    def needs_person(text):
        return sum(map(ord, text)) % 4 == 0

    monkeypatch.setattr(mlp, "needs_person", needs_person)
    monkeypatch.setattr(experiments, "needs_person", needs_person)
    ce = mlp.train("ce", 42, processed, runs, epochs=2)
    before = (ce / "checkpoint.pt").stat().st_mtime_ns

    def train(variant, *args, **options):
        run = mlp.train(variant, *args, **options)
        if variant == "small96":  # as if the extra epochs were the best ones
            path = run / "metrics.json"
            metrics = json.loads(path.read_text("utf-8"))
            for entry in metrics["history"][10:]:
                entry["dev_macro_f1"] = 2.0
            path.write_text(json.dumps(metrics), "utf-8")
        return run

    monkeypatch.setattr(experiments, "train", train)
    out = tmp_path / "experiments" / "report.json"
    experiments.compare(processed, runs, out, seeds=(42,), teacher_dir=tmp_path / "none")
    report = json.loads(out.read_text("utf-8"))
    assert (ce / "checkpoint.pt").stat().st_mtime_ns == before  # the CE run is a fixed reference
    assert set(report["runs"]) == {"ce", "ce-continued", "pruned", "small96"}
    assert report["kd"].startswith("blocked") and "kd - ce" not in report["macro_f1_change"]

    dev = prepare_module.load_split(processed, "dev")
    labels, review = dev.labels, np.array([needs_person(text) for text in dev.texts])
    assert 0 < review.sum() < len(review)
    f1 = {v: evaluate(np.load(runs / f"{v}-s42/dev_logits.npy"), labels)["macro_f1"] for v in report["runs"]}
    for variant, value in f1.items():
        assert report["summary"][variant]["fp32"]["macro_f1"]["mean"] == pytest.approx(value)
    change = report["macro_f1_change"]["pruned - small96"]["per_seed"]
    assert change == pytest.approx([f1["pruned"] - f1["small96"]])
    history = json.loads((runs / "small96-s42/metrics.json").read_text("utf-8"))["history"]
    assert len(history) == 13
    first = report["small96_macro_f1_without_extra_epochs"]["per_seed"]
    assert first == [max(h["dev_macro_f1"] for h in history[:10])]

    # A variant is routed with the CE threshold, which differs from its own.
    scores = {v: softmax(np.load(runs / f"{v}-s42/dev_logits.npy")).max(axis=1) for v in ("ce", "pruned")}
    row = report["runs"]["pruned"][0]["fp32"]
    threshold = json.loads((ce / "metrics.json").read_text("utf-8"))["threshold"]["threshold"]
    assert row["ce_threshold"]["threshold"] == threshold != row["own_threshold"]["threshold"]
    routed = {v: s >= threshold for v, s in scores.items()}
    assert (
        row["ce_threshold"]["coverage"]
        == (routed["pruned"] & ~review).mean()
        != row["own_threshold"]["coverage"]
    )
    assert row["ce_threshold"]["route_changed_vs_ce"] == ((routed["ce"] != routed["pruned"]) & ~review).mean()

    ce_row = report["runs"]["ce"][0]["fp32"]
    chosen = json.loads((ce / "metrics.json").read_text("utf-8"))["threshold"]
    assert ce_row["own_threshold"]["coverage"] == chosen["coverage"]
    assert ce_row["ce_threshold"]["route_changed_vs_ce"] == 0
    assert ce_row["own_threshold"]["coverage"] == ce_row["ce_threshold"]["coverage"]
    summary = report["summary"]
    assert summary["pruned"]["fp32"]["bytes"] == summary["small96"]["fp32"]["bytes"]
    assert summary["pruned"]["int8"]["bytes"] < summary["pruned"]["fp32"]["bytes"]
    assert summary["pruned"]["fp32"]["bytes"] < summary["ce"]["fp32"]["bytes"]


def test_ce_run_of_other_code_is_trained_again(tmp_path, monkeypatch):
    for seed, code in ((42, mlp.code_sha256()), (43, "older")):
        (tmp_path / f"ce-s{seed}").mkdir()
        (tmp_path / f"ce-s{seed}" / "config.json").write_text(json.dumps({"code_sha256": code}))
    trained = []
    monkeypatch.setattr(experiments, "train", lambda variant, seed, *_: trained.append((variant, seed)))
    for seed in (42, 43, 44):
        experiments._ce_run(seed, tmp_path, tmp_path)
    assert trained == [("ce", 43), ("ce", 44)]


def test_recall_changes_are_averaged_over_seeds_with_support():
    def run(**recall):
        values = [0.5] * N_LABELS
        for label, value in recall.items():
            values[int(label[1:])] = value
        return {"fp32": {"recall": values}}

    support = list(range(N_LABELS))
    names = [f"nhãn_{i}" for i in range(N_LABELS)]
    changes = experiments._recall_changes([run(c3=1.0, c9=0.0), run(c3=0.7)], [run(), run()], support, names)
    top, bottom = changes["most_gained"][0], changes["most_lost"][0]
    assert (top["label"], top["name"], top["support"]) == (3, "nhãn_3", 3)
    assert top["mean_change"] == pytest.approx(0.35) and top["per_seed"] == pytest.approx([0.5, 0.2])
    assert bottom["label"] == 9 and bottom["mean_change"] == pytest.approx(-0.25)
