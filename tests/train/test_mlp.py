import json

import numpy as np
import pytest
import torch

from bankserve.contracts import N_LABELS, normalize, sha256_file
from bankserve.data.prepare import load_split
from bankserve.data.tfidf import Tfidf, fit_tfidf
from bankserve.train import mlp
from bankserve.train.teacher_bundle import write_teacher_bundle


@pytest.fixture
def processed(tmp_path, synthetic_rows):
    """Four train rows and one dev row per label. There is no test split to read."""
    out = tmp_path / "dữ liệu & processed"
    out.mkdir()
    splits = {}
    for name, wanted in {"train": range(4), "dev": [4]}.items():
        rows = [r for i, r in enumerate(synthetic_rows) if i % 20 in wanted]
        path = out / f"{name}.jsonl"
        lines = [
            {"sample_id": f"{name}:{i}", "text": normalize(vi), "raw_text": vi, "label": label}
            for i, (vi, _, label) in enumerate(rows)
        ]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), "utf-8", newline="\n")
        ids = [line["sample_id"] for line in lines]
        splits[name] = {"jsonl_sha256": sha256_file(path), "sample_id": ids}
    labels = [f"nhãn_{i}" for i in range(N_LABELS)]
    manifest = {"labels": labels, "splits": splits, "split_sha256": "synthetic"}
    (out / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    return out


def read(run, name):
    return json.loads((run / name).read_text("utf-8"))


def test_run_round_trips_and_fits_on_train_only(processed, tmp_path):
    run = mlp.train("ce", 42, processed, tmp_path / "runs & kết quả", epochs=3)
    assert run.name == "ce-s42"
    assert {p.name for p in run.iterdir()} == {
        "checkpoint.pt",
        "vocab.json",
        "idf.npy",
        "labels.json",
        "config.json",
        "metrics.json",
        "dev_logits.npy",
    }
    vocab, metrics, config = (read(run, f"{n}.json") for n in ("vocab", "metrics", "config"))
    assert "số3" in vocab and "số4" not in vocab  # "số4" occurs only in dev
    np.testing.assert_array_equal(
        np.load(run / "idf.npy"), fit_tfidf(load_split(processed, "train").texts)[1]
    )

    model = mlp.load_model(run)
    assert not model.training
    dev = load_split(processed, "dev")
    features = Tfidf(vocab, np.load(run / "idf.npy")).transform(dev.texts)
    saved = np.load(run / "dev_logits.npy")
    assert saved.dtype == np.float32 and saved.shape == (N_LABELS, N_LABELS)
    np.testing.assert_array_equal(mlp.predict(model, torch.from_numpy(features)), saved)

    scores = [h["dev_macro_f1"] for h in metrics["history"]]
    assert len(scores) == 3
    assert metrics["dev"]["macro_f1"] == max(scores) == scores[metrics["best_epoch"] - 1]
    assert 0 <= metrics["threshold"]["coverage"] <= 1
    assert (config["hidden"], config["seed"], config["split_sha256"]) == (128, 42, "synthetic")
    assert config["code_sha256"] == mlp.code_sha256()
    assert read(run, "labels.json")[5] == "nhãn_5"


def test_fit_restores_the_best_epoch_not_the_last():
    model = mlp.build_model(hidden=4)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    weights = iter([1, -1000, -1000])  # one batch per epoch: learn label 3, then unlearn it

    def loss_fn(logits, rows):
        return next(weights) * torch.nn.functional.cross_entropy(logits, torch.full((len(rows),), 3))

    zeros = torch.zeros(8, mlp.N_FEATURES)
    best, history = mlp.fit(model, loss_fn, zeros, zeros[:2], np.array([3, 3]), seed=0, epochs=3)
    assert best == 1
    assert history[-1]["dev_accuracy"] == 0
    assert mlp.predict(model, zeros[:2]).argmax(1).tolist() == [3, 3]


def test_fit_selects_by_macro_f1_not_by_accuracy(monkeypatch):
    labels = np.array([0] * 8 + [1, 2])
    # Always the common class: accuracy 0.8. Half of it, and both rare classes: accuracy 0.6, higher macro-F1.
    common, rare = (np.eye(N_LABELS, dtype=np.float32)[p] for p in ([0] * 10, [0] * 4 + [3] * 4 + [1, 2]))
    outputs = iter([common, rare, common])
    monkeypatch.setattr(mlp, "predict", lambda *_: next(outputs))
    zeros = torch.zeros(1, mlp.N_FEATURES)
    model = mlp.build_model(hidden=2)
    best, history = mlp.fit(model, lambda logits, _: logits.sum(), zeros, zeros, labels, seed=0, epochs=3)
    assert [h["dev_accuracy"] for h in history] == pytest.approx([0.8, 0.6, 0.8])
    assert best == 2


def test_dev_rows_never_reach_the_weights(processed, tmp_path):
    def weights(name):
        # One epoch, because dev may choose between epochs.
        run = mlp.train("ce", 42, processed, tmp_path / name, epochs=1)
        return mlp.load_model(run).state_dict() | {"idf": torch.from_numpy(np.load(run / "idf.npy"))}

    before = weights("a")
    path = processed / "dev.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    changed = [r | {"text": f"khác {r['label']}", "label": (r["label"] + 1) % N_LABELS} for r in rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in changed), "utf-8", newline="\n")
    manifest = json.loads((processed / "manifest.json").read_text("utf-8"))
    manifest["splits"]["dev"]["jsonl_sha256"] = sha256_file(path)
    (processed / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    after = weights("b")
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_same_seed_gives_same_weights(processed, tmp_path):
    a, b, other = (
        mlp.load_model(mlp.train("ce", seed, processed, tmp_path / name, epochs=2)).state_dict()
        for seed, name in ((42, "a"), (42, "b"), (43, "a"))
    )
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["0.weight"], other["0.weight"])


def test_failed_write_keeps_the_previous_run_and_a_retrain_replaces_it(processed, tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    run = mlp.train("ce", 42, processed, runs, epochs=1)
    (run / "stale.txt").write_text("x")

    with monkeypatch.context() as m:
        m.setattr(mlp, "_write_json", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            mlp.train("ce", 42, processed, runs, epochs=1)
    assert (run / "stale.txt").exists()
    assert [p.name for p in runs.iterdir()] == ["ce-s42"]

    mlp.train("ce", 42, processed, runs, epochs=1)
    assert not (run / "stale.txt").exists()
    assert [p.name for p in runs.iterdir()] == ["ce-s42"]


def test_unknown_variant_is_rejected(processed, tmp_path):
    with pytest.raises(ValueError, match="unknown variant"):
        mlp.train("typo", 42, processed, tmp_path / "runs")


def test_pruned_network_equals_the_original_with_the_weak_neurons_silenced():
    torch.manual_seed(0)
    model = mlp.build_model(hidden=8).eval()
    weak = [1, 4, 6]
    with torch.no_grad():
        model[0].weight[weak] *= 0.01
        model[0].weight[1, 0] = 5  # smallest L1 norms still, but the largest L2 norm
        model[0].bias.fill_(0.5)  # ReLU passes, so a wrong row or a forgotten bias shows in the logits
    features = torch.rand(5, mlp.N_FEATURES)
    small = mlp.prune(model, 5).eval()
    assert small[0].weight.shape == (5, mlp.N_FEATURES) and small[3].weight.shape == (N_LABELS, 5)
    full = mlp.predict(model, features)
    with torch.no_grad():
        model[0].weight[weak] = 0
        model[0].bias[weak] = 0
    np.testing.assert_allclose(mlp.predict(small, features), mlp.predict(model, features), atol=1e-5)
    assert np.abs(full - mlp.predict(small, features)).max() > 1e-3


def test_kd_loss_matches_hand_computed_value():
    ln3 = float(np.log(3))
    # At T=2 the student gives (1/4, 3/4) in both rows. Its plain softmax is (1/10, 9/10).
    student = torch.tensor([[0.0, 2 * ln3], [0.0, 2 * ln3]])
    teacher = torch.tensor([[0.0, 0.0], [0.0, 2 * ln3]])  # (1/2, 1/2), then equal to the student
    kl = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
    ce = -(np.log(0.9) + np.log(0.1)) / 2
    loss = mlp.kd_loss(student, teacher, torch.tensor([1, 0]))
    assert loss.item() == pytest.approx(0.5 * ce + 0.5 * 4 * kl / 2, rel=1e-6)


def write_teacher(processed, out, order):
    manifest = json.loads((processed / "manifest.json").read_text("utf-8"))
    ids = manifest["splits"]["train"]["sample_id"]
    logits = np.random.default_rng(0).normal(size=(len(ids), N_LABELS)).astype(np.float32)
    parts = [ids[i] for i in order], logits[order], manifest["labels"], {}
    write_teacher_bundle(out, *parts, manifest["split_sha256"], "code")


def test_kd_joins_teacher_rows_by_id(processed, tmp_path):
    rows = 4 * N_LABELS
    write_teacher(processed, tmp_path / "a", np.arange(rows))
    write_teacher(processed, tmp_path / "b", np.random.default_rng(1).permutation(rows))
    a, b = (
        mlp.train("kd", 42, processed, tmp_path / f"runs-{n}", epochs=1, teacher_dir=tmp_path / n)
        for n in ("a", "b")
    )
    states = [mlp.load_model(run).state_dict() for run in (a, b)]
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    ce = mlp.load_model(mlp.train("ce", 42, processed, tmp_path / "runs", epochs=1)).state_dict()
    assert not torch.equal(ce["0.weight"], states[0]["0.weight"])
    assert read(a, "config.json")["distillation"]["alpha"] == 0.5


def test_kd_with_no_teacher_weight_is_exactly_ce(processed, tmp_path, monkeypatch):
    write_teacher(processed, tmp_path / "teacher", np.arange(4 * N_LABELS))
    monkeypatch.setattr(mlp, "ALPHA", 0.0)
    kd = mlp.train("kd", 42, processed, tmp_path / "runs", epochs=2, teacher_dir=tmp_path / "teacher")
    ce = mlp.train("ce", 42, processed, tmp_path / "runs", epochs=2)
    np.testing.assert_array_equal(np.load(kd / "dev_logits.npy"), np.load(ce / "dev_logits.npy"))
    assert read(kd, "metrics.json")["history"] == read(ce, "metrics.json")["history"]


def test_fine_tuned_variants_start_from_the_ce_run_of_the_same_seed(processed, tmp_path):
    runs = tmp_path / "runs"
    with pytest.raises(FileNotFoundError):
        mlp.train("pruned", 42, processed, runs)
    ce = mlp.train("ce", 42, processed, runs, epochs=1)
    for variant, hidden in (("pruned", 96), ("ce-continued", 128)):
        run = mlp.train(variant, 42, processed, runs)
        config, metrics = read(run, "config.json"), read(run, "metrics.json")
        assert run.name == f"{variant}-s42" and mlp.load_model(run)[0].out_features == hidden
        assert (config["hidden"], config["epochs"]) == (hidden, mlp.FINE_TUNE_EPOCHS)
        assert config["learning_rate"] == mlp.FINE_TUNE_LEARNING_RATE
        assert config["parent"]["checkpoint_sha256"] == sha256_file(ce / "checkpoint.pt")
    assert metrics["before_fine_tune"]["macro_f1"] == read(ce, "metrics.json")["dev"]["macro_f1"]
    small = mlp.train("small96", 42, processed, runs, epochs=1)
    assert mlp.load_model(small)[0].out_features == 96
    assert len(read(small, "metrics.json")["history"]) == 1 + mlp.FINE_TUNE_EPOCHS

    config = read(ce, "config.json")
    for key, message in (("split_sha256", "another split"), ("code_sha256", "other code")):
        (ce / "config.json").write_text(json.dumps(config | {key: "other"}), "utf-8")
        for variant in ("pruned", "ce-continued"):
            with pytest.raises(ValueError, match=message):
                mlp.train(variant, 42, processed, runs)


def test_code_sha256_covers_only_contracts_data_and_train(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    import bankserve

    copy = tmp_path / "bankserve"
    shutil.copytree(Path(bankserve.__file__).parent, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(bankserve, "__file__", str(copy / "__init__.py"))
    baseline = mlp.code_sha256()

    for ignored in ("cli.py", "api/app.py", "release/deploy.py", "runtime/triton_backend.py"):
        path = copy / ignored
        path.write_text(path.read_text("utf-8") + "\n# serving edit\n", "utf-8")
    assert mlp.code_sha256() == baseline

    for tracked in ("contracts.py", "data/tfidf.py", "train/mlp.py"):
        path = copy / tracked
        original = path.read_text("utf-8")
        path.write_text(original + "\n# training edit\n", "utf-8")
        assert mlp.code_sha256() != baseline
        path.write_text(original, "utf-8")
        assert mlp.code_sha256() == baseline
