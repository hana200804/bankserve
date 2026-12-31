"""The training loop with a tiny stand-in for XLM-R, so no test needs transformers or the network."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from bankserve.contracts import N_LABELS, sha256_file
from bankserve.data import prepare as prepare_module
from bankserve.data.prepare import load_split
from bankserve.train import teacher
from bankserve.train.teacher_bundle import load_teacher_logits


class Tokenizer:
    pad_token_id = 1

    def __call__(self, texts, truncation=False, max_length=None):
        rows = [[0, *(3 + sum(map(ord, w)) % 500 for w in t.split()), 2] for t in texts]
        return {"input_ids": [r[: max_length - 1] + [2] if truncation else r for r in rows]}


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.drop, self.head = nn.Embedding(503, 16), nn.Dropout(0.3), nn.Linear(16, N_LABELS)

    def forward(self, input_ids, attention_mask):
        mask = attention_mask[..., None]
        pooled = (self.embed(input_ids) * mask).sum(1) / mask.sum(1)
        return SimpleNamespace(logits=self.head(self.drop(pooled)))


@pytest.fixture
def processed(tmp_path, synthetic_rows, monkeypatch):
    source = {"train": synthetic_rows, "test": [(f"riêng {i}", f"held out {i}", i) for i in range(N_LABELS)]}
    monkeypatch.setattr(prepare_module, "_fetch", lambda _, split: split)
    monkeypatch.setattr(prepare_module, "_read", lambda s: [(*r, f"nhãn_{r[2]}") for r in source[s]])
    out = tmp_path / "dữ liệu & processed"
    prepare_module.prepare(tmp_path, out)
    (out / "test.jsonl").unlink()  # the package has no test split, so nothing here may read it
    monkeypatch.setattr(teacher, "load_tokenizer", Tokenizer)
    monkeypatch.setattr(teacher, "load_model", Model)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="0"))
    monkeypatch.setattr(teacher, "_device", lambda: "cpu")
    return out


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_a_run_lost_in_mid_epoch_resumes_to_the_same_result(processed, tmp_path, monkeypatch, precision):
    monkeypatch.setattr(teacher, "_precision", lambda _: precision)  # fp16 is what turns the scaler on
    report = teacher.rehearse(processed, tmp_path / "work")
    assert report == {"resumed_from": [2, 2], "sessions": 2, "noise": 0.0, "resume_difference": 0.0}
    full, resumed = (teacher._load(tmp_path / "work" / n / "latest.pt") for n in ("full", "resumed"))
    assert all(torch.equal(full["model"][k], resumed["model"][k]) for k in full["model"])
    assert full["progress"]["history"] == resumed["progress"]["history"]
    assert full["scheduler"] == resumed["scheduler"]
    assert full["scaler"] == resumed["scaler"] and bool(full["scaler"]) == (precision == "fp16")


def test_dev_rows_never_reach_the_weights(processed, tmp_path):
    def weights(name):
        teacher.train(processed, tmp_path / name, limit=32, epochs=1)
        return teacher._load(tmp_path / name / "latest.pt")["model"]

    before = weights("a")
    path = processed / "dev.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    changed = [r | {"raw_text": f"khác {r['label']}", "label": (r["label"] + 1) % N_LABELS} for r in rows]
    path.write_text("".join(json.dumps(r) + "\n" for r in changed), "utf-8", newline="\n")
    manifest = json.loads((processed / "manifest.json").read_text("utf-8"))
    manifest["splits"]["dev"]["jsonl_sha256"] = sha256_file(path)
    (processed / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    after = weights("b")
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_a_short_batch_has_the_mean_loss_of_its_own_rows(processed, tmp_path, monkeypatch):
    clip, bias_grads = nn.utils.clip_grad_norm_, []

    def record(parameters, max_norm):
        parameters = list(parameters)
        bias_grads.append(parameters[-1].grad.clone())
        return clip(parameters, max_norm)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", record)
    progress = teacher.train(processed, tmp_path / "work", limit=1, epochs=1)  # 1 row in a batch of 32
    # For one row, the output bias of its label has gradient p - 1, and the loss is -log(p).
    expected = np.exp(-progress["history"][0]["train_loss"]) - 1
    assert bias_grads[0].min().item() == pytest.approx(expected, rel=1e-5)


def test_rehearsal_notices_a_resume_that_loses_the_dropout_state(processed, tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "_set_rng_state", lambda _: None)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        teacher.rehearse(processed, tmp_path / "work")


def test_checkpoint_of_another_configuration_or_split_is_refused(processed, tmp_path):
    teacher.train(processed, tmp_path / "work", limit=32, epochs=1)
    with pytest.raises(ValueError, match="different micro_batch, accumulate,"):
        teacher.train(processed, tmp_path / "work", limit=32, epochs=1, micro_batch=4, accumulate=8)
    path = processed / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {"split_sha256": "other"}), "utf-8")
    with pytest.raises(ValueError, match="different split_sha256,"):
        teacher.train(processed, tmp_path / "work", limit=32, epochs=1)
    with pytest.raises(ValueError, match="another split"):
        teacher.export_bundle(processed, tmp_path / "work", tmp_path / "bundle")


def test_checkpoint_survives_a_stop_between_the_two_renames(tmp_path):
    path = tmp_path / "latest.pt"
    teacher._save(path, {"n": 1})
    teacher._save(path, {"n": 2})
    assert [p.name for p in tmp_path.iterdir()] == ["latest.pt"]
    path.rename(tmp_path / "latest.old")
    assert teacher._load(path) == {"n": 2}


def test_export_holds_the_best_epoch_for_every_train_row(processed, tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "LEARNING_RATE", 0.05)
    monkeypatch.setattr(teacher, "MAX_TOKENS", 6)  # the synthetic texts have 6 words and 2 special tokens
    progress = teacher.train(processed, tmp_path / "work", epochs=2)
    metrics = teacher.export_bundle(processed, tmp_path / "work", tmp_path / "bundle")
    assert metrics["dev"]["macro_f1"] == progress["best_macro_f1"]
    assert metrics["dev"]["macro_f1"] == max(h["dev_macro_f1"] for h in progress["history"])
    assert metrics["truncation"]["train"]["rate"] == 1.0

    train = load_split(processed, "train")
    logits = load_teacher_logits(tmp_path / "bundle", processed)
    assert logits.dtype == np.float32 and logits.shape == (len(train.labels), N_LABELS)
    model = Model()
    model.load_state_dict(teacher._load(tmp_path / "work" / "best.pt")["model"])
    encoded, _ = teacher.encode(Tokenizer(), train.raw_texts[-1:])
    np.testing.assert_allclose(teacher.predict(model, encoded, 1, "cpu")[0], logits[-1], atol=1e-5)


def test_an_unfinished_or_rehearsal_run_is_not_accepted_as_the_teacher(processed, tmp_path):
    teacher.train(processed, tmp_path / "work", limit=32, epochs=2, stop_after=2)  # one step per epoch
    with pytest.raises(ValueError, match="only 1 of 2 epochs"):
        teacher.export_bundle(processed, tmp_path / "work", tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
    teacher.train(processed, tmp_path / "work", limit=32, epochs=2)
    teacher.export_bundle(processed, tmp_path / "work", tmp_path / "bundle")
    with pytest.raises(ValueError, match="exactly once"):
        load_teacher_logits(tmp_path / "bundle", processed)
