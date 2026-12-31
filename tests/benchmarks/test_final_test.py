import json

import pytest

from bankserve.contracts import N_LABELS, BundleError, load_bundle, sha256_file, write_manifest
from benchmarks import final_test


@pytest.fixture
def final(tmp_path, make_bundle):
    path = make_bundle().path
    write_manifest(path, model_format="fp32", source={"variant": "ce", "split_sha256": "s"})
    ce, chosen = load_bundle(path), make_bundle("chosen")
    splits = {
        "train": [(f"nhãn{i}", i) for i in range(N_LABELS)],
        "dev": [("thẻ", 0)],
        # right, wrong, no known word, right but a denial
        "test": [("thẻ", 0), ("tiền", 0), ("lạ", 5), ("không bị thẻ", 0)],
    }
    manifest = {"labels": ce.labels, "split_sha256": "s", "splits": {}}
    for name, rows in splits.items():
        path = tmp_path / f"{name}.jsonl"
        lines = [
            {"sample_id": f"{name}:{i}", "text": t, "raw_text": t, "label": y}
            for i, (t, y) in enumerate(rows)
        ]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), "utf-8")
        manifest["splits"][name] = {"jsonl_sha256": sha256_file(path)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    argv = [f"ce={ce.path}@{ce.sha256}", f"chosen={chosen.path}@{chosen.sha256}"]
    return argv, manifest, tmp_path / "final" / "test.json"


def test_scores_both_bundles_once(tmp_path, final):
    argv, _, out = final
    assert final_test.main(argv, tmp_path, out) == 0
    models = json.loads(out.read_text("utf-8"))["models"]
    assert set(models) == {"linear_svc", "ce", "chosen"} and models["linear_svc"]["rows"] == 4
    ce = models["ce"]
    assert (ce["accuracy"], ce["coverage"], ce["suggest_accuracy"]) == pytest.approx((2 / 4, 2 / 4, 1 / 2))
    assert (ce["suggested_correct"], ce["suggested"]) == (1, 2)
    with pytest.raises(FileExistsError):
        final_test.main(argv, tmp_path, out)


def test_a_problem_found_early_does_not_use_up_the_attempt(tmp_path, final, monkeypatch):
    argv, manifest, out = final

    def refused(error, argv=argv, match=None):
        with pytest.raises(error, match=match):
            final_test.main(argv, tmp_path, out)
        assert not out.parent.exists()

    refused(SystemExit, argv[:1])
    refused(ValueError, [argv[1].replace("chosen=", "ce="), argv[0].replace("ce=", "chosen=")], "CE FP32")
    refused(BundleError, [f"{argv[0][:-64]}{'0' * 64}", argv[1]])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest | {"split_sha256": "other"}), "utf-8")
    refused(ValueError, match="another split")
    path.write_text(json.dumps(manifest), "utf-8")

    with monkeypatch.context() as m:  # fails on dev, before the test split is touched
        m.setattr(final_test, "evaluate", lambda *_: 1 / 0)
        refused(ZeroDivisionError)
    test = tmp_path / "test.jsonl"
    content = test.read_bytes()
    test.write_bytes(content + b"\n")
    refused(ValueError, match="differs from the manifest")
    test.write_bytes(content)
    assert final_test.main(argv, tmp_path, out) == 0


def test_an_interrupted_attempt_leaves_no_report_and_still_counts(tmp_path, final, monkeypatch):
    argv, _, out = final
    with monkeypatch.context() as m:
        m.setattr(final_test, "write_atomic", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            final_test.main(argv, tmp_path, out)
    assert not out.exists()
    with pytest.raises(FileExistsError):
        final_test.main(argv, tmp_path, out)
