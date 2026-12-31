"""Time the model and the preprocessing alone, on ready inputs, in one process with one thread.

python -m benchmarks.micro --run artifacts/runs/ce-s42 --seconds 0.5

These numbers come from the host's Python, not from the Linux images, so compare them only with each other.
"""

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from itertools import cycle
from pathlib import Path

import numpy as np

from bankserve.contracts import TOKEN_PATTERN, normalize, softmax
from bankserve.data.prepare import load_split
from bankserve.data.tfidf import Tfidf
from bankserve.runtime.ort_backend import create_session
from benchmarks.bench import write_csv
from benchmarks.environment import ROOT, describe, host_cpu_busy
from benchmarks.load import percentile


def timed(call, inputs: list, seconds: float) -> list[float]:
    """Microseconds of each call, after a short warm-up."""
    source, samples = cycle(inputs), []
    for _ in range(20):
        call(next(source))
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        x = next(source)
        start = time.perf_counter_ns()
        call(x)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return samples


def sklearn_transform(vocab: dict[str, int], idf: np.ndarray):
    """The reference preprocessing: the fitted scikit-learn vectorizer, rebuilt from the served files."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, lowercase=False, token_pattern=TOKEN_PATTERN,
        dtype=np.float32, vocabulary=vocab,
    )  # fmt: skip
    vectorizer.idf_ = idf
    return lambda text: vectorizer.transform([text]).toarray()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2.0, help="per variant and round")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args(argv)

    import torch

    from bankserve.train.mlp import load_model

    torch.set_num_threads(1)
    vocab = json.loads((args.run / "vocab.json").read_text("utf-8"))
    idf = np.load(args.run / "idf.npy", allow_pickle=False)
    texts = [normalize(t) for t in load_split(ROOT / "data/processed", "dev").raw_texts]
    fast, reference = Tfidf(vocab, idf).transform_one, sklearn_transform(vocab, idf)
    features = np.concatenate([fast(t) for t in texts])
    error = max(float(np.abs(reference(t) - x).max()) for t, x in zip(texts, features, strict=True))

    model = load_model(args.run)
    sessions = {f: create_session(args.run / f"{f}.onnx") for f in ("fp32", "int8")}

    def torch_call(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()

    def ort_call(model_format):
        return lambda x: sessions[model_format].run(["logits"], {"features": x})[0]

    def pipeline(transform, model_format):
        infer = ort_call(model_format)
        return lambda text: softmax(infer(transform(text)))

    cases = []
    for batch in (1, 8, 32):
        inputs = [features[i : i + batch] for i in range(0, len(features) - batch + 1, batch)]
        for name, call in (
            ("pytorch-fp32", torch_call),
            ("ort-fp32", ort_call("fp32")),
            ("ort-int8", ort_call("int8")),
        ):
            cases.append(("model", name, batch, call, inputs))
    for name, transform in (("sklearn", reference), ("optimized", fast)):
        cases.append(("tfidf", name, 1, transform, texts))
        for model_format in sessions:
            cases.append(
                ("pipeline", f"{name}+ort-{model_format}", 1, pipeline(transform, model_format), texts)
            )

    # Measure host busyness before timing, not after.
    env = describe()
    rounds = [[] for _ in cases]
    for round_number in range(1, args.rounds + 1):
        # Alternate order so a drifting host does not always favor the same variant.
        order = range(len(cases)) if round_number % 2 else range(len(cases) - 1, -1, -1)
        for idx in order:
            *_, call, inputs = cases[idx]
            samples = timed(call, inputs, args.seconds)
            rounds[idx].append(
                {"calls": len(samples)} | {f"p{q}_us": percentile(samples, q) for q in (50, 95, 99)}
            )
    rows = []
    for (layer, name, batch, *_), results in zip(cases, rounds, strict=True):
        row = {"layer": layer, "variant": name, "batch": batch, "calls": sum(r["calls"] for r in results)}
        for metric in ("p50_us", "p95_us", "p99_us"):
            values = [r[metric] for r in results]
            row |= {
                metric: statistics.median(values),
                f"{metric}_min": min(values),
                f"{metric}_max": max(values),
            }
        rows.append(row)
        print(f"{layer:9}{name:22}B={batch:<3} p50 {row['p50_us']:8.1f} us  p95 {row['p95_us']:8.1f} us")

    out = ROOT / "artifacts/bench" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-micro"
    out.mkdir(parents=True)
    write_csv(out / "micro.csv", rows)
    environment = env | {
        "run": args.run.name,
        "model_bytes": {f: (args.run / f"{f}.onnx").stat().st_size for f in sessions},
        "tfidf_max_abs_error": error,
        "host_cpu_busy_after": host_cpu_busy(),
        "seconds": args.seconds,
        "rounds": args.rounds,
    }
    (out / "environment.json").write_text(json.dumps(environment, indent=2), "utf-8")
    print(f"TF-IDF error against scikit-learn {error:.2g}\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
