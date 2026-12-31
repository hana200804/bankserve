"""Export the student to ONNX, quantize it and compare it with a reference. Build-time only."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from bankserve.contracts import MAX_BATCH, N_FEATURES, SEED, check_logits, decide, sha256_file, softmax
from bankserve.runtime.ort_backend import create_session


def _describe(path: Path) -> dict:
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path))
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "ir_version": model.ir_version,
        "opset": {o.domain or "ai.onnx": o.version for o in model.opset_import},
        "ops": dict(Counter(node.op_type for node in model.graph.node)),
    }


def export_fp32(run_dir: Path, out_path: Path) -> dict:
    import torch

    from bankserve.train.mlp import load_model

    torch.onnx.export(
        load_model(run_dir),
        (torch.zeros(4, N_FEATURES),),
        str(out_path),
        input_names=["features"],
        output_names=["logits"],
        dynamo=True,
        opset_version=18,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=MAX_BATCH)},),
        external_data=False,
        verbose=False,  # its progress messages contain emoji, which a legacy Windows console cannot encode
    )
    # The exporter records stack traces: they leak local paths and make the hash differ per machine.
    model = onnx.load(str(out_path))
    for node in model.graph.node:
        del node.metadata_props[:]
    onnx.save(model, str(out_path))
    return {**_describe(Path(out_path)), "torch": torch.__version__}


def quantize_int8(fp32_path: Path, out_path: Path) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    # Given a path, its shape inference loses the file when the folder name is not ASCII on Windows.
    quantize_dynamic(onnx.load(str(fp32_path)), str(out_path), weight_type=QuantType.QInt8)
    info = _describe(Path(out_path))
    if not info["ops"].get("MatMulInteger"):
        raise ValueError("the quantized graph has no MatMulInteger")
    return {**info, "onnxruntime": ort.__version__}


def run_batches(session: ort.InferenceSession, features: np.ndarray, batch: int) -> np.ndarray:
    parts = [
        session.run(["logits"], {"features": features[i : i + batch]})[0]
        for i in range(0, len(features), batch)
    ]
    logits = np.concatenate(parts)
    check_logits(logits, len(features))
    return logits


def _difference(logits: np.ndarray, reference: np.ndarray, threshold: float) -> dict:
    """`route_changed` looks at the score alone, before the rules that send a request to a person."""
    scores, want = softmax(logits), softmax(reference)
    routes, want_routes = ([decide(s, threshold) for s in p.max(axis=1).tolist()] for p in (scores, want))
    return {
        "max_abs_logit": float(np.abs(logits - reference).max()),
        "max_abs_score": float(np.abs(scores - want).max()),
        "top1_changed": int((logits.argmax(axis=1) != reference.argmax(axis=1)).sum()),
        "route_changed": sum(a != b for a, b in zip(routes, want_routes, strict=True)),
    }


def check_parity(
    reference_logits: np.ndarray,
    onnx_path: Path,
    features: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    *,
    strict: bool = True,
) -> dict:
    """Compare a model with reference logits, and with itself when a row has other neighbours.

    `strict` is for FP32 and raises on any mismatch. INT8 is reported only, because
    DynamicQuantizeLinear picks one scale per batch, so its scores depend on the neighbours.
    """
    from bankserve.train.metrics import evaluate

    check_logits(reference_logits, len(features))
    session = create_session(onnx_path)
    single = run_batches(session, features, 1)
    as_is = np.arange(len(features))
    orders = {
        "as_is": as_is,
        "reversed": as_is[::-1],
        "shuffled": np.random.default_rng(SEED).permutation(as_is),
    }
    runs = []
    for batch in (1, 8, 32):
        for name, order in orders.items():
            logits = np.empty_like(single)
            logits[order] = run_batches(session, features[order], batch)
            runs.append(
                {
                    "batch": batch,
                    "order": name,
                    "macro_f1": evaluate(logits, labels)["macro_f1"],
                    "vs_reference": _difference(logits, reference_logits, threshold),
                    "vs_single": _difference(logits, single, threshold),
                }
            )
            close = np.allclose(logits, reference_logits, rtol=1e-4, atol=1e-5)
            if strict and (not close or runs[-1]["vs_reference"]["top1_changed"]):
                raise ValueError(f"{Path(onnx_path).name} differs from the reference: {runs[-1]}")
    return {
        "rows": len(features),
        "last_batch_rows": {str(b): len(features) % b or b for b in (1, 8, 32)},
        "threshold": threshold,
        "reference_macro_f1": evaluate(reference_logits, labels)["macro_f1"],
        "runs": runs,
    }


def export_run(run_dir: Path, processed_dir: Path) -> dict:
    """Write fp32.onnx, int8.onnx and export_report.json into the run, measured on the dev split."""
    from bankserve.data.prepare import load_split
    from bankserve.data.tfidf import Tfidf

    run_dir = Path(run_dir)
    vocab, metrics, config = (
        json.loads((run_dir / f"{name}.json").read_text("utf-8")) for name in ("vocab", "metrics", "config")
    )
    threshold = metrics["threshold"]["threshold"]
    dev = load_split(processed_dir, "dev")
    features = Tfidf(vocab, np.load(run_dir / "idf.npy", allow_pickle=False)).transform(dev.texts)
    torch_logits = np.load(run_dir / "dev_logits.npy", allow_pickle=False)

    fp32_path, int8_path = run_dir / "fp32.onnx", run_dir / "int8.onnx"
    fp32, int8 = export_fp32(run_dir, fp32_path), quantize_int8(fp32_path, int8_path)
    fp32["parity_with_pytorch"] = check_parity(torch_logits, fp32_path, features, dev.labels, threshold)
    fp32_logits = run_batches(create_session(fp32_path), features, 1)
    int8["parity_with_fp32"] = check_parity(
        fp32_logits, int8_path, features, dev.labels, threshold, strict=False
    )
    report = {
        "split": "dev",
        "split_sha256": config["split_sha256"],
        "checkpoint_sha256": sha256_file(run_dir / "checkpoint.pt"),
        "fp32": fp32,
        "int8": int8,
    }
    (run_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8", newline="\n")
    return report
