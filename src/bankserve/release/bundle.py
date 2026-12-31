"""Package a trained run as a self-contained, immutable release bundle."""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from bankserve.contracts import (
    BUNDLE_FILES,
    NORMALIZATION,
    TOKEN_PATTERN,
    Bundle,
    BundleError,
    write_manifest,
)
from bankserve.release._local import publish_bundle


def build_bundle(run_dir: Path, model_format: Literal["fp32", "int8"], out_dir: Path) -> Bundle:
    if model_format not in ("fp32", "int8"):
        raise ValueError("model_format must be fp32 or int8")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bundle-", dir=out_dir.parent) as directory:
        staged = Path(directory)
        try:
            config = json.loads((run_dir / "config.json").read_text("utf-8"))
            metrics = json.loads((run_dir / "metrics.json").read_text("utf-8"))
            threshold = metrics["threshold"]["threshold"]
            if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
                raise ValueError("invalid dev threshold")
            source = {key: config[key] for key in ("variant", "seed", "split_sha256", "code_sha256")}
            source["run_id"] = run_dir.name
            for name in BUNDLE_FILES:
                if name == "config.json":
                    continue
                origin = f"{model_format}.onnx" if name == "model.onnx" else name
                shutil.copyfile(run_dir / origin, staged / name)
            config.update(threshold=threshold, normalization=NORMALIZATION, token_pattern=TOKEN_PATTERN)
            (staged / "config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True), "utf-8", newline="\n"
            )
            sha256 = write_manifest(staged, model_format=model_format, source=source)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise BundleError(f"cannot package training run: {type(exc).__name__}") from exc
        return publish_bundle(staged, out_dir, sha256)
