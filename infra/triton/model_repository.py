"""Write a Triton model repository for one release bundle.

python infra/triton/model_repository.py --bundle releases/3/bundle --version 3 --batching off \\
    --out artifacts/triton/off
"""

import argparse
import shutil
from pathlib import Path

from bankserve.contracts import TRITON_MODEL_NAME, load_bundle

# Delay in microseconds. "off" also sets max_batch_size 1, which stops auto-complete from adding a batcher.
BATCHING = {"off": None, "500": 500, "2000": 2000}

CONFIG = """\
name: "{name}"
backend: "onnxruntime"
max_batch_size: {max_batch}
input [{{ name: "features" data_type: TYPE_FP32 dims: [{features}] }}]
output [{{ name: "logits" data_type: TYPE_FP32 dims: [{labels}] }}]
instance_group [{{ kind: KIND_CPU count: 1 }}]
version_policy {{ specific {{ versions: [{version}] }} }}
parameters {{ key: "intra_op_thread_count" value: {{ string_value: "1" }} }}
parameters {{ key: "inter_op_thread_count" value: {{ string_value: "1" }} }}
parameters {{ key: "bundle_sha256" value: {{ string_value: "{bundle_sha256}" }} }}
"""


def write_repository(bundle_dir: Path, version: int, batching: str, out: Path) -> Path:
    if version < 1:
        raise ValueError("Triton model version must be >= 1")
    bundle = load_bundle(bundle_dir)
    delay = BATCHING[batching]
    config = CONFIG.format(
        name=TRITON_MODEL_NAME,
        max_batch=1 if delay is None else 8,
        features=bundle.n_features,
        labels=bundle.n_labels,
        version=version,
        bundle_sha256=bundle.sha256,
    )
    if delay is not None:
        config += f"dynamic_batching {{ max_queue_delay_microseconds: {delay} }}\n"
    model = Path(out) / TRITON_MODEL_NAME
    # Refuse to mix two releases in one repository.
    model.parent.mkdir(parents=True, exist_ok=True)
    model.mkdir()
    (model / str(version)).mkdir()
    shutil.copyfile(bundle.model_path, model / str(version) / "model.onnx")
    (model / "config.pbtxt").write_text(config, "utf-8", newline="\n")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--batching", choices=BATCHING, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory, mounted at /models")
    args = parser.parse_args()
    print(write_repository(args.bundle, args.version, args.batching, args.out))
