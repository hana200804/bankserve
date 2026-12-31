"""Shared contracts. Owned by Lead: every other package imports from here and never redefines it.

Serving-safe: bundle verification uses ONNX Runtime, with no training dependencies.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

N_FEATURES = 8192
N_LABELS = 77
MAX_BATCH = 32
SEED = 42
MODEL_NAME = "bank-intent"  # MLflow registered model
TRITON_MODEL_NAME = "bank_intent"
NORMALIZATION = "nfc-lower-ws-v1"
TOKEN_PATTERN = r"(?u)\b\w\w+\b"  # scikit-learn default, reproduced by the serving transform

DATASET = "GreenNode/banking77-vn"
DATASET_REVISION = "42541b07c25a49604be129fba6d70b752be229c1"
DATASET_SHA256 = {
    "train": "d2e520244a745bb2dd21602f6a708fe4548e2b6b7cd6abb335d9b18c9de8f71a",
    "test": "45cfec35a0e3566a33051cbebcb9182d309112d7027837f81b89feedcc08f50b",
}

Route = Literal["suggest", "human_review"]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# --- inference -------------------------------------------------------------------------------


class BackendError(Exception):
    """Base for inference failures. Messages must never contain request text."""


class BackendUnavailable(BackendError):
    """Maps to HTTP 503."""


class BackendTimeout(BackendError):
    """Maps to HTTP 504."""


class Backend(Protocol):
    """features float32[B, F] -> logits float32[B, L], 1 <= B <= 32, row order preserved."""

    name: Literal["ort", "triton"]
    model_version: str

    async def infer(self, features: np.ndarray, timeout_s: float) -> np.ndarray: ...

    async def ready(self) -> bool:
        """True only when exactly `model_version` is loaded and can serve."""

    async def close(self) -> None: ...


def check_features(x: np.ndarray, n_features: int = N_FEATURES) -> None:
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != n_features or not 1 <= len(x) <= MAX_BATCH:
        raise ValueError(f"features must be float32[1..{MAX_BATCH}, {n_features}], got {x.dtype}{x.shape}")


def check_logits(y: np.ndarray, batch: int, n_labels: int = N_LABELS) -> None:
    if y.dtype != np.float32 or y.shape != (batch, n_labels) or not np.isfinite(y).all():
        raise BackendError(f"backend returned invalid logits {y.dtype}{y.shape}")


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def decide(top_score: float, threshold: float) -> Route:
    """The only routing rule. A threshold above 1 means every request goes to a person."""
    return "suggest" if top_score >= threshold else "human_review"


def needs_person(text: str) -> bool:
    """Recognize explicit denials and paired requests in normalized Vietnamese text."""
    denial = (
        r"\b(?:không|chưa|chẳng|chả) (?:(?:có )?bị|phải|hề"
        r"|(?:có )?(?:mất|quên|giao dịch|thực hiện|ủy quyền))\b"
        r"|\bchưa (?:từng|bao giờ)\b|\b(?:đâu|chẳng|chả) có(?= \w)"
        r"|\bkhông\b[^?!.;,]*\bnào bị\b"
        r"|\b(?:không|chưa) [^?!.;]*?, (?:cũng |và )?(?:không|chưa) (?:cần|muốn|định)\b"
    )
    if re.search(denial, text):
        return True

    request = r"\b(?:(?:tôi|mình|em|anh|chị) (?:cũng )?(?:muốn|cần)|cho (?:tôi|mình|em) hỏi|hãy|xin|nhờ)\b"
    additive = r"\b(?:và|rồi|đồng thời|ngoài ra|với lại|tiện thể|thêm nữa)\b"
    action = (
        r"(?:rút|chuyển|đổi|khóa|mở|kiểm tra|hủy|cập nhật|nạp|thanh toán|"
        r"đăng ký|kích hoạt|tra cứu|xem|chặn|lấy lại)\b"
    )
    parallel = rf"(?:^|[.!?;] *){action}|{request} {action}|(?:làm sao|làm thế nào) (?:để )?{action}"
    return bool(
        re.search(r"\w[^?]*\? *\w[^?]*\?", text)
        or re.search(rf"{request} .+?(?:{additive}|[,;.!?]) *{request}", text)
        or re.search(rf"(?:{parallel})[^?!.;]*?{additive} *(?:(?:cũng|cả|cần|muốn|vừa) )?{action}", text)
    )


# --- HTTP ------------------------------------------------------------------------------------


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    top_k: int = Field(default=3, ge=1, le=5, strict=True)

    @field_validator("text")
    @classmethod
    def _trimmed_length(cls, v: str) -> str:
        v = v.strip()
        if not 1 <= len(v) <= 1000:
            raise ValueError("text must be 1..1000 characters after trimming")
        return v


class Prediction(BaseModel):
    label: str
    score: float


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    model_version: str
    backend: Literal["ort", "triton"]
    predictions: list[Prediction]
    route: Route


# --- release bundle --------------------------------------------------------------------------

BUNDLE_FILES = ("model.onnx", "vocab.json", "idf.npy", "labels.json", "config.json")


class BundleError(Exception):
    """The bundle is incomplete, altered or inconsistent and must not be served."""


@dataclass(frozen=True)
class Bundle:
    """One immutable model version. The registry version number is not part of the bundle bytes."""

    path: Path
    sha256: str  # hash of manifest.json, which itself pins every file
    vocab: dict[str, int]
    idf: np.ndarray
    labels: list[str]
    threshold: float
    manifest: dict

    @property
    def model_path(self) -> Path:
        return self.path / "model.onnx"

    @property
    def n_features(self) -> int:
        return len(self.idf)

    @property
    def n_labels(self) -> int:
        return len(self.labels)


def write_manifest(path: Path, *, model_format: Literal["fp32", "int8"], source: dict) -> str:
    """Pin the files already written in `path`. Returns the bundle hash."""
    manifest = {
        "schema": 1,
        "model_format": model_format,
        "source": source,  # run id, variant, seed, split hash, code hash
        "files": {name: sha256_file(path / name) for name in BUNDLE_FILES},
    }
    out = path / "manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), "utf-8", newline="\n")
    return sha256_file(out)


def load_bundle(path: Path, expected_sha256: str | None = None) -> Bundle:
    """Verify hashes and cross-file consistency, then load. The only way to read a bundle."""
    try:
        return _load_bundle(Path(path), expected_sha256)
    except BundleError:
        raise
    except Exception as e:  # malformed content can fail in many ways, and none of them may be served
        raise BundleError(f"unreadable bundle: {type(e).__name__}") from e


def _load_bundle(path: Path, expected_sha256: str | None) -> Bundle:
    from bankserve.runtime.ort_backend import create_session

    digest = sha256_file(path / "manifest.json")
    if expected_sha256 is not None and digest != expected_sha256:
        raise BundleError("manifest hash differs from the registered version")
    manifest = json.loads((path / "manifest.json").read_text("utf-8"))
    known = manifest["schema"] == 1 and manifest["model_format"] in ("fp32", "int8")
    if not known or set(manifest["files"]) != set(BUNDLE_FILES):
        raise BundleError("unsupported manifest")
    for name, want in manifest["files"].items():
        if sha256_file(path / name) != want:
            raise BundleError(f"checksum mismatch: {name}")
    vocab, labels, config = (
        json.loads((path / f"{name}.json").read_text("utf-8")) for name in ("vocab", "labels", "config")
    )
    idf = np.load(path / "idf.npy", allow_pickle=False)
    if type(config["threshold"]) not in (int, float):
        raise BundleError("threshold must be a number")
    threshold = float(config["threshold"])
    if config["normalization"] != NORMALIZATION or config["token_pattern"] != TOKEN_PATTERN:
        raise BundleError("bundle was built with a different preprocessing version")
    if not isinstance(vocab, dict) or not vocab or not isinstance(labels, list):
        raise BundleError("vocab must be a non-empty object and labels a list")
    if not labels or not all(isinstance(x, str) for x in labels) or len(set(labels)) != len(labels):
        raise BundleError("labels must be a non-empty list of distinct names")
    if idf.dtype != np.float32 or idf.ndim != 1 or not idf.size or not np.isfinite(idf).all():
        raise BundleError("idf must be a non-empty vector of finite float32 values")
    columns = list(vocab.values())
    # type() rather than isinstance(): a bool is an int, and a float index would be truncated.
    if not all(type(i) is int and 0 <= i < len(idf) for i in columns) or len(set(columns)) != len(columns):
        raise BundleError("vocab indices must be unique and within the feature space")
    if not (idf[columns] > 0).all():  # a zero weight makes the L2 norm zero and the features NaN
        raise BundleError("every vocab term needs a positive idf")
    if not 0 <= threshold < float("inf"):
        raise BundleError("threshold must be a finite non-negative number")
    bundle = Bundle(path, digest, vocab, idf, labels, threshold, manifest)
    try:
        create_session(bundle.model_path, n_features=bundle.n_features, n_labels=bundle.n_labels)
    except BackendError as e:
        raise BundleError(str(e)) from None
    return bundle
