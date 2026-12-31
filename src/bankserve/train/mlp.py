"""Student MLP on TF-IDF features. Reads the train and dev splits only."""

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn

import bankserve
from bankserve.contracts import N_FEATURES, N_LABELS, needs_person, sha256_file
from bankserve.data.prepare import load_split
from bankserve.data.tfidf import Tfidf, fit_tfidf
from bankserve.train.metrics import evaluate, select_threshold
from bankserve.train.teacher_bundle import load_teacher_logits

HIDDEN = 128
DROPOUT = 0.2
LEARNING_RATE = 0.003
BATCH_SIZE = 128
VARIANTS = ("ce", "kd", "pruned", "ce-continued", "small96")
PRUNED_HIDDEN = 96
FINE_TUNE_EPOCHS = 3
FINE_TUNE_LEARNING_RATE = 0.0003  # a tenth, because AdamW restarts without its state on trained weights
TEMPERATURE = 2.0
ALPHA = 0.5


def build_model(hidden: int = HIDDEN) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(N_FEATURES, hidden), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(hidden, N_LABELS)
    )


def load_model(run_dir: Path) -> nn.Module:
    run_dir = Path(run_dir)
    model = build_model(json.loads((run_dir / "config.json").read_text("utf-8"))["hidden"])
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", weights_only=True))
    return model.eval()


def prune(model: nn.Sequential, keep: int) -> nn.Sequential:
    """A smaller network holding the `keep` hidden neurons with the largest L1 norm of incoming weights."""
    first, last = model[0], model[3]
    rows = first.weight.abs().sum(dim=1).topk(keep).indices.sort().values
    small = build_model(keep)
    with torch.no_grad():
        small[0].weight.copy_(first.weight[rows])
        small[0].bias.copy_(first.bias[rows])
        small[3].weight.copy_(last.weight[:, rows])
        small[3].bias.copy_(last.bias)
    return small


def kd_loss(logits: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    soft = nn.functional.kl_div(
        nn.functional.log_softmax(logits / TEMPERATURE, dim=-1),
        nn.functional.softmax(teacher / TEMPERATURE, dim=-1),
        reduction="batchmean",
    )
    hard = nn.functional.cross_entropy(logits, labels)
    return (1 - ALPHA) * hard + ALPHA * TEMPERATURE**2 * soft


def predict(model: nn.Module, features: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return model(features).numpy()


def fit(
    model: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    features: torch.Tensor,
    dev_features: torch.Tensor,
    dev_labels: np.ndarray,
    seed: int,
    epochs: int,
    learning_rate: float = LEARNING_RATE,
) -> tuple[int, list[dict]]:
    """Leaves `model` at its best dev macro-F1 epoch. `loss_fn(logits, rows)` gets the train row indices."""
    # Its own generator, so the batch order does not depend on how much randomness the model consumes.
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, best_f1, best_epoch, best_state = [], -1.0, 0, {}
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(features), generator=order).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss = loss_fn(model(features[rows]), rows)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        dev = evaluate(predict(model, dev_features), dev_labels)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(features),
                "dev_macro_f1": dev["macro_f1"],
                "dev_accuracy": dev["accuracy"],
            }
        )
        if dev["macro_f1"] > best_f1:
            best_f1, best_epoch = dev["macro_f1"], epoch
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_epoch, history


def code_sha256() -> str:
    root = Path(bankserve.__file__).parent
    # Serving and release edits must not invalidate trained models.
    files = [root / "contracts.py", *(root / "data").rglob("*.py"), *(root / "train").rglob("*.py")]
    digest = hashlib.sha256()
    for name, path in sorted((p.relative_to(root).as_posix(), p) for p in files):
        # Text mode, so CRLF and LF checkouts of the same code hash the same.
        content = hashlib.sha256(path.read_text("utf-8").encode()).hexdigest()
        digest.update(f"{name} {content}\n".encode())
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf-8", newline="\n")


def train(
    variant: str,
    seed: int,
    processed_dir: Path,
    runs_dir: Path,
    epochs: int = 10,
    teacher_dir: Path = Path("private/teacher_bundle"),
) -> Path:
    """`epochs` is the budget from scratch. `pruned` and `ce-continued` fine-tune the CE run of the same seed.

    `small96` also gets the fine-tuning epochs, so it trains as long as `pruned` did in total.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    code_hash = code_sha256()
    processed_dir, runs_dir = Path(processed_dir), Path(runs_dir)
    manifest = json.loads((processed_dir / "manifest.json").read_text("utf-8"))
    train_split, dev_split = load_split(processed_dir, "train"), load_split(processed_dir, "dev")
    vocab, idf = fit_tfidf(train_split.texts)
    tfidf = Tfidf(vocab, idf)
    features = torch.from_numpy(tfidf.transform(train_split.texts))
    dev_features = torch.from_numpy(tfidf.transform(dev_split.texts))
    labels = torch.from_numpy(train_split.labels)

    def loss_fn(logits, rows):
        return nn.functional.cross_entropy(logits, labels[rows])

    torch.set_num_threads(1)  # float sums depend on the thread count, so this keeps a seed reproducible
    torch.manual_seed(seed)  # initial weights and dropout
    learning_rate, extra_config, extra_metrics = LEARNING_RATE, {}, {}
    if variant in ("pruned", "ce-continued"):
        parent = runs_dir / f"ce-s{seed}"
        parent_config, parent_vocab = (
            json.loads((parent / name).read_text("utf-8")) for name in ("config.json", "vocab.json")
        )
        if parent_config["split_sha256"] != manifest["split_sha256"] or parent_vocab != vocab:
            raise ValueError(f"{parent.name} was trained on another split, train it again")
        if parent_config["code_sha256"] != code_hash:
            raise ValueError(f"{parent.name} was trained by other code, train it again")
        model = load_model(parent)
        if variant == "pruned":
            model = prune(model, PRUNED_HIDDEN)
        epochs, learning_rate = FINE_TUNE_EPOCHS, FINE_TUNE_LEARNING_RATE
        extra_config["parent"] = {
            "run": parent.name,
            "checkpoint_sha256": sha256_file(parent / "checkpoint.pt"),
            "code_sha256": parent_config["code_sha256"],
        }
        before = evaluate(predict(model, dev_features), dev_split.labels)
        extra_metrics["before_fine_tune"] = {k: before[k] for k in ("macro_f1", "accuracy")}
    elif variant == "small96":
        model = build_model(PRUNED_HIDDEN)
        epochs += FINE_TUNE_EPOCHS
    else:
        model = build_model()
    if variant == "kd":
        teacher = torch.from_numpy(load_teacher_logits(teacher_dir, processed_dir))
        extra_config["distillation"] = {
            "temperature": TEMPERATURE,
            "alpha": ALPHA,
            "teacher_manifest_sha256": sha256_file(Path(teacher_dir) / "manifest.json"),
        }

        def loss_fn(logits, rows):
            return kd_loss(logits, teacher[rows], labels[rows])

    start = time.perf_counter()
    best_epoch, history = fit(
        model,
        loss_fn,
        features,
        dev_features,
        dev_split.labels,
        seed,
        epochs,
        learning_rate,
    )
    train_seconds = time.perf_counter() - start

    dev_logits = predict(model, dev_features)
    # The API sends an empty vector to a person too, without scoring it.
    review = np.array([needs_person(text) for text in dev_split.texts]) | ~dev_features.numpy().any(axis=1)
    metrics = {
        "dev": evaluate(dev_logits, dev_split.labels),
        "threshold": select_threshold(dev_logits, dev_split.labels, review=review),
        "best_epoch": best_epoch,
        "history": history,
        "train_seconds": train_seconds,  # includes scoring dev after each epoch
        **extra_metrics,
    }
    config = {
        "variant": variant,
        "seed": seed,
        "hidden": model[0].out_features,
        "dropout": DROPOUT,
        "loss": "distillation" if variant == "kd" else "cross_entropy",
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "batch_size": BATCH_SIZE,
        "epochs": epochs,
        "split_sha256": manifest["split_sha256"],
        "code_sha256": code_hash,
        **extra_config,
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }

    run_dir = runs_dir / f"{variant}-s{seed}"
    staging, old = (runs_dir / f".{run_dir.name}.{suffix}" for suffix in ("tmp", "old"))
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        torch.save(model.state_dict(), staging / "checkpoint.pt")
        np.save(staging / "idf.npy", idf)
        np.save(staging / "dev_logits.npy", dev_logits)
        _write_json(staging / "vocab.json", vocab)
        _write_json(staging / "labels.json", manifest["labels"])
        _write_json(staging / "config.json", config)
        _write_json(staging / "metrics.json", metrics)
        _replace_dir(staging, run_dir, old)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return run_dir


def _replace_dir(new: Path, target: Path, old: Path) -> None:
    """Windows cannot rename over a directory, so the previous one steps aside and returns on failure."""
    if not target.exists():
        new.rename(target)
        return
    shutil.rmtree(old, ignore_errors=True)
    target.rename(old)
    try:
        new.rename(target)
    except OSError:
        old.rename(target)
        raise
    shutil.rmtree(old, ignore_errors=True)
