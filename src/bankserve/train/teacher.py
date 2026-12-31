"""XLM-R teacher, fine-tuned on a Colab GPU. Reads the train and dev splits only."""

import gc
import json
import os
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from bankserve.contracts import N_LABELS, SEED
from bankserve.data.prepare import load_split
from bankserve.train.metrics import evaluate
from bankserve.train.mlp import code_sha256
from bankserve.train.teacher_bundle import BACKBONE, BACKBONE_REVISION, write_teacher_bundle

MAX_TOKENS = 128
LEARNING_RATE = 2e-5
WARMUP = 0.1  # share of all optimizer steps
CLIP_NORM = 1.0
EVAL_BATCH = 64


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BACKBONE, revision=BACKBONE_REVISION)


def load_model() -> nn.Module:
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, revision=BACKBONE_REVISION, num_labels=N_LABELS
    ).float()  # transformers 5 keeps the dtype of the file, optimizer weights must be FP32


def encode(tokenizer, texts: list[str]) -> tuple[list[torch.Tensor], dict]:
    """Token ids cut at MAX_TOKENS, and how many texts were cut."""
    lengths = [len(ids) for ids in tokenizer(texts)["input_ids"]]
    kept = tokenizer(texts, truncation=True, max_length=MAX_TOKENS)["input_ids"]
    cut = sum(n > MAX_TOKENS for n in lengths)
    report = {"rows": len(texts), "truncated": cut, "rate": cut / len(texts), "longest": max(lengths)}
    return [torch.tensor(ids) for ids in kept], report


def _logits(model: nn.Module, batch: list[torch.Tensor], pad: int, device: str) -> torch.Tensor:
    ids = pad_sequence(batch, batch_first=True, padding_value=pad).to(device)
    return model(input_ids=ids, attention_mask=(ids != pad).long()).logits.float()


def predict(model: nn.Module, encoded: list[torch.Tensor], pad: int, device: str) -> np.ndarray:
    """float32[N, 77] in the order of `encoded`. No autocast, so exported logits are real FP32."""
    model.eval()
    with torch.inference_mode():
        batches = [encoded[i : i + EVAL_BATCH] for i in range(0, len(encoded), EVAL_BATCH)]
        return torch.cat([_logits(model, b, pad, device).cpu() for b in batches]).numpy()


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _precision(device: str) -> str:
    if device == "cpu":
        return "fp32"
    # A T4 only emulates bf16, which is slower than fp16.
    return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"


def _environment() -> dict:
    import transformers

    return {
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # a str subclass, which weights_only=True refuses to load
        "transformers": transformers.__version__,
        "numpy": np.__version__,
    }


def _rng_state() -> dict:
    name, keys, *rest = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), *rest),  # plain values, so weights_only=True can load them
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def _save(path: Path, value: dict) -> None:
    part, old = path.with_suffix(".part"), path.with_suffix(".old")
    torch.save(value, part)
    if path.exists():
        os.replace(path, old)
    os.replace(part, path)
    if old.exists():
        # Drive moves deleted files to the trash, which counts against the quota: empty the file first.
        os.truncate(old, 0)
        old.unlink()


def _load(path: Path) -> dict:
    old = path.with_suffix(".old")
    if not path.exists() and old.exists():  # stopped between the two renames in _save
        os.replace(old, path)
    # Tensors and plain containers only, so a checkpoint can never run code.
    return torch.load(path, map_location="cpu", weights_only=True)


def train(
    processed_dir: Path,
    work_dir: Path,
    *,
    limit: int | None = None,
    micro_batch: int = 8,
    accumulate: int = 4,
    gradient_checkpointing: bool = False,
    epochs: int = 4,
    save_every: int = 200,
    stop_after: int | None = None,
) -> dict:
    """Start, or continue from `work_dir/latest.pt`. Leaves the best dev macro-F1 weights in `best.pt`.

    Out of GPU memory: halve `micro_batch`, double `accumulate`, then try `gradient_checkpointing`, in a new
    `work_dir`. `stop_after` drops the run after that many optimizer steps, as a lost session would.
    """
    processed_dir, work_dir = Path(processed_dir), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = _device()
    precision = _precision(device)
    config = {
        "backbone": BACKBONE,
        "revision": BACKBONE_REVISION,
        "max_tokens": MAX_TOKENS,
        "learning_rate": LEARNING_RATE,
        "warmup": WARMUP,
        "clip_norm": CLIP_NORM,
        "micro_batch": micro_batch,
        "accumulate": accumulate,
        "gradient_checkpointing": gradient_checkpointing,
        "epochs": epochs,
        "limit": limit,
        "seed": SEED,
        "precision": precision,
        "split_sha256": json.loads((processed_dir / "manifest.json").read_text("utf-8"))["split_sha256"],
        "code_sha256": code_sha256(),
    }
    latest = work_dir / "latest.pt"
    checkpoint = None
    if latest.exists() or latest.with_suffix(".old").exists():
        checkpoint = _load(latest)
        changed = [k for k in config if checkpoint["config"].get(k) != config[k]]
        if changed:
            raise ValueError(f"{latest} was made with a different {', '.join(changed)}, use a new work_dir")

    train_split, dev_split = load_split(processed_dir, "train"), load_split(processed_dir, "dev")
    tokenizer = load_tokenizer()
    pad = tokenizer.pad_token_id
    encoded, _ = encode(tokenizer, train_split.raw_texts[:limit])
    dev_encoded, _ = encode(tokenizer, dev_split.raw_texts[:limit])
    labels = torch.from_numpy(train_split.labels[:limit]).to(device)
    dev_labels = dev_split.labels[:limit]

    gc.collect()  # a previous run in this process may still hold GPU memory through reference cycles
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)  # classification head and dropout
    model = load_model().to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    batch_size = micro_batch * accumulate
    steps_per_epoch = -(-len(encoded) // batch_size)
    total = steps_per_epoch * epochs
    warmup = max(1, round(WARMUP * total))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (total - step) / max(1, total - warmup))
    )
    scaler = torch.amp.GradScaler(device, enabled=precision == "fp16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    # `step` counts finished batches of `epoch`, so (epoch, step) is the next batch to run.
    progress = {"epoch": 1, "step": 0, "loss_sum": 0.0, "best_macro_f1": -1.0, "best_epoch": 0}
    progress |= {"history": [], "seconds": 0.0, "sessions": []}
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        progress = checkpoint["progress"]
        _set_rng_state(checkpoint["rng"])  # last, because building the model consumed random numbers
        print(f"resume at epoch {progress['epoch']}, step {progress['step']}/{steps_per_epoch}", flush=True)
        del checkpoint
    progress["sessions"].append(_environment())
    started = time.perf_counter() - progress["seconds"]

    def save_latest() -> None:
        progress["seconds"] = time.perf_counter() - started
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
        state |= {"scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": _rng_state()}
        _save(latest, state | {"progress": progress, "config": config})

    done = 0
    while progress["epoch"] <= epochs:
        epoch = progress["epoch"]
        # The order depends on the epoch alone, so a resumed run rebuilds it and skips what is done.
        order = torch.randperm(len(encoded), generator=torch.Generator().manual_seed(SEED + epoch))
        model.train()
        for rows in order.split(batch_size)[progress["step"] :]:
            for micro in rows.split(micro_batch):
                with torch.autocast(device, dtype=amp_dtype, enabled=precision != "fp32"):
                    logits = _logits(model, [encoded[i] for i in micro], pad, device)
                # Divided by the real batch size, because the last batch of an epoch is smaller.
                loss = nn.functional.cross_entropy(logits, labels[micro.to(device)], reduction="sum")
                scaler.scale(loss / len(rows)).backward()
                progress["loss_sum"] += loss.item()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            # Also counts a step that the fp16 scaler skipped on overflow, so the learning rate can run ahead.
            scheduler.step()
            progress["step"] += 1
            done += 1
            if progress["step"] % save_every == 0 and progress["step"] < steps_per_epoch:
                save_latest()
                print(f"epoch {epoch} step {progress['step']}/{steps_per_epoch} saved", flush=True)
            if done == stop_after:
                return progress

        dev_logits = predict(model, dev_encoded, pad, device)
        dev = evaluate(dev_logits, dev_labels)
        entry = {"epoch": epoch, "train_loss": progress["loss_sum"] / len(encoded)}
        entry |= {"dev_macro_f1": dev["macro_f1"], "dev_accuracy": dev["accuracy"]}
        progress["history"].append(entry)
        progress |= {"epoch": epoch + 1, "step": 0, "loss_sum": 0.0}
        progress["last_dev_logits"] = torch.from_numpy(dev_logits)
        if dev["macro_f1"] > progress["best_macro_f1"]:
            progress |= {"best_macro_f1": dev["macro_f1"], "best_epoch": epoch}
            # Before `latest`: if the session dies in between, resuming repeats this epoch and rewrites it.
            # Weights only. Resuming always uses `latest`, and an optimizer here would triple the Drive space.
            _save(work_dir / "best.pt", {"model": model.state_dict(), "epoch": epoch, "config": config})
        save_latest()
        print(entry, flush=True)
    return progress


def rehearse(processed_dir: Path, work_dir: Path, limit: int = 32) -> dict:
    """Lose a short run in the middle of an epoch, resume it, and compare with runs that were not stopped.

    A GPU does not repeat itself bit for bit, so two uninterrupted runs give the noise to compare against.
    """
    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    options = {"limit": limit, "micro_batch": 4, "accumulate": 2, "epochs": 2, "save_every": 2}
    # 32 rows make 4 steps per epoch: step 7 is lost, and the run resumes from epoch 2, step 2.
    train(processed_dir, work_dir / "resumed", stop_after=7, **options)
    stopped = _load(work_dir / "resumed" / "latest.pt")["progress"]
    runs = {name: train(processed_dir, work_dir / name, **options) for name in ("resumed", "full", "again")}
    logits = {name: run["last_dev_logits"] for name, run in runs.items()}
    noise = (logits["full"] - logits["again"]).abs().max().item()
    difference = (logits["full"] - logits["resumed"]).abs().max().item()
    report = {
        "resumed_from": [stopped["epoch"], stopped["step"]],
        "sessions": len(runs["resumed"]["sessions"]),
        "noise": noise,
        "resume_difference": difference,
    }
    if difference > 10 * noise + 1e-6:
        raise RuntimeError(f"resuming does not reproduce the uninterrupted run: {report}")
    return report


def export_bundle(processed_dir: Path, work_dir: Path, out_dir: Path) -> dict:
    """Score the train split with the best checkpoint and write the bundle. Returns its metrics."""
    work_dir = Path(work_dir)
    best, latest = _load(work_dir / "best.pt"), _load(work_dir / "latest.pt")
    config, progress = best["config"], latest["progress"]
    if latest["config"] != config:
        raise ValueError("best.pt and latest.pt come from different runs")
    manifest = json.loads((Path(processed_dir) / "manifest.json").read_text("utf-8"))
    if manifest["split_sha256"] != config["split_sha256"]:
        raise ValueError("the checkpoint was trained on another split")
    finished = len(progress["history"])
    if finished < config["epochs"]:
        raise ValueError(f"only {finished} of {config['epochs']} epochs are done, call train again to resume")
    del latest

    train_split, dev_split = load_split(processed_dir, "train"), load_split(processed_dir, "dev")
    tokenizer, device = load_tokenizer(), _device()
    encoded, train_cut = encode(tokenizer, train_split.raw_texts[: config["limit"]])
    dev_encoded, dev_cut = encode(tokenizer, dev_split.raw_texts[: config["limit"]])
    model = load_model()
    model.load_state_dict(best["model"])
    model.to(device)
    dev_logits = predict(model, dev_encoded, tokenizer.pad_token_id, device)
    metrics = {
        "dev": evaluate(dev_logits, dev_split.labels[: config["limit"]]),
        "best_epoch": best["epoch"],
        "epochs_finished": finished,
        "history": progress["history"],
        "truncation": {"max_tokens": MAX_TOKENS, "train": train_cut, "dev": dev_cut},
        "train_seconds": progress["seconds"],  # includes scoring dev and saving checkpoints
        "sessions": progress["sessions"],
        "config": config,
    }
    write_teacher_bundle(
        out_dir,
        train_split.sample_ids[: config["limit"]],
        predict(model, encoded, tokenizer.pad_token_id, device),
        manifest["labels"],
        metrics,
        config["split_sha256"],
        config["code_sha256"],
    )
    return metrics
