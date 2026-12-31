"""Measure the service over HTTP and Triton over gRPC, one Compose stack at a time.

python -m benchmarks.bench --run artifacts/runs/ce-s42 --suite explore
python -m benchmarks.bench --run artifacts/runs/ce-s42 --suite release --targets ort-fp32,ort-int8,triton-off

Loads: c8 keeps 8 requests in flight, r50 sends 50 per second, and b50 sends 250 per second for the middle
10 seconds at a base rate of 50 per second. Constant rates must ascend; remaining constant rates are skipped
once one saturates the target. Only the release suite is meant for published numbers, on an idle host.
"""

import argparse
import csv
import ctypes
import json
import math
import os
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from bankserve.contracts import sha256_file
from bankserve.data.prepare import load_split
from bankserve.release.bundle import build_bundle
from benchmarks.environment import ROOT, describe, host_cpu_busy, output
from benchmarks.load import GENERATOR_CPUS
from infra.triton.model_repository import write_repository

PROJECT = "bankserve-bench"
API_IMAGE = "bankserve-api:dev"
VERSION = "1"


class Target(NamedTuple):
    path: str
    model_format: str
    batching: str | None  # None: ONNX Runtime inside the API process


TARGETS = {
    "ort-fp32": Target("http", "fp32", None),
    "ort-int8": Target("http", "int8", None),
    "triton-off": Target("http", "fp32", "off"),
    "triton-500": Target("http", "fp32", "500"),
    "triton-2000": Target("http", "fp32", "2000"),
    "grpc-off": Target("grpc", "fp32", "off"),
    "grpc-2000": Target("grpc", "fp32", "2000"),
}
SUITES = {
    "explore": {"loads": "c1,c8,c32,r50", "warmup": 2, "seconds": 5, "rounds": 1},
    "release": {"loads": "c32,r50,r400", "warmup": 15, "seconds": 60, "rounds": 3},
}
# Fixed so that a target keeps its color in every chart. Validated in this order for color blindness.
COLORS = dict(
    zip(TARGETS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"), strict=True)
)


def parse_load(text: str) -> tuple[str, int]:
    mode = {"c": "closed", "r": "open", "b": "burst"}.get(text[:1])
    if mode is None or not text[1:].isdigit() or int(text[1:]) < 1:
        raise argparse.ArgumentTypeError(f"load must look like c8, r50, or b50, got {text!r}")
    return mode, int(text[1:])


def parse_loads(text: str) -> list[tuple[str, int]]:
    loads = [parse_load(item) for item in text.split(",")]
    rates = [value for mode, value in loads if mode == "open"]
    if any(b <= a for a, b in pairwise(rates)):
        raise argparse.ArgumentTypeError(f"open rates must strictly ascend, got {rates}")
    return loads


def is_official(suite: str, settings: dict, git_dirty: bool) -> bool:
    return (
        suite == "release"
        and not git_dirty
        and all(settings.get(k) == v for k, v in SUITES["release"].items())
    )


# --- stack -----------------------------------------------------------------------------------


def prepare(run_dir: Path, work: Path, targets: list[str]) -> dict[str, str]:
    """Build private releases, so the benchmark never reads or changes the deployed one.

    Returns the bundle hash of each format, which ties the numbers to one exact bundle.
    """
    hashes = {}
    for model_format in {TARGETS[t].model_format for t in targets}:
        releases = work / model_format
        bundle = build_bundle(run_dir, model_format, releases / VERSION / "bundle")
        hashes[model_format] = bundle.sha256
        current = {"version": VERSION, "bundle_sha256": bundle.sha256, "previous": None}
        (releases / "current.json").write_text(json.dumps(current), "utf-8")
    for batching in {TARGETS[t].batching for t in targets} - {None}:
        write_repository(
            work / "fp32" / VERSION / "bundle", int(VERSION), batching, work / f"triton-{batching}"
        )
    return hashes


def refuse_other_stacks() -> None:
    others = [
        name
        for name in output("docker", "ps", "--format", "{{.Names}}").split()
        if name.startswith("bankserve-")
    ]
    if others:
        raise RuntimeError(f"another bankserve stack is running, it would distort the numbers: {others}")


@contextmanager
def stack(target: Target, work: Path):
    """Yield (containers, seconds until healthy). Its own project name keeps `down` off other stacks."""
    refuse_other_stacks()
    profile = "triton" if target.batching else "ort"
    env = os.environ | {"BANKSERVE_RELEASES": str(work / target.model_format)}
    if target.batching:
        env["BANKSERVE_TRITON_MODELS"] = str(work / f"triton-{target.batching}")

    def compose(*args: str) -> None:
        command = ["docker", "compose", "-p", PROJECT, "--profile", profile, *args]
        done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, encoding="utf-8", timeout=180)
        if done.returncode:
            raise RuntimeError(f"docker compose {args[0]} failed: {done.stderr[-500:]}")

    # gRPC targets hit Triton directly, so starting api-triton would distort measured CPU and RSS.
    services = (
        ["triton"] if target.path == "grpc" else ["api-triton", "triton"] if target.batching else ["api-ort"]
    )
    try:
        start = time.monotonic()
        compose("up", "-d", "--wait", "--no-build", *services)
        yield [f"{PROJECT}-{s}-1" for s in services], time.monotonic() - start
    finally:
        compose("down")


def usage(container: str) -> dict:
    """Read the container's own cgroup, with its own clock."""
    text = output(
        "docker", "exec", container, "sh", "-c",
        "date +%s%N; cd /sys/fs/cgroup; cat cpu.stat memory.stat; echo peak $(cat memory.peak)",
    )  # fmt: skip
    clock, *lines = text.splitlines()
    fields = dict(line.split() for line in lines)
    return {
        "clock_s": int(clock) / 1e9,
        "cpu_s": int(fields["usage_usec"]) / 1e6,
        "rss_mb": int(fields["anon"]) / 1e6,
        "peak_mb": int(fields["peak"]) / 1e6,
    }


def resources(before: dict, after: dict) -> dict:
    cpu = (after["cpu_s"] - before["cpu_s"]) / (after["clock_s"] - before["clock_s"])
    return {"cpu_cores": cpu, "rss_mb": after["rss_mb"], "peak_mb": after["peak_mb"]}


def started_at(containers: list[str]) -> str:
    return output("docker", "inspect", "-f", "{{.State.StartedAt}} {{.RestartCount}}", *containers)


def measure(name: str, work: Path, corpus: Path, loads: list, args, serving: str) -> tuple[dict, list]:
    """One round of one target. Returns the cold start and [(summary, records)]."""
    target = TARGETS[name]
    spec = {
        "path": target.path,
        "host": "api-triton" if target.batching else "api-ort",
        "triton": target.batching is not None,
        "version": VERSION,
        "bundle": "/bench/bundle",
        "corpus": "/bench/corpus.jsonl",
        "loads": loads,
        "warmup": args.warmup,
        "seconds": args.seconds,
    }
    mounts = {
        ROOT / "benchmarks/load.py": "/bench/load.py",
        corpus: spec["corpus"],
        work / target.model_format / VERSION / "bundle": spec["bundle"],
    }
    volumes = [part for host, inside in mounts.items() for part in ("-v", f"{host}:{inside}:ro")]
    command = [
        "docker", "run", "--rm", "--name", f"{PROJECT}-load", "--network", f"{PROJECT}_default",
        "--cpus", str(GENERATOR_CPUS), "--memory", "768m", "--read-only", "--cap-drop", "ALL", *volumes,
        API_IMAGE, "python", "/bench/load.py", json.dumps(spec),
    ]  # fmt: skip
    results = []
    with stack(target, work) as (containers, up_s):
        cold = {"up_s": up_s}
        started = started_at(containers)
        services = {c.removeprefix(f"{PROJECT}-")[:-2]: c for c in containers}

        def snapshot(window: float) -> dict:
            return {
                "elapsed_s": time.monotonic() - window,
                "containers": {name: usage(c) for name, c in services.items()},
            }

        with subprocess.Popen(command, stdout=subprocess.PIPE, encoding="utf-8") as process:
            try:
                for line in process.stdout:
                    event = json.loads(line)
                    if event["event"] == "ready":
                        if event["serving_sha256"] != serving:
                            raise RuntimeError(
                                f"{API_IMAGE} holds other code than the working tree, rebuild it"
                            )
                        cold |= {k: event[k] for k in ("first_request_ms", "first_status")}
                    elif event["event"] == "window":
                        window = time.monotonic()
                        history = [snapshot(window)]
                        checkpoints = set(range(60, math.ceil(args.seconds), 60))
                        # Preserve the in-window reading used for the release metrics.
                        legacy_at = 0.85 * args.seconds
                        for offset in sorted(checkpoints | {legacy_at}):
                            time.sleep(max(0.0, window + offset - time.monotonic()))
                            reading = snapshot(window)
                            if offset == legacy_at:
                                used = {
                                    name: resources(
                                        history[0]["containers"][name], reading["containers"][name]
                                    )
                                    for name in services
                                }
                            if offset in checkpoints:
                                history.append(reading)
                    else:
                        summary = event["summary"]
                        summary["usage_over_time"] = [*history, snapshot(window)]
                        summary["containers"] = used
                        summary["cpu_cores"] = sum(u["cpu_cores"] for u in used.values())
                        summary["rss_mb"] = sum(u["rss_mb"] for u in used.values())
                        results.append((summary, event["records"]))
            except BaseException:
                subprocess.run(["docker", "rm", "-f", f"{PROJECT}-load"], capture_output=True, timeout=30)
                raise
        if process.returncode:
            raise RuntimeError(f"load generator exited with {process.returncode}")
        if started_at(containers) != started:
            raise RuntimeError("a container restarted during the measurement")
    return cold, results


# --- report ----------------------------------------------------------------------------------

METRICS = (
    "ok_rps", "p50_ms", "p95_ms", "p99_ms", "failure_rate", "batch_ratio", "queue_us", "cpu_cores", "rss_mb",
)  # fmt: skip


def aggregate(runs: list[dict]) -> list[dict]:
    """Median and range over the valid rounds of each target and load. Percentiles are never averaged."""
    groups = {}
    for run in runs:
        groups.setdefault((run["target"], run["mode"], run["value"]), []).append(run)
    rows = []
    for (target, mode, value), rounds in groups.items():
        valid = [r | r.get("batching", {}) for r in rounds if not r["problems"]]
        row = {
            "target": target,
            "mode": mode,
            "value": value,
            "rounds": len(rounds),
            "valid_rounds": len(valid),
        }
        for metric in METRICS:
            values = [r.get(metric) for r in valid]
            # A round without one success has no latency. The other rounds alone would look too good.
            values = [] if None in values else values
            row[metric] = statistics.median(values) if values else None
            row[f"{metric}_min"], row[f"{metric}_max"] = (
                (min(values), max(values)) if values else (None, None)
            )
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(path: Path, rows: list[dict], title: str) -> None:
    """p95 against successful requests per second. HTTP, gRPC, closed and open loads get their own panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["p95_ms"] is not None]
    panels = sorted({(TARGETS[r["target"]].path, r["mode"]) for r in rows}, reverse=True)
    if not panels:
        return
    figure, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5), squeeze=False)
    for axis, (path_name, mode) in zip(axes[0], panels, strict=True):
        for name in TARGETS:
            line = [
                r
                for r in rows
                if r["target"] == name and r["mode"] == mode and TARGETS[name].path == path_name
            ]
            if not line:
                continue
            line.sort(key=lambda r: r["value"])
            x, y = [r["ok_rps"] for r in line], [r["p95_ms"] for r in line]
            spread = [
                [r["p95_ms"] - r["p95_ms_min"] for r in line],
                [r["p95_ms_max"] - r["p95_ms"] for r in line],
            ]
            axis.errorbar(
                x, y, spread, color=COLORS[name], marker="o", ms=7, mec="white", lw=2, capsize=3, label=name
            )
            # Hollow markers distinguish points above 1% failure rate from healthy latency.
            failing = [r for r in line if (r.get("failure_rate") or 0) > 0.01]
            if failing:
                axis.plot(
                    [r["ok_rps"] for r in failing],
                    [r["p95_ms"] for r in failing],
                    linestyle="none",
                    marker="o",
                    ms=7,
                    mfc="white",
                    mec=COLORS[name],
                    mew=2,
                    zorder=4,
                )
            for r in line:
                at = (r["ok_rps"], r["p95_ms"])
                axis.annotate(r["value"], at, (6, 4), textcoords="offset points", fontsize=7, color="#666666")
        load = {
            "closed": "requests in flight",
            "open": "requests sent per second",
            "burst": "base requests per second",
        }[mode]
        axis.set_title(f"{path_name.upper()}, points show {load}", loc="left", fontsize=10, color="#191919")
        axis.set_xlabel("successful requests per second", color="#666666")
        axis.set_ylabel("p95 latency (ms)", color="#666666")
        shown = [r for r in rows if (TARGETS[r["target"]].path, r["mode"]) == (path_name, mode)]
        if any((r.get("failure_rate") or 0) > 0.01 for r in shown):
            axis.plot(
                [],
                [],
                linestyle="none",
                marker="o",
                ms=7,
                mfc="white",
                mec="#666666",
                mew=2,
                label=">1% failed",
            )
        axis.set_xlim(0, 1.15 * max(r["ok_rps"] for r in shown))
        axis.set_ylim(0, 1.15 * max(r["p95_ms_max"] for r in shown))
        axis.grid(color="#e6e6e6", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors="#666666")
        # Below the axes, where it cannot cover a point.
        axis.legend(frameon=False, fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    figure.suptitle(title, x=0.01, ha="left", fontsize=11, color="#191919")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def remaining(targets: list[str], rounds: int, runs: list[dict]) -> list[tuple[int, str]]:
    """Alternate the order so that a drifting host does not always favor the same target."""
    done = {(r["round"], r["target"]) for r in runs}
    order = [(n, t) for n in range(1, rounds + 1) for t in (targets if n % 2 else reversed(targets))]
    return [step for step in order if step not in done]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True, help="training run with fp32.onnx and int8.onnx")
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--loads")
    parser.add_argument("--warmup", type=float)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--resume", type=Path, help="directory of an interrupted run with equal settings")
    args = parser.parse_args(argv)
    for key, value in SUITES[args.suite].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    targets = args.targets.split(",")
    if unknown := set(targets) - set(TARGETS):
        parser.error(f"unknown targets {sorted(unknown)}, choose from {list(TARGETS)}")
    try:
        loads = parse_loads(args.loads)
    except argparse.ArgumentTypeError as e:
        parser.error(str(e))
    if any(mode == "burst" for mode, _ in loads) and not (math.isfinite(args.seconds) and args.seconds > 10):
        parser.error("burst loads require a measurement window longer than 10 seconds")

    load_split(ROOT / "data/processed", "dev")  # checks the corpus against the split manifest
    refuse_other_stacks()
    if os.name == "nt":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: an idle laptop would sleep mid-run. Ends with the process.
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))
    out = args.resume or ROOT / "artifacts/bench" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{args.suite}"
    (out / "samples").mkdir(parents=True, exist_ok=bool(args.resume))
    env = describe()
    settings = {k: getattr(args, k) for k in ("loads", "warmup", "seconds", "rounds")} | {"targets": targets}
    official = is_official(args.suite, settings, env["git_dirty"]) and env["power"] != "battery"
    environment = env | {
        "official": official,
        "run": args.run.name,
        "model_sha256": {f: sha256_file(args.run / f"{f}.onnx") for f in ("fp32", "int8")},
        "model_bytes": {f: (args.run / f"{f}.onnx").stat().st_size for f in ("fp32", "int8")},
        "compose_sha256": sha256_file(ROOT / "compose.yaml"),
        "images": output(
            "docker",
            "image",
            "inspect",
            "-f",
            "{{index .RepoTags 0}} {{.Id}}",
            API_IMAGE,
            "bankserve-triton:26.12-cpu",
        ).splitlines(),
        "docker": output("docker", "info", "-f", "{{.ServerVersion}} cpus={{.NCPU}} memory={{.MemTotal}}"),
        "settings": settings,
    }
    runs = []
    if args.resume:
        before = json.loads((out / "environment.json").read_text("utf-8"))
        # These describe the moment, everything else must be the same or the rounds are not comparable.
        moment = ("time", "host_cpu_busy_before", "bundle_bytes", "resumed")
        if changed := [k for k in before if k not in moment and before[k] != environment.get(k)]:
            parser.error(f"cannot resume {out}, these changed: {changed}")
        if (out / "runs.json").exists():
            runs = json.loads((out / "runs.json").read_text("utf-8"))
        environment["resumed"] = [*before.get("resumed", []), environment["time"]]
        environment["time"] = before["time"]
    with TemporaryDirectory(prefix=".bench-", dir=out.parent) as directory:
        work = Path(directory)
        bundle_sha256 = prepare(args.run, work, targets)
        if environment.setdefault("bundle_sha256", bundle_sha256) != bundle_sha256:
            raise RuntimeError("the bundles differ from the ones measured before")
        environment["bundle_bytes"] = {
            d.name: sum(f.stat().st_size for f in (d / VERSION / "bundle").iterdir())
            for d in work.iterdir()
            if (d / "current.json").exists()
        }
        (out / "environment.json").write_text(json.dumps(environment, indent=2), "utf-8")
        for round_number, name in remaining(targets, args.rounds, runs):
            busy = host_cpu_busy()
            cold, results = measure(
                name, work, ROOT / "data/processed/dev.jsonl", loads, args, environment["serving_sha256"]
            )
            for summary, records in results:
                run = {
                    "target": name,
                    "round": round_number,
                    "host_cpu_busy_before": busy,
                    "cold": cold,
                } | summary
                runs.append(run)
                label = f"{name}-{summary['mode']}{summary['value']}-r{round_number}"
                write_csv(
                    out / "samples" / f"{label}.csv",
                    [
                        {
                            "due_ms": due * 1000,
                            "sent_ms": sent * 1000,
                            "end_ms": end * 1000,
                            "status": status,
                        }
                        for due, sent, end, status in records
                    ],
                )
                p95 = "-" if summary["p95_ms"] is None else f"{summary['p95_ms']:.1f} ms"
                print(
                    f"{label}: {summary['ok_rps']:.0f} rps, p95 {p95}, "
                    f"failed {summary['failure_rate']:.2%} {summary['problems'] or ''}",
                    flush=True,
                )
            # Rewritten every time, so an interrupted run keeps what it measured.
            (out / "runs.json").write_text(json.dumps(runs, indent=2), "utf-8")
    rows = aggregate(runs)
    write_csv(out / "summary.csv", rows)
    note = "median and range of rounds" if official else "EXPLORATORY, busy host, not for publication"
    plot(out / "p95_by_rps.png", rows, f"{args.run.name}: {note}")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
