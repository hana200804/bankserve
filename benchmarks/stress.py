"""Analyze a saved benchmark offline: python -m benchmarks.stress RUN_DIR."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import linear_regression

from benchmarks.load import burst_bounds, percentile


def read_samples(path):
    with path.open(encoding="utf-8", newline="") as file:
        return [(float(r["due_ms"]), float(r["end_ms"]), r["status"]) for r in csv.DictReader(file)]


def p95(samples):
    latencies = [end - due for due, end, status in samples if status == "ok"]
    return percentile(latencies, 95) if latencies else None


def burst_report(samples, seconds):
    start, end = burst_bounds(seconds)
    buckets = {name: [] for name in ("base", "burst", "after")}
    windows, by_second = defaultdict(list), defaultdict(list)
    for sample in samples:
        due = sample[0]
        by_second[int(due // 1000)].append(sample)
        phase = "base" if due < start * 1000 else "burst" if due < end * 1000 else "after"
        buckets[phase].append(sample)
        if phase == "after":
            windows[int((due - end * 1000) // 1000)].append(sample)

    phases = {}
    for (name, rows), at in zip(buckets.items(), (0, start, end), strict=True):
        counts = Counter(status for _, _, status in rows)
        phases[name] = {
            "start_s": at, "requests": len(rows), "ok": counts.pop("ok", 0), "p95_ms": p95(rows),
            "timeouts": counts.pop("timeout", 0), "dropped": counts.pop("dropped", 0), "errors": dict(counts),
        }  # fmt: skip

    baseline = phases["base"]["p95_ms"]
    streak, recovery = 0, None
    if baseline is not None:
        # A partial final second, or one with a failed or missing answer, cannot confirm recovery.
        for second in range(int(seconds - end)):
            rows = windows[second]
            clean = bool(rows) and all(status == "ok" for _, _, status in rows)
            streak = streak + 1 if clean and p95(rows) <= 1.2 * baseline else 0
            if streak == 5:
                recovery = second - 4
                break
    latency = [{"start_s": second, "p95_ms": p95(rows)} for second, rows in sorted(by_second.items())]
    return {"phases": phases, "recovery_s": recovery, "seconds": latency}


def soak_report(samples, history):
    bins = defaultdict(list)
    for sample in samples:
        bins[int(sample[0] // 60_000)].append(sample)
    minutes = []
    for i in range(max(bins, default=0) + 1):
        rows = bins[i]
        ok = sum(status == "ok" for _, _, status in rows)
        minutes.append({"start_s": i * 60, "requests": len(rows), "ok": ok, "p95_ms": p95(rows)})

    readings = defaultdict(list)
    for point in history:
        for name, usage in point["containers"].items():
            readings[name].append((point["elapsed_s"], usage["rss_mb"]))
    rss = {}
    for name, points in readings.items():
        after = [(elapsed / 60, mb) for elapsed, mb in points if elapsed >= 300]
        slope = linear_regression(*zip(*after, strict=True)).slope if len(after) >= 5 else None
        rss[name] = {
            "readings": [{"elapsed_s": s, "rss_mb": mb} for s, mb in points],
            "slope_mb_per_min": slope,
        }
    return {"minutes": minutes, "rss": rss}


def plot(path, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_rss = any(run.get("rss") for run in report)
    figure, axes = plt.subplots(
        1 + has_rss, figsize=(9, 3 + 3 * has_rss), layout="constrained", squeeze=False
    )
    latency = axes[0, 0]
    for run in report:
        periods = run["seconds"] if "phases" in run else run["minutes"]
        if "phases" in run:
            latency.axvspan(run["phases"]["burst"]["start_s"], run["phases"]["after"]["start_s"], alpha=0.1)
        latency.plot([p["start_s"] for p in periods], [p["p95_ms"] for p in periods], "o-", label=run["run"])
        for name, series in run.get("rss", {}).items():
            points = series["readings"]
            axes[1, 0].plot(
                [p["elapsed_s"] for p in points],
                [p["rss_mb"] for p in points],
                "o-",
                label=f"{run['run']} {name}",
            )
    for axis, ylabel in zip(axes[:, 0], ("p95 latency (ms)", "RSS (MB)"), strict=False):
        axis.set(xlabel="Seconds since start", ylabel=ylabel)
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    root = parser.parse_args(argv).run_dir
    report = []
    print("Run\tInterval\tRequests\tOK\tp95 (ms)\tTimeouts\tDropped\tErrors")
    for run in json.loads((root / "runs.json").read_text("utf-8")):
        label = f"{run['target']}-{run['mode']}{run['value']}-r{run['round']}"
        samples = read_samples(root / "samples" / f"{label}.csv")
        if run["mode"] == "burst":
            result = burst_report(samples, run["window_s"])
            periods = list(result["phases"].items())
        else:
            result = soak_report(samples, run.get("usage_over_time", []))
            periods = [(f"min {i}", row) for i, row in enumerate(result["minutes"], 1)]
        for interval, row in periods:
            value = row["p95_ms"]
            p95_cell = "-" if value is None else f"{value:.2f}"
            errors = ", ".join(f"{s}={n}" for s, n in sorted(row.get("errors", {}).items())) or "-"
            print(
                f"{label}\t{interval}\t{row['requests']}\t{row['ok']}\t{p95_cell}\t"
                f"{row.get('timeouts', '-')}\t{row.get('dropped', '-')}\t{errors}"
            )
        if "recovery_s" in result:
            recovered = result["recovery_s"]
            print(f"Recovery: {recovered} s" if recovered is not None else "Recovery: not observed")
        report.append({"run": label} | result)
    (root / "stress.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(root / "stress.png", report)


if __name__ == "__main__":
    main()
