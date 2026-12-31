"""Load generator for one running stack. bench.py starts it in a container on the Compose network.

It does not run on the Windows host, where asyncio timers fire about 10 ms late. Output is one JSON object per
line. Request texts are never printed.
"""

import asyncio
import hashlib
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections import Counter
from functools import partial
from pathlib import Path

CLIENT_TIMEOUT_S = 2.0
MAX_OUTSTANDING = 256  # open loop: a request due while this many are unanswered is dropped
MIN_OK = 200  # p99 of fewer samples is decided by one or two requests
MAX_LAG_MS = 5.0
GENERATOR_CPUS = 2  # container limit
MAX_GENERATOR_CPU = 0.8
SERVING = (
    "__init__.py",
    "contracts.py",
    "api",
    "data/tfidf.py",
    "runtime/ort_backend.py",
    "runtime/triton_backend.py",
)


def percentile(samples: list[float], q: float) -> float:
    """Nearest rank, so the result is always a latency that was observed."""
    return sorted(samples)[max(math.ceil(q / 100 * len(samples)), 1) - 1]


def serving_sha256(package: Path) -> str:
    """Hash of the code on the request path. It must be the same in the image and in the working tree."""
    files = sorted(
        f
        for name in SERVING
        for f in ([package / name] if name.endswith(".py") else (package / name).glob("*.py"))
    )
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(package).as_posix().encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()


# --- senders: send(i) -> "ok", "timeout" or an error name ------------------------------------


class Http:
    """Keep-alive HTTP/1.1. A general client would spend more CPU per request than the service does."""

    def __init__(self, host: str, port: int, texts: list[str]):
        self._address = host, port
        self._idle = []
        self._requests = []
        for text in texts:
            body = json.dumps({"text": text}).encode()
            head = (
                f"POST /v1/predict HTTP/1.1\r\nHost: {host}:{port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            )
            self._requests.append(head.encode() + body)

    async def send(self, i: int, *, keep_http_504: bool = False) -> str:
        connection = None
        while self._idle and connection is None:
            reader, writer, since = self._idle.pop()
            # Uvicorn closes a connection idle for 5 s. Racing with that is not a failed request.
            if reader.at_eof() or time.monotonic() - since > 4:
                writer.close()
            else:
                connection = reader, writer
        reader, writer = connection or await asyncio.open_connection(*self._address)
        try:
            writer.write(self._requests[i % len(self._requests)])
            head = await reader.readuntil(b"\r\n\r\n")
            await reader.readexactly(int(re.search(rb"(?i)\r\ncontent-length: *(\d+)", head)[1]))
        except BaseException:
            writer.close()
            raise
        self._idle.append((reader, writer, time.monotonic()))
        status = int(head[9:12])
        statuses = {200: "ok"} if keep_http_504 else {200: "ok", 504: "timeout"}
        return statuses.get(status, f"http_{status}")

    async def close(self) -> None:
        for _, writer, _ in self._idle:
            writer.close()


class Grpc:
    """The service's own Triton client with ready tensors, B=1."""

    def __init__(self, address: str, version: str, features):
        from bankserve.runtime.triton_backend import TritonBackend

        self._backend, self._features = TritonBackend(address, version, ""), features

    async def send(self, i: int) -> str:
        from bankserve.contracts import BackendError, BackendTimeout

        row = i % len(self._features)
        try:
            await self._backend.infer(self._features[row : row + 1], CLIENT_TIMEOUT_S)
        except BackendTimeout:
            return "timeout"
        except BackendError as e:
            return type(e).__name__
        return "ok"

    async def close(self) -> None:
        await self._backend.close()


# --- load ------------------------------------------------------------------------------------

# A record is (due, sent, finished, status) in seconds from the start of the window.


async def _attempt(send, i: int, t0: float, due: float | None, records: list) -> None:
    sent = time.perf_counter() - t0
    try:
        async with asyncio.timeout(CLIENT_TIMEOUT_S):
            status = await send(i)
    except TimeoutError:
        status = "timeout"
    except (OSError, EOFError):
        status = "connection"
    records.append((sent if due is None else due, sent, time.perf_counter() - t0, status))


async def closed_loop(send, concurrency: int, seconds: float) -> list[tuple]:
    """Each worker sends its next request when the previous one is answered."""
    records, t0 = [], time.perf_counter()

    async def worker(first: int) -> None:
        i = first
        while time.perf_counter() - t0 < seconds:
            await _attempt(send, i, t0, None, records)
            i += concurrency

    await asyncio.gather(*(worker(i) for i in range(concurrency)))
    return records


def burst_bounds(seconds: float) -> tuple[float, float]:
    start = (seconds - 10) / 2
    return start, start + 10


def schedule(rate: float, seconds: float, burst: bool = False):
    start, end = burst_bounds(seconds)
    segments = (
        [(0, start, rate), (start, end, 5 * rate), (end, seconds, rate)] if burst else [(0, seconds, rate)]
    )
    for first, last, segment_rate in segments:
        yield from (first + i / segment_rate for i in range(round((last - first) * segment_rate)))


async def open_loop(send, rate: float, seconds: float, *, burst: bool = False) -> list[tuple]:
    """Requests are due at fixed times whether or not earlier ones were answered."""
    records, tasks, t0 = [], set(), time.perf_counter()
    for i, due in enumerate(schedule(rate, seconds, burst)):
        if (wait := due - (time.perf_counter() - t0)) > 0:
            await asyncio.sleep(wait)
        if len(tasks) >= MAX_OUTSTANDING:
            now = time.perf_counter() - t0
            records.append((due, now, now, "dropped"))
            await asyncio.sleep(0)  # a late generator never waits above, and answers must still be read
            continue
        task = asyncio.create_task(_attempt(send, i, t0, due, records))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
    if tasks:
        await asyncio.wait(tasks)
    return records


def summarize(records: list[tuple], mode: str, value: float, seconds: float, cpu_s: float) -> dict:
    """Latency runs from the due time, so waiting in the generator or the server's queue is never hidden.

    Percentiles cover successful requests. Failures are counted next to them, over all requests.
    """
    counts = Counter(status for *_, status in records)
    ok = [(end - due) * 1000 for due, _, end, status in records if status == "ok"]
    elapsed = max(seconds, max((end for _, _, end, _ in records), default=0))
    if mode in ("open", "burst"):
        sends = [sent for _, sent, _, _ in records]
        offered = (len(sends) - 1) / (max(sends) - min(sends)) if sends and max(sends) > min(sends) else 0.0
    else:
        # Clip to [0, seconds] so tail drain from a slow final request does not reduce offered concurrency.
        offered = sum(max(0.0, min(end, seconds) - max(sent, 0.0)) for _, sent, end, _ in records) / seconds
    return {
        "mode": mode,
        "value": value,
        "offered": offered,
        "requests": len(records),
        "ok": len(ok),
        "timeouts": counts["timeout"],
        "dropped": counts["dropped"],
        "errors": {s: n for s, n in sorted(counts.items()) if s not in ("ok", "timeout", "dropped")},
        "failure_rate": 1 - len(ok) / len(records) if records else 1.0,
        "elapsed_s": elapsed,
        "ok_rps": len(ok) / elapsed,
        **{f"p{q}_ms": percentile(ok, q) if ok else None for q in (50, 95, 99)},
        "lag_p99_ms": percentile([(sent - due) * 1000 for due, sent, _, _ in records], 99)
        if records
        else None,
        "generator_cpu": cpu_s / elapsed,
    }


def problems(summary: dict) -> list[str]:
    """Why the run says nothing about the service. Slow or failing answers are results, not problems."""
    found = []
    if summary["requests"] < MIN_OK:
        found.append(f"only {summary['requests']} requests, {MIN_OK} needed")
    wanted = summary["value"]
    if summary["mode"] == "burst":
        wanted *= 1 + 40 / summary["window_s"]  # four extra base rates during 10 s
    if summary["offered"] < 0.95 * wanted:
        found.append(f"offered {summary['offered']:.1f} of {wanted:g}")
    if summary["lag_p99_ms"] is None or summary["lag_p99_ms"] > MAX_LAG_MS:
        found.append(f"generator sent late, p99 {summary['lag_p99_ms']} ms")
    if summary["generator_cpu"] > MAX_GENERATOR_CPU:
        found.append(f"generator used {summary['generator_cpu']:.0%} of its CPU limit")
    return found


def saturated(summary: dict) -> bool:
    return summary["failure_rate"] > 0.01 or summary["ok_rps"] < 0.95 * summary["value"]


# --- Triton counters -------------------------------------------------------------------------


def triton_counters(text: str, model: str, version: str) -> dict[str, float]:
    found = {}
    for name in ("nv_inference_count", "nv_inference_exec_count", "nv_inference_queue_duration_us"):
        rows = re.findall(rf"^{name}\{{(.*?)\}} (\S+)$", text, re.M)
        values = [
            float(v)
            for labels, v in rows
            if f'model="{model}"' in labels and f'version="{version}"' in labels
        ]
        if len(values) != 1:
            raise ValueError(f"expected one {name} for {model} version {version}, found {len(values)}")
        found[name] = values[0]
    return found


def batching(before: dict, after: dict) -> dict:
    """Mean batch size and queue time over a window of one server process."""
    delta = {name: after[name] - before[name] for name in before}
    if min(delta.values()) < 0:
        raise ValueError("a counter went down, the server restarted")
    inferences = delta["nv_inference_count"]
    executions = delta["nv_inference_exec_count"]
    ran = inferences > 0 and executions > 0
    return {
        "inferences": inferences,
        "executions": executions,
        "batch_ratio": inferences / executions if ran else None,
        "queue_us": delta["nv_inference_queue_duration_us"] / inferences if ran else None,
    }


# --- entry point -----------------------------------------------------------------------------


async def main(spec: dict) -> None:
    from bankserve import contracts
    from bankserve.data.tfidf import Tfidf

    def emit(**event) -> None:
        print(json.dumps(event), flush=True)

    with open(spec["corpus"], encoding="utf-8") as f:
        texts = [json.loads(line)["raw_text"] for line in f]
    random.Random(contracts.SEED).shuffle(texts)
    if spec["path"] == "http":
        client = Http(spec["host"], 8088, texts)
        with urllib.request.urlopen(f"http://{spec['host']}:8088/health/ready", timeout=5) as r:
            ready = json.load(r)
    else:
        bundle = contracts.load_bundle(Path(spec["bundle"]))
        features = Tfidf(bundle.vocab, bundle.idf).transform([contracts.normalize(t) for t in texts])
        client = Grpc("triton:8002", spec["version"], features)
        ready = None
    first = []
    await _attempt(client.send, 0, time.perf_counter(), None, first)
    emit(
        event="ready",
        ready=ready,
        serving_sha256=serving_sha256(Path(contracts.__file__).parent),
        first_request_ms=(first[0][2] - first[0][1]) * 1000,
        first_status=first[0][3],
    )

    def counters() -> dict:
        with urllib.request.urlopen("http://triton:8003/metrics", timeout=5) as r:
            return triton_counters(r.read().decode(), contracts.TRITON_MODEL_NAME, spec["version"])

    full = False
    for mode, value in spec["loads"]:
        if mode == "open" and full:
            continue
        run = closed_loop if mode == "closed" else open_loop
        await run(client.send, value, spec["warmup"])
        # Every request is answered here, so the counters below belong to the window alone.
        before = counters() if spec["triton"] else None
        emit(event="window")
        process_cpu, loop_cpu = time.process_time(), time.thread_time()
        seconds = spec["seconds"]
        if mode == "burst":
            send = partial(client.send, keep_http_504=True) if spec["path"] == "http" else client.send
            records = await open_loop(send, value, seconds, burst=True)
        else:
            records = await run(client.send, value, seconds)
        # The event loop is limited to one core, and it shares the container with gRPC's own threads.
        cpu = max(time.thread_time() - loop_cpu, (time.process_time() - process_cpu) / GENERATOR_CPUS)
        summary = summarize(records, mode, value, seconds, cpu)
        if mode == "burst":
            summary["window_s"] = seconds
        if spec["triton"]:
            summary["batching"] = batching(before, counters())
        found = problems(summary)
        # Only a valid open-loop run can saturate a target; closed loads between rates must not clear it.
        if mode == "open" and not found and saturated(summary):
            full = True
        emit(event="result", summary=summary | {"problems": found}, records=records)
    await client.close()


if __name__ == "__main__":
    asyncio.run(main(json.loads(sys.argv[1])))
