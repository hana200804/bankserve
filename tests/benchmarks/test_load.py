"""Offline checks of the measuring code, against servers whose behavior is known."""

import argparse
import asyncio
import io
import json
import sys
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from benchmarks import bench, load, micro
from benchmarks.load import (
    MIN_OK,
    Http,
    batching,
    closed_loop,
    open_loop,
    percentile,
    problems,
    saturated,
    summarize,
    triton_counters,
)


def test_percentile_is_the_nearest_rank():
    samples = list(range(100, 0, -1))
    assert [percentile(samples, q) for q in (50, 95, 99, 100)] == [50, 95, 99, 100]
    assert percentile([7.0], 99) == 7.0
    assert percentile([1, 2, 3], 50) == 2 and percentile([1, 2, 3, 4], 50) == 2


def test_open_loop_latency_includes_waiting_for_a_busy_server():
    async def main():
        busy = asyncio.Lock()

        async def one_at_a_time(_):
            async with busy:
                await asyncio.sleep(0.03)
            return "ok"

        # 100 arrive per second and at most 33 are served, so the queue grows for the whole window.
        open_records = await open_loop(one_at_a_time, 100, 0.5)
        closed_records = await closed_loop(one_at_a_time, 1, 0.5)
        return summarize(open_records, "open", 100, 0.5, 0.25), summarize(closed_records, "closed", 1, 0.5, 0)

    opened, closed = asyncio.run(main())
    assert opened["ok"] == 50 and opened["ok_rps"] < 40 and saturated(opened)
    assert opened["p95_ms"] > 900  # the last ones wait for about 50 * 30 ms - 500 ms
    assert opened["generator_cpu"] == pytest.approx(0.25 / opened["elapsed_s"])
    assert 28 <= closed["p50_ms"] < 100
    # Open-loop offered rate and failure-rate saturation threshold.
    steady = [(i * 0.02, i * 0.02, i * 0.02 + 0.005, "ok") for i in range(50)]
    assert summarize(steady, "open", 50, 1.0, 0)["offered"] == pytest.approx(50.0)
    assert saturated({"failure_rate": 0.02, "ok_rps": 50.0, "value": 50})
    assert not saturated({"failure_rate": 0.01, "ok_rps": 50.0, "value": 50})


def test_a_stalled_generator_shows_in_latency_and_is_refused():
    async def main():
        async def send(i):
            if i == 10:
                time.sleep(0.3)  # blocks the event loop, so the following requests go out late
            return "ok"

        return summarize(await open_loop(send, 400, 1.0), "open", 400, 1.0, 0)

    summary = asyncio.run(main())
    assert summary["ok"] == 400 and summary["p95_ms"] > 200
    assert any("late" in problem for problem in problems(summary))


def test_open_loop_drops_instead_of_queueing_without_limit(monkeypatch):
    monkeypatch.setattr("benchmarks.load.MAX_OUTSTANDING", 5)

    async def main():
        async def send(_):
            await asyncio.sleep(1)
            return "ok"

        return summarize(await open_loop(send, 100, 0.3), "open", 100, 0.3, 0)

    summary = asyncio.run(main())
    assert (summary["requests"], summary["ok"], summary["dropped"]) == (30, 5, 25)
    assert summary["ok_rps"] == pytest.approx(summary["ok"] / summary["elapsed_s"])
    assert summary["failure_rate"] == pytest.approx(25 / 30)


def test_http_client_counts_every_kind_of_failure(monkeypatch):
    monkeypatch.setattr("benchmarks.load.CLIENT_TIMEOUT_S", 0.3)
    connections = []

    async def serve(reader, writer):
        connections.append(writer)
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                size = int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
                text = json.loads(await reader.readexactly(size))["text"]
                if text == "hang":
                    await asyncio.sleep(1)
                    return
                if text == "cut":
                    writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 10\r\n\r\nabc")
                    return
                writer.write(b"HTTP/1.1 %s X\r\ncontent-length: 2\r\n\r\n{}" % text.encode())
        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()

    async def main():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        texts = ["200", "200", "503", "429", "504", "hang", "cut"]
        client = Http("127.0.0.1", port, texts)
        records = await open_loop(client.send, 20, len(texts) / 20)
        # One failed request must not poison the connection of the next one.
        again = await open_loop(client.send, 20, 2 / 20)
        # The server may be closing a connection this old, so it must not be used again.
        client._idle = [(r, w, since - 4.5) for r, w, since in client._idle]
        opened = len(connections)
        assert await client.send(0) == "ok" and len(connections) == opened + 1
        assert await client.send(4, keep_http_504=True) == "http_504"
        await client.close()
        server.close()
        return summarize(records, "open", 20, 0.35, 0), [status for *_, status in again]

    summary, again = asyncio.run(main())
    assert (summary["ok"], summary["timeouts"]) == (2, 2)  # the service's 504 and the client's own deadline
    assert summary["errors"] == {"connection": 1, "http_429": 1, "http_503": 1}
    assert summary["failure_rate"] == pytest.approx(5 / 7)
    assert again == ["ok", "ok"] and len(connections) < 10


def good_run(**changes) -> dict:
    run = {"mode": "open", "requests": 3000, "offered": 50.0, "value": 50}
    run |= {"lag_p99_ms": 0.5, "generator_cpu": 0.1}
    return run | changes


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"requests": MIN_OK - 1}, "requests"),
        ({"offered": 40.0}, "offered"),
        ({"lag_p99_ms": 20.0}, "late"),
        ({"generator_cpu": 0.95}, "CPU"),
    ],
)
def test_a_run_without_enough_load_is_refused(changes, reason):
    assert problems(good_run()) == []
    (problem,) = problems(good_run(**changes))
    assert reason in problem


def test_closed_loop_offered_uses_measurement_window_only():
    # 31 workers finish at 5.0s; 1 worker hits a 2.0s timeout at 4.8s, extending drain to 6.8s.
    steady = [(t * 0.2, t * 0.2, (t + 1) * 0.2, "ok") for _ in range(31) for t in range(25)]
    straggler = [(t * 0.2, t * 0.2, (t + 1) * 0.2, "ok") for t in range(24)] + [(4.8, 4.8, 6.8, "timeout")]
    tail = summarize(steady + straggler, "closed", 32, 5.0, 0)
    assert tail["offered"] == pytest.approx(32.0) and problems(tail) == []
    # A generator that genuinely only keeps half the workers busy is still flagged.
    half = [(t * 0.2, t * 0.2, (t + 1) * 0.2, "ok") for _ in range(16) for t in range(25)]
    under = summarize(half, "closed", 32, 5.0, 0)
    assert under["offered"] == pytest.approx(16.0)
    assert any("offered" in p for p in problems(under))
    # A 30 s burst at 50/s averages 117/s, so sending only the base rate means the burst never happened.
    burst = good_run(mode="burst", window_s=30, value=50)
    assert any("offered" in p for p in problems(burst | {"offered": 50}))
    assert problems(burst | {"offered": 116}) == []


METRICS = """\
# TYPE nv_inference_count counter
nv_inference_count{model="bank_intent",version="1"} %d
nv_inference_count{model="other",version="1"} 999
nv_inference_exec_count{model="bank_intent",version="1"} %d
nv_inference_queue_duration_us{model="bank_intent",version="1"} %d
"""


def test_batch_ratio_comes_from_counter_differences():
    before, after = (
        triton_counters(METRICS % v, "bank_intent", "1") for v in ((100, 90, 1000), (400, 190, 7000))
    )
    result = batching(before, after)
    assert (result["batch_ratio"], result["queue_us"]) == (3.0, 20.0)
    with pytest.raises(ValueError, match="restarted"):
        batching(after, before)
    # Any single counter decreasing must still be caught as a restart.
    for values in ((200, 80, 2000), (200, 120, 500)):
        with pytest.raises(ValueError, match="restarted"):
            batching(before, triton_counters(METRICS % values, "bank_intent", "1"))
    assert batching(after, after) == {
        "inferences": 0.0,
        "executions": 0.0,
        "batch_ratio": None,
        "queue_us": None,
    }
    with pytest.raises(ValueError, match="version 2"):
        triton_counters(METRICS % (1, 1, 1), "bank_intent", "2")


def test_load_main_saturation_problems_and_zero_inference_triton(monkeypatch, tmp_path, capsys):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"raw_text": "chao"}\n', encoding="utf-8")

    class FakeHttp:
        def __init__(self, *_):
            pass

        async def send(self, _, *, keep_http_504=False):
            return "http_504" if keep_http_504 else "ok"

        async def close(self):
            pass

    def fake_urlopen(url, timeout=5):
        body = (METRICS % (100, 90, 1000)).encode() if url.endswith("/metrics") else b'{"status":"ready"}'
        return nullcontext(io.BytesIO(body))

    monkeypatch.setattr(load, "Http", FakeHttp)
    monkeypatch.setattr(load.urllib.request, "urlopen", fake_urlopen)

    def run_case(loads, records_by_load, *, triton=False, seconds=5.0):
        async def fake_loop(mode, send, value, seconds):
            if mode == "burst":
                assert await send(0) == "http_504"
            return [] if seconds == 0 else records_by_load[(mode, value)]

        monkeypatch.setattr(
            load,
            "open_loop",
            lambda s, v, sec, burst=False: fake_loop("burst" if burst else "open", s, v, sec),
        )
        monkeypatch.setattr(load, "closed_loop", lambda s, v, sec: fake_loop("closed", s, v, sec))
        spec = {
            "path": "http",
            "host": "api",
            "triton": triton,
            "version": "1",
            "corpus": str(corpus),
            "loads": loads,
            "warmup": 0,
            "seconds": seconds,
        }
        asyncio.run(load.main(spec))
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        return [e["summary"] for e in events if e["event"] == "result"]

    valid_open = [(i * 0.02, i * 0.02, i * 0.02 + 0.005, "ok") for i in range(250)]
    saturated_open = [
        (i * 0.02, i * 0.02, i * 0.02 + 0.005, "http_503" if i % 2 else "ok") for i in range(250)
    ]
    problem_open = [(i * 0.02, i * 0.02, i * 0.02 + 0.005, "ok") for i in range(10)]  # < MIN_OK -> problem
    valid_closed = [(i * 0.02, i * 0.02, (i + 1) * 0.02, "ok") for i in range(250)]

    # M1: a run with generator problems must not skip higher open rates.
    out = run_case([("open", 50), ("open", 100)], {("open", 50): problem_open, ("open", 100): valid_open})
    assert [(r["mode"], r["value"]) for r in out] == [("open", 50), ("open", 100)]

    # M5: a closed load between open rates must not clear saturation.
    out = run_case(
        [("open", 50), ("closed", 1), ("open", 100)],
        {("open", 50): saturated_open, ("closed", 1): valid_closed, ("open", 100): valid_open},
    )
    assert [(r["mode"], r["value"]) for r in out] == [("open", 50), ("closed", 1)]

    # A stress window still runs after saturation of the constant-rate ladder.
    out = run_case(
        [("open", 50), ("burst", 50)],
        {("open", 50): saturated_open, ("burst", 50): valid_open},
        seconds=30,
    )
    assert [r["mode"] for r in out] == ["open", "burst"]
    assert out[1]["window_s"] == 30 and out[1]["offered"] == pytest.approx(50.0)

    # H5: Triton target with 100% failures records failure_rate=1.0 and None batching instead of crashing.
    all_failed = [(i * 0.02, i * 0.02, i * 0.02 + 0.005, "http_503") for i in range(250)]
    (triton_fail,) = run_case([("open", 50)], {("open", 50): all_failed}, triton=True)
    assert triton_fail["failure_rate"] == 1.0
    assert triton_fail["batching"]["batch_ratio"] is None and triton_fail["batching"]["queue_us"] is None


def test_aggregate_reports_the_median_and_range_of_valid_rounds():
    def run(p95, problems=()):
        numbers = {m: 1.0 for m in bench.METRICS if m not in ("batch_ratio", "queue_us")} | {"p95_ms": p95}
        return (
            {"target": "ort-fp32", "mode": "open", "value": 50, "problems": list(problems)}
            | numbers
            | {"batching": {"batch_ratio": 2.5, "queue_us": 12.0}}
        )

    (row,) = bench.aggregate([run(9.0), run(4.0), run(5.0), run(500.0, ["generator sent late"])])
    assert (row["rounds"], row["valid_rounds"]) == (4, 3)
    assert (row["p95_ms_min"], row["p95_ms"], row["p95_ms_max"]) == (4.0, 5.0, 9.0)
    assert (row["batch_ratio"], row["queue_us"]) == (2.5, 12.0)
    (row,) = bench.aggregate([run(500.0, ["generator sent late"])])
    assert row["valid_rounds"] == 0 and row["p95_ms"] is None
    (row,) = bench.aggregate([run(None), run(1800.0), run(None)])
    assert row["valid_rounds"] == 3 and row["p95_ms"] is None and row["p95_ms_max"] is None
    assert bench.resources(
        {"clock_s": 10.0, "cpu_s": 2.0, "rss_mb": 50.0, "peak_mb": 60.0},
        {"clock_s": 12.0, "cpu_s": 3.5, "rss_mb": 55.0, "peak_mb": 70.0},
    ) == {"cpu_cores": pytest.approx(0.75), "rss_mb": 55.0, "peak_mb": 70.0}


def test_an_interrupted_benchmark_continues_in_the_same_order():
    assert bench.remaining(["a", "b"], 2, []) == [(1, "a"), (1, "b"), (2, "b"), (2, "a")]
    done = [{"round": 1, "target": "a"}, {"round": 1, "target": "a"}, {"round": 1, "target": "b"}]
    assert bench.remaining(["a", "b"], 2, done) == [(2, "b"), (2, "a")]


def test_another_running_stack_is_refused_and_left_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "output", lambda *_: "signa-db-1\nbankserve-api-ort-1")
    monkeypatch.setattr(bench.subprocess, "run", lambda *_, **__: pytest.fail("must not touch Docker"))
    with pytest.raises(RuntimeError, match="bankserve-api-ort-1"):
        with bench.stack(bench.TARGETS["ort-fp32"], tmp_path):
            pass

    # H4: gRPC targets start only triton and measure only its container.
    commands = []
    monkeypatch.setattr(bench, "output", lambda *_: "")
    monkeypatch.setattr(
        bench.subprocess,
        "run",
        lambda cmd, **_: commands.append(cmd) or SimpleNamespace(returncode=0, stderr=""),
    )
    with bench.stack(bench.TARGETS["grpc-off"], tmp_path) as (containers, _):
        assert containers == [f"{bench.PROJECT}-triton-1"]
    assert commands[0][-1] == "triton" and "api-triton" not in commands[0]
    commands.clear()
    with bench.stack(bench.TARGETS["triton-off"], tmp_path) as (containers, _):
        assert containers == [f"{bench.PROJECT}-api-triton-1", f"{bench.PROJECT}-triton-1"]
    assert commands[0][-2:] == ["api-triton", "triton"]


def test_bench_loads_official_plot_and_compose(monkeypatch, tmp_path):
    # M5: open rates must strictly ascend.
    assert bench.parse_loads("c1,r50,c8,r100") == [("closed", 1), ("open", 50), ("closed", 8), ("open", 100)]
    for bad in ("r100,r50", "r50,r50", "r100,c1,r50"):
        with pytest.raises(argparse.ArgumentTypeError):
            bench.parse_loads(bad)
    with pytest.raises(SystemExit):
        bench.main(["--run", str(tmp_path), "--suite", "explore", "--loads", "r100,r50"])

    # M10: official requires release suite, un-overridden settings, and clean git.
    release = dict(bench.SUITES["release"])
    assert bench.is_official("release", release, git_dirty=False)
    assert not bench.is_official("explore", release, git_dirty=False)
    assert not bench.is_official("release", release, git_dirty=True)
    for override in ({"loads": "r50"}, {"warmup": 2}, {"seconds": 5}, {"rounds": 1}):
        assert not bench.is_official("release", release | override, git_dirty=False)

    # M10: plot marks points with failure_rate > 1% as hollow circles.
    import matplotlib.pyplot as plt

    hollow = []
    real_close = plt.close

    def inspect_close(fig):
        for line in fig.axes[0].lines:
            if line.get_markerfacecolor() == "white" and len(line.get_xdata()):
                hollow.append((list(line.get_xdata()), list(line.get_ydata())))
        real_close(fig)

    monkeypatch.setattr(plt, "close", inspect_close)
    png = tmp_path / "p95.png"
    bench.plot(
        png,
        [
            {
                "target": "ort-fp32",
                "mode": "open",
                "value": 50,
                "ok_rps": 50.0,
                "p95_ms": 5.0,
                "p95_ms_min": 4.5,
                "p95_ms_max": 5.5,
                "failure_rate": 0.01,
            },
            {
                "target": "ort-fp32",
                "mode": "open",
                "value": 100,
                "ok_rps": 80.0,
                "p95_ms": 20.0,
                "p95_ms_min": 18.0,
                "p95_ms_max": 22.0,
                "failure_rate": 0.05,
            },
        ],
        "test",
    )
    assert png.exists() and hollow == [([80.0], [20.0])]

    # H6: equal stack budgets (3 CPU, 1536m) and fast-start / 30s steady-state healthchecks.
    services = yaml.safe_load((bench.ROOT / "compose.yaml").read_text("utf-8"))["services"]
    assert (services["api-ort"]["cpus"], services["api-ort"]["mem_limit"]) == (3, "1536m")
    assert (services["api-triton"]["cpus"], services["api-triton"]["mem_limit"]) == (2, "512m")
    assert (services["triton"]["cpus"], services["triton"]["mem_limit"]) == (1, "1g")
    for name in ("api-ort", "api-triton", "triton"):
        hc = services[name]["healthcheck"]
        assert hc["interval"] == "30s" and hc["start_period"] and hc["start_interval"]


def test_micro_measures_host_before_and_alternates_case_order(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "vocab.json").write_text('{"aa": 0}', encoding="utf-8")
    np.save(run_dir / "idf.npy", np.ones(8192, dtype=np.float32))
    for name in ("fp32.onnx", "int8.onnx"):
        (run_dir / name).write_bytes(b"0")

    events = []
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(set_num_threads=lambda _: None, inference_mode=nullcontext, from_numpy=lambda x: x),
    )
    monkeypatch.setitem(sys.modules, "bankserve.train.mlp", SimpleNamespace(load_model=lambda _: lambda x: x))
    monkeypatch.setattr(micro, "ROOT", tmp_path)
    monkeypatch.setattr(micro, "load_split", lambda *_: SimpleNamespace(raw_texts=["aa"] * 32))
    monkeypatch.setattr(
        micro, "create_session", lambda _: SimpleNamespace(run=lambda *_: [np.ones((1, 2), np.float32)])
    )
    monkeypatch.setattr(micro, "sklearn_transform", lambda v, idf: micro.Tfidf(v, idf).transform_one)
    monkeypatch.setattr(micro, "describe", lambda: events.append("describe") or {"host_cpu_busy_before": 0.1})
    monkeypatch.setattr(micro, "host_cpu_busy", lambda: events.append("after") or 0.2)
    monkeypatch.setattr(
        micro, "timed", lambda call, inputs, _: events.append((id(call), len(inputs))) or [1.0]
    )

    assert micro.main(["--run", str(run_dir), "--seconds", "0.01", "--rounds", "2"]) == 0
    assert events[0] == "describe" and events[-1] == "after"
    calls = events[1:-1]
    half = len(calls) // 2
    assert half > 1 and calls[half:] == list(reversed(calls[:half]))
