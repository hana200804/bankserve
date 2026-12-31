import argparse
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from benchmarks import bench, load, stress


def test_burst_schedule_and_release_settings(monkeypatch, tmp_path, capsys):
    assert bench.parse_loads("r50,b50,r100") == [("open", 50), ("burst", 50), ("open", 100)]
    with pytest.raises(argparse.ArgumentTypeError):
        bench.parse_loads("r100,b50,r50")
    monkeypatch.setattr(
        bench, "load_split", lambda *_: pytest.fail("must reject invalid duration before loading data")
    )
    with pytest.raises(SystemExit) as raised:
        bench.main(["--run", str(tmp_path), "--suite", "explore", "--loads", "b50", "--seconds", "10"])
    assert raised.value.code == 2
    assert "longer than 10 seconds" in capsys.readouterr().err
    due = list(load.schedule(50, 30, burst=True))
    assert due[:500] == [i / 50 for i in range(500)]
    assert due[500:3000] == [10 + i / 250 for i in range(2500)]
    assert due[3000:] == [20 + i / 50 for i in range(500)]
    assert list(load.schedule(50, 30)) == [i / 50 for i in range(1500)]

    release = {"loads": "c32,r50,r400", "warmup": 15, "seconds": 60, "rounds": 3}
    assert bench.SUITES["release"] == release
    assert bench.SUITES["explore"] == {"loads": "c1,c8,c32,r50", "warmup": 2, "seconds": 5, "rounds": 1}
    assert bench.is_official("release", release, git_dirty=False)
    assert not bench.is_official("explore", release, git_dirty=False)
    assert not bench.is_official("release", release | {"loads": "c32,b50,r400"}, git_dirty=False)
    assert not bench.is_official("release", release | {"seconds": 120}, git_dirty=False)


@pytest.mark.parametrize(("seconds", "times"), [(60, [0, 60]), (125, [0, 60, 120, 125])])
def test_measure_records_cgroup_usage_without_moving_the_release_reading(
    monkeypatch, tmp_path, seconds, times
):
    now = 1000.0
    initial = now
    containers = [f"{bench.PROJECT}-api-triton-1", f"{bench.PROJECT}-triton-1"]

    def sleep(delay):
        nonlocal now
        now += delay

    def events():
        yield '{"event":"window"}'
        sleep(initial + seconds - now)
        yield '{"event":"result","summary":{},"records":[]}'

    def usage(container):
        return {
            "clock_s": now,
            "cpu_s": now * 2,
            "rss_mb": now - initial + containers.index(container),
            "peak_mb": 500,
        }

    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    monkeypatch.setattr(bench, "stack", lambda *_: nullcontext((containers, 1)))
    monkeypatch.setattr(bench, "started_at", lambda _: "boot")
    monkeypatch.setattr(bench, "usage", usage)
    monkeypatch.setattr(bench.subprocess, "run", lambda *_, **__: pytest.fail("must not call Docker"))
    monkeypatch.setattr(
        bench.subprocess,
        "Popen",
        lambda *_, **__: nullcontext(SimpleNamespace(stdout=events(), returncode=0)),
    )
    _, [(row, _)] = bench.measure(
        "triton-off", tmp_path, tmp_path, [], SimpleNamespace(seconds=seconds, warmup=2), ""
    )
    history = row["usage_over_time"]
    assert [p["elapsed_s"] for p in history] == times
    assert [p["containers"]["api-triton"]["rss_mb"] for p in history] == times
    assert [p["containers"]["triton"]["rss_mb"] for p in history] == [t + 1 for t in times]
    assert row["containers"]["api-triton"] == {"cpu_cores": 2, "rss_mb": 0.85 * seconds, "peak_mb": 500}
    assert row["containers"]["triton"]["rss_mb"] == 0.85 * seconds + 1
    assert row["cpu_cores"] == 4 and row["rss_mb"] == 2 * 0.85 * seconds + 1


def test_a_late_request_is_charged_to_its_due_phase(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text("due_ms,sent_ms,end_ms,status\n9990,20000,21000,ok\n10000,10000,11500,ok\n", "utf-8")
    report = stress.burst_report(stress.read_samples(path), 30)
    assert [(row["requests"], row["p95_ms"]) for row in report["phases"].values()] == [
        (1, 11010),
        (1, 1500),
        (0, None),
    ]
    assert report["recovery_s"] is None
    assert report["seconds"] == [{"start_s": 9, "p95_ms": 11010}, {"start_s": 10, "p95_ms": 1500}]


@pytest.mark.parametrize("relapse", [13, None])
def test_recovery_restarts_on_a_relapse_or_an_empty_second(relapse):
    rows = [(0, 10, "ok")]
    for second, latency in enumerate([8, 12, relapse, 10, 10, 10, 10, 10]):
        due = 20_000 + second * 1000
        if latency is not None:
            rows.append((due, due + latency, "ok"))
    assert stress.burst_report(rows, 30)["recovery_s"] == 3
    assert stress.burst_report(rows[:-1], 30)["recovery_s"] is None


def test_fast_answers_among_rejections_are_not_a_recovery():
    rows = [(0, 10, "ok")]
    for due in range(20_000, 30_000, 1000):
        rows += [(due, due + 5, "ok"), (due, due + 1, "http_429")]
    assert stress.burst_report(rows, 30)["recovery_s"] is None


def test_a_partial_second_cannot_confirm_recovery():
    rows = [(0, 10, "ok"), *[(due, due + 10, "ok") for due in range(24_500, 29_000, 1000)]]
    assert stress.burst_report(rows, 29)["recovery_s"] is None


def test_soak_bins_and_rss_slope_use_elapsed_time_after_five_minutes():
    samples = [(59_999, 60_012, "ok"), (60_000, 60_030, "ok"), (180_000, 180_010, "http_503")]
    history = [
        {
            "elapsed_s": at,
            "containers": {
                "api": {"rss_mb": 1000 if at < 300 else 20 + at / 60 * 2.5},
                **({"triton": {"rss_mb": 30}} if at != 552 else {}),
            },
        }
        for at in (0, 299, 300, 359, 420, 481, 552)
    ]
    report = stress.soak_report(samples, history)
    assert [(r["requests"], r["ok"], r["p95_ms"]) for r in report["minutes"]] == [
        (1, 1, 13),
        (1, 1, 30),
        (0, 0, None),
        (1, 0, None),
    ]
    assert report["rss"]["api"]["slope_mb_per_min"] == pytest.approx(2.5)
    assert len(report["rss"]["api"]["readings"]) == 7
    assert report["rss"]["triton"]["slope_mb_per_min"] is None


def test_offline_report_when_every_request_is_refused(tmp_path, capsys):
    (tmp_path / "runs.json").write_text(
        json.dumps(
            [
                {"target": "ort-fp32", "mode": "burst", "value": 50, "round": 1, "window_s": 30},
                {"target": "ort-fp32", "mode": "open", "value": 50, "round": 1},
            ]
        ),
        "utf-8",
    )
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "ort-fp32-burst50-r1.csv").write_text(
        "due_ms,sent_ms,end_ms,status\n0,0,1,http_503\n10000,10000,10001,http_429\n"
        "10100,10100,10101,http_504\n10200,10200,10200,dropped\n10300,10300,12300,timeout\n"
        "20000,20000,20001,http_503\n",
        "utf-8",
    )
    (samples / "ort-fp32-open50-r1.csv").write_text(
        "due_ms,sent_ms,end_ms,status\n0,0,1,http_503\n",
        "utf-8",
    )
    stress.main([str(tmp_path)])
    burst, soak = json.loads((tmp_path / "stress.json").read_text("utf-8"))
    assert burst["recovery_s"] is None
    phase = burst["phases"]["burst"]
    assert (phase["requests"], phase["ok"], phase["p95_ms"]) == (4, 0, None)
    assert (phase["errors"], phase["timeouts"], phase["dropped"]) == ({"http_429": 1, "http_504": 1}, 1, 1)
    assert soak["rss"] == {} and soak["minutes"][0]["p95_ms"] is None
    assert "http_429=1, http_504=1" in capsys.readouterr().out
    assert (tmp_path / "stress.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
