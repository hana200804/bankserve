import asyncio
import json
import logging
import sys
import time
import unicodedata
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import ProcessCollector
from prometheus_client.parser import text_string_to_metric_families

from bankserve.api.app import MAX_BODY_BYTES, create_app
from bankserve.api.settings import Settings
from bankserve.contracts import N_LABELS, BackendError, BackendTimeout, BackendUnavailable, normalize

SECRET = "bimat4111222233334444"


class FakeBackend:
    """Same weights as the `bundle` fixture: word i of WORDS scores label i."""

    name = "ort"
    model_version = "7"

    def __init__(self, result=None, delay=0.0, loaded_version="7"):
        self.result, self.delay, self.loaded_version = result, delay, loaded_version
        self.calls, self.closed, self.timeouts = 0, False, []

    async def infer(self, features, timeout_s):
        self.calls += 1
        self.timeouts.append(timeout_s)
        assert 0 < timeout_s <= 5
        await asyncio.sleep(self.delay)
        if isinstance(self.result, Exception):
            raise self.result
        return features[:, :N_LABELS] * np.float32(20) if self.result is None else self.result

    async def ready(self):
        if isinstance(self.result, Exception):
            raise self.result
        return self.loaded_version == self.model_version

    async def close(self):
        self.closed = True


def make_app(bundle, backend=None, **settings):
    return create_app(bundle, backend or FakeBackend(), Settings(**{"timeout_s": 5.0, **settings}))


def post(app, text, **extra):
    with TestClient(app) as client:
        return client.post("/v1/predict", json={"text": text, **extra})


def assert_error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "request_id"}
    assert body["error"]["code"] == code and body["error"]["request_id"]


def test_predict_returns_ranked_labels_and_closes_backend(bundle):
    backend = FakeBackend()
    r = post(make_app(bundle, backend), "  Mất THẺ thẻ thẻ ")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "model_version", "backend", "predictions", "route"}
    assert (body["model_version"], body["backend"], body["route"]) == ("7", "ort", "suggest")
    # WORDS[0] is "thẻ", WORDS[2] is "mất"; remaining labels tie and keep their label order.
    assert [p["label"] for p in body["predictions"]] == ["label_00", "label_02", "label_01"]
    assert backend.closed


@pytest.mark.parametrize("top_k", [1, 2, 3, 4, 5])
def test_top_k_and_score_sum(bundle, top_k):
    logits = np.linspace(0, 3, N_LABELS, dtype=np.float32)[None]
    scores = [
        p["score"]
        for p in post(make_app(bundle, FakeBackend(logits)), "thẻ", top_k=top_k).json()["predictions"]
    ]
    expected = np.sort(np.exp(logits[0]) / np.exp(logits[0]).sum())[::-1][:top_k]
    np.testing.assert_allclose(scores, expected, rtol=1e-5)
    assert sum(scores) < 1


@pytest.mark.parametrize(("threshold", "route"), [(0.0, "suggest"), (0.99, "suggest"), (1.1, "human_review")])
def test_route_follows_threshold(make_bundle, threshold, route):
    r = post(make_app(make_bundle(threshold=threshold)), "thẻ").json()
    assert r["route"] == route and len(r["predictions"]) == 3


def test_guard_routes_to_a_person_and_preserves_predictions(bundle):
    logits = np.zeros((1, N_LABELS), dtype=np.float32)
    logits[0, 0] = 20
    backend = FakeBackend(logits)
    with TestClient(make_app(bundle, backend)) as client:

        def predict(text):
            response = client.post("/v1/predict", json={"text": text})
            assert response.status_code == 200
            return response.json()

        question = predict("Có cần khóa thẻ không?")
        denial = predict(unicodedata.normalize("NFD", f"TÔI  KHÔNG BỊ mất thẻ {SECRET}"))
        pair = predict("Tôi muốn khóa thẻ và đổi mã PIN")
        empty = predict("Không hề xyzzy")
        metrics = client.get("/metrics").text
    assert question["route"] == "suggest"
    for body in (denial, pair):
        assert body["route"] == "human_review"
        assert body["predictions"] == question["predictions"]
    assert empty["route"] == "human_review" and empty["predictions"] == []
    assert backend.calls == 3
    assert "bankserve_guard_hits_total 3.0" in metrics
    assert SECRET not in metrics


def test_empty_vector_goes_to_a_person_without_inference(make_bundle):
    backend = FakeBackend()
    r = post(make_app(make_bundle(threshold=0.0), backend), "xyzzy 😀")
    assert r.status_code == 200
    assert r.json()["route"] == "human_review" and r.json()["predictions"] == []
    assert backend.calls == 0


def test_nfd_and_nfc_inputs_agree(bundle):
    app = make_app(bundle)
    text = "Mất thẻ, chuyển khoản"
    nfc, nfd = (post(app, unicodedata.normalize(form, text)).json() for form in ("NFC", "NFD"))
    assert nfc["predictions"] and nfc["predictions"] == nfd["predictions"] and nfc["route"] == nfd["route"]


JSON = {"content-type": "application/json"}


@pytest.mark.parametrize(
    ("content", "headers"),
    [
        (json.dumps({"text": SECRET, "top_k": 6}), JSON),
        (json.dumps({"text": SECRET, "top_k": 0}), JSON),
        (json.dumps({"text": SECRET, "top_k": "3"}), JSON),
        (json.dumps({"text": SECRET, SECRET: 1}), JSON),
        (json.dumps({"text": [SECRET]}), JSON),
        (json.dumps({"text": SECRET + "a" * 1000}), JSON),
        (json.dumps({"text": "   "}), JSON),
        (json.dumps({"top_k": 3}), JSON),
        (json.dumps([SECRET]), JSON),
        ('{"text": "' + SECRET, JSON),
        ('{"text": "\\ud800' + SECRET + '"}', JSON),
        (b'{"text": "\xff' + SECRET.encode() + b'"}', JSON),
        ("[" * 10_000 + SECRET, JSON),
        (b"", JSON),
        (json.dumps({"text": SECRET + " " * MAX_BODY_BYTES}), JSON),
        (json.dumps({"text": SECRET}), {"content-type": "text/plain"}),
        (json.dumps({"text": SECRET}), {}),
    ],
)
def test_invalid_requests_are_422_and_never_echo_input(bundle, caplog, content, headers):
    caplog.set_level(logging.DEBUG)
    backend = FakeBackend()
    with TestClient(make_app(bundle, backend)) as client:
        r = client.post("/v1/predict", content=content, headers=headers)
        metrics = client.get("/metrics").text
    assert_error(r, 422, "invalid_request")
    assert backend.calls == 0
    for sink in (r.text, str(r.headers), metrics, caplog.text):
        assert SECRET not in sink


def test_longest_valid_text_fits_the_body_limit(bundle):
    with TestClient(make_app(bundle)) as client:
        body = json.dumps({"text": "😀" * 1000})  # escaped as surrogate pairs
        assert client.post("/v1/predict", content=body, headers=JSON).status_code == 200


def test_unknown_paths_and_methods_never_echo_input(bundle, caplog):
    caplog.set_level(logging.DEBUG)
    with TestClient(make_app(bundle), follow_redirects=False) as client:
        missing = client.get(f"/{SECRET}?q={SECRET}")
        slash = client.post(f"/v1/predict/?q={SECRET}", json={"text": SECRET})
        method = client.put(f"/v1/predict?q={SECRET}", json={"text": SECRET})
        metrics = client.get("/metrics").text
    assert_error(missing, 404, "not_found")
    assert_error(slash, 404, "not_found")
    assert_error(method, 405, "method_not_allowed")
    assert method.headers["allow"] == "POST"
    # The test client itself logs request URLs; only server records matter here.
    server_log = " ".join(r.getMessage() for r in caplog.records if not r.name.startswith("http"))
    for sink in (missing.text, slash.text, method.text, str(slash.headers), metrics, server_log):
        assert SECRET not in sink


@pytest.mark.parametrize(
    ("result", "status", "code"),
    [
        (BackendUnavailable(SECRET), 503, "unavailable"),
        (BackendTimeout(SECRET), 504, "timeout"),
        (BackendError(SECRET), 500, "internal"),
        (RuntimeError(SECRET), 500, "internal"),
        (np.full((1, N_LABELS), np.nan, np.float32), 500, "internal"),
        (np.zeros((1, N_LABELS - 1), np.float32), 500, "internal"),
        (np.zeros((2, N_LABELS), np.float32), 500, "internal"),
        (np.zeros((1, N_LABELS), np.float64), 500, "internal"),
    ],
)
def test_backend_failures(bundle, caplog, result, status, code):
    caplog.set_level(logging.DEBUG)
    backend = FakeBackend(result)
    with TestClient(make_app(bundle, backend)) as client:
        r = client.post("/v1/predict", json={"text": f"thẻ {SECRET}"})
        metrics = client.get("/metrics").text
    assert_error(r, status, code)
    assert backend.calls == 1  # no hidden retry
    assert f'bankserve_errors_total{{code="{code}"}} 1.0' in metrics
    assert "bankserve_inflight 0.0" in metrics
    for sink in (r.text, metrics, caplog.text):
        assert SECRET not in sink


def run_async(app, scenario):
    async def main():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await scenario(client)

    return asyncio.run(main())


def test_overload_is_429_and_recovers(bundle):
    backend = FakeBackend(delay=0.2)

    async def scenario(client):
        burst = await asyncio.gather(*(client.post("/v1/predict", json={"text": "thẻ"}) for _ in range(5)))
        return burst, await client.post("/v1/predict", json={"text": "thẻ"})

    burst, after = run_async(make_app(bundle, backend, max_inflight=2), scenario)
    assert sorted(r.status_code for r in burst) == [200, 200, 429, 429, 429]
    assert_error(next(r for r in burst if r.status_code == 429), 429, "overloaded")
    assert after.status_code == 200
    assert backend.calls == 3


def test_slot_is_released_after_timeout_and_after_cancel(bundle):
    backend = FakeBackend(delay=30)

    async def scenario(client):
        timed_out = await client.post("/v1/predict", json={"text": "thẻ"})
        cancelled = asyncio.create_task(client.post("/v1/predict", json={"text": "thẻ"}))
        while backend.calls < 2:
            await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        assert cancelled.cancelled()
        backend.delay = 0
        return timed_out, await client.post("/v1/predict", json={"text": "thẻ"})

    timed_out, after = run_async(make_app(bundle, backend, max_inflight=1, timeout_s=0.2), scenario)
    assert_error(timed_out, 504, "timeout")
    assert after.status_code == 200


def test_deadline_covers_a_slow_body(bundle):
    async def slow_body():
        yield b'{"text": '
        await asyncio.sleep(30)

    async def scenario(client):
        return await client.post("/v1/predict", content=slow_body(), headers=JSON)

    assert_error(run_async(make_app(bundle, timeout_s=0.1), scenario), 504, "timeout")


def test_body_without_content_length_stops_at_the_limit(bundle):
    sent = []

    async def endless():
        while len(sent) < 1000:
            sent.append(1)
            yield b" " * 1024

    async def scenario(client):
        return await client.post("/v1/predict", content=endless(), headers=JSON)

    assert_error(run_async(make_app(bundle), scenario), 422, "invalid_request")
    assert len(sent) <= MAX_BODY_BYTES // 1024 + 1


def test_health(bundle):
    with TestClient(make_app(bundle)) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"model_version": "7", "backend": "ort", "bundle_sha256": bundle.sha256}


@pytest.mark.parametrize("backend", [FakeBackend(loaded_version="6"), FakeBackend(RuntimeError(SECRET))])
def test_not_ready_is_503_while_live_stays_200(bundle, caplog, backend):
    with TestClient(make_app(bundle, backend)) as client:
        r = client.get("/health/ready")
        assert_error(r, 503, "unavailable")
        assert client.get("/health/live").status_code == 200
    assert SECRET not in r.text + caplog.text


def test_metrics_per_app(bundle):
    make_app(bundle)  # a second app must not collide with the first registry
    with TestClient(make_app(bundle)) as client:
        client.post("/v1/predict", json={"text": "thẻ"})
        client.post("/v1/predict", json={"text": "xyzzy"})
        text = client.get("/metrics").text
    for line in (
        'bankserve_requests_total{status="200"} 2.0',
        'bankserve_routes_total{route="suggest"} 1.0',
        'bankserve_routes_total{route="human_review"} 1.0',
        'bankserve_step_seconds_count{step="preprocess"} 2.0',
        'bankserve_step_seconds_count{step="inference"} 1.0',
        'bankserve_step_seconds_count{step="total"} 2.0',
        'bankserve_step_seconds_bucket{le="5e-05",step="preprocess"}',
        "bankserve_inflight 0.0",
        f'bankserve_model_info{{backend="ort",bundle_sha256="{bundle.sha256}",version="7"}} 1.0',
    ):
        assert line in text


def test_top_score_and_process_metrics(bundle):
    logits = np.zeros((1, N_LABELS), dtype=np.float32)
    with patch("bankserve.api.app.ProcessCollector", wraps=ProcessCollector) as collector:
        with TestClient(make_app(bundle, FakeBackend(logits))) as client:
            response = client.post("/v1/predict", json={"text": "thẻ"})
            client.post("/v1/predict", json={"text": "xyzzy"})
            metrics = client.get("/metrics").text
    assert response.json()["route"] == "human_review"
    assert collector.call_count == 1 and collector.call_args.kwargs["registry"] is not None
    if sys.platform == "linux":
        assert "process_start_time_seconds " in metrics
    families = {family.name: family for family in text_string_to_metric_families(metrics)}
    top_score = families["bankserve_top_score"].samples
    buckets = [sample for sample in top_score if sample.name.endswith("_bucket")]
    assert [float(sample.labels["le"]) for sample in buckets] == [i / 10 for i in range(1, 11)] + [np.inf]
    assert all(set(sample.labels) == {"le"} and sample.value == 1 for sample in buckets)
    assert "bankserve_top_score_count 1.0" in metrics
    total = next(sample for sample in top_score if sample.name.endswith("_sum"))
    assert total.value == response.json()["predictions"][0]["score"]


@pytest.mark.parametrize(
    ("text", "limit", "status", "calls"),
    [("thẻ", 0.05, 504, 0), ("xyzzy", 0.05, 504, 0), ("thẻ", 5.0, 200, 1), ("xyzzy", 5.0, 200, 0)],
)
def test_slow_preprocessing_uses_up_the_deadline(bundle, monkeypatch, text, limit, status, calls):
    def slow(value):
        time.sleep(0.1)
        return normalize(value)

    monkeypatch.setattr("bankserve.api.app.normalize", slow)
    backend = FakeBackend()
    assert post(make_app(bundle, backend, timeout_s=limit), text).status_code == status
    assert backend.calls == calls and all(t < limit - 0.09 for t in backend.timeouts)


def test_readiness_check_has_a_deadline(bundle):
    class Stuck(FakeBackend):
        async def ready(self):
            await asyncio.sleep(30)

    with TestClient(make_app(bundle, Stuck(), timeout_s=0.05)) as client:
        assert_error(client.get("/health/ready"), 503, "unavailable")


def test_failed_requests_are_counted_by_status(bundle):
    with TestClient(make_app(bundle, FakeBackend(BackendTimeout("x")))) as client:
        client.post("/v1/predict", json={"text": "thẻ"})
        assert 'bankserve_requests_total{status="504"} 1.0' in client.get("/metrics").text
