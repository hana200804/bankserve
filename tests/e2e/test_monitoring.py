"""Offline contract tests and opt-in live stack verification for Prometheus + Grafana monitoring."""

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from bankserve.api.app import create_app
from bankserve.api.settings import Settings
from bankserve.contracts import N_LABELS, BackendUnavailable
from infra.triton.model_repository import write_repository

ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = ROOT / "compose.yaml"
MONITORING_DIR = ROOT / "infra" / "monitoring"
PROMETHEUS_CONFIG = MONITORING_DIR / "prometheus" / "prometheus.yml"
GRAFANA_DATASOURCE = MONITORING_DIR / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
GRAFANA_DASHBOARD_PROVIDER = MONITORING_DIR / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
DASHBOARD_PATH = MONITORING_DIR / "grafana" / "dashboards" / "bankserve.json"

YAML_FILES = (COMPOSE_PATH, PROMETHEUS_CONFIG, GRAFANA_DATASOURCE, GRAFANA_DASHBOARD_PROVIDER)
TRITON_METRICS = frozenset(
    {"nv_inference_count", "nv_inference_exec_count", "nv_inference_queue_duration_us"}
)
# The API exports these on Linux only, so an offline run on Windows cannot see them.
PROCESS_METRICS = frozenset({"process_cpu_seconds_total", "process_resident_memory_bytes"})
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
LOCALHOST_PORT_RE = re.compile(r"^127\.0\.0\.1:(\d+):(\d+)(?:/(tcp|udp))?$")
FORBIDDEN_PORTS = {8080, 9000}
PROMQL_KEYWORDS = frozenset(
    {
        "and",
        "atan2",
        "bool",
        "by",
        "group_left",
        "group_right",
        "ignoring",
        "inf",
        "nan",
        "offset",
        "on",
        "or",
        "unless",
        "without",
    }
)


class _FakeBackend:
    name = "ort"
    model_version = "1"

    def __init__(self):
        self.fail = False

    async def infer(self, features, timeout_s):
        if self.fail:
            raise BackendUnavailable("down")
        return features[:, :N_LABELS] * np.float32(20)

    async def ready(self):
        return not self.fail

    async def close(self):
        pass


def _real_api_metric_names(bundle) -> set[str]:
    """Generate real /metrics exposition text from the FastAPI app and return all exported metric names."""
    backend = _FakeBackend()
    app = create_app(bundle, backend, Settings(timeout_s=5.0))
    with TestClient(app) as client:
        assert client.post("/v1/predict", json={"text": "thẻ"}).status_code == 200
        assert client.post("/v1/predict", json={"text": "xyzzy"}).status_code == 200
        assert client.post("/v1/predict", json={"text": "   "}).status_code == 422
        backend.fail = True
        assert client.post("/v1/predict", json={"text": "thẻ"}).status_code == 503
        text = client.get("/metrics").text
    names: set[str] = set()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        metric = line.split("{", 1)[0].split(" ", 1)[0].strip()
        if metric:
            names.add(metric)
    return names


def extract_promql_metrics(expr: str) -> set[str]:
    """Extract metric identifiers referenced by a PromQL expression."""
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`[^`]*`', " ", expr)
    cleaned = re.sub(r"\{[^{}]*\}", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^()]*\)",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    metrics: set[str] = set()
    for match in re.finditer(r"\b([a-zA-Z_:][a-zA-Z0-9_:]*)\b(\s*\()?", cleaned):
        ident, is_call = match.group(1), match.group(2)
        if is_call or ident.lower() in PROMQL_KEYWORDS:
            continue
        metrics.add(ident)
    return metrics


def _load_compose() -> dict:
    return yaml.safe_load(COMPOSE_PATH.read_text("utf-8"))


def _load_dashboard() -> dict:
    return json.loads(DASHBOARD_PATH.read_text("utf-8"))


def _parse_retention_hours(flag_value: str) -> float:
    match = re.fullmatch(r"(\d+)([smhd])", flag_value)
    assert match, f"unexpected retention duration: {flag_value!r}"
    amount, unit = int(match.group(1)), match.group(2)
    scale = {"s": 1 / 3600, "m": 1 / 60, "h": 1.0, "d": 24.0}[unit]
    return amount * scale


def test_promql_metric_extractor_catches_unknown_metrics():
    expr = (
        "1000 * histogram_quantile(0.95, sum by (step, le) "
        '(rate(bankserve_step_seconds_bucket{step="total"}[1m]))) + fake_metric'
    )
    assert extract_promql_metrics(expr) == {"bankserve_step_seconds_bucket", "fake_metric"}
    ratio = "sum by (route) (rate(a_total[1m])) / ignoring(route) group_left() (sum(rate(b_total[1m])) > 0)"
    assert extract_promql_metrics(ratio) == {"a_total", "b_total"}


@pytest.mark.parametrize("path", YAML_FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_monitoring_yaml_files_parse(path: Path):
    data = yaml.safe_load(path.read_text("utf-8"))
    assert isinstance(data, dict) and data


def test_monitoring_compose_profile_hardening_and_budgets():
    compose = _load_compose()
    services = compose["services"]

    # No cAdvisor and existing serving budgets / independence remain untouched.
    assert "cadvisor" not in {name.lower() for name in services}
    assert (services["api-ort"]["cpus"], services["api-ort"]["mem_limit"]) == (3, "1536m")
    assert (services["api-triton"]["cpus"], services["api-triton"]["mem_limit"]) == (2, "512m")
    assert (services["triton"]["cpus"], services["triton"]["mem_limit"]) == (1, "1g")
    for serving in ("api-ort", "api-triton", "triton"):
        assert "monitoring" not in services[serving].get("profiles", [])
        deps = services[serving].get("depends_on", {})
        dep_names = set(deps) if isinstance(deps, (dict, list)) else set()
        assert not (dep_names & {"prometheus", "grafana"})

    for name in ("prometheus", "grafana"):
        svc = services[name]
        assert svc["profiles"] == ["monitoring"]
        assert DIGEST_RE.search(svc["image"]), f"{name} image must be pinned by sha256 digest"
        assert svc["read_only"] is True
        assert "ALL" in svc["cap_drop"]
        assert "no-new-privileges:true" in svc["security_opt"]
        assert svc["mem_limit"] == "256m"
        ports = svc.get("ports", [])
        assert ports, f"{name} must publish a localhost port"
        for port in ports:
            match = LOCALHOST_PORT_RE.match(str(port))
            assert match, f"{name} port {port!r} must bind 127.0.0.1 only"
            assert int(match.group(1)) not in FORBIDDEN_PORTS

    # Short retention on Prometheus.
    prom_cmd = services["prometheus"]["command"]
    retention_flags = [arg for arg in prom_cmd if arg.startswith("--storage.tsdb.retention.time=")]
    assert len(retention_flags) == 1
    assert 0 < _parse_retention_hours(retention_flags[0].split("=", 1)[1]) <= 24
    assert any(arg.startswith("--storage.tsdb.retention.size=") for arg in prom_cmd)


def test_grafana_has_no_login_secret_and_disables_admin_and_telemetry():
    compose = _load_compose()
    env = compose["services"]["grafana"]["environment"]
    assert env["GF_AUTH_ANONYMOUS_ENABLED"] == "true"
    assert env["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Viewer"
    assert env["GF_AUTH_DISABLE_LOGIN_FORM"] == "true"
    assert env["GF_AUTH_BASIC_ENABLED"] == "false"
    assert env["GF_SECURITY_DISABLE_INITIAL_ADMIN_CREATION"] == "true"
    assert env["GF_ANALYTICS_REPORTING_ENABLED"] == "false"
    assert env["GF_ANALYTICS_CHECK_FOR_UPDATES"] == "false"
    assert env["GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES"] == "false"
    assert env["GF_NEWS_NEWS_FEED_ENABLED"] == "false"

    # Never store admin passwords or secrets in compose or provisioning files.
    for key in env:
        assert not re.search(r"PASSWORD|SECRET|TOKEN", key, re.IGNORECASE), f"secret key {key!r} in git"
    for path in (PROMETHEUS_CONFIG, GRAFANA_DATASOURCE, GRAFANA_DASHBOARD_PROVIDER, DASHBOARD_PATH):
        text = path.read_text("utf-8")
        assert not re.search(r"admin_password|basicAuthPassword|password\s*:", text, re.IGNORECASE)


def test_prometheus_scrapes_api_and_triton_without_ort_alert_storm():
    prom = yaml.safe_load(PROMETHEUS_CONFIG.read_text("utf-8"))
    assert not prom.get("rule_files")
    jobs = {job["job_name"]: job for job in prom["scrape_configs"]}
    assert set(jobs) == {"bankserve-api", "triton"}

    api_job = jobs["bankserve-api"]
    assert api_job.get("metrics_path", "/metrics") == "/metrics"
    api_sd = api_job["dns_sd_configs"][0]
    assert set(api_sd["names"]) == {"api-ort", "api-triton"}
    assert api_sd["port"] == 8088

    triton_job = jobs["triton"]
    assert triton_job.get("metrics_path", "/metrics") == "/metrics"
    # DNS SD treats missing Triton under the ort profile as zero targets instead of down-target churn.
    triton_sd = triton_job["dns_sd_configs"][0]
    assert triton_sd["names"] == ["triton"]
    assert triton_sd["port"] == 8003

    datasource = yaml.safe_load(GRAFANA_DATASOURCE.read_text("utf-8"))["datasources"][0]
    assert datasource["url"] == "http://prometheus:9090"
    assert datasource["uid"] == "prometheus"
    assert datasource["type"] == "prometheus"


def test_dashboard_metrics_exist_in_real_api_or_triton_and_cover_requirements(bundle):
    api_metrics = _real_api_metric_names(bundle)
    allowed = api_metrics | TRITON_METRICS | PROCESS_METRICS
    dashboard = _load_dashboard()
    panels = dashboard["panels"]
    assert panels

    referenced: set[str] = set()
    all_exprs: list[str] = []
    latency_panels = []
    for panel in panels:
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel.get("targets", []):
            expr = target["expr"]
            all_exprs.append(expr)
            metrics = extract_promql_metrics(expr)
            assert metrics, f"panel {panel['title']!r} query has no metric: {expr}"
            unknown = metrics - allowed
            assert not unknown, f"panel {panel['title']!r} references unknown metrics: {sorted(unknown)}"
            referenced |= metrics
            if "bankserve_step_seconds_bucket" in metrics:
                latency_panels.append(panel)

    # Every required metric group is present.
    required = {
        "bankserve_requests_total",
        "bankserve_errors_total",
        "bankserve_step_seconds_bucket",
        "bankserve_inflight",
        "bankserve_routes_total",
        "bankserve_model_info",
        "bankserve_top_score_bucket",
        "bankserve_guard_hits_total",
        *PROCESS_METRICS,
        "nv_inference_count",
        "nv_inference_exec_count",
        "nv_inference_queue_duration_us",
    }
    assert required <= referenced

    # Latency panels cover p50/p95/p99 across total, preprocess, inference and show the 50 ms target line.
    latency_exprs = " ".join(t["expr"] for p in latency_panels for t in p.get("targets", []))
    for token in ("0.50", "0.95", "0.99", "total", "preprocess", "inference"):
        assert token in latency_exprs, f"missing {token!r} in latency panels"
    has_50ms_line = any(
        p.get("fieldConfig", {}).get("defaults", {}).get("unit") == "ms"
        and p.get("fieldConfig", {})
        .get("defaults", {})
        .get("custom", {})
        .get("thresholdsStyle", {})
        .get("mode")
        == "line"
        and any(
            step.get("value") == 50
            for step in p.get("fieldConfig", {}).get("defaults", {}).get("thresholds", {}).get("steps", [])
        )
        for p in latency_panels
    )
    assert has_50ms_line, "latency panel must display a visible 50 ms threshold line"

    # No overlapping panel coordinates on the 24-column grid.
    occupied: set[tuple[int, int]] = set()
    for panel in panels:
        pos = panel["gridPos"]
        assert 0 <= pos["x"] and pos["x"] + pos["w"] <= 24
        cells = {
            (x, y) for x in range(pos["x"], pos["x"] + pos["w"]) for y in range(pos["y"], pos["y"] + pos["h"])
        }
        assert not (occupied & cells), f"panel {panel['title']!r} overlaps another panel"
        occupied |= cells


# --- Live integration test (opt-in so offline CI never requires Docker) ---------------------


def _http_json(url: str, *, method: str = "GET", data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(body)
        except json.JSONDecodeError:
            return err.code, {"raw": body}


def _prom_query(expr: str) -> dict:
    qs = urllib.parse.urlencode({"query": expr})
    status, body = _http_json(f"http://127.0.0.1:9090/api/v1/query?{qs}")
    assert status == 200 and body["status"] == "success", (expr, status, body)
    return body["data"]


@pytest.mark.triton
@pytest.mark.skipif(
    os.environ.get("BANKSERVE_MONITORING_LIVE") != "1",
    reason="set BANKSERVE_MONITORING_LIVE=1 to run real Prometheus + Grafana + Triton integration",
)
def test_monitoring_live_stack_returns_prometheus_evidence(tmp_path, make_bundle):
    running = subprocess.run(
        ["docker", "ps", "--format", "{{.Names}}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.splitlines()
    assert not any(name.startswith("bankserve-") for name in running), f"existing stack running: {running}"

    bundle = make_bundle("mon-v1")
    releases = tmp_path / "releases"
    version_dir = releases / "1"
    version_dir.mkdir(parents=True)
    shutil.copytree(bundle.path, version_dir / "bundle")
    (releases / "current.json").write_text(
        json.dumps({"version": "1", "bundle_sha256": bundle.sha256, "previous": None}),
        "utf-8",
    )
    triton_models = tmp_path / "triton-models"
    write_repository(version_dir / "bundle", 1, "off", triton_models)

    project = f"bankserve-mon-{uuid4().hex[:8]}"
    env = {
        **os.environ,
        "BANKSERVE_RELEASES": releases.as_posix(),
        "BANKSERVE_TRITON_MODELS": triton_models.as_posix(),
    }
    env.pop("COMPOSE_PROFILES", None)

    def compose(profiles: list[str], *args: str, check: bool = True):
        cmd = ["docker", "compose", "-p", project, "-f", str(COMPOSE_PATH)]
        for profile in profiles:
            cmd.extend(["--profile", profile])
        cmd.extend(args)
        return subprocess.run(
            cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=check, timeout=180
        )

    dashboard = _load_dashboard()
    evidence: dict = {"project": project, "triton_profile": {}, "ort_profile": {}}

    try:
        # 1) Triton + monitoring: both targets up and every dashboard query returns data.
        compose(["triton", "monitoring"], "up", "-d", "--no-build", "--wait", "--wait-timeout", "90")

        deadline = time.monotonic() + 45
        active_targets = []
        while time.monotonic() < deadline:
            status, payload = _http_json("http://127.0.0.1:9090/api/v1/targets")
            assert status == 200 and payload["status"] == "success"
            active_targets = payload["data"]["activeTargets"]
            up_jobs = {t["labels"]["job"] for t in active_targets if t["health"] == "up"}
            if up_jobs == {"bankserve-api", "triton"} and len(active_targets) == 2:
                break
            time.sleep(1)
        else:
            pytest.fail(f"expected both targets up, got: {active_targets}")

        # Generate traffic across multiple scrape intervals so rate() queries have >= 2 samples.
        json_headers = {"Content-Type": "application/json"}
        for _ in range(3):
            for text in ("thẻ", "tiền", "xyzzy"):
                code, _ = _http_json(
                    "http://127.0.0.1:8088/v1/predict",
                    method="POST",
                    data=json.dumps({"text": text}).encode("utf-8"),
                    headers=json_headers,
                )
                assert code == 200
            code, _ = _http_json(
                "http://127.0.0.1:8088/v1/predict",
                method="POST",
                data=json.dumps({"text": "   "}).encode("utf-8"),
                headers=json_headers,
            )
            assert code == 422
            time.sleep(6)

        query_results = {}
        for panel in dashboard["panels"]:
            for target in panel["targets"]:
                key = f"{panel['title']} [{target['refId']}]"
                data = _prom_query(target["expr"])
                assert data["result"], f"empty Prometheus result for {key}: {target['expr']}"
                query_results[key] = {"expr": target["expr"], "result": data["result"]}

        # Verify Grafana anonymous viewer and provisioned dashboard without any credentials.
        g_health_code, g_health = _http_json("http://127.0.0.1:3000/api/health")
        assert g_health_code == 200 and g_health["database"] == "ok"
        g_dash_code, g_dash = _http_json("http://127.0.0.1:3000/api/dashboards/uid/bankserve-overview")
        assert g_dash_code == 200 and g_dash["dashboard"]["title"] == dashboard["title"]
        login_code, login_body = _http_json(
            "http://127.0.0.1:3000/login",
            method="POST",
            data=json.dumps({"user": "admin", "password": "admin"}).encode("utf-8"),
            headers=json_headers,
        )
        assert login_code in (400, 401, 403, 404), (login_code, login_body)
        admin_code, _ = _http_json("http://127.0.0.1:3000/api/admin/stats")
        assert admin_code in (401, 403)

        evidence["triton_profile"] = {
            "targets": [
                {
                    "job": t["labels"]["job"],
                    "instance": t["labels"]["instance"],
                    "health": t["health"],
                }
                for t in active_targets
            ],
            "queries": query_results,
            "grafana": {
                "health": g_health,
                "dashboard_uid": g_dash["dashboard"]["uid"],
                "panel_count": len(g_dash["dashboard"]["panels"]),
                "admin_login_status": login_code,
                "admin_login_response": login_body,
                "admin_stats_status": admin_code,
            },
        }
        compose(["triton", "monitoring"], "down")

        # 2) ORT + monitoring: API target up, missing Triton produces 0 down targets.
        compose(["ort", "monitoring"], "up", "-d", "--no-build", "--wait", "--wait-timeout", "90")
        deadline = time.monotonic() + 45
        ort_targets = []
        while time.monotonic() < deadline:
            status, payload = _http_json("http://127.0.0.1:9090/api/v1/targets")
            assert status == 200 and payload["status"] == "success"
            ort_targets = payload["data"]["activeTargets"]
            if len(ort_targets) == 1 and ort_targets[0]["health"] == "up":
                break
            time.sleep(1)
        else:
            pytest.fail(f"expected only api-ort target up, got: {ort_targets}")

        assert ort_targets[0]["labels"]["job"] == "bankserve-api"
        assert ort_targets[0]["labels"]["instance"] == "api-ort:8088"
        evidence["ort_profile"] = {
            "targets": [
                {
                    "job": t["labels"]["job"],
                    "instance": t["labels"]["instance"],
                    "health": t["health"],
                }
                for t in ort_targets
            ]
        }
    except subprocess.CalledProcessError as err:
        logs = compose(["triton", "ort", "monitoring"], "logs", "--no-color", check=False)
        pytest.fail(f"{err.stderr}\n{logs.stdout}\n{logs.stderr}")
    finally:
        compose(["triton", "ort", "monitoring"], "down", check=False)

    rendered = json.dumps(evidence, indent=2)
    print(rendered)
    if out := os.environ.get("BANKSERVE_MONITORING_EVIDENCE"):
        Path(out).write_text(rendered + "\n", "utf-8")
