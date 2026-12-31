"""REST service: validate, normalize, TF-IDF, infer, route. Request text never leaves this process."""

import asyncio
import logging
import traceback
from contextlib import asynccontextmanager
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    ProcessCollector,
)
from prometheus_client import generate_latest as render_metrics
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from bankserve.api.settings import Settings
from bankserve.contracts import (
    Backend,
    BackendTimeout,
    BackendUnavailable,
    Bundle,
    Prediction,
    PredictRequest,
    PredictResponse,
    check_logits,
    decide,
    needs_person,
    normalize,
    softmax,
)
from bankserve.data.tfidf import Tfidf

log = logging.getLogger("bankserve.api")

MAX_BODY_BYTES = 16 * 1024  # 1000 non-BMP characters written as \uXXXX pairs take 12 kB
BUCKETS = (50e-6, 1e-4, 25e-5, 5e-4, 1e-3, 25e-4, 5e-3, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
STATUS = {
    "invalid_request": 422,
    "overloaded": 429,
    "unavailable": 503,
    "timeout": 504,
    "internal": 500,
    "not_found": 404,
    "method_not_allowed": 405,
}


def error_response(code: str, request_id: str, headers=None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "request_id": request_id}}, STATUS[code], headers)


async def read_request(request: Request) -> PredictRequest | None:
    """None for any unacceptable body. The reason is dropped because pydantic errors quote the input."""
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        return None
    body = bytearray()
    try:
        # Counting real bytes also covers chunked bodies, which carry no Content-Length.
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY_BYTES:
                return None
        return PredictRequest.model_validate_json(bytes(body))
    except (ValidationError, ClientDisconnect):
        return None


def create_app(bundle: Bundle, backend: Backend, settings: Settings) -> FastAPI:
    """Serve one bundle through one backend. The app closes `backend` on shutdown."""
    tfidf = Tfidf(bundle.vocab, bundle.idf)
    inflight = 0

    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    requests = Counter("bankserve_requests", "Finished requests by status", ["status"], registry=registry)
    routes = Counter("bankserve_routes", "Routing decisions", ["route"], registry=registry)
    guard_hits = Counter("bankserve_guard_hits", "Routing guard matches", registry=registry)
    top_score = Histogram(
        "bankserve_top_score", "Top softmax score", buckets=[i / 10 for i in range(1, 11)], registry=registry
    )
    errors = Counter("bankserve_errors", "Error responses by code", ["code"], registry=registry)
    steps = Histogram("bankserve_step_seconds", "Time per step", ["step"], buckets=BUCKETS, registry=registry)
    Gauge("bankserve_inflight", "Requests being processed", registry=registry).set_function(lambda: inflight)
    Info("bankserve_model", "Model being served", registry=registry).info(
        {"version": backend.model_version, "backend": backend.name, "bundle_sha256": bundle.sha256}
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await backend.close()

    # A slash redirect would echo the path and query string back in Location.
    app = FastAPI(title="bankserve", lifespan=lifespan, redirect_slashes=False)

    def fail(code: str, request_id: str, headers=None) -> JSONResponse:
        errors.labels(code).inc()
        requests.labels(str(STATUS[code])).inc()
        return error_response(code, request_id, headers)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return fail("invalid_request", uuid4().hex)

    @app.exception_handler(HTTPException)
    async def on_http_error(_: Request, exc: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "invalid_request")
        return fail(code, uuid4().hex, exc.headers)

    async def classify(req: PredictRequest, request_id: str, deadline: float) -> PredictResponse:
        with steps.labels("preprocess").time():
            text = normalize(req.text)
            guard_hit = needs_person(text)
            features = tfidf.transform_one(text)
        # Preprocessing holds the event loop, so the timer cannot have fired yet when it overruns.
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError
        predictions, route = [], "human_review"
        if features.any():
            with steps.labels("inference").time():
                logits = await backend.infer(features, remaining)
            check_logits(logits, 1, bundle.n_labels)
            scores = softmax(logits[0])
            top = np.argsort(-logits[0], kind="stable")[: req.top_k]
            predictions = [Prediction(label=bundle.labels[i], score=float(scores[i])) for i in top]
            top_score.observe(predictions[0].score)
            route = decide(predictions[0].score, bundle.threshold)
        if guard_hit:
            guard_hits.inc()
            route = "human_review"
        return PredictResponse(
            request_id=request_id,
            model_version=backend.model_version,
            backend=backend.name,
            predictions=predictions,
            route=route,
        )

    # The body is read by hand so the size limit and the deadline apply before any parsing.
    body_schema = {"schema": PredictRequest.model_json_schema()}
    openapi = {"requestBody": {"required": True, "content": {"application/json": body_schema}}}

    @app.post("/v1/predict", response_model=PredictResponse, openapi_extra=openapi)
    async def predict(request: Request) -> Response:
        nonlocal inflight
        request_id = uuid4().hex
        if inflight >= settings.max_inflight:
            return fail("overloaded", request_id)
        inflight += 1
        try:
            with steps.labels("total").time():
                async with asyncio.timeout(settings.timeout_s) as timer:
                    req = await read_request(request)
                    if req is None:
                        return fail("invalid_request", request_id)
                    result = await classify(req, request_id, timer.when())
            response = Response(result.model_dump_json(), media_type="application/json")
        except (TimeoutError, BackendTimeout):
            return fail("timeout", request_id)
        except BackendUnavailable:
            return fail("unavailable", request_id)
        except Exception as e:
            # Type and location only: an arbitrary exception message may quote the input.
            where = traceback.extract_tb(e.__traceback__)[-1]
            log.error(
                "predict failed request_id=%s type=%s at %s:%s",
                request_id,
                type(e).__name__,
                where.filename,
                where.lineno,
            )
            return fail("internal", request_id)
        finally:
            inflight -= 1
        routes.labels(result.route).inc()
        requests.labels("200").inc()
        return response

    @app.get("/health/live")
    async def live() -> dict:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready() -> Response:
        try:
            async with asyncio.timeout(settings.timeout_s):
                ok = await backend.ready()
        except Exception as e:
            log.warning("readiness check failed type=%s", type(e).__name__)
            ok = False
        if not ok:
            return error_response("unavailable", uuid4().hex)
        return JSONResponse(
            {"model_version": backend.model_version, "backend": backend.name, "bundle_sha256": bundle.sha256}
        )

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(render_metrics(registry), headers={"content-type": CONTENT_TYPE_LATEST})

    return app
