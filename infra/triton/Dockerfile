# CPU-only Triton 2.76.0 (NVIDIA 26.12). Local use only: the files copied here are covered by the NVIDIA Deep
# Learning Container License kept in /opt/tritonserver, so never push this image to a registry.
# Build: docker compose --profile triton build triton
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS fetch
COPY fetch.py /
RUN python -I /fetch.py /out

# Same release as NVIDIA's base, because the binaries need its glibc and libstdc++.
FROM ubuntu:26.04@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
RUN apt-get update && apt-get install -y --no-install-recommends \
        libb64-0d libcurl4t64 libnuma1 libssh2-1t64 libxml2-16 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=fetch /out /
# Fail the build, not the server, when a library is missing.
RUN printf '%s\n' /opt/tritonserver/lib /usr/local/cuda-13.5/targets/x86_64-linux/lib \
        > /etc/ld.so.conf.d/triton.conf && ldconfig \
    && ! ldd /opt/tritonserver/bin/tritonserver /opt/tritonserver/backends/onnxruntime/libtriton_onnxruntime.so \
        | grep "not found"
ENV ORT_DISABLE_TELEMETRY=1
USER 1000:1000
WORKDIR /opt/tritonserver
EXPOSE 8001 8002 8003
# Ubuntu has no curl or python, and server health alone does not prove that the model loaded.
HEALTHCHECK --interval=2s --timeout=3s --start-period=30s --retries=5 CMD ["bash", "-c", \
    "exec 3<>/dev/tcp/127.0.0.1/8001; printf 'GET /v2/models/bank_intent/ready HTTP/1.0\\r\\n\\r\\n' >&3; grep -q '200 OK' <&3"]
# Mount a repository written by model_repository.py at /models.
ENTRYPOINT ["/opt/tritonserver/bin/tritonserver", "--model-repository=/models", \
    "--http-port=8001", "--metrics-port=8003", "--grpc-port=8002"]
