# syntax=docker/dockerfile:1.7
# The HTTP API with ONE framework installed (frameworks are never combined; see docs/adr/0002).
#   docker build --build-arg EXTRA=langgraph -t afb-api:langgraph .
ARG EXTRA=raw

# ---- build stage: build wheels once, keep the runtime image small ----
FROM python:3.12-slim AS builder
ARG EXTRA
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY afb_core ./afb_core
COPY afb_impls ./afb_impls
COPY afb_bench ./afb_bench
RUN pip wheel --wheel-dir /wheels ".[api,${EXTRA}]"

# ---- runtime stage ----
FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    AFB_API_MODE=scripted CREWAI_DISABLE_TELEMETRY=true CREWAI_TRACING_ENABLED=false
RUN useradd --create-home --uid 10001 app
WORKDIR /srv
COPY --from=builder /wheels /wheels
RUN pip install /wheels/* && rm -rf /wheels
USER app
EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8100/healthz').status==200 else 1)"
CMD ["uvicorn", "afb_bench.api:app", "--host", "0.0.0.0", "--port", "8100"]
