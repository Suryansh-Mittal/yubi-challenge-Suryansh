# syntax=docker/dockerfile:1
# Production container for the bond pricing engine.
# Base image pinned by digest-free tag of an exact patch release; deps installed from uv.lock (frozen).
FROM python:3.11.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

# Optional build secret "ca" lets builds behind a TLS-intercepting proxy trust its CA.
# It is a no-op in a normal build (secret absent) and never lands in an image layer.
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    pip install --no-cache-dir uv==0.11.32

WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    uv sync --frozen --no-install-project --python /usr/local/bin/python3.11

COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY Makefile ./
RUN --mount=type=secret,id=ca,required=false \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    uv sync --frozen --no-editable --python /usr/local/bin/python3.11

RUN useradd --create-home engine && mkdir -p /app/out && chown -R engine /app
USER engine

ENTRYPOINT ["python", "-m", "bond_engine.cli"]
CMD ["run", "--out", "/app/out"]
